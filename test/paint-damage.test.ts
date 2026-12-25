import assert from 'node:assert/strict';
import { loadPaintEngineFromBytes } from '../editor/src/paint-engine.js';

// Exercise the i64 boundary without depending on a locally compiled engine.
const original = WebAssembly.instantiate;
const memory = new WebAssembly.Memory({ initial: 2 });
let cursor = 8;
let damage = (100n << 48n) | (40n << 32n) | (150n << 16n) | 61n;
const exports = {
  memory,
  wasm_abi_version: () => 2,
  wasm_alloc: (length: number) => { const p = cursor; cursor += length; return p; },
  wasm_free: () => {},
  wasm_stroke_safe: () => damage,
  wasm_stroke_safe_ctx: () => damage,
  wasm_renderer_new: () => 1n,
  wasm_renderer_adopt: () => 1,
  wasm_renderer_composite: () => damage,
  wasm_renderer_free: () => {},
};
WebAssembly.instantiate = (async () => ({ instance: { exports } })) as unknown as typeof WebAssembly.instantiate;
let passed = 0;
let failed = 0;
try {
  const engine = await loadPaintEngineFromBytes(new Uint8Array());
  const expected = { x0: 100, y0: 40, x1: 150, y1: 61 };
  const session = engine.session(new Uint8Array(16), 2, 2);
  const live = engine.liveStroke(new Uint8Array(16), 2, 2, {});
  const op = { brush: {}, points: [] };
  for (const [name, action] of [
    ['session preserves all four coordinates', () => assert.deepEqual(session.stroke(op), expected)],
    ['context stroke preserves all four coordinates', () => assert.deepEqual(session.stroke(op, {}), expected)],
    ['live composite preserves all four coordinates', () => assert.deepEqual(live.composite(), expected)],
    ['negative sentinel still throws', () => {
      damage = -1n;
      assert.throws(() => session.stroke(op), /stroke failed/);
      assert.throws(() => session.stroke(op, {}), /stroke failed/);
      assert.throws(() => live.composite(), /composite failed/);
    }],
  ] as const) {
    try { action(); passed++; console.log(`ok ${name}`); }
    catch (error) { failed++; console.error(`FAIL ${name}`, error); }
  }
  session.free();
  live.free();
} finally {
  WebAssembly.instantiate = original;
}
console.log(`${passed} passed, ${failed} failed`);
if (failed) process.exitCode = 1;
