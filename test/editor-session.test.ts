/** Editor regression tests. No installed app, user documents or real timers. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import ts from 'typescript';
import { createCanvas, ImageData, loadImage } from '@napi-rs/canvas';
import { initializeCanvas, readPsd } from 'ag-psd';
import { exportPsd } from '../src/psd-write.js';
import { DocumentModel } from '../editor/src/document.js';
import type { Backend } from '../editor/src/backend.js';
import { Keymap, keyComboFromEvent } from '../editor/src/keymap.js';
import { isTypingTarget, wireShortcuts } from '../editor/src/shortcuts.js';

const noop = () => {};
const storage = { getItem: () => null, setItem: noop, removeItem: noop };
const canvas = (w: number, h: number) => createCanvas(w, h) as unknown as HTMLCanvasElement;
initializeCanvas(canvas);
Object.assign(globalThis, {
  localStorage: storage, ImageData,
  document: { createElement: () => canvas(1, 1), querySelector: () => null },
  createImageBitmap: async (blob: Blob) => Object.assign(await loadImage(Buffer.from(await blob.arrayBuffer())), { close: noop }),
});

const red = [255, 0, 0, 255], blue = [0, 0, 255, 255];
const rgba = (color: number[]) => Array.from({ length: 16 }, () => color).flat();
function png(color: string) {
  const c = createCanvas(4, 4), ctx = c.getContext('2d');
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 4, 4);
  return c.toBuffer('image/png');
}
const decode = (url: string) => Buffer.from(url.split(',')[1], 'base64');
async function pixelsOf(bytes: Uint8Array, width: number, height: number) {
  const ctx = createCanvas(width, height).getContext('2d');
  ctx.drawImage(await loadImage(Buffer.from(bytes)), 0, 0);
  return Array.from(ctx.getImageData(0, 0, width, height).data);
}
async function pixels(bytes: Uint8Array) {
  return pixelsOf(bytes, 4, 4);
}
const image = 'images/bg.png', mask = 'images/mask.png';
const project = (dir: string) => ({ dir, files: {}, manifest: {
  format: 'compo-project', version: 13, canvas: { width: 4, height: 4 },
  layers: [{ id: 'bg', kind: 'image', name: 'bg', imageFile: image, mask: { file: mask, enabled: true } }],
} });
const stamp = { size: 125, mtimeMs: 100 };
async function fixture() {
  const disk = new Map([['A/' + image, png('transparent')], ['A/' + mask, png('black')],
    ['B/' + image, png('blue')], ['B/' + mask, png('white')]]);
  const writes: string[] = [], copies: Record<string, string>[] = [];
  const backend = {
    statProject: async () => ({ files: {}, manifest: stamp }),
    statManifest: async (dir: string) => dir === 'C' && !copies.length ? null : stamp,
    readProjectImage: async (dir: string, rel: string) => {
      const bytes = disk.get(dir + '/' + rel);
      if (!bytes) throw new Error('missing ' + rel);
      return bytes;
    },
    writeImage: async (dir: string, rel: string, url: string) => { disk.set(dir + '/' + rel, decode(url)); },
    copyImage: async (dir: string, src: string, dst: string) => {
      const bytes = disk.get(dir + '/' + src);
      if (!bytes) throw new Error('missing ' + src);
      disk.set(dir + '/' + dst, bytes);
    },
    listProjectDir: async (dir: string, rel: string) => [...disk.keys()]
      .filter((path) => path.startsWith(dir + '/' + rel + '/'))
      .map((path) => path.slice((dir + '/' + rel + '/').length)),
    deleteProjectPath: async (dir: string, rel: string) => { disk.delete(dir + '/' + rel); },
    writeManifest: async (_dir: string, json: string) => { writes.push(json); },
    saveProjectAs: async (dst: string, _json: string, files: Record<string, string>) => {
      copies.push(files);
      for (const [rel, url] of Object.entries(files)) disk.set(dst + '/' + rel, decode(url));
    },
    pickProject: async () => 'B', pickSaveDir: async () => 'C',
    readProject: async (dir: string) => project(dir), readManifest: async () => project('A').manifest,
  };
  const doc = new DocumentModel(backend as unknown as Backend, noop);
  await doc.load(project('A'));
  const paint = (color: number[]) => assert.ok(doc.applyPixelsToLayer('bg', 'stroke', data => data.set(rgba(color))));
  return { doc, backend, disk, writes, copies, paint };
}

const compositeBytes = (doc: DocumentModel) => {
  const c = doc.composite!;
  return [...c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data];
};

test('geometry: resizing keeps the original files, undo and redo restore painted pixels and masks', async () => {
  const { doc, disk, paint, writes } = await fixture();
  paint(red);
  await doc.invertMask();
  const original = doc.snapshot(), history = doc.pastCount;
  const originals = new Map(disk);
  await doc.resizeImage(2, 2);
  const resized = doc.snapshot(), layer = doc.layers[0];
  assert.equal(doc.pastCount, history + 1);
  assert.equal(writes.length, 0, 'editing must not force a save');
  assert.notEqual(layer.imageFile, image);
  assert.notEqual(layer.mask!.file, mask);
  for (const [key, bytes] of originals) assert.deepEqual(disk.get(key), bytes);
  for (const rel of [layer.imageFile!, layer.mask!.file]) {
    const bytes = disk.get('A/' + rel)!;
    assert.deepEqual([bytes.readUInt32BE(16), bytes.readUInt32BE(20)], [2, 2]);
  }
  assert.deepEqual(compositeBytes(doc), rgba(red).slice(0, 16));
  assert.ok(doc.undo());
  assert.equal(doc.snapshot(), original);
  assert.deepEqual(compositeBytes(doc), rgba(red));
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + image)!), rgba(red));
  assert.deepEqual(await pixels(disk.get('A/' + mask)!), rgba([255, 255, 255, 255]));
  assert.ok(doc.redo());
  assert.equal(doc.snapshot(), resized);
  assert.deepEqual(compositeBytes(doc), rgba(red).slice(0, 16));
  assert.equal(doc.getRaster('bg')!.width, 2);
  assert.ok(doc.applyPixelsToLayer('bg', 'blue', d => d.set(rgba(blue).slice(0, 16))));
  assert.ok(doc.undo()); assert.ok(doc.undo());
  assert.deepEqual(compositeBytes(doc), rgba(red));
  assert.ok(doc.redo()); assert.ok(doc.redo());
  assert.deepEqual(compositeBytes(doc), rgba(blue).slice(0, 16));
});

test('geometry: offset mask inversion previews, undoes and saves in the original mask frame', async () => {
  for (const x of [1, -1]) {
    const { doc, backend, disk, writes } = await fixture();
    const data = project('A');
    const placement = { x, y: 1, width: 3, height: 2 };
    Object.assign(data.manifest.layers[0].mask, { maskLinked: false, maskPlacement: placement });
    disk.set('A/' + image, png('red'));
    const src = createCanvas(3, 2), ctx = src.getContext('2d');
    ctx.fillStyle = 'black'; ctx.fillRect(0, 0, 3, 2);
    ctx.fillStyle = 'white'; ctx.fillRect(0, 0, 2, 2);
    disk.set('A/' + mask, src.toBuffer('image/png'));
    await doc.load(data);
    const expected = (inverted: boolean) => Array.from({ length: 16 }, (_, i) => {
      const mx = i % 4 - x, y = Math.floor(i / 4);
      return mx >= 0 && mx < 3 && y >= 1 && y < 3 && (mx < 2) !== inverted ? red : [0, 0, 0, 0];
    }).flat();
    assert.deepEqual(compositeBytes(doc), expected(false));
    const history = doc.pastCount;
    await doc.invertMask();
    assert.equal(doc.pastCount, history + 1);
    assert.deepEqual(compositeBytes(doc), expected(true));
    assert.ok(doc.undo());
    assert.deepEqual(compositeBytes(doc), expected(false));
    assert.ok(doc.redo());
    assert.deepEqual(compositeBytes(doc), expected(true));
    assert.equal(writes.length, 0);
    await doc.save();
    const saved = disk.get('A/' + mask)!;
    assert.deepEqual([saved.readUInt32BE(16), saved.readUInt32BE(20)], [3, 2]);
    const luma = x < 0 ? [255, 0, 255] : [0, 0, 255];
    const row = luma.flatMap(v => [v, v, v, 255]);
    assert.deepEqual(await pixelsOf(saved, 3, 2), [...row, ...row]);
    const manifest = JSON.parse(writes.at(-1)!);
    assert.deepEqual(manifest.layers[0].mask.maskPlacement, placement);
    const reopened = new DocumentModel(backend as unknown as Backend, noop);
    await reopened.load({ ...data, manifest });
    assert.deepEqual(compositeBytes(reopened), expected(true));
  }
});

test('geometry: history brush crosses consecutive resizes with an untouched intermediate size', async () => {
  const { doc, paint } = await fixture();
  paint(red);
  const painted = doc.pastCount;
  await doc.resizeImage(2, 2);
  await doc.resizeImage(1, 1);
  const check = async (n: number, side: number, color: number[]) => {
    const raster = await doc.rasterAtState('bg', n);
    assert.ok(raster);
    assert.deepEqual([raster.width, raster.height], [side, side], `source at step ${n}`);
    const bytes = new Uint8ClampedArray(side * side * 4);
    raster.exportTo(bytes, side);
    assert.deepEqual([...bytes], rgba(color).slice(0, bytes.length));
  };
  await check(painted + 1, 2, red);
  await check(painted, 4, red);
  await check(0, 4, [0, 0, 0, 0]);
  assert.ok(doc.undo() && doc.undo() && doc.redo() && doc.redo());
  await check(painted, 4, red);
});

test('geometry: a concurrent edit in the same dirty document survives cancellation', async () => {
  const { doc, disk, backend, paint, writes } = await fixture();
  paint(red);
  const original = new Map(disk), write = backend.writeImage, history = doc.pastCount;
  backend.writeImage = async (...args) => { await write(...args); paint(blue); };
  await assert.rejects(doc.resizeImage(2, 2), /已变化/);
  assert.deepEqual(disk, original);
  assert.deepEqual(writes, []);
  assert.equal(doc.pastCount, history + 1);
  assert.equal(doc.dirty, true);
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + image)!), rgba(blue));
});

test('geometry: a rollback error names only the file left behind and preserves the write error', async () => {
  const { doc, disk, backend } = await fixture();
  const initial = doc.snapshot(), write = backend.writeImage, drop = backend.deleteProjectPath;
  const staged: string[] = [];
  backend.writeImage = async (...args) => {
    staged.push(args[1]); await write(...args);
    if (staged.length === 2) throw new Error('disk full');
  };
  backend.deleteProjectPath = async (dir, rel) => {
    if (rel === staged[0]) throw new Error('busy');
    await drop(dir, rel);
  };
  await assert.rejects(doc.resizeImage(2, 2), (error: Error) => {
    assert.match(error.message, /disk full.*回滚失败/);
    assert.ok(error.message.includes(staged[0]) && !error.message.includes(staged[1]));
    return true;
  });
  assert.ok(disk.has('A/' + staged[0]) && !disk.has('A/' + staged[1]));
  assert.equal(doc.snapshot(), initial); assert.equal(doc.pastCount, 0);
});

test('geometry: skip case-insensitive file collisions and names already staged for another channel', async (t) => {
  const { doc, backend, disk } = await fixture();
  const id = 'abcdef00-1234-4321-8000-abcdef123456' as const;
  t.mock.method(crypto, 'randomUUID', () => id);
  const existing = `images/${id.toUpperCase()}.PNG`;
  disk.set(`A/${existing}`, png('blue'));
  backend.statProject = async () => ({ files: { [existing]: stamp }, manifest: stamp });
  await doc.resizeImage(2, 2);
  assert.equal(doc.layers[0].imageFile, `images/${id}-1.png`);
  assert.equal(doc.layers[0].mask!.file, `images/${id}-2.png`);
  assert.deepEqual(await pixels(disk.get(`A/${existing}`)!), rgba(blue));
});

test('geometry: failure on a later mask write rolls back without touching history or saved files', async () => {
  const { doc, backend, disk, writes, paint } = await fixture();
  paint(red); doc.undo();
  const original = new Map(disk), state = () => [doc.snapshot(), doc.revision, doc.historyLabels(), doc.dirty];
  const start = state(), write = backend.writeImage;
  let n = 0;
  backend.writeImage = async (...args) => { await write(...args); if (++n === 2) throw new Error('disk full'); };
  await assert.rejects(doc.resizeImage(2, 2), /disk full/);
  assert.deepEqual(state(), start);
  assert.deepEqual(disk, original);
  assert.deepEqual(writes, []);
  assert.ok(doc.redo());
});

test('geometry: changing projects during resize cannot publish files or history into either project', async () => {
  const { doc, backend, disk, writes } = await fixture();
  const original = new Map(disk), write = backend.writeImage;
  backend.writeImage = async (...args) => { await write(...args); await doc.load(project('B')); };
  await assert.rejects(doc.resizeImage(2, 2), /已变化/);
  assert.equal(doc.dir, 'B');
  assert.equal(doc.pastCount, 0);
  assert.equal(doc.dirty, false);
  assert.deepEqual(compositeBytes(doc), rgba(blue));
  assert.deepEqual(disk, original);
  assert.deepEqual(writes, []);
});

test('geometry: default image and independent mask follow crop and nine anchors, retaining canvas flags', async () => {
  const { doc } = await fixture();
  const m = doc.manifest!;
  m.canvas.gray = true;
  m.guides = [{ id: 'v', axis: 'vertical', position: 2 }];
  Object.assign(m.layers[0].mask!, { maskLinked: false, maskPlacement: { x: 1, y: 2, width: 2, height: 1 } });
  const before = doc.snapshot();
  for (const ax of [0, 0.5, 1] as const) for (const ay of [0, 0.5, 1] as const) {
    doc.resizeCanvas(8, 6, ax, ay);
    assert.equal(doc.layers[0].transform?.x ?? 0, 4 * ax);
    assert.equal(doc.layers[0].transform?.y ?? 0, 2 * ay);
    assert.equal(doc.manifest!.guides![0].position, 2 + 4 * ax);
    assert.deepEqual(doc.layers[0].mask!.maskPlacement, { x: 1 + 4 * ax, y: 2 + 2 * ay, width: 2, height: 1 });
    assert.equal(doc.manifest!.canvas.gray, true);
    assert.ok(doc.undo()); assert.equal(doc.snapshot(), before);
  }
  doc.crop(1, 2, 2, 2);
  assert.deepEqual(doc.layers[0].mask!.maskPlacement, { x: 0, y: 0, width: 2, height: 1 });
  assert.equal(doc.layers[0].transform?.x, -1);
  assert.equal(doc.layers[0].transform?.y, -2);
  assert.equal(doc.manifest!.canvas.gray, true);
});

test('geometry: aligned quarter turns and canvas reflections are exact pixel permutations', async () => {
  const { doc, paint } = await fixture();
  delete doc.layers[0].mask;
  const data = Array.from({ length: 16 }, (_, i) => [i * 13, 30, (i % 2) * 255, 255]);
  paint(data[0]);
  doc.applyPixelsToLayer('bg', 'pattern', p => p.set(data.flat()));
  for (const rotation of [90, 180, 270, -90]) {
    doc.withUndo('turn', m => { m.layers[0].transform = { rotation }; });
    const expected = data.map((_, i) => {
      const x = i % 4, y = Math.floor(i / 4);
      return data[rotation === 90 ? (3 - x) * 4 + y : rotation === 180 ? 15 - i : x * 4 + 3 - y];
    });
    assert.deepEqual(compositeBytes(doc), expected.flat());
    await doc.flipCanvas('x');
    assert.deepEqual(compositeBytes(doc), expected.map((_, i) => expected[i ^ 3]).flat());
    doc.undo(); doc.undo();
  }
});

test('new layer: one undo removes the entire layer; redo restores a paintable PNG', async () => {
  const { doc, disk, writes } = await fixture();
  await doc.addEmptyLayer();
  const above = doc.activeLayerId;
  doc.activeLayerId = 'bg'; // insert into the middle, not at the top
  doc.selectedIds = new Set(['bg', above!]);
  const before = doc.snapshot(), past = doc.historyLabels().past;
  await doc.addEmptyLayer();
  const id = doc.activeLayerId!, rel = `images/${id}.png`;
  assert.deepEqual(doc.layers.map(l => l.id), ['bg', id, above]);
  assert.equal(doc.activeLayer()?.imageFile, rel);
  assert.deepEqual(await pixels(disk.get('A/' + rel)!), rgba([0, 0, 0, 0]));
  assert.deepEqual(doc.historyLabels().past, [...past, '新建图层']);
  assert.deepEqual(doc.selectionIds(), [id]);
  assert.ok(doc.undo());
  assert.equal(doc.snapshot(), before);
  assert.equal(doc.activeLayerId, 'bg');
  assert.deepEqual(doc.selectionIds(), ['bg', above]);
  await doc.save();
  assert.deepEqual(JSON.parse(writes.at(-1)!).layers.map((l: { id: string }) => l.id), ['bg', above]);
  assert.ok(doc.redo());
  assert.equal(doc.activeLayerId, id);
  assert.deepEqual(doc.selectionIds(), [id]);
  assert.ok(doc.applyPixelsToLayer(id, 'stroke', data => data.set(rgba(red))));
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + rel)!), rgba(red));
});

test('new layer: failed PNG write never publishes a layer or clears redo', async () => {
  const { doc, backend, paint } = await fixture();
  paint(blue);
  assert.ok(doc.undo());
  const state = () => [doc.snapshot(), doc.activeLayerId, doc.historyLabels(), doc.revision, doc.dirty];
  const before = state();
  backend.writeImage = async () => { throw new Error('disk full'); };
  await assert.rejects(doc.addEmptyLayer(), /disk full/);
  assert.deepEqual(state(), before);
  assert.ok(doc.redo());
});

test('new layer: a concurrent save cannot see a layer without an image reference', async () => {
  const { doc, backend, writes } = await fixture();
  const write = backend.writeImage;
  backend.writeImage = async (...args) => {
    await doc.save();
    await write(...args);
  };
  await doc.addEmptyLayer();
  assert.equal(JSON.parse(writes[0]).layers.length, 1);
  assert.equal(doc.layers.length, 2);
  assert.equal(doc.dirty, true);
});

test('new layer: completing an old write cannot publish into the next project', async () => {
  const { doc, backend } = await fixture();
  const write = backend.writeImage;
  backend.writeImage = async (...args) => { await write(...args); await doc.load(project('B')); };
  await doc.addEmptyLayer();
  assert.equal(doc.dir, 'B');
  assert.equal(doc.activeLayerId, 'bg');
  assert.equal(doc.layers.length, 1);
  assert.equal(doc.historyLabels().past.length, 0);
  assert.equal(doc.dirty, false);
});

test('save freezes pixels and JSON while later edits and undo/redo stay dirty', async () => {
  const { doc, backend, disk, writes, paint } = await fixture();
  paint(red);
  let saved = 0;
  doc.onSaved = () => { saved++; };
  const write = backend.writeManifest;
  backend.writeManifest = async (dir, json) => {
    paint(blue); // pixel-only, no change to the manifest
    await write(dir, json);
  };
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + image)!), rgba(red));
  assert.equal(doc.dirty, true);
  assert.equal(saved, 0);
  const rev = doc.revision;
  doc.undo(); doc.redo();
  assert.ok(doc.revision >= rev + 2);
  backend.writeManifest = async (dir, json) => {
    doc.withUndo('rename', m => { m.layers[0].name = 'renamed'; });
    await write(dir, json);
  };
  await doc.save();
  assert.equal(JSON.parse(writes[1]).layers[0].name, 'bg');
  assert.equal(doc.dirty, true);
  assert.equal(saved, 0);
  backend.writeManifest = write;
  await doc.save();
  assert.equal(JSON.parse(writes[2]).layers[0].name, 'renamed');
  assert.deepEqual(await pixels(disk.get('A/' + image)!), rgba(blue));
  assert.equal(doc.dirty, false);
  assert.equal(saved, 1);
});

test('A black mask cannot overwrite a white mask with identical id and path in B', async () => {
  const { doc, disk } = await fixture();
  assert.ok(doc.getMaskRaster('bg'));
  assert.deepEqual(await pixels(decode(doc.exportMaskPng('bg')!)), rgba([0, 0, 0, 255]));
  await doc.load(project('B'));
  assert.equal(doc.exportMaskPng('bg'), null);
  doc.withUndo('rename', m => { m.layers[0].name = 'B'; });
  await doc.save();
  assert.deepEqual(await pixels(disk.get('B/' + mask)!), Array(64).fill(255));
});

test('adopted mask survives undo/redo and save without a stale tile store', async () => {
  const { doc, disk, backend } = await fixture();
  assert.ok(doc.getMaskRaster('bg'));
  disk.set('A/' + mask, png('white'));
  const external = structuredClone(doc.manifest!);
  const stat = { manifest: stamp, files: { [mask]: stamp } };
  backend.statProject = async () => stat;
  const decision = await doc.adoptExternal(external, stat);
  assert.equal(decision.conflicts[0].key, 'mask:bg');
  await doc.adoptExternal(external, stat, { 'mask:bg': 'theirs' });
  assert.equal(doc.exportMaskPng('bg'), null);
  assert.ok(doc.undo());
  assert.deepEqual(await pixels(decode(doc.exportMaskPng('bg')!)), rgba([0, 0, 0, 255]));
  assert.ok(doc.redo());
  assert.equal(doc.exportMaskPng('bg'), null);
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + mask)!), Array(64).fill(255));
});

test('replacing a mask file invalidates prior paint in both the preview and the next save', async () => {
  const { doc, disk } = await fixture();
  assert.ok(doc.getMaskRaster('bg'));
  await doc.writeMaskPixels('bg', 'data:image/png;base64,' + png('white').toString('base64'));
  assert.equal(doc.exportMaskPng('bg'), null);
  await doc.save();
  assert.deepEqual(await pixels(disk.get('A/' + mask)!), Array(64).fill(255));
});

test('save as uses painted pixels, not blank cached PNG, and includes non-rendered attachments', async () => {
  const { doc, disk, copies, paint } = await fixture();
  doc.registerEmptyLayer('bg');
  doc.dataUrls.set(image, 'data:image/png;base64,' + png('transparent').toString('base64'));
  paint(red);
  const extra = ['images/next.png', 'patterns/tile.png', 'images/source.psd', 'images/input.png', 'spots/ink.png', 'marks/rev.png'];
  Object.assign(doc.layers[0], {
    animation: { frames: [{ file: extra[0], delayMs: 100 }] }, effects: { patternOverlay: { patternFile: extra[1] } },
    smartSource: extra[2], recipe: { input: { file: extra[3] } },
  });
  Object.assign(doc.manifest!, { spotChannels: [{ file: extra[4] }], revisions: [{ overlay: extra[5] }] });
  extra.forEach((rel, i) => disk.set('A/' + rel, Buffer.from([0, 255, i])));
  assert.equal(await doc.copySavedProject('C'), false);
  await doc.save();
  assert.equal(await doc.copySavedProject('C'), true);
  assert.equal(copies.length, 1);
  assert.deepEqual(Object.keys(copies[0]).sort(), [image, mask, ...extra].sort());
  for (const rel of [image, mask, ...extra]) assert.deepEqual(disk.get('C/' + rel), disk.get('A/' + rel));
  assert.deepEqual(await pixels(disk.get('C/' + image)!), rgba(red));
});

test('missing/empty resources and an edit while reading prevent creating the copy', async () => {
  const { doc, backend, copies, disk } = await fixture();
  disk.delete('A/' + mask);
  await assert.rejects(doc.copySavedProject('C'), /missing/);
  disk.set('A/' + mask, Buffer.alloc(0));
  await assert.rejects(doc.copySavedProject('C'), /mask.png/);
  backend.readProjectImage = async () => { doc.dirty = true; return png('red'); };
  assert.equal(await doc.copySavedProject('C'), false);
  assert.equal(copies.length, 0);
});

test('unsaved PSD round trip: real red layer and half-white editable mask, not import cache', async () => {
  const { doc, paint, writes } = await fixture();
  paint(red);
  const selection = Uint8Array.from({ length: 16 }, (_, i) => i % 4 < 2 ? 255 : 0);
  assert.ok(doc.applySelectionAsMask('bg', selection));
  const { bytes } = exportPsd(doc.manifest!, await doc.psdAssets(), { createCanvas: (w, h) => canvas(w, h) as never });
  const psd = readPsd(bytes, { useImageData: true, skipThumbnail: true });
  const layer = psd.children![0];
  assert.deepEqual(Array.from(layer.imageData!.data), rgba(red));
  assert.deepEqual(Array.from(layer.mask!.imageData!.data).filter((_, i) => i % 4 === 0), Array.from(selection));
  assert.deepEqual(Array.from(psd.imageData!.data).filter((_, i) => i % 4 === 3), Array.from(selection));
  assert.equal(writes.length, 0);
  assert.equal(doc.dirty, true);
});

test('duplicateLayers without a selection keeps the full layer and one history entry', async () => {
  const { doc, disk, paint } = await fixture();
  paint(red);
  const before = doc.historyLabels().past;
  const ids = await doc.duplicateLayers(['bg']);
  assert.equal(ids.length, 1);
  assert.deepEqual(doc.historyLabels().past, [...before, '复制图层']);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.equal(copy.transform, undefined);
  assert.deepEqual(await pixels(disk.get('A/' + copy.imageFile!)!), rgba(red));
  assert.notEqual(copy.mask?.file, mask);
});

test('Ctrl+J with a rectangle selection trims pixels, transform and mask independently', async () => {
  const { doc, disk, paint } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  paint(red);
  const selection = new Uint8Array(16);
  for (let y = 1; y < 3; y++) selection.fill(255, y * 4 + 1, y * 4 + 3);
  const before = doc.historyLabels().past;
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  assert.deepEqual(doc.historyLabels().past, [...before, '复制图层']);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.deepEqual(copy.transform, { x: 1, y: 1, width: 2, height: 2 });
  assert.deepEqual(await pixelsOf(disk.get('A/' + copy.imageFile!)!, 2, 2), rgba(red.slice(0, 4)).slice(0, 16));
  assert.notEqual(copy.imageFile, image);
  assert.notEqual(copy.mask?.file, mask);
  assert.ok(copy.mask?.file);
  assert.deepEqual(await pixelsOf(disk.get('A/' + copy.mask!.file)!, 2, 2), rgba([255, 255, 255, 255]).slice(0, 16));
});

test('Ctrl+J with a selection crops a solid layer into an image copy', async () => {
  const { doc, disk } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  const source = doc.layers[0];
  source.kind = 'solid';
  source.solid = { color: [220, 40, 10] };
  source.transform = { x: 0, y: 0, width: 4, height: 4 };
  source.opacity = 0.5;
  delete source.imageFile;
  source.mask = { file: mask, enabled: true, linked: true };
  doc.manifest!.version = 25;
  const selection = new Uint8Array(16);
  selection.fill(255, 5, 7);
  selection.fill(255, 9, 11);
  const before = doc.historyLabels().past;
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.equal(copy.kind, 'image');
  assert.equal(copy.solid, undefined);
  assert.equal(copy.opacity, 0.5);
  assert.deepEqual(copy.transform, { x: 1, y: 1, width: 2, height: 2 });
  assert.ok(copy.imageFile && disk.has('A/' + copy.imageFile));
  assert.deepEqual(await pixelsOf(disk.get('A/' + copy.imageFile!)!, 2, 2), [
    220, 40, 10, 255, 220, 40, 10, 255,
    220, 40, 10, 255, 220, 40, 10, 255,
  ]);
  assert.deepEqual(doc.historyLabels().past, [...before, '复制图层']);
});

test('Ctrl+J with an ellipse selection preserves transparent corners', async () => {
  const { doc, disk, paint } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  paint(red);
  const selection = new Uint8Array(16);
  const cx = 2, cy = 2, rx = 2, ry = 2;
  for (let y = 0; y < 4; y++) for (let x = 0; x < 4; x++) {
    const nx = (x + 0.5 - cx) / rx, ny = (y + 0.5 - cy) / ry;
    if (nx * nx + ny * ny <= 1) selection[y * 4 + x] = 255;
  }
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.deepEqual(copy.transform, { x: 0, y: 0, width: 4, height: 4 });
  const out = await pixelsOf(disk.get('A/' + copy.imageFile!)!, 4, 4);
  assert.equal(out[3], 0);
  assert.equal(out[12 + 3], 0);
  assert.equal(out[15 + 3], 0);
  assert.equal(out[(2 * 4 + 2) * 4 + 3], 255);
});

test('Ctrl+J keeps layer appearance editable and relinks a cropped unlinked mask', async () => {
  const { doc, disk, paint } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  paint(red);
  Object.assign(doc.layers[0], {
    opacity: 0.5,
    fillOpacity: 0.4,
    blendMode: 'multiply',
    effects: { colorOverlay: { color: [0, 0, 255], opacity: 0.5 } },
    mask: { file: mask, enabled: true, linked: true, maskLinked: false, maskPlacement: { x: 1, y: 1, width: 2, height: 2 } },
  });
  const selection = new Uint8Array(16);
  selection.fill(255, 5, 7);
  const before = doc.snapshot();
  const past = doc.historyLabels().past;
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.equal(copy.opacity, 0.5);
  assert.equal(copy.fillOpacity, 0.4);
  assert.equal(copy.blendMode, 'multiply');
  assert.deepEqual(copy.effects, { colorOverlay: { color: [0, 0, 255], opacity: 0.5 } });
  assert.equal(copy.mask?.maskLinked, true);
  assert.equal(copy.mask?.maskPlacement, undefined);
  assert.deepEqual(copy.transform, { x: 1, y: 1, width: 2, height: 1 });
  assert.deepEqual(await pixelsOf(disk.get('A/' + copy.imageFile!)!, 2, 1), [...red, ...red]);
  assert.deepEqual(await pixelsOf(disk.get('A/' + copy.mask!.file)!, 2, 1), rgba([255, 255, 255, 255]).slice(0, 8));
  const originalRender = doc.renderLayers(['bg'])!.getContext('2d')!.getImageData(1, 1, 2, 1).data;
  const duplicateRender = doc.renderLayers([copy.id])!.getContext('2d')!.getImageData(1, 1, 2, 1).data;
  assert.deepEqual(Array.from(duplicateRender), Array.from(originalRender));
  assert.deepEqual(doc.historyLabels().past, [...past, '复制图层']);
  assert.ok(doc.undo());
  assert.equal(doc.snapshot(), before);
  assert.ok(doc.redo());
  assert.equal(doc.layers.some((l) => l.id === ids[0]), true);
  assert.deepEqual(doc.historyLabels().past, [...past, '复制图层']);
});

test('Ctrl+J with no effective pixels is a no-op', async () => {
  const { doc, disk, paint } = await fixture();
  paint(red);
  const before = doc.snapshot();
  const past = doc.historyLabels().past;
  const files = [...disk.keys()].sort();
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: new Uint8Array(16), width: 4, height: 4 });
  assert.deepEqual(ids, []);
  assert.equal(doc.snapshot(), before);
  assert.deepEqual(doc.historyLabels().past, past);
  assert.deepEqual([...disk.keys()].sort(), files);
});

test('Ctrl+J bakes scale and rotation once while preserving soft selection and opacity', async () => {
  const { doc, disk, paint } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  paint(red);
  doc.layers[0].transform = { x: 0.5, y: 0.25, width: 3, height: 2.5, rotation: 25, flipX: true };
  doc.layers[0].opacity = 0.5;
  const selected = new Uint8Array(16).fill(255);
  const beforePixels = doc.renderLayers(['bg'])!.getContext('2d')!.getImageData(0, 0, 4, 4).data;
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selected, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.equal(copy.opacity, 0.5);
  assert.equal(copy.transform?.rotation, undefined);
  assert.equal(copy.transform?.flipX, undefined);
  const afterPixels = doc.renderLayers([copy.id])!.getContext('2d')!.getImageData(0, 0, 4, 4).data;
  for (let i = 3; i < beforePixels.length; i += 4) assert.ok(Math.abs(afterPixels[i] - beforePixels[i]) <= 1, `alpha differs at pixel ${Math.floor(i / 4)}`);
  assert.ok(disk.has('A/' + copy.imageFile!));
});

test('Ctrl+J soft selection scales copied alpha and failed writes publish no layer', async () => {
  const { doc, disk, backend, paint } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  paint(red);
  const selection = new Uint8Array(16);
  selection[5] = 128;
  selection[6] = 64;
  const before = doc.snapshot();
  const past = doc.historyLabels().past;
  const ids = await doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 });
  assert.equal(ids.length, 1);
  const copy = doc.layers.find((l) => l.id === ids[0])!;
  assert.deepEqual(copy.transform, { x: 1, y: 1, width: 2, height: 1 });
  const out = await pixelsOf(disk.get('A/' + copy.imageFile!)!, 2, 1);
  assert.deepEqual([out[3], out[7]], [128, 64]);
  assert.deepEqual(doc.historyLabels().past, [...past, '复制图层']);
  assert.ok(doc.undo());
  assert.equal(doc.snapshot(), before);
  assert.ok(doc.redo());
  assert.equal(doc.layers.some((l) => l.id === ids[0]), true);

  const failed = await fixture();
  failed.disk.set('A/' + mask, png('white'));
  await failed.doc.load(project('A'));
  failed.paint(red);
  const failedBefore = failed.doc.snapshot();
  const failedPast = failed.doc.historyLabels().past;
  const failedRevision = failed.doc.revision;
  const attempted: string[] = [];
  failed.backend.writeImage = async (_dir, rel) => { attempted.push(rel); throw new Error('disk full'); };
  await assert.rejects(failed.doc.duplicateLayers(['bg'], undefined, undefined, { mask: selection, width: 4, height: 4 }), /disk full/);
  assert.ok(attempted.length > 0);
  assert.equal(failed.doc.snapshot(), failedBefore);
  assert.deepEqual(failed.doc.historyLabels().past, failedPast);
  assert.equal(failed.doc.revision, failedRevision);
});

test('Ctrl+J removes a solid selection copy when its later mask write fails', async () => {
  const { doc, disk, backend } = await fixture();
  disk.set('A/' + mask, png('white'));
  await doc.load(project('A'));
  const source = doc.layers[0];
  source.kind = 'solid';
  source.solid = { color: [220, 40, 10] };
  source.transform = { x: 0, y: 0, width: 4, height: 4 };
  delete source.imageFile;
  const beforeFiles = [...disk.keys()].filter((path) => path.startsWith('A/images/')).sort();
  const writeImage = backend.writeImage;
  let writes = 0;
  backend.writeImage = async (...args) => {
    writes++;
    await writeImage(...args);
    if (writes === 2) throw new Error('disk full after partial mask write');
  };
  await assert.rejects(
    doc.duplicateLayers(['bg'], undefined, undefined, { mask: new Uint8Array(16).fill(255), width: 4, height: 4 }),
    /disk full after partial mask write/,
  );
  assert.deepEqual([...disk.keys()].filter((path) => path.startsWith('A/images/')).sort(), beforeFiles);
  assert.equal(doc.layers.length, 1);
});

test('duplicateLayers avoids an existing asset id instead of overwriting its file', async () => {
  const { doc, disk, backend } = await fixture();
  const collision = 'images/deadbeef.png';
  const originalBytes = png('green');
  disk.set('A/' + collision, originalBytes);
  const randomUUID = crypto.randomUUID;
  let calls = 0;
  Object.defineProperty(crypto, 'randomUUID', {
    configurable: true,
    value: () => (++calls === 1 ? 'deadbeef-0000-4000-8000-000000000000' : 'feedface-0000-4000-8000-000000000000'),
  });
  backend.statProject = async () => ({ files: { [collision]: stamp }, manifest: stamp });
  let ids: string[];
  try {
    ids = await doc.duplicateLayers(['bg']);
  } finally {
    Object.defineProperty(crypto, 'randomUUID', { configurable: true, value: randomUUID });
  }
  assert.equal(ids.length, 1);
  assert.equal(ids[0], 'dup00000');
  assert.deepEqual(disk.get('A/' + collision), originalBytes);
});

test('duplicateLayers cleans the old project when the active project changes mid-write', async () => {
  const { doc, disk, backend } = await fixture();
  const copyImage = backend.copyImage;
  let switched = false;
  backend.copyImage = async (...args) => {
    await copyImage(...args);
    if (!switched) {
      switched = true;
      await doc.load(project('B'));
    }
  };
  await assert.rejects(doc.duplicateLayers(['bg']), /工程或内容已变化/);
  assert.equal(doc.dir, 'B');
  assert.equal(doc.layers.length, 1);
  assert.equal(doc.layers[0].id, 'bg');
  assert.ok(doc.assets.has(image));
  assert.deepEqual([...disk.keys()].filter((path) => path.startsWith('A/images/')).sort(), [
    'A/images/bg.png', 'A/images/mask.png',
  ]);
  assert.ok(doc.assets.has(image));
});

test('Ctrl+J reports rollback failures without hiding the original resource error', async () => {
  const { doc, disk, backend } = await fixture();
  const beforeFiles = [...disk.keys()].filter((path) => path.startsWith('A/images/')).sort();
  const copyImage = backend.copyImage;
  backend.copyImage = async (...args) => {
    await copyImage(...args);
    throw new Error('original resource failure');
  };
  backend.deleteProjectPath = async () => { throw new Error('cleanup denied'); };
  await assert.rejects(doc.duplicateLayers(['bg']), (error: unknown) => {
    assert.match(String(error), /original resource failure/);
    assert.match(String(error), /cleanup denied/);
    return true;
  });
  assert.equal(doc.layers.length, 1);
  assert.equal([...disk.keys()].filter((path) => path.startsWith('A/images/')).length, beforeFiles.length + 1);
});

test('Ctrl+J removes earlier image writes when a later mask write fails', async () => {
  const { doc, disk, backend } = await fixture();
  const topImage = 'images/top.png', topMask = 'images/top.mask.png';
  disk.set('A/' + mask, png('white'));
  disk.set('A/' + topImage, png('blue'));
  disk.set('A/' + topMask, png('white'));
  const source = project('A');
  source.manifest.layers = [
    { ...source.manifest.layers[0], id: 'bg' },
    { ...source.manifest.layers[0], id: 'top', name: 'top', imageFile: topImage, mask: { file: topMask, enabled: true } },
  ];
  await doc.load(source);
  const beforeFiles = [...disk.keys()].filter((path) => path.startsWith('A/images/')).sort();
  const writeImage = backend.writeImage;
  let writes = 0;
  backend.writeImage = async (...args) => {
    writes++;
    await writeImage(...args);
    if (writes === 2) throw new Error('disk full after partial write');
  };
  await assert.rejects(
    doc.duplicateLayers(['bg', 'top'], undefined, undefined, { mask: new Uint8Array(16).fill(255), width: 4, height: 4 }),
    /disk full after partial write/,
  );
  assert.deepEqual([...disk.keys()].filter((path) => path.startsWith('A/images/')).sort(), beforeFiles);
  assert.equal(doc.layers.length, 2);
});

// main.ts boots the whole WebView on import. Execute its actual named actions
// and boot's keyboard registrations in isolation, substituting only UI/IO seams.
const source = ts.createSourceFile('main.ts', readFileSync(new URL('../editor/src/main.ts', import.meta.url), 'utf8'), ts.ScriptTarget.Latest, true);
const functions = new Map(source.statements.filter(ts.isFunctionDeclaration).map(f => [f.name?.text, f]));
const compile = (code: string) => ts.transpileModule(code, { compilerOptions: { target: ts.ScriptTarget.ES2022 } }).outputText;
const sessionCode = compile(['wireActions', 'saveAndSync', 'syncExternal', 'readyToLeave', 'switchTab', 'closeTab', 'openProject', 'loadProject', 'pushTab']
  .map(name => functions.get(name)!.getText(source)).join('\n'));
async function session(choice = 'save') {
  const fx = await fixture();
  fx.doc.dirty = true;
  const errors: string[] = [], messages: string[] = [];
  const ui = {
    ...fx, openingProject: false, selfSaveInFlight: false, selfSaveGuardUntil: 0,
    externalBusy: false, externalAsking: false, lastKnownStat: stamp, activeTabDir: 'A',
    openTabs: [{ dir: 'A' }, { dir: 'B' }], tabSessions: new Map(), localStorage: storage,
    paint: {}, tools: {}, textTool: {}, viewport: { fit: noop, resetRotation: noop }, selection: { resize: noop }, rulers: {},
    askSaveDiscardCancel: async () => choice, openReconcileDialog: async () => undefined,
    stashTabSession: noop, restoreTabSession: noop, showWelcome: noop, renderTabs: noop, pushRecent: noop,
    renderChrome: noop, recoverJournal: noop, journalRead: () => null, $: () => ({}),
    showToast: (msg: string) => messages.push(msg), showError: (err: unknown) => errors.push(String(err)),
  };
  const actions = runInNewContext(sessionCode + '\nconst { open, saveAs } = wireActions(); ({ open, saveAs, closeTab, switchTab })', ui);
  return { ui, actions, errors, messages };
}
for (const action of ['closeTab', 'switchTab', 'open', 'saveAs']) {
  for (const cause of ['write error', 'conflict', 'new edit']) {
    test(`${action} keeps A and stops on ${cause}`, async () => {
      const { ui, actions, errors, messages } = await session();
      let reached = false;
      if (cause === 'conflict') {
        ui.backend.statManifest = async dir => dir === 'C' ? null : { ...stamp, size: 999 };
        ui.doc.adoptExternal = async () => { reached = true; return { conflicts: [{ key: 'name' }] } as never; };
      } else {
        ui.backend.writeManifest = async () => {
          reached = true;
          if (cause === 'write error') throw new Error('disk full');
          ui.doc.dirty = true;
        };
      }
      await actions[action](action === 'closeTab' ? 'A' : 'B');
      assert.ok(reached, errors.join('; '));
      if (cause === 'write error') assert.match(errors.join(), /disk full/);
      else { assert.deepEqual(errors, []); assert.ok(messages.length); }
      assert.equal(ui.activeTabDir, 'A');
      assert.deepEqual(ui.openTabs.map(t => t.dir), ['A', 'B']);
      assert.equal(ui.doc.dir, 'A');
      assert.ok(ui.doc.dirty);
      assert.equal(ui.copies.length + ui.writes.length, 0);
    });
  }
}

test('cancel preserves edits, discard requires a readable neighbour, save closes only after success', async () => {
  for (const choice of ['save', 'cancel', 'discard']) {
    const { ui, actions, errors } = await session(choice);
    if (choice === 'discard') ui.backend.readProject = async () => { throw new Error('unavailable'); };
    await actions.closeTab('A');
    assert.equal(ui.doc.dir, choice === 'save' ? 'B' : 'A');
    assert.equal(ui.activeTabDir, ui.doc.dir);
    assert.equal(ui.openTabs.length, choice === 'save' ? 1 : 2);
    assert.equal(ui.writes.length, choice === 'save' ? 1 : 0);
    assert.equal(ui.doc.dirty, choice !== 'save');
    if (choice === 'discard') assert.match(errors.join(), /unavailable/);
    else assert.deepEqual(errors, []);
  }
});

test('failed merge or unreadable source cannot authorize a save', async () => {
  for (const reason of ['merge', 'stat']) {
    const { ui, actions, errors } = await session();
    ui.backend.statManifest = async () => reason === 'stat' ? null : { ...stamp, size: 999 };
    ui.doc.adoptExternal = async () => { throw new Error('merge failed'); };
    await actions.closeTab('A');
    assert.match(errors.join(), reason === 'merge' ? /merge failed/ : /无法确认/);
    assert.equal(ui.doc.dir, 'A');
    assert.equal(ui.doc.dirty, true);
    assert.equal(ui.writes.length, 0);
  }
});

test('a stroke while the destination is being read aborts the switch', async () => {
  const { ui, actions, errors } = await session();
  ui.backend.readProject = async dir => { ui.doc.dirty = true; return project(dir); };
  await actions.switchTab('B');
  assert.match(errors.join(), /停止切换/);
  assert.equal(ui.doc.dir, 'A');
  assert.equal(ui.doc.dirty, true);
  assert.equal(ui.activeTabDir, 'A');
});

test('save as opens C only after the source was flushed and copied', async () => {
  const { ui, actions, errors } = await session();
  await actions.saveAs();
  assert.deepEqual(errors, []);
  assert.equal(ui.writes.length, 1);
  assert.equal(ui.copies.length, 1);
  assert.equal(ui.activeTabDir, 'C');
  assert.equal(ui.doc.dir, 'C');
});

test('modifier recording and dispatch agree; Alt does not fall through to unrelated commands', () => {
  const keys = new Keymap();
  const input = { key: 'G', ctrlKey: true, metaKey: false, shiftKey: false, altKey: true };
  assert.equal(keyComboFromEvent({ ...input, key: 'Alt' }), null);
  assert.equal(keyComboFromEvent(input), 'ctrl+alt+g');
  assert.equal(keys.match(input), 'toggleClip');
  assert.equal(keys.match({ ...input, altKey: false }), 'groupLayers');
  assert.equal(keys.match({ ...input, key: 's' }), null);
  assert.equal(keys.match({ ...input, key: 'ArrowLeft', ctrlKey: false }), 'nudgeLeft');
  const remap = { ...input, key: 'p' };
  keys.rebind('open', keyComboFromEvent(remap)!);
  assert.equal(keys.match(remap), 'open');
});

test('one dispatch per shortcut: Ctrl+O, F1, R, clip/group, blend, Tab and Shift+Tab', () => {
  const events: string[] = [];
  const listeners: Array<(e: KeyboardEvent) => void> = [];
  const win = { addEventListener: (type: string, fn: (e: KeyboardEvent) => void) => { if (type === 'keydown') listeners.push(fn); } };
  Object.assign(globalThis, { window: win });
  const log = (name: string) => () => events.push(name);
  const actions = { open: log('open'), setPixelTool: (id: string) => events.push(id), groupLayers: log('group'), setBlendMode: log('blend') };
  const viewport = { draw: noop };
  wireShortcuts({} as never, viewport as never, {} as never, actions as never);
  const boot = functions.get('boot')!.body!.statements;
  const handlers = boot.filter(s => s.getText(source).startsWith("window.addEventListener('keydown'") && /keymap\.match|zen-right/.test(s.getText(source)));
  assert.equal(handlers.length, 2);
  runInNewContext(compile(handlers.map(s => s.getText(source)).join('\n')), {
    window: win, openingProject: false, isTypingTarget, isTypingTargetEvent: isTypingTarget,
    document: { querySelector: () => null, getElementById: () => ({ classList: { toggle: (k: string) => events.push(k), remove: noop } }) },
    keymap: new Keymap(), openHelp: log('help'), toggleActiveClip: log('clip'), viewport, paint: {}, wireActionsCache: actions, actionsRef: actions,
  });
  for (const [key, ctrlKey, altKey, shiftKey, expected] of [
    ['o', true, false, false, 'open'], ['F1', false, false, false, 'help'], ['r', false, false, false, 'rotate-view'],
    ['g', true, true, false, 'clip'], ['g', true, false, false, 'group'], ['M', false, true, true, 'blend'],
    ['Tab', false, false, false, 'zen'], ['Tab', false, false, true, 'zen-right'],
  ] as const) {
    let stopped = false;
    const event = { key, code: key === 'M' ? 'KeyM' : key, ctrlKey, altKey, shiftKey, metaKey: false, defaultPrevented: false,
      preventDefault() { this.defaultPrevented = true; }, stopImmediatePropagation() { stopped = true; } };
    for (const listener of listeners) { listener(event as unknown as KeyboardEvent); if (stopped) break; }
    assert.deepEqual(events.splice(0), [expected]);
    assert.ok(event.defaultPrevented);
  }
});
