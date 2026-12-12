# AGENTS.md — 定制 PS 长程项目

## §0 主人原话（逐字锚，一字不改）

> 我日常工作使用PS比较多，然而Adobe订阅费太高了，我决定使用开源项目进行复刻，现在我手上有一个项目，是别人做的仿PS的图像编辑器，先读他的源码，然后广泛深挖（十轮以上）整个GitHub有关的类似项目，给我自己搭建一个定制的PS软件，作为一个长期迭代的项目。要求是使用体验尽可能接近原版PS，各种功能操作可自己定制改造，这是我提到的别人的库https://github.com/zwl467135974/compo，先调研出方案，不直接动手

## 关键路径

- 基座源码（已克隆）：`ps-clone/compo/`（MIT，v0.8.1，上游 github.com/zwl467135974/compo）
- 调研报告：`ps-clone/research/01-调研报告-方案.md`
- TODO 台账：`ps-clone/TODO.md`

## 项目纪律

- 基座决策：fork compo 长期独立演进；PhotoCraft + Compositor 作行为对照规格，不作基座。
- 引擎层（src/ + engine-rs/）改动前必须跑对拍闸门与测试链；只改 editor 层则 typecheck + 测试即可。
- 一次推一个阶段，按 TODO.md 的稳定 ID（S1/S2/S5-T1…）认领，只追加不重写。
