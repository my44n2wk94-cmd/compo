# AGENTS.md — 定制 PS 长程项目（pm/，勿与上游根目录 AGENTS.md 混淆）

## §0 主人原话（逐字锚，一字不改）

> 我日常工作使用PS比较多，然而Adobe订阅费太高了，我决定使用开源项目进行复刻，现在我手上有一个项目，是别人做的仿PS的图像编辑器，先读他的源码，然后广泛深挖（十轮以上）整个GitHub有关的类似项目，给我自己搭建一个定制的PS软件，作为一个长期迭代的项目。要求是使用体验尽可能接近原版PS，各种功能操作可自己定制改造，这是我提到的别人的库https://github.com/zwl467135974/compo，先调研出方案，不直接动手

## 关键路径

- **项目家目录：`F:\APP\compo\`（即本目录，git 仓库本体）**
- 基座源码：仓库根目录（上游 github.com/zwl467135974/compo，MIT，v0.8.1）
- 调研报告：`pm/research/`
- TODO 台账：`pm/TODO.md`

## 远程与分支

- `origin` → 主人的 fork（github.com/my44n2wk94-cmd/compo），可推送
- `upstream` → 原作者库（zwl467135974/compo），只读
- `main` 跟上游；**主人的全部定制只走 `custom` 分支**；上游修复 cherry-pick 进 main 后 rebase/merge 进 custom

## 项目纪律

- 基座决策：fork compo 长期独立演进；PhotoCraft + Compositor 作行为对照规格，不作基座。
- 引擎层（src/ + engine-rs/）改动前必须跑对拍闸门与测试链；只改 editor 层则 typecheck + 测试即可。
- 一次推一个阶段，按 TODO.md 的稳定 ID（S1/S2/S5-T1…）认领，只追加不重写。
