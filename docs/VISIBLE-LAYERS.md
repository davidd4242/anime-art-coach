# 第十八轮 · 可见图层与局部遮挡

[自动读图](INSPECTION.md) · [指令定位](LOCATE.md) · [验收口径](READING-CHECKS.md) · [English](#visible-surfaces-and-local-occlusion)

第十九轮起，`read-layers` 默认分析[局部归属和附着依据](OWNERSHIP.md)。已有的第一版工程仍可查询。使用新版局部指令前，在新的输出目录构建第二版工程即可。

需要复核跨部件交界时，对第二版目录运行 [review-boundaries](BOUNDARIES.md)。也可以在新建图层时加 `--review-boundaries`。已有的旧图和分层目录保持不变。

从未改动的角色图和与其绑定的读图目录开始。可以直接复用第十七轮的读图结果。以下命令在项目根目录使用本地 Studio 环境运行。新建目录时避免使用已有路径。

## 构建和查阅

```sh
python scripts/character.py inspect examples/momo.png runs/read --layers --mechanics
python scripts/character.py read-layers examples/momo.png runs/read runs/scene --ora --cards 0
python scripts/character.py verify-layers examples/momo.png runs/read runs/scene --point 478 262 --pair 478 262 481 264
```

已有同版 `review-reading` 结果时，构建命令可加 `--audit runs/audit` 复用结构复核意见。省略时使用原有的可见结构、颜色和深度。所有坐标均为转正后的原图像素，原点在左上角。查询两点时，`front_point` 为 1 或 2 表示哪一侧可能在前。为空时要看 `state` 与 `reason`，包括同一可见表面、同一发束、分束线、缺少交界证据等情况。

| 文件 | 解释 |
| --- | --- |
| `scene.json` | 输入摘要、读图版本、证据文件清单和统计 |
| `owner.png`、`material.png` | 原尺寸可见部件编号与材质类别。新编号只拆分原编号，原始记录保留 |
| `surfaces.json` | 部件位置、支持它的骨段、可能的附着关系、可见颜色角色和面积 |
| `relations.csv`、`relations.json` | 每段交界的两个部件、前后判断、判据和是否需复核。发束之间沿用原有的局部发束交界记录 |
| `bridges.json`、`continuations.svg` | 遮挡区域里的三次贝塞尔推测，原图坐标。SVG 只有路径，不内嵌角色图 |
| `carrier_hint.png` | 仅记录亮笔两侧在同一部件、同一发束内的可见色面证据。0 为未知，1 为受光底色，2 为阴影 |
| `overview.png`、`flags.png` | 分区预览和原生复核位图。青色线表示推测延续，橙色表示需核对的交界，深红色表示冲突，蓝色表示材质更改 |
| `protect.png` | 白色为额外限制。保护材质改判、局部层序冲突、推测路径和两侧同为阴影的亮笔 |
| `visible.ora` | 指定 `--ora` 时生成的 OpenRaster 工程，可用 Krita 打开 |

### 如何看待工程图层

每一层只保存可见的 sRGB 色样及原始透明度，按材质、部件和可见笔触分组。底色、阴影、高光、描线、过渡和待复核分开保存。背景与未归属像素单列。被遮住的真实颜色、原作者混合模式和绘制顺序不能由一张合成图唯一恢复。跨部件的前后关系要看局部交界表。工程树的排列仅用于组织互斥的可见像素。

存在延续假设时，工程里另有默认关闭的参考层。`verify-layers` 逐个解码可见色层，检查覆盖、透明度和位深，另核对整图预览。16 位分层仍保存 16 位色样。视觉判读使用 8 位工作副本。

## 怎样推断遮挡

1. 将肩肘腕和髋膝踝的投影连接成局部参照。根据肢体覆盖、邻近颜色和连通面积检查手臂与腿、鞋袜与腿、饰物与衣料。缺少直接投影时不借骨架填补看不见的区域。保留独立的描边、图案和眼部细节。
2. 在交界两侧分别读取轮廓、色面及相对深度。沿两个半径检查 T 形终止，沿可见部件内部检查投影是否从交界向外变淡。只在同一段交界比较不同依据，同源的多个样本只保留最高一票。分数为规则权重，不解释为概率。
3. 从可见轴线的一段估计切线与曲率，用端点方向和受限手柄拟合单段三次贝塞尔。需要发束粗细、色彩、方向、深度相容，且中间确有一个连续的可见遮挡物。多解、穿过透明空隙、跨越多个前景或深度明显冲突都会放弃连接。只导出位于遮挡物之内的那一段。
4. 将附件推测、几何假设和未知分开。不同网格可以出现相反的局部顺序。在同一细网格中形成循环时撤回造成循环的弱关系，不传播成全图的固定堆叠。衣褶主线仍以可见笔触为准，力学只供参考。

## 本机视觉复核

默认生成最多 3 张局部复核卡，不启动任何模型服务。`--cards 0` 关闭裁片输出。每张裁片的交界框在四周各留至少 25% 上下文，画布边缘截断。左侧是原稿局部，右侧是同一画面的 A、B 可见区域指示。

要用已经在本机运行的 Ollama 视觉模型，可在 **新目录** 上构建并指定实际安装的模型名和端口，例如以下命令。

```sh
python scripts/character.py read-layers examples/momo.png runs/read runs/reviewed --cards 3 --local-vision qwen3.5:9b --vision-port 11434 --ora
```

该入口只连接 `127.0.0.1`，检查本地标签、视觉能力和远程标记，不自动下载权重。只用可信的本机服务。单次最多 6 张。选择裁片时仅看交界证据，不读验收题，模型不会获得算法所猜的答案。结果保存在 `vision/decisions.json`。材料不符、与强证据冲突、仅有模型意见、回复格式不合格时都不放行。模型不得写入像素或替用户确认。

## 缩小人指定的目标

用 `locate` 时可加 `--layer-map runs/scene`。再任选一个范围。

- `--surface 编号` 将范围限制到 `surfaces.json` 中的一个可见部件。
- `--bank 交界编号 front` 或 `--bank 交界编号 back` 选取该交界附近的一侧。编号取自本版 `relations.csv`。未知顺序返回 `unverified_order`，暂定关系只供预览。

其他坐标、截图、保护区和文字约束仍取交集。使用 `confirm-location` 时传入相同 `--layer-map`。不能用一个跨部件、含冲突或依赖隐藏像素的候选直接导出可写蒙版。换图后必须重新读图，不能沿用上一轮编号。

## Visible surfaces and local occlusion

Use an original and its matching inventory. Run `read-layers` once. Add `--ora` for an editable, disjoint visible-layer archive with hidden guides, and `--audit` for matching structural review evidence. Use `verify-layers` to check the decoded layers, native colours, coverage, disabled guides, and individual point or pair queries.

Local ordering can reverse across the illustration. Scores are heuristic weights. Original unseen paint, true layer order and blending modes remain unknown. Curves show hypotheses behind a single visible occluder. They cannot authorize a repair. Optional loopback-only visual review requires an already installed model with vision support. No hosted fallback is used. A verified layer map can only narrow a location and must also accompany its confirmation.
