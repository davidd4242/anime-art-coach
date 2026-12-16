# Anime Art Coach：用算法精修动漫立绘

简体中文 · [English](README.en.md)

**减淡一条多余的亮纹，别把膝盖的转面也抹掉。** Anime Art Coach 是一套本地立绘后处理与视觉复核工具：输入已有的 PNG 或 JPG，输出原尺寸 PNG，并把底色、阴影、高光和描线分开，方便回看每一处改动。

可以直接用 Python 运行，也可以让 Codex 或 DeepSeek Harness（DSH）运行工具、定位局部、对照结果。默认渲染在本地 CPU 上完成，不需要 API 密钥，默认推理不训练模型。新图由外部生图工具提供。可选的训练脚本只读取本机数值特征表。

## 角色与画法工具

[第 25 轮 · 光影分层与视觉复核](docs/VISUAL-COLOUR.md) 让 Codex 先看部位与光影，再判断错色原因。修复前比较多种候选并检查原有明暗、墨线和保护范围。

[第 24 轮 · 局部改色](docs/COLOUR-REPAIRS.md) 用 `scan-colour` 找色斑、串色和阴影污染，用 `fix-colour` 按选定位置输出 PNG、SVG 与改动蒙版。

[可选实验 · 同画交界建议](docs/CONTACT-ADVICE.md) 只补看第六版仍未定的交界，原工程保持只读。

[第二十三轮 · 跨画风遮挡复核](docs/NATIVE-OCCLUSION.md) 在原尺寸检查刘海、袖口、衣摆和鞋袜边缘，区分真实接触、物件碎片与中间遮挡。

[第二十二轮 · 整图语义识别和自主纠错](docs/WHOLE-SCENE.md) 先看全图，再核对色块和每处交界。允许更新受保护部位的识别判断，原稿和旧的编辑限制都保留。

[第二十一轮 · 视觉语义与局部重分割](docs/SEMANTIC-REVIEW.md) 可让当前 Codex 会话或已安装的本机视觉模型读取同一组局部图卡。程序按两侧的部件判断重分割，保留原色、描线、纹样、旧保护和拒绝原因。

[第二十轮 · 交界复核](docs/BOUNDARIES.md) 在原有分层上检查容易混淆的部件和局部前后关系，输出风险图、位置和触发依据。沿用已有图层时无需再次运行分割。通过中间部件推测的顺序仅用于查看。

[第十九轮 · 材质与部件归属](docs/OWNERSHIP.md) 分开记录可见部件、材质外观和附着对象。可选用已安装的服装模型复核，按局部依据查找绒球、头饰褶边和绑带间的皮肤。争议区域仅供查看。

[第十八轮 · 可见图层与局部遮挡](docs/VISIBLE-LAYERS.md) 支持从已有读图记录导出 Krita 可打开的 ORA 工程，查询两个位置的前后关系，并用局部交界限制定位范围。被遮挡部分仅作可关闭的曲线参考。

[第十七轮 · 读图自查与指令定位](docs/LOCATE.md) 可以从当前原稿定位中文描述、局部截图或手绘圈。先看原尺寸候选和需复核的理由，明确选定后才导出局部蒙版。[验收办法](docs/READING-CHECKS.md) 分别检查刻意笔触保护、漏报与误报。

[第十六轮 · 底色、阴影、高光与描线](docs/PAINT-INSPECTION.md) 已接入 `inspect`。按发束和可见色面估计局部受光，再到原图核对细线、眼部反光和浅色笔触。`inspect-point` 可查看分类依据。孤立亮纹留待确认。

[第十五轮 · 自动读图与逐项修复](docs/INSPECTION.md) 支持只读分析、按原图坐标查询、限定可见部位、保护已确认区域和回贴后复核。红发孤立白线可在确认选区后运行一个完整循环。其他修复可接入已对齐的局部裁片。

`inspect --mechanics --compare-loads` 可加做[衣褶受力推测](docs/FOLDS.md)，比较支点静止、侧向加速和按轮廓选择的载荷。先固定视觉主线，力学只在独立图里标出有支持的弱线。

[第十四轮验证与待推进事项](docs/NEXT.md)

在 Codex 里绘制角色时，可从角色原稿固定色卡与 HEX 取样，生图后按同一份基准校色。自动模式结合多个材质的中间调区分偏色和饱和度偏差。需要平涂时可另存严格限色版和细节版。若裙摆、薄纱或发饰旁出现限色接缝，可加 `--cel-mode adaptive`。[色彩流程](docs/CALIBRATION.md)包括批次复用、可见图层保护、透明轮廓和验收命令。

离线入口 `python scripts/character.py --help` 提供原稿比例采样、局部明暗与饱和度分析、装饰保护、生成后检查、分层和曲线去锯齿。画法迁移区分角色固有色和参考图的用色方式。程序导出指导图与提示词，可接入单独的图像生成工具。[安装、用法与局限](docs/CHARACTER.md)

## 先分层，再修局部

源码新增实验选项 `--studio`。它先提取线稿、色块、阴影、高光和相对深度，再标注部位和网格。每个问题框向四边各外扩 25%，只把 SVG 补笔写回目标蒙版。可读取画师参考统计并保留修复前后的同位置裁片。[安装、运行和复核](docs/STUDIO.md)。下方 v1.0.1 下载包仍为原有版本。

用 `--studio --auto-eyes --ora` 可定位眼睑、复核瞳孔候选并导出 Krita 可编辑图层。自动定位需要另备两个小模型。[查看安装与验证](docs/STUDIO.md)。

从[形体与上色指南](docs/FORM.md)可以尝试骨架和衣褶分析、发束跟踪及三种局部阴影。建议第一次用 `--studio --form-study --study-only` 只看分析图。

[只修异色](docs/COLOUR.md)使用 `--studio --colour-only --ora`。先区分白发底色、成组反光与孤立白线，再检查发束串色和腿部阴影。保持原有光影画法。可在 `pass-1/paint/` 单独查看底色、阴影、高光、交界暖色和每处修色理由。

自动修色版本为 `studio-svg-11`。先判断发束走向和遮挡，再沿同一色面取色，核对低对比度色斑。可查看[每处补笔的依据](docs/COLOUR.md)和未获自动回贴许可的候选。

新增[全自动分析和上色](docs/AUTOPAINT.md)。使用 `--studio --auto-paint --ora` 从一张原图推断骨架、衣褶支点、发束前后与颜色过渡，导出可独立开关的补笔组。可加 `--study-only` 先检查定位。

## 下载和运行

| 版本 | 适合谁 |
| --- | --- |
| [Windows x64 便携版](https://github.com/davidd4242/anime-art-coach/releases/download/v1.0.1/anime-art-coach-windows-x64.zip) | 想直接拖图处理，不想单独安装 Python |
| [Codex 版](https://github.com/davidd4242/anime-art-coach/releases/download/v1.0.1/anime-art-coach-codex.zip) | 想用命令行或让 Codex 运行，查看成图、图层、保护蒙版和报告 |
| [DeepSeek Harness 版](https://github.com/davidd4242/anime-art-coach/releases/download/v1.0.1/anime-art-coach-dsh.zip) | 需要定位网格、变化读数和同位置裁片，方便逐项复核 |

以上为 v1.0.1。[所有版本与校验文件](https://github.com/davidd4242/anime-art-coach/releases)

**Windows 10/11（Intel 或 AMD 64 位）：** 完整解压便携包，双击 `Run.cmd` 选图，或把图片拖到它上面；用 `Review.cmd` 额外生成网格和裁片。成图位于 `runs\本次编号\pass-1\result.png`。[Windows 使用说明](windows/README.md)

**macOS / Linux：** 在解压后的项目根目录打开终端，将原稿命名为 `input.png`，或替换为实际路径。透明立绘建议使用原始 PNG。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt

# 按所下载的版本，任选一条
python adapters/codex/run.py input.png runs/first
python adapters/dsh/run.py input.png runs/first
```

打开 `runs/first/pass-1/result.png`。先将成图与原稿缩到相同显示高度看整张，再放大看细节。默认只跑一遍，每次使用新的输出目录。想让改动轻一点，可用 `python scripts/redraw.py input.png -o runs/gentler --strength 0.65`。[完整操作与参数](docs/USAGE.md)

## 看哪里变了，哪里没变

**腿部亮纹、膝盖和袜口。** 第一遍从五处候选亮纹中处理了两处，第二遍没有再选中亮纹。这个数字说明规则何时介入；膝盖转面、后腿投影和袜口的金色纹样有没有保住，要看图。下图从左到右是原稿、早期基线、当前版第一遍和第二遍。

![同位置回归对照：腿部亮纹、膝盖和袜口纹样](examples/iteration/case-2-regression.png)

**领口、穿绳孔和兔子徽章。** 早期版本减弱明暗时，也压淡了徽章脸上的两笔粉线。当前版用这张已审阅原稿的专用蒙版恢复细节。这个例子展示了保护机制的作用，不代表新图也能自动识别同类细节。[打开四栏局部对照](examples/iteration/case-1-regression.png)

想看全身效果：[领口案例](examples/momo-compare.png) · [腿部案例](examples/starfish-compare.png)。这两张展示图左边是透明 PNG 原稿，右边是用户提供的交付成品，曾缩放和压缩为 JPG；右栏不是脚本的直接输出，不能用来做逐像素验证。

## 算法处理什么

1. **识别区域与线条。** 根据透明度、颜色、亮度和邻接关系估计材质，并区分外轮廓、材质交界和材质内部的线。
2. **拆开光影再调整。** 将底色、乘法阴影、滤色高光和透明描线分别处理，让一条亮纹可以变淡，同时保留附近的遮挡暗边。
3. **回看可能被削弱的细节。** 对照原稿与临时合成，按保护权重保留原图中的细线、浅色印记和小纹样，输出成图和检查依据。

`pass-1` 中的 `result.png` 是成图，`layer_*.png` 是四个图层，`debug_detail_protect.png` 显示细节保护权重，`report.json` 记录运行参数和本机路径，公开分享前请先检查。

[分层、规则和样本迭代](docs/METHOD.md) · [阴影分解](examples/maps/case-1-source-shadow.png) · [线条分级](examples/maps/case-2-line-tiers.png) · [独立单目相对深度示意](examples/maps/case-2-depth-view.png)。相对深度图是单独实验，日常渲染仍使用二维分层。

## 怎样交给助手复核

可以这样交代：「先看整图，再对照同位置裁片。只检查三件事：膝盖转面还在不在、后腿是否仍在暗面、袜口星纹能不能辨认。每条注明依据哪张图，看不清就写‘待人工核对’。」

DSH 版可用 `--crop 左 上 右 下` 指定原图像素坐标，并输出 `grid.png`、`evidence.json` 和裁片。变化读数只能帮你定位，不能判断哪张更好看。在线模型复核是可选的，是否能读图和是否产生用量取决于你的 DSH 配置。

[Codex 操作书](adapters/codex/OPERATIONS.md) · [DSH 操作书](adapters/dsh/OPERATIONS.md)

## 验证和局限

- 两张公开原稿各跑过两遍，核对了尺寸、透明通道和原尺寸 RGBA 像素摘要。v1.0.1 便携包也用内置解释器通过了 [Windows x64 CI](https://github.com/davidd4242/anime-art-coach/actions/runs/45244488990)。
- 强逆光和镜面金属上的亮边可能正是交代体积和材质的笔触。遇到新画风，先看原稿和默认结果，再决定是否减弱强度或使用局部蒙版。
- 样本用来找问题、调整规则和检验能否推广，不会自动训练模型。两个入口使用同一渲染内核，不代表不同助手的视觉判断能力相同；项目没有验证商业模型之间的在线识图排名。

[验证记录与复跑](docs/VALIDATION.md) · [第三方组件、可选权重与素材说明](docs/THIRD_PARTY.md)
