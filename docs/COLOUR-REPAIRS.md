# 按位置修复色斑、串色和阴影污染

使用 Python 3.11 和 `requirements-studio.txt`。检查只读一张图，在本机运行。输入 8 位 PNG 或 JPG，颜色先按文件配置归一为 sRGB，坐标以校正方向后的原尺寸图为准。不透明度低于 235/255 的像素不参与补色。16 位原稿须先保留原件并另做 8 位工作副本。

## 检查一张图

```sh
python scripts/character.py scan-colour generated.png review
```

打开 `review/map.png` 定位候选。问号表示证据有冲突，或范围需要确认。`scan.json` 包含原稿 SHA-256、坐标、识别依据和每个候选的 ID。每个 ID 目录的 `before.png` 为上下文，`mask.png` 为识别范围，`core.png` 为可供复核的保守写入范围。两张蒙版均为原尺寸。没有候选时也可以按用户圈定范围修复。

| 类别 | 主要依据 | 需要保留的内容 |
|---|---|---|
| 色斑 `spot` | 局部颜色偏离同一材质的底色趋势 | 渐变、白色挑染、眼神光、重复印花 |
| 串色 `bleed` | 邻面供色、受染面底色、染色方向和沿墨线的连续截面 | 供色侧、墨线、前后遮挡、同色装饰 |
| 阴影污染 `shadow` | 同一面上从暗部过渡到亮面的方向、颜色和局部色差 | 原有软硬边、接触影、暖色转折 |

## 只修已选定的一处

用户指定了明确问题后，可用对应 ID 重新从原图核验。各次运行使用新的输出目录。

```sh
python scripts/character.py fix-colour generated.png repair --candidate "$CANDIDATE_ID" --edit-lock protected.png
```

已给出准确选区时，使用与原图同尺寸的单通道 PNG，0 表示保持，255 表示授权修复。用 `--kind` 指明问题类型。串色可额外提供一对干净取色点，分别位于供色面和受染面。取色点必须在选区外、局部上下文内。对应示例为两点均在裁片中的情形。

```sh
python scripts/character.py fix-colour generated.png spot-result --mask stain.png --kind spot
python scripts/character.py fix-colour generated.png shadow-result --mask stain.png --kind shadow
python scripts/character.py fix-colour generated.png bleed-result --mask spill.png --kind bleed --donor 381 512 --receiver 410 516
```

`--edit-lock` 可省略，非零像素禁止写入。锁定区域仍可提供可见颜色依据。先在问题框四边各加至少 25% 的上下文，遇到画布边缘裁断。取色与修补分开，额外的上下文不授予写入权限。候选 ID 绑定原稿、类别、位置、方向及两张像素蒙版，换图后重检。工具不会自动遍历候选涂改整图。

- `result.png` 为原尺寸副本。`before.png` 和 `after.png` 使用相同的局部坐标。
- `overlay.svg` 可放在原画布左上角。`paint.svg` 是裁片坐标的可编辑着色载体，在 `repair.json` 记录的位置放置。路径使用三次曲线，渐变按局部颜色场生成，内嵌像素蒙版精确裁切。透明图以保留原 Alpha 的 PNG 为准。
- `permission.png` 与 `changed.png` 对照允许范围和实际变化。`matte.png` 是裁片尺寸的实际改动。提供锁时另存二值化的 `lock.png` 和其 SHA-256。
- `repair.json` 记录位置、像素数、输出摘要、实际越界、透明度与保护区变动。`abstained` 表示未写入。用户确认仍需要基于原图、局部和保护细节。

## 训练与限制

识别器读取两份随代码提供的数值树参数。区域分类比较周围色面、形状、明暗方向及相邻取色，像素分类区分识别范围和写入范围。训练包括正常手绘笔触的局部统计、分层工程中暗层与亮层的变化量、生成图和可追溯的模拟缺陷。模型没有针对全部插画风格校准，分数不能作为可靠概率。其余步骤对大面积低彩度污染和越过墨线的完整串色分别处理，只给出待确认候选。局部色板缺失、与图案完全同色的污渍、密集线稿及未经验证的透明边缘仍可能漏检。

只运行工具无需训练。可选的 `scripts/fit_colour_models.py` 使用 scikit-learn 1.6.1 从已有的本机数值特征表拟合。输入为区域目录中每份 `.npz` 的 `x`、`y`、`q`，对应 106 列测量值、0 至 3 的正常与三类标签、0 至 1 的样本质量。轮廓目录的 `*margin.npz` 含 80 列 `x` 和布尔标签 `y`。参考表为 JSON 数组，每行是明度变化和色度向量变化长度。按原作分组，禁止把验收图或同图裁片混入训练。没有私有素材或训练表随代码发布。

详见[验收方法](REPAIR-ACCEPTANCE.md)。真实图的目视结论与有干净参考的逐像素评分分开记录。旧图修正后只能用于回归。

## English

Use Python 3.11 with `requirements-studio.txt`. Run `scan-colour` on an 8-bit generated image to produce a native-coordinate report, numbered map, and separate detection and write masks. A question mark calls for visual review. The tool writes a new copy only when a candidate ID or a binary mask and class are explicitly supplied to `fix-colour`. Use the commands above. Lock files are native grayscale PNGs where nonzero pixels forbid changes. Colour witness points use source x and y outside the stain. Each side of the context extends at least 25% where the canvas permits.

Use `overlay.svg` at the canvas origin and `paint.svg` in the local crop. Both carry a pixel-accurate matte. The PNG preserves the original alpha. The numerical models are included. Retraining from authorized numeric feature tables is optional. Scores are uncalibrated. Exact shades, isolated intentional details, patterned surfaces and transparent edges may require a human choice. Evaluate fresh AI art, controlled corruptions, unchanged controls and visual examples separately.
