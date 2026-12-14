# 在 Codex 里固定色卡、校色和做平涂

简体中文 · [English](CALIBRATION.en.md)

使用 `scripts/character.py`。它接受单张图片或目录。生成工具负责绘制，Python 负责生成前准备、生成后检查和另存结果。所有步骤都使用新目录，保留角色原稿、风格图与模型返回的原图。没有本地 VAE 训练环节。

## 已经有 PNG 时

在项目根目录用 Python 3.11 安装 `requirements-studio.txt`。下面的命令用同一张标准彩图校正生成图，输出独立的校色、限色和细节版本。没有调色参考时省略 `--reference`，此时只使用非线性彩度调整。启动这些处理无需联网或调用图像模型。

```sh
python -m pip install -r requirements-studio.txt
python scripts/character.py calibrate drawn.png run/flat --reference subject.png --colors 16 32 64 --filter both
python tests/verify_colour.py drawn.png run/flat
```

只想校正偏色时，省略 `--colors`。独立命令默认统计可见前景的整体分布。有本地插画模型时加 `--detect` 可重新定位输入与参考的材质。也可分别传入之前的 `read-style` 结果，使用 `--study` 与 `--ref-study`。

## Codex 生成与多轮修改

按[角色工具](CHARACTER.md)准备本地权重。先确定角色原稿与画风参考的分工。角色决定发色、瞳色、服饰和配件归属。画风图提供用笔方式、明暗、对比度和同类材质饱和度。变形后的彩色全身指导图只给出大致比例及站姿，生成时允许模型重新起形。

```sh
python scripts/character.py transfer subject.png run/base --style style.png
python scripts/character.py restyle run/base subject.png style.png run/guide
python scripts/character.py color-key subject.png run/key --study run/guide/character-study --guide run/guide
```

只画原角色时，第一步改用 `protect subject.png run/base`，跳过第二步，使用 `color-key subject.png run/key`。需要分区取色可先对原稿运行 `read-style`，并在制卡时传入对应的 `--study`。没有指定样点时会选择实际像素。精确样点可按下面的 JSON 格式用 `--samples samples.json` 传入。坐标原点为左上角，尺寸和 SHA-256 应与原稿相符。半径 2 表示可见的 5 × 5 邻域。记录值取最接近局部中位数的实际 RGB。

```json
{"source_sha256":"REPLACE_WITH_SOURCE_DIGEST","size":[1000,1500],
 "swatches":[{"name":"iris","xy":[501,297],"radius":2}]}
```

让 Codex 将 `key.json` 中的 `references` 依次交给图像模型，末张固定为 `colour-key.png`。有高保真参考选项时按实际模型能力使用。色卡提示不会强制模型逐像素遵循 HEX，需在输出后量测。赛璐珞任务使用 `prompt.txt` 中的正向描述和排除项。其他画法只带入角色相关色号与约束，避免改变既定画风。当前脚本不代为发出付费生成请求。

```sh
python scripts/character.py color-prompt run/key run/revision --change "Change only the expression to a slight smile."
python scripts/character.py color-prompt run/key run/patch-prompt --patch run/patch --change "Restore the missing gem."
```

第二条适用于已有 `mask` 裁片的局部重绘。它保留裁片、白色编辑区和原色卡，检查两张裁片文件的摘要。不要从新生成图重新取色建卡。保存每次实际使用的完整提示词及模型原图。

## 生成后自动衔接

```sh
python scripts/character.py check run/base drawn.png run/checked --brief run/guide --color-key run/key --colors 16 32 64
python tests/verify_colour.py drawn.png run/checked/colour
python scripts/character.py polish-cel run/checked/colour run/edge --count 64
```

`check` 收到同一角色的 `--color-key` 后，会先重新识别成图再在 `colour` 里运行校色。普通角色绘制省略 `--brief`。只要求原配色时也省略 `--colors`。Codex 在拿到成图后执行该命令，脚本本身不会监听其他项目。若误生成了另一种发色或服装，参阅 `identity.json` 和局部图并重新核实，统计校色无法重建设计。

| 输出 | 适用范围 |
| --- | --- |
| `calibrated.png` | 固定 L*，只对 a*、b* 作受限处理。转回整数 RGB 后有舍入误差。 |
| `smoothed.png` | 在材质内部去纹理，排除描线、虹膜等保护位置。 |
| `cel-32.png` | 所有透明度大于零的像素，合计最多 32 种 RGB。低色数可能损失细线。 |
| `cel-32-detail.png` | 保留勾线抗锯齿、脸部过渡和可见纹样，允许增加色号。 |
| `palettes.json` | 本次约束 K-Means 的共享中心色和参考摘要。 |
| `report.json` | 分区候选、亮度误差、色相误差、色数、保护区和文件摘要。 |

默认结果保留透明度。单独的 `polish-cel` 适合 8 位透明立绘，读取细节版的保护区，在内线上拟合三次贝塞尔，并比较傅里叶与贝塞尔外轮廓。它另存结果并报告边缘透明度的变化，保持半透明阈值两侧的像素归属。

## 批处理与图层保护

```sh
python scripts/character.py calibrate batch-input run/batch --key run/key --detect --colors 32 64 --filter both --reuse run/checked/colour/palettes.json
python scripts/character.py calibrate drawn.png run/layer-colours --key run/key --study run/checked --layers run/layers --colors 64 --filter both
```

不提供 `--reuse` 时，同一目录内各帧共同拟合一份调色盘。复用时检查色彩基准摘要，所有图都用同一张原稿基准。文件名按字典顺序输出到各自的子目录。已有分区结果时，`--study` 指向以输入文件主名分组的目录。批量图层和保护记录同理。

- `--guard` 使用同图的核对或复核保护区，限制校色和滤波。严格限色版仍须量化保护区。
- `--layers` 指向同一成图的 `layers` 目录。细节版默认从校色图取回眼部、薄纱、金饰、菱星、纹样与独立伙伴的可见像素。用一个或多个 `--keep-layer ID` 自选。图层哈希、尺寸和可见范围须一致。不会回贴遮挡推测。
- `--filter` 可选 `bilateral`、`guided`、`both`、`none`。双边权重参考色差与空间距离，颜色混合使用线性 RGB。引导滤波使用线性亮度，按材质隔开。默认不缩放。可选 `--nearest 0.97` 只试验内部颜色标签的最近邻缩小与还原。它容易产生台阶，细线和透明边缘不参与。
- 量化按整批固定种子抽样。连续色面共用有充分支持的色号，避免微小噪声跨越聚类边界形成大片杂色。明暗相近的皮肤可共用底色，不会复制另一条腿的投影形状。

## 色彩管理和指标

1. 支持单幅 8 位图片和 16 位 PNG。输入按 ICC、PNG sRGB 与传递信息识别。无标签时默认按 sRGB 解释并记入报告。`--require-profile` 会拒绝缺少标记的图片。已知未标记的输入可指定 `--space linear` 或 `--space srgb`。ICC 的 RGB 数据由 LittleCMS 转至 sRGB，16 位转换依赖 Pillow 所链接的 [LittleCMS 原生接口](https://github.com/mm2/Little-CMS/blob/master/include/lcms2.h)。接口缺失会提示预转换，避免无声降位。
2. 采用[标准 sRGB 分段传递函数](https://www.w3.org/TR/css-color-4/#color-conversion-code)和 D65 白点。先解码为线性 RGB，再转换 Lab。固定 L* 后沿色度方向压回色域。仅在输出时重新编码。透明通道为直通 alpha，颜色转换不对 alpha 做伽马运算。严格限色使用 8 位色盘，16 位文件按比例扩展每个色号，保留原透明度精度。
3. `--mode auto` 先检查多个材质能否共同支持同一幅度的彩度漂移或偏色。无此证据时逐区比较保持原色、稳健均值与标准差匹配、彩度直方图匹配和中位色移动。单区候选需改善综合误差且不增大中位色差。可手选 `reinhard`、`histogram`、`median`。模式 `none` 关闭统计匹配，`--boost 0` 关闭非线性彩度增益。需要同时关闭时使用两项。
4. 皮肤和头发通常沿现有色相调彩度。共同偏色在同一材质上得到独立验证时，自动模式可以纠回已偏移的色相。需严格保留输入色相可加 `--lock-hue`。报告中的 `p95_skin_hair_hue_error_deg` 衡量输出相对输入的转角。判断还原误差需要配准的干净原稿作为独立真值。
5. NumPy 环境可从 `scripts/character_kit/calibration.py` 调用 `calibrate_tensor`。显式传入 `space` 及 `channel_axis`，布局为 HWC、CHW、NHWC 或 NCHW。接受 8 位、16 位无符号整数或有限的 [0,1] 浮点 RGB(A)。返回同形状的浮点 sRGB，透明度保持线性。没有可训练的本地解码器，调用过程无需 LPIPS 或 PatchGAN。

## 第十四轮的选择依据

在 `calibrate` 中用 `--detect` 分别解析输入和参考，或提供两边各自的分区记录。使用固定色卡时，制卡那一步也需要 `--study` 才能保存分材质证据。只给一份全局统计无法独立验证发色或肤色。

- 共同偏色需要多个材质的支持。自动模式比较 L* 在 20 至 80 之间的三个区间。至少两个区间的明度和色彩分布可比，且至少两类材质给出相近的 a*、b* 位移，才尝试按中间调校正。在头发和皮肤上，只有提供了证据的分区可以转动色相。若彩度缩放也能解释观测值，将两种拟合在相同明度段的均值和离散程度一起比较。
- 接近 sRGB 边界时，估算因压缩丢失的径向彩度，减弱近白、近黑及很小的校正。新色卡的 `gamut_counts` 按明度和色相记录可见样本数与触及色域边界的数量。若原色就已接近饱和，降彩度时少改。旧色卡仍可使用，缺少该字段时沿用原先的边界权重。
- `report.json` 的 `calibration.common_drift` 记录估计，`common_selected` 表示整体候选是否实际胜出。若同时拟合了两种解释，查看 `midtones.fit_error`。`hue_correction_materials` 列出允许纠偏的发肤分区。没有参考时仅运行非线性彩度处理。

## 在同一色盘上比较接缝

`calibrate` 与带固定色卡的 `check` 都支持 `--cel-mode` 和 `--layers`。图层目录须来自同一张生成原图。未提供图层时仍会检查色面间的跳色。

| 模式 | 严格限色版 | 细节版 |
| --- | --- | --- |
| `connected`，默认 | 按连通色面选色 | 沿用原流程，添加可见图层只取回蒙版内的像素 |
| `pixel` | 逐像素选最近色，保持原始标签网格 | 用作对照，不能同时指定非 1 的 `--nearest` |
| `adaptive` | 对被重新分配的像素，比较邻边与原图的反差，只允许改回同一位置的最近色 | 检查限色新添的接缝和丢失的彩色细线，允许在保护区外取回同坐标的过渡 |

三种模式的严格版共享色数上限。自适应细节版沿接缝在线性 RGB 下取回原过渡，可能增加局部渐变。它保留可见层和保护区的校色像素，避开透明缝隙，不从遮挡猜测中取色。`report.json` 中每个色数的 `transitions` 记录候选像素与实际改动数。下列比较只切换处理方式，不更换参考、输入或色盘。

```sh
python scripts/character.py calibrate drawn.png run/planes --key run/key --study run/checked --layers run/layers --colors 64 --filter both
python scripts/character.py calibrate drawn.png run/per-pixel --key run/key --study run/checked --layers run/layers --colors 64 --filter both --reuse run/planes/palettes.json --cel-mode pixel
python scripts/character.py calibrate drawn.png run/edges --key run/key --study run/checked --layers run/layers --colors 64 --filter both --reuse run/planes/palettes.json --cel-mode adaptive
python tests/verify_colour.py drawn.png run/edges
```

## 复测已知偏色

```sh
python tests/benchmark_colour.py examples/starfish.png runs/base-recovery
python tests/benchmark_colour.py examples/momo.png runs/cross-recovery --suite cross --long-side 640
```

该命令需要本地 Studio 模型。它把偏色副本放在临时目录，逐张重新识别，结束后仅保存 `recovery.json`。原图分区用于制卡和评分，输入图分区独立计算。基准组覆盖暖、冷、降低和提高彩度，交叉组改变偏色方向。两组均包含原色对照。按种子 873401 从原稿透明度至少为 225/255 的位置抽取至多 130000 点。记录 ΔE00 均值、95 百分位、升降超过 0.1 的点数，并单列高亮触顶皮肤。发色统计与皮肤之外的统计有重叠，不能直接求和。不同尺寸仍属于同一作品。
