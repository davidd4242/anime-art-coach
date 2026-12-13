# 骨架、衣褶、发束与阴影

简体中文 · [English](FORM.en.md)

这是 Studio 的可选分析和局部上色工具。它适合完整的单人立绘。输入干净原稿，姿态推理、着色和 SVG 渲染均在本机 CPU 上完成。原有日常命令和不开启形体分析的 Studio 命令不需要姿态模型。

## 先分析一张图

按 [Studio 说明](STUDIO.md) 安装 Python 3.11 依赖、深度和部位模型，再执行下列命令。第一行是一次性的下载步骤，下载上游约 104 MB 的压缩包，校验后只保留其中的 ONNX。后续渲染不会下载模型，也不会上传原稿。

```sh
python scripts/form_pose.py
python adapters/codex/run.py examples/momo.png runs/shape-study --studio --form-study --study-only
python tests/verify_studio.py --run examples/momo.png runs/shape-study/pass-1
```

指定自选模型目录时，把同一目录传给 `scripts/studio_models.py`、`scripts/form_pose.py` 及运行入口的 `--models`。眼区功能仍需另装可选模型。发布的 v1.0.1 便携版不含这套功能。

| 参数 | 行为 |
| --- | --- |
| `--form-study --study-only` | 只分析，输出 PNG 保持原稿。 |
| `--form-study` | 增加分析图，同时保留原 Studio 的局部修复。 |
| `--auto-form` | 启用分析，并尝试少量有支持的转面影。方向或部位不明确时可能一笔也不落。 |
| `--form-guide plan.json` | 启用分析，只按给定的形体路径试笔。原有的普通修复仍可运行。与 `--auto-form` 互斥。 |
| `--shadow-style hybrid / cel / wash` | 选择混合、硬边、柔边。需同时选择 `--auto-form` 或 `--form-guide`。 |
| `--part-guide`、`--protect`、`--auto-eyes` | 沿用部位校正、保护蒙版与眼区保护。 |
| `--ora` | 附加带分层、分析图和独立补笔的 OpenRaster 工程。 |

图像原点在左上。每笔问题框的左右按框宽、上下按框高各外扩 25%，向上取整，靠近画布边界会裁断。重叠裁片中的每个改动像素只允许一笔认领，强度很小、8 位取整后不产生改动的颜色不占用后续笔触。只给形体路径时请勿同时使用 `--fix`。

## 如何判断要不要动笔

1. **骨架。** [RTMPose-L body7](https://github.com/Tau-J/rtmlib) 的 ONNX 模型来自 [OpenMMLab](https://github.com/open-mmlab/mmpose)。在三个取景尺度上各做原向和镜像推理，按人本身的左右映射回原稿。考察肩、肘、腕、髋、膝、踝共 12 点。用中位位置、六次偏移的第 90 百分位、模型响应及部位遮挡判断是否可作参考。结果是二维投影。宽袖下的手腕、强透视和截断身体不能可靠恢复。
2. **衣褶。** 沿明暗边采样法线两侧。要求支持位置落在同一块布、景深连续且两侧亮度差的符号一致。检查方向与固定点的径向和肢体轴线的夹角。袖子不借髋部支点。带人工固定点时优先使用本部位的可见缝口、收束处和翻折边。标签是绘画解释，不能当作张力测量。[Palmie 的衣褶示范](https://tips.clip-studio.com/en-us/articles/1676)与 [miyuli 的垂褶讲解](https://www.clipstudio.net/how-to-draw/archives/157926)可作为观察参考。
3. **发束。** 在每个已标部位内按色相、明度突变与细暗线分隔相邻带。依据相邻截面的重合与色差追踪，遇到明显分叉、遮挡或颜色跳变就结束一段。长发候选利用躯干轴、腿部排除带和深度估计，只能阻止误把发尾当衣服，不能据此直接上色。参看[森倉円的分束与受光处理](https://tips.clip-studio.com/en-us/articles/813)。
4. **色彩。** 从同部位、相近深度的有效像素对统计 CIELAB 明度下降时 a、b 的变化。低彩度和高彩度分开，少于 24 对时仅用局部色样。色度发生明显突变时不把印花边当成转面。使用动态规划将路径吸附到已有细节，再形成两端收尖的三次贝塞尔面。局部笔触强度受原有墨线、色域、透明度、深度和保护区约束。没有改模型权重。
5. **复核。** 打开同坐标裁片。检查颜色是否串到邻近发束，接触暗边是否留在遮挡下方，模糊是否破坏转折。如果关节或分束判断失败，保留原稿，修改被采纳的支点或部位标注。

## 只标袖子也能试笔

在部位引导里把可见衣袖标为 `sleeve`，配合 `--auto-form` 即可。程序沿每片已复核袖子的长轴取 20 段横截面，去掉两端弧顶，寻找连续的窄处和向下展开的宽面。若一个截面有超过 22% 的像素带明显描线，先在这里断开，以免把手镯两侧的布料当成一个宽面。只有袖身向下、宽度持续增长、候选轴线落在同一片布上时，才尝试补出支点。近端靠近稳定肩投影时检查牵拉方向，其余按悬垂方向检查。已有手工支点优先。直筒、倒置、明显横向或遮断的轮廓有可能没有建议。

在 `form/folds.json` 的 `anchors` 中，`origin` 为 `silhouette` 的项来自袖子轮廓，`widths_px` 是窄端和展开端的横截面宽度中位数。图中的紫色虚线只给出布料走向。不会用宽袖轮廓补全被遮住的肘腕，也不会把自动识别的整片连衣裙当成袖子。再从实际明暗边选方向相符的段落，经过色差、保护和深度检查后才会落笔。若只想预览可加 `--study-only`。

## 读分析结果

`pass-1/form/` 中包含以下证据。

| 文件 | 用途 |
| --- | --- |
| `pose.png`、`pose.json` | projected 为较稳定的投影，occluded 受遮挡，uncertain 分歧大或响应不足。后两种不作为自动落笔依据。 |
| `folds.png`、`folds.json` | 青色牵拉、紫红挤压、蓝色垂落、棕色叠压。未知项只写入 JSON。agreement 是方向和距离评分，未校准为概率。 |
| `locks.png`、`lock_id.png`、`locks.json` | 发束可见段、16 位编号和分段中心线。H 是部位内的轨迹，? 是待确认候选。编号不等同于真实发束数量。 |
| `possible_hair.png` | 灰度候选区域。已复核部位不被自动候选覆盖。 |
| `swatches.json` | 各部位中性与有色像素对的明度差、色度方向和离散程度。 |
| `proposal.json`、可选 `plan.json` | 自动建议、实际输入的引导数据。二者可不同。 |
| `brushes.png`、`wash_id.png` | 实际使用的路径。编号 0 为无新增上色，1 为转面，2 为接触阴影，3 为反光。 |
| 上一级的 `report.json` 与 `patches/` | 位置、部位 ID、网格、色差、SVG 和回贴权重。SVG 单独打开只能看笔形，应用时必须使用配套 opacity.png。 |

## 复用建议与比较样式

```sh
python adapters/codex/run.py examples/momo.png runs/automatic --studio --auto-form --ora
python adapters/codex/run.py examples/momo.png runs/reviewed --studio --form-guide runs/automatic/pass-1/form/proposal.json --shadow-style hybrid --ora
```

保留粘贴的 source_sha256。根据原图的 `parts.json` 调整 proposal.json，pin 的 at 是支点，towards 给方向，reach 是支持半径，单位为源像素。role 取 support、bend、hang、overlap 或 root。每条路径在 `strokes` 内独立命名，part 对应部位标签。mode 取 turn、contact 或 bounce。points 按绘制方向排列，每笔 2 到 64 个点。法向由切线 (dx,dy) 旋转得到 (-dy,dx)，side 为 1 或 -1。width 是源像素笔宽，amount 取 0 到 1。曲线急转时分笔。支持不足会记录 review 原因。

把三次输出的 pass-1 目录合成一个工程前，务必使用同一份原图、标注、保护、强度与路径。只改变 `--shadow-style`，分别生成带 `--ora` 的三版。

```sh
python tools/compare_forms.py runs/hybrid/pass-1 runs/cel/pass-1 runs/wash/pass-1 -o comparison.ora
```

用 Krita 打开，展开「成图」，每次打开一种样式。「底稿取样」使上层切换时能干净覆盖下方的笔触，建议保留开启。关闭所有风格组可查看原有局部修复，继续关闭单独的修复层可看原稿。Krita 可另存 KRA。若要求完全透明处的隐藏 RGB 也相同，使用直接输出的 result.png。

本项目的离线检查可运行 `python -m unittest discover -s tests -p 'test_*.py'` 及 `python tests/verify_studio.py --run 原稿.png 输出目录/pass-1`。在授信的本地输出目录中执行。
