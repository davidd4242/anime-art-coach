# 分层、标注和局部 SVG 修复

简体中文 · [English](STUDIO.en.md)

`--studio` 是源码里的实验模式，适合原稿大部分已经满意、只想修几笔的情况。输入原始 PNG 或 JPEG，输出同尺寸 PNG。保留原始透明通道和透明像素里的 RGB。没有合适的落笔位置时，结果和原稿逐像素相同。原有日常模式继续使用原依赖和原参数。

## 跑一个例子

在项目根目录用 Python 3.11 建立环境。首次安装依赖和权重需要联网，之后推理和 SVG 渲染都在本地进行。程序不会上传图片。源码包不含模型，历史 v1.0.1 便携包也不含本模式。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-studio.txt
python scripts/studio_models.py
python adapters/codex/run.py examples/starfish.png runs/local-star --studio
python tests/verify_studio.py --run examples/starfish.png runs/local-star/pass-1
```

Windows 可用 `py -3.11 -m venv .venv`，之后用 `.venv\Scripts\python.exe` 代替 `python`。也可以改用 `adapters/dsh/run.py`，输出目录顶层会另有 DSH 的变化统计和对照裁片。两个入口都需要新输出目录。一次只处理原稿一遍。

下载器固定版本并核对 SHA-256，总量约 209 MB。用 `python scripts/studio_models.py 自选目录` 下载到其他位置后，运行时加 `--models 自选目录`。文件缺失或摘要错误时会停止。请查看 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)、[深度 ONNX 版本](https://huggingface.co/onnx-community/depth-anything-v2-small)、[SegFormer 衣物分割模型说明和许可](https://huggingface.co/mattmdjaga/segformer_b2_clothes#license)和[部位 ONNX 版本](https://huggingface.co/Xenova/segformer_b2_clothes)。矢量图由 [resvg-py](https://pypi.org/project/resvg-py/) 在 CPU 上渲染。

## 从眼区定位到 Krita 分层

自动定位是显式选项。默认的四层分解和局部修复仍只需上面两个模型。若本地已有 `models/studio/face.onnx` 和 `models/studio/eye_landmarks.onnx`，可直接跳到第二行。第一行用 [uv](https://docs.astral.sh/uv/) 的隔离 Python 3.12 环境准备模型，会下载 PyTorch 和构建依赖。普通渲染继续使用 Python 3.11。SHA-256 不符时停止，避免加载未知模型。

```sh
uv run --script tools/prepare_eye_models.py
python adapters/codex/run.py examples/momo.png runs/eye --studio --auto-eyes --ora
python tests/verify_studio.py --run examples/momo.png runs/eye/pass-1
```

- `--auto-eyes` 用 [deepghs 人脸检测器](https://huggingface.co/deepghs/anime_face_detection) 定位画面中的脸，再用 [hysts 的 HRNetV2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) 估计两组眼睑关键点。热图峰值只反映检测响应，并非正确率。闭合、过窄或证据不足的眼区保持保护，不补画瞳孔。多人、重叠、眼镜与侧脸可能漏检。
- 可重复加 `--eye-box 左,上,右,下` 或 `--eye-box B1.d4` 指定单眼，单独使用时无需自动定位模型。明确的眼框优先，自动框次之，部位标注中的 eye 多边形提供备用框。叠加使用时锁定这些范围的并集。宽泛的部位框可能连同头发一起锁定。
- `eye_locations.png` 标出眼睑和稳定候选中心。`eyes.json` 的 `pupil_xy` 是原稿坐标。各 `eyes/NNN/` 下的 source 和 overlay 含四边参考范围，zones.png 仅含单眼框，0–5 对应未分配、虹膜色、上部暗面、下部亮面、瞳孔候选、高光候选。区域是像素估计，不能等同于画师实际图层。
- `stable` 表示调整取景后中心仍然接近。最多取 7 个框，至少 4 个且至少 70% 有候选，中心与中位点距离以及候选距离的第 90 百分位均需在容差内。容差取 1.5 像素和框短边 3.5% 中较大者。`inspect` 留待检查，`unresolved` 表示没有可靠位置。没有检测到眼区时，报告的 eye_windows 为零。
- `--ora` 输出 `pass-1/result.ora`。用 Krita 打开，成图组内每段补笔都能单独开关。只看原稿分层时隐藏成图组并打开原稿分层组。绘画层继承透明度，使用正片叠底与滤色。眼部分析和定位图默认隐藏。其他 OpenRaster 阅读器对透明度继承的支持可能不同。[Krita 格式说明](https://docs.krita.org/en/general_concepts/file_formats/file_ora.html)与[图层规范](https://www.openraster.org/baseline/layer-stack-spec.html)。
- 工程中的补笔是 SVG 渲染后的局部像素层。原始曲线保留在 patches 目录。单独导出已有的运行目录可用 `python tools/export_ora.py 原稿.png 运行目录/pass-1 作品.ora`。输出必须是新文件。透明区域的隐藏 RGB 请以 result.png 为准。

## 阅读参考工程

`python tools/layer_index.py A.clip B.clip -o layers.json` 只输出层级、混合编号、可见性和透明度，不修改工程。CLIP 使用容器内的 SQLite 元数据，需要支持 deserialize 的 Python，读取第一张画布。PSD 和 PSB 可用独立环境安装 `psd-tools==1.28.0` 后同样索引。层名是原作者的命名，供查阅用。不要把有私密层名的输出直接公开。

`--reference` 还接受一个内嵌多个统计记录的 JSON。格式为 `{"schema":"paint-library-1","studies":[...]}`。每项是完整的 study.json，可补充 series 和 original_sha256。文件不会触发网络或读取其中指定的路径。每项只影响具有观测依据的材质和线宽。不同系列权重相同，尤其适合将同一构图的多个时间或调色版本归组。

## 先看画师如何处理同一种材质

[isuZu 的明暗示范](https://tips.clip-studio.com/en-us/articles/941)先按底色分区画投影，再退回全图检查光向和色调。[Laovaan 的头发示范](https://www.clipstudio.net/how-to-draw/archives/171638)把大范围渐变和顺发束的硬边分开处理。本模式依此区分平稳底色、窄亮纹、遮挡边和笔触走向。单张合成图的原始图层和实际笔顺没有唯一解。

可以把有权使用的画师原稿单独做成统计参考。下面以两张项目原图演示命令，不假设它们是手绘真值。

```sh
python adapters/codex/run.py examples/momo.png runs/ref --studio --study-only
python adapters/codex/run.py examples/starfish.png runs/target --studio \
  --reference runs/ref/pass-1/study.json --fix glare B4.d2
```

- `study.json` 记录各材质的有效样本、阴影和亮部面积占比、阴影 RGB 降幅、窄亮暗纹对比度，以及按短边归一化的各类线宽。
- 可以重复传入 `--reference`。按源文件摘要去重。带 `series` 的同系列只计一次中位数，目标图或其原件摘要命中时排除该系列。亮暗纹以同材质参考的第 90 百分位读数的中位数为依据，保留四分之一本图权重，限制到 0.4–4 个亮度级。轮廓参考最多影响内侧描线宽度 20%。色彩始终取自当前裁片。没有对应参考时只用本图。不会更新模型权重。
- 先标定想保留的硬边和想修复的断点。拿另一张没有用于选参数的作品看整图，再核对同位置的裁片。服装换色、金属高光和眼睛反光需要分别判断。

## 按处理顺序检查文件

以下路径均相对 `pass-1/`。

| 文件 | 读法 |
| --- | --- |
| `original_layers/layer_lines.png`、`layer_flat.png`、`layer_shadow.png`、`layer_highlight.png` | 原稿分解。先底色乘阴影，再滤色高光，最后按描线透明度叠加。高光使用中性滤色，色差保留在底色和阴影。单独保存的 8 位图层会有取整误差。 |
| `original_layers/fill_id.png`、`fills.json` | 16 位色块编号与估计材质。按整数索引读取。 |
| `original_layers/layer_depth.png` | 16 位单目相对深度，亮处较近。在同图内检查遮挡，不能换算成距离。 |
| `parts.png`、`parts_id.png`、`parts.json` | 按部位连通域编号，大块加图中文字。编号 0 是未分配或背景。记录内部锚点、网格、像素框、深度、模型分数和校正像素数。 |
| `grid.png`、`targets.png` | 原尺寸网格和实际选框。左上角为原点，列 A–D、行 1–6。每格再分 a–d 和 1–4。网格只用于定位。 |
| `patches/001/` 等 | `location.png` 标明问题框，`before.png`、`after.png` 为同坐标裁片。`target.png` 是可选范围，`repair.svg` 是局部矢量补笔，`opacity.png` 已含 SVG 覆盖率和保护限制。证据不足的裁片没有补笔，报告写明原因。 |
| `result.png`、`layer_*.png`、`change_mask.png`、`protected.png`、`report.json` | 最终图、更新后的四层、实际变化、保护区和逐处记录。报告的 `box`、`crop`、`local_box` 分别是原图问题框、原图裁片框、裁片内部问题框，坐标左闭右开、上闭下开。 |

## 决定在哪里修

默认寻找两类问题。第一类是同一平稳肤色面上成对且近似共线的窄亮纹。第二类是透明立绘上持续明暗跳动、内侧颜色平稳的长轮廓。后者沿轮廓法向采样，在同一部位和连续深度内拟合三次贝塞尔曲线，用渐变描线还原笔触。发丝交叠、金属和短促反光容易误判，先检查 `targets.png`。深度模型和衣物模型均可能误读夸张服饰、长发或多人物画面。

```sh
python adapters/codex/run.py examples/starfish.png runs/by-box --studio \
  --fix glare 471,825,489,896 --padding 0.25 --strength 0.8
```

- `--fix` 可重复。给出后只处理指定选区。第二个参数可以是 `B4.d2` 或 `左,上,右,下`。用 `glare` 收敛窄亮纹，`shade` 缓和孤立暗斑，`ink` 接通断线。接线需要框住一对方向相对、颜色相近的线端；存在多种接法时留待复核。自动轮廓只在未传 `--fix` 时运行。
- 四边各外扩 25%，水平按问题宽度、竖直按高度向上取整。允许 `0.20 < padding <= 2`。到画布边界会截断，实际余量写入 `margin_px`。外扩部分只用于参考。相交裁片里已经改动的像素不会再次写入。
- `--protect 文件.png` 接受同尺寸灰度蒙版，非黑处保护。`--strength` 取 0–1。需要保留风格化线条时可以先用低强度。
- 自动标注错位时，给 `--part-guide 校正.json`。从对应 `report.json` 复制源文件摘要，顶点使用原图整数坐标。后画的多边形覆盖先画的名称，已保护的区域一直保留。原模型结果另存为 `parts_auto.png` 和 `parts_auto.json`。名称见 `scripts/studio_grid.py` 中的 `PART_NAMES`。

```json
{
  "source_sha256": "替换为本图的完整摘要",
  "polygons": [
    {"part":"ornament","points":[[595,1011],[654,1011],[654,1048],[595,1048]],"protect":true}
  ]
}
```

## 本地验证

`python tests/verify_studio.py` 检查网格互逆、外扩边界、摘要绑定、参考聚合、分层复合、深度保护、补线和渐变。追加 `--run 原稿 pass-1目录` 会独立渲染各 SVG，按导出的蒙版从原稿复原结果，逐像素检查透明度、禁改区、分层和裁片。测试只读取可信的本机运行目录。另用 `python tests/verify_ornaments.py` 核对原有装饰保护。


结构保护在同材质、同部位、相近深度内归一化滤波，避开邻近描线。跨明暗台阶的笔触和连续狭长的发束高光会被保留。轮廓短段只有在与可靠长段相邻、部位有共同支持、内部填色与深度连续且没有跨过人工标注时，才允许在标签缺口处延续。没有写入平稳间隔。运行 `python tests/test_painter.py` 可检查这些规则及眼区定位。
