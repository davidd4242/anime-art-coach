# 单张原稿的全自动分析与上色

简体中文 · [English](AUTOPAINT.en.md)

仅检查和修正异色时，使用[只修异色](COLOUR.md)模式。两个自动模式共享发色和阴影异色判定。色彩编号 6 至 11 及反光路径见该说明。

`--studio --auto-paint` 接受单人原稿。它从原图恢复部位、姿态和发束方向，生成可复核的局部 SVG 笔触。适合身体大致竖直、四肢和衣料轮廓可辨的立绘。没有把握的区域会保留原样。日常命令和原来的 `--auto-form` 仍可独立运行。

## 安装与试跑

先按 [Studio 安装说明](STUDIO.md)准备 Python 3.11 环境、深度模型和眼部模型。下面的第三步只需在没有 face.onnx 和 eye_landmarks.onnx 时执行。最后一个下载器固定模型修订版与 SHA-256，两个附加模型合计约 666 MB。运行时只在本机 CPU 推理，不会把图片发到网上。

```sh
python -m pip install -r requirements-studio.txt
python scripts/studio_models.py
uv run --script tools/prepare_eye_models.py
python scripts/illustration_models.py

python adapters/codex/run.py examples/momo.png runs/inspect --studio --auto-paint --study-only
python adapters/codex/run.py examples/momo.png runs/paint --studio --auto-paint --ora
python tests/verify_studio.py --run examples/momo.png runs/paint/pass-1
```

使用新的输出目录。也可以用 DSH 入口。自定权重位置时，安装与运行都指向同一目录，运行使用 `--models`。该模式使用插画专用姿态权重，不必额外下载旧的 pose.onnx。模型来源如下。

- [AnimeSeg v3](https://huggingface.co/suzukimain/AnimeSeg) 的 [ONNX 转换版及输入说明](https://huggingface.co/VioletXF/manga-character-parts-coreml) 提供头发、皮肤、服装、脸部和配饰等候选。加载 body-skin.onnx 的所有 12 类输出。
- [Anime RTMPose-X v1](https://huggingface.co/Stax124/anime-pose-detection) 用于单人二维身体投影。另用 Studio 原有的深度、人脸与眼睑定位模型。模型文件不随源码分发，使用前请查看各自的模型说明。

## 怎样复核

在 `pass-1/` 中先看 `original_layers/` 的描线、底色、阴影、高光与相对深度，再看 `parts.png` 和 `grid.png`。点击文件查看时可以放大到原图像素。以下文件提供判断依据。

| 文件 | 内容 |
| --- | --- |
| semantic.png、votes.png | 插画分区和支持票数。四种取景各做正反两次，票数仅表示一致程度。 |
| surfaces.json、parts.json | 由布面连续性与手臂方向支持的候选、部位编号及坐标。自动模式的 reviewed_pixels 均为 0。 |
| form/pose.png、pose.json | 骨架和六次全身推理的分歧。上半身复查仅在原关节不稳定或路径明显穿出体表时启用。实线为稳定投影，虚线为多次取景支持的推断。手指不在该模型的输出范围。 |
| form/folds.png、folds.json | 基于衣料变宽、收束、关节和可见明暗边判断的牵拉、挤压、垂落与叠压。agreement 是几何一致性得分，不是实测张力或概率。 |
| form/locks.png、locks.json、lock_id.png | 可见段、中心线、逐段宽度和 16 位编号。同一束头发可被遮挡拆成多段。 |
| form/order.png、order.json | 相邻段的前后、轮廓和方向证据。青色为同向连续，红色为有深度依据的遮挡，紫色为交错，蓝色为独立内线，灰色为待定。仅有方向相似不能确定前后顺序。 |
| form/crossings.png、dividers.png | 密集编发、交错线条和不可跨越的边。 |
| colours.json | 按部位、色彩组和亮度区间统计的原图与成图 Lab 色样、肤色参考、同束取样位置、渐变连接和未采纳的候选。 |
| colour_id.png | 0 未修色，1 串色，2 局部色斑，3 肤色，4 局部色阶，5 同一发面的连续渐变。 |
| form/brushes.png、wash_id.png | 自动拟合的笔路。0 无笔触，1 转面，2 接触暗边，3 反光，4 高光。 |
| report.json、patches/ | 每个原图问题框、参考框、部位、SVG、回贴强度和审查原因。SVG 与 opacity.png 要一起使用。 |

## 决策顺序

1. **几何先行。** 先检验身体和布面。相邻发段在接触处向两侧取深度、检测墨线并比较切线。深度顺序明确时保留遮挡。编发交叉、有独立分界或前后未明时，保留各自边缘。
2. **先判断染色范围。** 沿同一发段中心线双向查找原色。跨越饰品、断层或另一束时停止。只有一侧可信时会在记录中保留单侧证据。强色差只给候选，不能单独授权去线。
3. **局部与整束分开。** 先确认长而连续的发面，再找浅色底与稳定有色段之间多处异常硬切。需要相接发段、足够长的上下游和一致的染色方向。渐变顺弧长变化，横向保留受光面和侧面差异。只在这样的发面上允许纠正通用材质模型误判的亮色小块。当前专门针对大致竖向的长发，短发、横向飘带和复杂交错可能只得到诊断。
4. **比较同材质。** 皮肤按同一张图里的脸、肩臂和腿部独立比较。脸保留作参考。当受光区显著偏白且色度也不足时才薄补，阴影和局部高光仍受保护。布料和头发分低彩度与有彩度统计，局部去除相邻异色和孤立色斑。原有染发、投影、图案和刻意制造的断色仍可能产生歧义。
5. **写回受限。** 默认每边多取问题框宽或高的 25%，边界处按画布截断。每个被修改的像素只有一笔可以认领。原始 Alpha、透明区隐藏 RGB 与未选中位置保持不变。光影和修色分别保存保护范围。工程含原稿、分层、眼部分析、定位和按用途分组的补笔层。Krita 可能把全透明像素里的 RGB 清零，保真时使用直接输出的 PNG。

`--auto-paint` 自带眼区检测，不能混入人工部位、眼框、参考图、保护图、路径或 `--fix`。如需人工校正，使用[原形体引导模式](FORM.md)。自动模式中的 proposal.json 用来审阅拟合前的笔路，依赖该次的模型分区与发段编号。可用 `--shadow-style cel` 或 `--shadow-style wash` 对比光影表现。默认 hybrid。单幅合成图无法唯一还原遮住的肢体、原画师笔顺或物理光源。对不确定区域，建议在工程中单独切换补笔层复核。
