# 第十六轮 · 底色、阴影、高光与描线

[读图和局部复核](INSPECTION.md) · [English](#native-paint-evidence)

这是只读分析。先识别可见部位、色面和发束，再回到原图像素核验笔触。每个可见像素分到一种角色。标成高光只表示存在反光证据，不能证明这笔需要保留或删除。

## 运行与查看

使用[本地 Studio 环境](CHARACTER.md#在本地准备)，安装依赖并准备模型权重。命令在项目根目录运行，输出用新目录。普通 `inspect` 已启用新版识别。加 `--layers` 可另存六个透明 PNG。仍可用 `--mechanics` 分开核验衣褶。

```sh
python scripts/character.py inspect examples/momo.png runs/momo-16 --layers
python scripts/character.py verify-inspection examples/momo.png runs/momo-16
python scripts/character.py inspect-point examples/momo.png runs/momo-16 --point 476 251 --point 537 326
```

| 文件或字段 | 用途 |
| --- | --- |
| `paint.png` | 单通道原尺寸索引。编码依次为 0 背景、1 底色、2 阴影、3 高光、4 描线、5 过渡、6 不确定 |
| `paint_evidence.png` | 同一坐标的判断依据。通过 `inspection.json` 中的 `paint_analysis.codes` 与 `roles` 解码 |
| `views/lighting.png` | 颜色角色全图预览。分辨率可能低于原图，不能用来量线宽 |
| `views/marks.png` | 原尺寸笔触预览。深蓝是描线，橙色是高光，青绿是眼部反光，紫红是暂不定性的孤立亮纹 |
| `layers/` | 各层保留归一到 sRGB 后的可见颜色、透明度和位深。按互斥蒙版取回可见像素，不能还原被遮挡的底图 |
| `swatches.csv` | 每个部位各类颜色的代表样本与原图坐标。旧版索引仍可核验，查询旧报告的 `paint_reason` 返回空值 |

全透明像素的隐藏 RGB 不参与匹配。对无透明通道的图，沿画布边缘连通的近白纸面仍依赖原有背景估计。颜色统计与分层使用转正后的原图坐标。模型识别、Lab 分析和预览使用 8 位工作副本，16 位 PNG 的分层按原精度提取。核验会逐层比对有效像素、区域编号、采样色、依据标签和原图摘要。

## 判断依据

- **底色**　按可见部位、发束和相邻固有色分组。排除候选重线与强反光后，用区域明度的上分位数估计受光面。连续染发或布料渐变使用稳健的二维斜面拟合，并用相近的 Lab 色度约束结果。具有独立描边的亮色镶片不能抬高整片衣料的明度参照。
- **阴影**　沿同一可见表面找连续明暗台阶。只有两侧色度相容、暗向一致、有足够相邻样本时才传播。暗面与更深的接触阴影可以同时存在。四肢允许出现暖色转折，脸颊发红本身不足以判为阴影。色面支持少时保留保守标签。
- **高光**　要求亮心在两侧都有亮度回落，同时考虑彩度变化与笔触是否连续。先在测量副本上压低细暗线的影响，避免把大面积浅色固有色当成亮斑。检查平行和扇形发光笔触、饰物上的微小反光及虹膜内的小面积色光。单条狭长亮纹缺少同组证据时标为 `isolated_light_mark`，归入不确定层。
- **描线**　从原图测量笔宽，在多个方向、距离上比较暗槽与局部色度峰。单向硬阴影边不能只因反差大就当描线。检查透明边界时只沿同一可见表面向内取样。画布外侧不做透明轮廓。小图限制取样跨度，缩小后混在一个像素里的笔触无法可靠分离。

## 与修复循环的关系

先用 `inspect-point` 核对取色点，查看 `paint`、`paint_reason`、`review` 与发束编号。默认 `mask --inspection` 拒绝待复核像素。若人已经明确指定要移除的那一条孤立亮纹，且该点位于可信发束、只有 `ambiguous_paint` 一项复核原因，可以在[目标 JSON](INSPECTION.md)的单个 `regions` 元素内设置 `"confirm_light_mark": true`。同时提供同版 `part_ids`、限定多边形与 `colour_seed`。只放行该点所在的四连通亮纹，并继续执行色差、同发束、透明度和保护区约束。该开关不处理其他模糊区域，不能给普通高光批量授权。先核对 `allowed.png` 和 `marked.png`，再决定是否回贴。

识别结果不会自动启动修复。旧记录中的同名编号不能直接用于新图。重新读图可能改变亮纹的分类。保留原图，新位置用当前版本重新查询，下一轮传入此前已接受的保护目录。

## 可选的半尺寸复读

```sh
python scripts/character.py paint-stability examples/momo.png runs/momo-16 runs/momo-audit --point 476 251
```

这条命令在临时目录把原图按线性 RGB 和预乘透明度缩至半尺寸，用相同模型重新分析。将原像素中心映射到小图，记录两次判定。原始分色、已有保护记录和图像都不改变。它只提示尺度敏感性，不自动裁决，不是修改蒙版。

- `audit.json` 记录原图、读图报告、小图摘要、查询点和类别转移表。转移表的行是原图，列是半尺寸，排除原稿背景。
- `half_roles.png` 是小图角色索引。`stability.png` 是原尺寸分歧图，按 `states` 解码。`preview.png` 为可视化。
- 预览中蓝色为底色和阴影互换，绿色为只有原图读到笔触，橙色为只有小图读到笔触，紫红为描线与高光互换，灰紫为其他过渡或待复核变化，深色为小图失去可见覆盖。即便两次相同也可能判断有误。

## 复测

```sh
python tests/score_paint.py examples/momo.png runs/momo-16 tests/paint_samples/momo.json runs/momo-16-paint.json
python tests/benchmark_inspection.py examples/momo.png runs/momo-16 tests/inspection_samples/momo-checks.json runs/momo-16-sizes.json --paint-probes tests/paint_samples/momo.json --sizes half 400
```

`score_paint.py` 可加 `--previous 旧读图目录`，比较同一原稿的两次判断。新表以原图坐标和真实采样颜色绑定，单像素严格计分，过渡和待复核都算未命中。缩图按像素中心投影，另外记录位置碰撞。旧版 `score_inspection.py` 保持原有邻域口径。两种抽查不能合并。抽查表只进入测试代码，不作为模型输入。抽查命中不代表整图准确率。

## Native paint evidence

Run the commands above from the project root using the Studio environment. `inspect` estimates colour roles on connected pigment regions and rechecks lines and reflections on the original pixel grid. `--layers` exports six disjoint visible layers including transitions and unknowns. The source, metadata and mask checks use the same oriented sRGB image.

`paint.png` indexes roles. `paint_evidence.png` indexes the explanations in `inspection.json` under `paint_analysis`. `views/marks.png` distinguishes dark-blue ink, orange highlights, teal eye reflections and magenta unconfirmed light strokes. Use `inspect-point` for the original position and the reason. Neither a bright mark nor a predicted shadow grants edit permission.

If a person explicitly confirms a single ambiguous hair streak, the corresponding region may specify `"confirm_light_mark": true` with an exact colour seed, one visible hair part and a polygon. This applies only to a connected `isolated_light_mark` with no other review flag. Other exclusions, alpha, locks and previous protections still apply.

The optional `paint-stability` command compares the full image to an independently analysed half-size version. It reports disagreements without replacing classifications or authorizing edits.

The new scorer uses exact centre pixels, including abstentions as misses. The older neighbourhood benchmark remains separate. The included samples are illustrative probes, not dense ground truth. A colour role cannot establish an artist's intent.
