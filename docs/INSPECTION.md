# 自动读图与逐项修复

简体中文 · [English](INSPECTION.en.md) · [重力、惯性与褶向估计](FOLDS.md)

从文字、截图或圈图开始时，先用[读图自查与指令定位](LOCATE.md)生成候选。确认后的 `request.json` 与 `allowed.png` 接下文第 3 步。不要把预览的编号图当作允许写回的蒙版。

原尺寸分色与孤立亮纹确认见[第十六轮操作说明](PAINT-INSPECTION.md)。新版输出的 `paint_evidence.png` 记录判别依据。`confirm_light_mark` 只供已人工确认的单条亮纹使用。

先读当前图，选择一个问题并核对蒙版，修完重新读图。接受后才把候选图和配套读图记录交给下一轮。想重试就退回同一个修改前版本。命令都在本地运行，每步使用新目录。

## 1　原图只读分析

按[本地准备](CHARACTER.md#在本地准备)安装 Studio 依赖和五个模型。已有权重可传 `--models`。以下两条命令不会改图。

```sh
python scripts/character.py inspect examples/momo.png runs/read-0 --layers
python scripts/character.py verify-inspection examples/momo.png runs/read-0
```

| 从哪里看 | 可复用的内容 |
| --- | --- |
| `views/grid.png`、`views/numbered.png` | 网格和原尺寸编号图。图上避让重叠标签，完整编号查 `part_id.png` 和 `parts.csv` |
| `material.png`、`parts.json`、`swatches.csv` | 可见部位、区域锚点、分区颜色与原图采样位置。HEX 为代表样本，16 位源另保留原始精度 |
| `landmarks.json`、`feature_id.png` | 关节、五官和可见眼部结构。关节按角色自身左右，眼睛按画面左右。虚线表示遮挡或推断 |
| `structure.json`、`lock_id.png` | 发束轴线、分段、局部接触、前后关系和可能延续。棕色端点独立编号，不填补被遮住的像素 |
| `motif_id.png`、`views/folds.png` | 重复色块候选、长褶线和短凹槽。受力联系是推测，短凹槽不推断受力 |
| `paint.png`、`brush.json`、`layers/` | 描线、底色、阴影、高光、过渡和不确定项。可选图层按可见像素归组，不恢复隐藏图层 |
| `inverse_depth.png`、`boundaries.png` | 同图内的相对远近和发束边界证据。深度值越大越近 |
| `review.png`、`views/review.png` | 待复核原因位图和预览，多个原因可叠加。用 `inspection.json` 的 `review_bits` 解码 |

坐标原点在完成 EXIF 转正后的图像左上角。框含左、上边界，排除右、下边界。自动分析长边最多 1936 像素，再映射回原图。长边 240 至 639 像素时增加 1200 像素的辅助判读。部位分歧记为待复核。若原生眼窗不足，会交叉核对眼睑位置、开度、原图对比和放大视图的虹膜证据。

小图辅助结果在 `landmarks.json` 标为 `cross_scale_lid`，相应的 `native_eyes` 保留原生检测结果。放大视图的虹膜中心仅作定位提示，眼窗标为待复核，不据此推断瞳孔纹理、色号或反光。透明度、色号和回贴坐标都来自原尺寸图。白底抠取限于和画布边缘连通的近白区域，可能误分白色衣料。

数字图是索引，显示图在 `views/`。编号 0 表示没有该类记录。材质组 `arm` 包括躯干皮肤、手臂和手，`shoe` 包括鞋袜，`extra` 只表示独立或归属不确定的附属物。附件归属推测与深度判断单列。高光候选不能证明画师意图。即使没有待复核标记，仍需检查具体目标。

## 2　按当前图定位

```sh
python scripts/character.py inspect-point examples/momo.png runs/read-0 --point 345 250 --point 530 190
```

这条命令复用已核验的读图记录，输出颜色、坐标、网格、部位与发束编号。输入文件变化就重新分析，编号不会跨版本固定。原图、读图记录、选区和候选图都要成套使用。

下列模板只说明一个已确认的红发孤立白线目标。用实际图的查询结果替换摘要、尺寸、编号和位置。多边形画出允许修改的最大范围，`colour_seed` 指向确实要去掉的颜色。先看整体，确认这处不属于刘海、刻意挑染、描边或真实反光。请勿直接在公开示例上照抄模板。

```json
{
  "source_sha256": "<inspect-point 的 source_sha256>",
  "inspection_sha256": "<inspect-point 的 inspection_sha256>",
  "size": [900, 1500],
  "instruction": "只移除指定白线，保留其余高光",
  "regions": [{
    "id": "one-streak",
    "part_ids": [7],
    "polygons": [[[302,550],[334,550],[334,592],[302,592]]],
    "colour_seed": {"xy": [318,570], "delta_e76": 6}
  }]
}
```

```sh
python scripts/character.py inspect source.png read-0
python scripts/character.py inspect-point source.png read-0 --point 318 570
python scripts/character.py mask source.png target-1.json select-1 --inspection read-0
```

核对 `select-1/marked.png`、`allowed.png` 和 `request.json`。问题框每边外扩 25% 取上下文，遇画布边界截断。绿色标记只用于查看。只允许白色蒙版内的像素被改动。可用 `exclude` 多边形排除区域，用 `lock_ids` 进一步限定发束。使用 `--inspection` 时必须给同版图的部位编号，待复核像素默认被排除。仅当人已明确确认单条孤立亮纹，才按[单条亮纹的规则](PAINT-INSPECTION.md)指定 `confirm_light_mark`。取色只在同一部位内按固定样本的 Lab 色差和四连通性收窄范围。发束间还需直接相邻、局部走向和深度连续，且没有描线阻断。

## 3　单项修复与复核

确认选区后，当前专项支持不透明红发上的一条孤立浅色线。它先在当前发束内拟合线性 RGB 渐变。局部支撑不足时只允许有连续证据、色彩相符的紧邻分段提供额外样本。宽色块、非白色、透明边、样本不足或跨越遮挡时停止。

```sh
python scripts/character.py cycle-streak source.png read-0 select-1 round-1
```

打开 `round-1/review/before.png`、`after.png` 和 `round-1/repair/result.png`，核对 `round-1/fit.json` 及 `round-1/review/review.json`。命令不覆盖输入，也不把候选自动认定为成品。复核比较实际像素、透明度、位深、保护区和各文件摘要，重新运行整图识别。分类变化单独统计，不能当成画面被修改。`needs_visual_review` 表示仍需看图。蒙版即使没有越界也有可能选错。

接受第一次修改后，下一轮同时传入新图、新读图和上一轮复核目录。以下命令假设已按新图填好第二个目标。

```sh
python scripts/character.py inspect-point round-1/repair/result.png round-1/review/inspection --point 522 618
python scripts/character.py mask round-1/repair/result.png target-2.json select-2 --inspection round-1/review/inspection --protect round-1/review
python scripts/character.py cycle-streak round-1/repair/result.png round-1/review/inspection select-2 round-2 --protect round-1/review
```

`--protect` 传前一轮复核目录时，检查图像和证据后继承累计保护区。也可传人工指定的原尺寸二值图，白色表示禁止触碰。定位时指定的保护记录必须同样用于回贴复核。旧图、旧编号或其他轮次的保护目录不能混用。若对第一轮不满意，从 `source.png` 和 `read-0` 重新选择，保留失败记录。重试第二轮则回到第一轮已接受的版本。

## 其他修复器与验收

普通目标沿用项目的 `mask` 和 `apply`。已对齐的不透明原尺寸裁片可用 `apply --native-patch` 精确回贴，此选项需要绑定读图记录，不支持几何配准。受保护回贴使用规范化的 8 位 sRGB 输入。16 位图可读图和验证，不能通过本入口静默降位深。

```sh
python scripts/character.py apply source.png select-1 returned-crop.png custom-1
python scripts/character.py recheck source.png read-0 select-1 custom-1 review-1
```

外部白线工具可以读取 `read-0/context` 的头发否决证据。它只标出可信头发候选，不能把该目录当成完整的部位表。兼容的外部结果需要已确认的 `localization.json`、`allowed.png`、`writeback.json` 和 `result.png`，包括一致的图像、蒙版、上下文和候选摘要。`recheck` 不处理轮廓变更。分析和本项目的白线循环不依赖外部工具。

以下评分程序只在识别完成后加载抽查点。单点命中不代表整图像素正确率。五官与关节分别容许图高 1.2% 与 4% 的距离，按同类一对一匹配。发束和长褶线取最近段，中心距上限分别为图高 1.4% 与 1.6%，方向容差 30°。层序须匹配局部部位对，附着假设单列。底色和阴影取原图 3×3 邻域多数，描线与高光容许图高 0.3% 的邻近证据，并记录中心预测。缩放副本只用于同图稳定性检查。

```sh
python tests/score_inspection.py examples/momo.png runs/read-0 tests/inspection_samples/momo-checks.json runs/momo-score.json
python tests/benchmark_inspection.py examples/momo.png runs/read-0 tests/inspection_samples/momo-checks.json runs/momo-sizes.json --sizes half 400
python -B -W error -m unittest discover -s tests -p 'test_*.py'
python -B -W error tests/verify_studio.py
```
