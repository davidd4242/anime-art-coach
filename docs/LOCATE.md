# 第十七轮 · 读图自查和指令定位

[自动读图](INSPECTION.md) · [原尺寸分色](PAINT-INSPECTION.md) · [English](#review-and-localize)

分析前后交叠时，可以先构建[可见图层](VISIBLE-LAYERS.md)，在定位和确认时传入同一 `--layer-map`。只处理交界的一侧时，在定位时另给 `--bank` 和明确的交界编号与方向。

先保存原稿，按[本机准备说明](CHARACTER.md)安装 Studio 依赖和模型。以下命令在项目根目录执行，每个输出目录只使用一次。自动读图和自查都不需要手工标注。定位时只提供本次要处理的目标。

## 先查部位、笔触和遮挡

```sh
python scripts/character.py inspect examples/momo.png runs/read --layers --mechanics
python scripts/character.py review-reading examples/momo.png runs/read runs/audit --point 478 262
python scripts/character.py review-lights examples/momo.png runs/read runs/audit runs/light-check
python scripts/character.py locate examples/momo.png runs/read runs/left --audit runs/audit --text "标出画面左眼的反光，保留描线"
```

原生像素决定颜色和透明度。另一次读取使用线性光、预乘透明度和面积缩小的半尺寸图。若模型内部缩放后两次结构分析的长边之比仍超过 0.8，会在约 60% 的分析长边再核对一次结构。各次输入尺寸和摘要写入 `review.json` 的 `secondary`。可通过 `--half-inspection` 指向同算法、同权重、同缩小方法生成的半尺寸记录。图像摘要不符即停止。

| 文件 | 怎样读 |
|---|---|
| `overview.png` | 蓝色为部位优先复核，橙色为分色优先复核，紫色为两者重叠，深红色为疑似异色笔触 |
| `priority.png` | 原尺寸位图。1 是部位，2 是分色，3 是两者。无提示也可能有错 |
| `owner_alert.png`、`paint_alert.png` | 所有强弱证据的位图。按 `review.json` 的 `owner_bits` 和 `paint_bits` 解码。弱线索单列，不都计为优先复核 |
| `contrast_alert.png` | 另看像素两侧的明暗峰谷和同一色面的相对明度。按 `contrast_bits` 解码，不回改原图的分类 |
| `decision.png`、`intent_reason.png` | 0 背景、1 倾向保留、2 证据不足、3 疑似异常。原因按 `intent_reasons` 解码 |
| `stroke_id.png`、`strokes.json` | 四连通亮纹的原尺寸编号、粗细变化、同组笔触、相邻色差及发束连续性 |
| `structure_review.json` | 分开比对原图与小图上的五官、关节、发束走向、局部前后关系与衣褶边缘。对照基于位置和材质，各图编号独立 |

单色、细长、较亮都可能是刻意用笔。检查眼内结构和图案、相邻成组亮纹、两侧颜色、收尖、发束分界和遮挡。沿笔触长轴拟合渐变，检查两端是否突然截断。独立找到的浅色细条即使补齐了原来漏掉的像素，也不能直接扩大可写范围。腿部的皮肤与鞋袜判读会参考同一人脸部和手臂的受光色，只有关节有直接投影时才检查相应的小腿范围。证据不足时保留原样。

即使两次读图相同，也无法从一张合成图证明绘制意图。结构复核中的 `fold_edges` 只反映两次读到的原始衣褶边缘，衣褶主线另按[视觉主线](FOLDS.md)检验。力学只给补充建议。`suggested_contacts` 单列原有层序未定时的局部推测，参考同一对部位附近的轮廓和附着关系。原有的未知、冲突和已观察到的顺序都不会被覆盖。

## 独立核对有色区域里的亮纹

当头发、鞋袜或衣服上有不明的浅线时，用 `review-lights` 补查。它从原稿实际颜色寻找四周封闭的细长笔触。在外沿像素上拟合线性 RGB 平面，用 Lab 色差测量内部像素偏离周围色面的程度。再沿两端追踪是否仍有浅色笔触延续，核对收尖、相邻同组笔触、材质和透明度。

- `profiles.json` 给出位置、两端延续比例、色差、外沿拟合残差、主判断和独立证据。它可以在缺少可靠发束编号时报告颜色异常，不能据此合并发束。
- `alert_id.png` 为原尺寸光学提示编号。非零值对应 `profiles.json` 里的 `id`。`optical.json` 绑定同一原稿、读图、自查记录与本次输出。
- 看到 `abrupt_light_trace` 时对照原稿和 `previous_decision`。真实单笔反光也可能有硬切边。提示区域不能直接交给修复程序，也不能把原本不可靠的部位编号变成可写区域。明确目标以后再用 `locate` 核对选区。

## 给出一个目标

```sh
python scripts/character.py locate examples/momo.png runs/read runs/iris --text "画面右眼的虹膜"
python scripts/character.py locate examples/momo.png runs/read runs/circle --text "画面左眼的反光" --circle 478 262 30
python scripts/character.py locate examples/momo.png runs/read runs/view --text "画面左眼" --viewport 400 200 600 400 --screen-size 400 400 --ellipse 156 124 72 68
```

- `--text` 支持单目标的常见简繁中文表达。说明“画面左边”或“角色左腿”。后者需对应关节有可靠投影。只写“左边”会要求澄清。支持眼睛、眼白、眼角、虹膜、瞳孔、眉、鼻、嘴、发束、手臂、腿、鞋袜、衣料、饰物等类别。小物件的细分词通常只能缩到候选材质。它不能理解任意长对话。
- 把保留项写在单独的分句，如“保留高光和发饰”。有条件、否定、多对象或跨轮指代时核对 `instruction` 和 `issues`。遇到复杂描述请分成独立步骤。没有严格匹配到物件时不要用第一个候选代替。
- `--shot detail.png` 可输入单个缩放或有压缩的局部截图。匹配会比较相隔较远的第二候选、局部线条与颜色，避免只靠大面积单色背景确定位置。支持平移和等比缩放。镜像、显著旋转、拼图、遮挡、无纹理或重复花纹可能无法定位。
- 彩色手绘圈用 `--shot circled.png --marked`。按原稿与截图的残差检查圈迹。圈只限定搜索范围。只看到部分弧线时仅出预览。手机界面遮住内容时可指定 `--window 左 上 右 下` 选取截图里的绘图区。
- `--point X Y` 是原稿像素。`--grid B2.a4` 是原稿网格。两者与其他提示取交集。色斑需要明确给出材质和原生取色点，沿同一可见部位的四连通近色收窄。取色始终比较种子色，头发还要求是同一可见发束。它不会把同色整片直接认定为瑕疵。
- `--circle X Y R` 或 `--ellipse X Y RX RY` 默认用原图坐标。有截图时用完整截图坐标。有已知视口时用 `--viewport 左 上 右 下 --screen-size 宽 高` 将显示坐标换算到原稿。框为左上含、右下不含，所有原点在左上角。
- `--protect` 传原尺寸黑白保护图，或上一轮已接受的复核目录。白色区域禁止触碰。给出 `--audit` 时同时读取完整的尺度与结构自查。省略它只计算原尺寸的局部提示。

## 先看候选，再确认选区

先打开 `location.json`，核对目标、保留项、方向、状态和坐标。查看 `preview.png` 的候选编号，再看 `C01.png` 等裁片。绿色仅标明候选范围，四边各留 25% 上下文并截到画布内。`scope.png` 是搜索范围，`candidate_id.png` 是原尺寸候选编号。两者都不能直接用于回贴。默认最多显示 6 个候选。

| 状态 | 操作 |
|---|---|
| `needs_choice` / `needs_confirmation` | 比较候选与原稿，核对唯一目标。查询类指令不能转成修复请求 |
| `needs_clarification` / `orientation_unverified` | 先确认条件、方向、遮挡或完整圈迹 |
| `no_match` / `multiple_matches` / `insufficient_detail` | 用能看见相邻饰物或发束的更大截图 |
| `unverified_ring` / `multiple_rings` | 只保留一个清楚的彩色圈，或提供坐标 |
| 其他未命中 | 核对可见部位、取色点、保护区与原生坐标，不扩大许可范围 |

对实际修复请求，确认所选编号后才调用 `confirm-location 原图 读图目录 定位目录 新选区目录 --candidate C01`。如定位传了 `--shot`、`--audit`、`--protect`，确认时也要传相同输入。命令重放定位并逐像素核对编号图和选区。仅对逐条看过并确认的疑似红发孤立白线，可另加 `--confirm-light-mark`。真实高光、部分选中、遮挡冲突、仅靠独立检查发现的亮色块及其他复核位不会因此放行。

确认仅导出 `request.json`、`allowed.png` 和局部裁片。再核对选区是否确实符合要求。后续见[逐项修复与回退](INSPECTION.md)。建议先用一个目标走通，接受候选成图后再传新记录与累计保护区。工具不会自动选定候选或覆盖原图。

## 复算误报与漏报

```sh
python tests/score_reading_review.py examples/momo.png runs/read runs/audit tests/inspection_samples/momo-checks.json tests/paint_samples/momo.json runs/score.json
```

评分表只由检测后的评分程序读取。部位和原尺寸分色分别以错点为正例，给出错点提示率、正确点误报率、提示精确率和未提示区域的错误率。分母为空时结果为 `null`。另报保护判定和分类同时正确的数量，不能把“全部保留”当成理解画师意图。`supplemental_order` 分别记录额外推测命中和判反的数量，不并入主成绩。

## Review and localize

Follow the examples above from the repository root with the Studio dependencies. The text parser supports a limited set of Chinese expressions for a single visible target. Use `review-reading` for a second opinion, then `locate` for a preview. The review separates ownership errors, paint errors, inferred anatomy and disputed brush marks. Two scales can agree and still be wrong.

Use `review-lights` for a separate check of abrupt pale strokes on a coloured surface. Its labels and fit residuals are evidence only and cannot authorize a repair.

Screenshots may be translated or uniformly resized. Use `--marked` for one coloured hand-drawn loop. Explicit points are native pixels. Circles and ellipses use the supplied screenshot or viewport coordinates when present. All spatial cues intersect. A repeated motif, clipped annotation or conditional instruction requires review.

Once the person has identified a candidate, replay it with `confirm-location` and the same inputs. This creates a constrained selection only. Keep all source versions and verify the selection before any writeback. See [the inspection guide](INSPECTION.en.md) for the supervised repair cycle.
