# 读图与指定修复的验收办法

**第 24 轮优先验收[色斑、串色和阴影污染的识别与修复](REPAIR-ACCEPTANCE.md)。** 三类分别报告自动识别、给定位置后修复和从识别到成品的结果。优先检查真实漏修和误改，保留画师意图、自查及跨画风遮挡的回归记录。

每轮先登记输入与版本、开发组和留出组，再封存检查位置。评分程序可以读取这些位置，自动识别只读取原图。按作品和角色归组。同图换姿、转存、裁剪、缩放或生成多个版本都须说明来源关系。使用过的留出样本后续只做回归。

## 两项常规检查

**画师意图与保留项。** 测试时先分别列出应保留、已知异常和证据不足的样本。对准画师明确标注的笔触、用户确认的目标和人为注入的已知图形，分别给出判断依据。常规反例包含白色刘海、挑染、成组单色高光、眼内反光、金属边、暖色明暗交界、衣褶线、透明边与前后交叠的发束。按例报告保护、疑似异常、未定和实际误改。对争议位置保留不同解释。判断为保留但部位或分色错误的点单列。分层工程的原始笔触、剪贴范围和合成后实际可见像素也要分开。

**算法自查。** 先对整图输出部位和分色的复核位图，再揭晓答案。另列前后次序、发束、关节、五官和衣褶方向的尺度分歧。以判错为正例，使用相同位置比较早期提示、尺度变化、全部线索和优先提示。至少给出以下四个原数。

| 原稿判读与程序结论 | 有优先提示 | 没有优先提示 |
|---|---|---|
| 不同 | 识别错且提示 | 识别错但漏报 |
| 相同 | 正确点被误报 | 正确且未提示 |

错点覆盖率用所有错点作分母，正确点误报率用所有正确点作分母，提示精确率用全部提示点作分母。还需统计未提示点中有多少错误。分母为空时记空值，样本不足时列原数。不能只通过增加提示面积判断改进。

## 顺序和边界

1. **自动读图。** 核对可见部位、五官、关节、发束轴向、局部遮挡、底色、阴影、高光、描线和衣褶方向。附着推测与可见遮挡证据、推测关节与直接投影分开。衣褶以视觉主线为准，重力和惯性不能改写主线。
2. **理解与定位。** 同一目标用文字、缩放截图、手绘圈和坐标视口重复核对。分开统计首选覆盖、候选覆盖、截图框交并比、实际选区交并比。错图、重复配饰、条件语句、圈未闭合和方向不明时检查能否安全停止。用[实际命令](LOCATE.md)重放选取，不用正确答案生成候选。
3. **指定修复。** 给定已确认目标，原问题框每边多取 25% 上下文，边界处按原图裁断。报告实际变化、漏改、区域外和保护区变化、透明度变化、回退和第二次读图。已知测试副本可比较干净真值，真实委托仍需看图判断。用户指定前不覆盖任何原稿。
4. **独立验收。** 识别与人指定修复各自记录结果。保留上一版、失败样本和可复现步骤，后续调参要另换未参与调参的作品。两项都有验收依据后再切换到自主绘制、迁移和自主纠错。

## Evaluation

Freeze the inspection inputs and the scoring questions separately. Group crops and alternate versions by their original work. Report intended marks, known defects and uncertain cases separately. Count detected errors, missed errors, correct samples that trigger alerts, and correct samples without alerts. Measure native centre labels independently of neighbourhood tests. A candidate, a successful match, and an acceptable repair are three different results. Keep a separate record of every write outside the requested region or inside a protected detail.
