# 由支撑、重力和惯性估计衣褶走向

[逐项读图与回贴](INSPECTION.md) · [English](#projected-fabric-directions)

**先固定原图线条和明暗预测。力学只负责在视觉留下的弱线中提出额外建议，不改主线的端点、条数和排序。**

这个工具只生成判断依据。单幅立绘没有布料的静止形状、质量、真实材料参数和时间信息。支点、加速度与受力方向都是假设。看见的明暗边、计算出的方向和最终候选分别保存。它们都不授权改图。

## 运行

用 [Studio 依赖与已核验的模型](CHARACTER.md#在本地准备)读图。已有同图的读图记录时，直接运行第二条命令即可，无需再加载识别模型。

```sh
python scripts/character.py inspect examples/momo.png runs/read
python scripts/character.py fold-directions examples/momo.png runs/read runs/folds --compare-loads
python scripts/character.py verify-folds examples/momo.png runs/read runs/folds
```

要在读图、局部回贴、重新读图的循环中复用同一组设置，可一次启用。后续 `recheck` 和 `cycle-streak` 会对新图重跑整套估计，不能沿用旧坐标和旧三角形。

```sh
python scripts/character.py inspect examples/momo.png runs/read-with-folds --mechanics --compare-loads
python scripts/character.py verify-inspection examples/momo.png runs/read-with-folds
```

结果在 `runs/read-with-folds/mechanics/`。单独运行时在指定输出目录。图像坐标向右、向下为正，加速度单位为 g。`--support-accel 0 0` 假定支点静止，`--support-accel 0.5 0` 表示支点向右加速，惯性项向左。给定加速度会应用于每块受支撑衣料。省略此参数时，逐片检查能否从轮廓提出侧向加速度假设。这里假定重力沿画面向下。镜头有旋转时，方向读数可能不可靠。

| 文件 | 读法 |
| --- | --- |
| `supports.png` | 深色圆点是约束位置，橙点为弯折挤压，紫红点为手部牵拉。短线表示受力下可能的褶脊方向。空白可能表示缺少布片、支撑或稳定方向 |
| `primary.json`、`directions.png` | 先于载荷计算完成。灰色是通过原尺寸归属检查的已有线段，紫色是从明暗预测的主线。数据另列未达主线要求的弱线 |
| `suggestions.png` | 单独显示有力学支持的弱线。没有合适建议时保留空白标注层，不能据此否定已有线条 |
| `folds.json` | 每片衣料的支撑来源、稳定单元数、相对平衡残差、假设加速度与有效载荷。主线为 `base` 和 `visual`，按原顺序保留。另从 `trials.selected.suggestions` 读取指向 `weak` 的编号，编号从 1 开始。`visual_vetoes` 记录被视觉排除的弱线。候选段数不代表真实褶皱数量 |
| `field.npz` | `vertices` 是各三角形三个原图顶点，`panel_id` 为衣片编号。`axis2` 是双角表示，`quality` 和 `spread_deg` 是稳定性指标。`strain_min/max` 是虚拟载荷产生的主应变，不能解释成真实布料的测量结果 |

## 使用的力学近似

1. 保留可见衣料的完整网格单元。跨越不同部位、透明空隙、识别出的重复纹样或低透明度的单元剔除。按四连通性分片，将方格交替剖成线性三角形。取肩、腕、腰部收窄、腰带接触、袖口收窄和上缘接缝作为候选约束。接触不足时留空。
2. 在支点平移的参考系里，有效重力为 $g_{eff}=(0,1)-a_s$。这是 [Princeton 加速悬摆示例](https://kirkmcd.princeton.edu/examples/pendulum_acc.pdf) 中平移参考系的惯性项。外力按三角形面积均分给三个顶点。给定支点向下加速 1 g 且没有其他力时，中心载荷为零。恒定速度本身不产生惯性项。
3. 单图自动模式取垂挂衣片的横截面中心，比较其稳健斜率和支撑到下摆的倾角。两者方向一致且衣片未被抓握或挤压时，比较水平加速度 0、±0.25、±0.5 和 ±0.85 g。评分为轮廓倾角与有效载荷倾角的绝对弧度差，加上 $0.13|a_x|$ 作为抑制过大假设的经验项。改善不足 0.10 时保留静止假设。静态裁片、风或姿态都可能造成相似倾角，不能从这里反推出真实运动。
4. 肩、肘、腕均有直接投影时，用 $c=1-\|S-W\|/(\|S-E\|+\|E-W\|)$ 估计相对缩短量。沿内弯两侧布料节点施加一对等大反向拉近力，相对大小取 $\min(0.65,1.35c)$。前臂延伸方向、手部与布料接触和外侧位置都满足条件时，再施加相对大小 0.36 的牵拉。两者都是按该片总重归一化的经验项，透视缩短可能导致误判。
5. 按小变形平面应力求 $Ku=f$，$K=\sum_e A_e B_e^T D B_e$，其中 $B_e$ 是常应变三角形的位移梯度矩阵。各向同性材料采用 $D=E/(1-\nu^2)\begin{bmatrix}1&\nu&0\\\nu&1&0\\0&0&(1-\nu)/2\end{bmatrix}$。泊松比设为 0.30，弹性模量和厚度取 1。顶点坐标按图像长边归一化，合力再统一乘 0.01。单位只服务于方向估计。没有足够独立约束、方程奇异或自由节点相对残差超过 $10^{-6}$ 时不给方向。
6. 计算 $\varepsilon=(\nabla u+\nabla u^T)/2$。主压缩来自最小特征值对应的轴，褶脊候选与它垂直。这个方向关系参考 [Gillette 等人的布料褶皱研究](https://diglib.eg.org/items/b49d82b6-969d-4928-9f0c-77822f573bd3)。文献处理动态三维网格，此处只做投影到图像平面的准静态试验。旋转重力方向 ±15°、改变局部载荷 ±50%，非零加速度另做 ±35% 扰动。没有压缩、接近各向同性、方向偏转超过 30° 或稳定性指标不超过 0.2 的单元不参与融合。
7. 先从 Lab 明度梯度的局部结构张量取切线，并据同布片两侧的色差、深度、边缘连续性和对比筛选线段。按原图索引复查整条线，冻结主线。另用较低的视觉门槛提取已有明暗起伏但支持较弱的残余线段。原有描线、主线邻域、遮挡边、部位不明和重复纹理可否决补充建议。
8. 用 $v=(\cos 2\theta,\sin 2\theta)$ 表示无首尾的方向，避免 0° 和 180° 被平均成 90°。只在弱线的 11 个采样位置中至少 7 个获得稳定力学支持时核对方向。轴向夹角的中位数须不超过 22.5°，第 90 百分位须不超过 35°。通过后只记录已有弱线的编号和支持证据。绝不按力学结果新画线、改变视觉线角度或重排候选。复核时完全不传载荷，重新计算原图视觉记录并逐条比对。

## 可复核的比较

```sh
python tests/score_folds.py examples/momo.png runs/read runs/folds tests/inspection_samples/momo-checks.json tests/inspection_samples/momo-axes.json runs/fold-score.json
python tests/benchmark_inspection.py examples/momo.png runs/read-with-folds tests/inspection_samples/momo-checks.json runs/sizes.json --fold-probes tests/inspection_samples/momo-axes.json
```

先做推断，后读抽查点。按距离选最近段，再检查轴向误差是否在 30° 内。旧组半径为图高 1.6%，新组为 1.2%。对照点距任何候选不超过图高 0.6% 就计为触发，越少越好。分别记录 `original`、`screened`、`primary` 和 `with_suggestions`。最后一项仅在检查半径内找不到任何主线时允许查看补充建议。主线方向即使有偏差，也不能挑一条更合预期的弱线顶替。若加速度改变了主线端点、序号或主线图，直接视为实现错误。该评价只衡量可见方向，不能证明物理载荷正确。

## Projected fabric directions

The first three commands analyse an existing inventory and verify the output. The optional `--mechanics` flag stores it under the inventory and carries the settings through post-edit rechecks. `--compare-loads` adds left and right trials. `--support-accel AX AY` specifies the acceleration of a translating support frame in units of g, positive right and down. Omit it for a conservative outline hypothesis, or use `0 0` for a stationary support.

This is a virtual two-dimensional plane-stress experiment, not a reconstruction of true fabric properties. It solves a constrained triangular membrane under effective gravity, elbow compression and possible hand traction. Instability, missing supports or lack of compression cause abstention. The visual pass freezes the existing lines and tonal predictions in `primary.json` and `directions.png` before solving any loads. Mechanics can only reference existing weak visual IDs in `trials.selected.suggestions`. Their review overlay is `suggestions.png`. It cannot move a line or reorder candidates. The evaluator checks the closest primary segment first and consults suggestions only in an uncovered neighbourhood. Results never authorize edits.
