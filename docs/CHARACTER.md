# 角色保护、画法迁移与线稿整理

简体中文 · [English](CHARACTER.en.md)

`scripts/character.py` 是离线命令行工具。准备阶段只读取角色原稿和风格参考原稿，输出可检查的指导图。生成环节可交给支持多张参考图的图像模型。下列命令不调用在线生图服务。每个步骤使用新目录。

## 在本地准备

按[自动分析指南](AUTOPAINT.md)安装 Python 3.11、Studio 依赖、插画分区、姿态、深度、人脸和眼部模型。首次准备模型需要联网，源码包不含权重。

```sh
python -m pip install -r requirements-studio.txt
python scripts/studio_models.py
uv run --script tools/prepare_eye_models.py
python scripts/illustration_models.py
python scripts/character.py --help
```

## 两张图的分工

单独绘制角色时运行 `protect`。原生色号、位置、肢体、眼部结构、饰品、阴影边缘均作为比对依据。生成后用 `check` 重新检测，给出提示和保护区。颜色与阴影的自动复核均开启。色差提示只要求核对，不授权自动重画。

```sh
python scripts/character.py protect subject.png run/keep
python scripts/character.py colors run/keep '#FFFFFF' run/white.csv
python scripts/character.py check run/keep drawn.png run/keep-check
```

色号索引保留所有非零透明度像素的 RGB、横纵坐标和透明度。查询时换成 `character/colors.csv.gz` 中实际存在的色号。预览色卡只显示代表色。眼睛与眉毛的分切见 `character/eye-parts.png`，身体的原始和变形裁片见 `character/proportions.png`，定位图见 `character/atlas.png`。

仅在用户要求迁移画法时运行下面这组。角色提供发色、瞳色、服饰、纹样和遮挡关系。风格图提供比例、笔触、同类材质明暗、局部饱和度、折面与高光画法。精确色号及旧阴影形状的限制都关闭。换发色、换服装属于额外的设计要求。

```sh
python scripts/character.py read-style reference.png run/study
python scripts/character.py transfer subject.png run/base --style reference.png
python scripts/character.py verify run/base
python scripts/character.py restyle run/base subject.png reference.png run/guide
```

将 `run/guide/generation.json` 的 `references` 按顺序交给图像模型。第一张是角色，后面是彩色画法参考。用 `brief` 说明画法，补充已确认的角色细节。检查分区后再交付参考图。黑白结构图 `line-guide.png` 只用于检查。可用 `--tone-strength 0` 在指导图上关闭明暗及饱和度调整。

几何计算记录在 `character/inverse_map.npz`。眼距、眼角、上下眼睑、眉、鼻口和肢体比例在坐标场中合并，原稿纹理只进行一次几何采样。重调比例时重新读取原稿。换一张生成图充当原稿会被摘要校验拒绝。

```sh
python scripts/character.py refit run/base subject.png reference.png run/fit --strength 0.9
python scripts/character.py replay subject.png run/fit
```

`refit` 是独立的几何试验。要让调整进入生成包，用相同参数重新运行 `transfer` 和 `restyle`。关键点不完整时请检查 `geometry.json` 的回退记录。

## 怎样检查画法

- `reading.json` 按前发、后发、脸、四肢、浅色布面、垂落布面及装饰分别记录。读取左、右腿时按画面方向。膝踝附近还需验证肢体走向，避免把长布条归作鞋子。
- `surfaces.png` 和 `roles.png` 使用编号，名称在 `surface_names` 和 `role_names`。它们按分析分辨率存储。取色与横截面追溯到原图像素，舍弃低透明度样本。输入按 sRGB 解读。角色固有色、物体遮挡和材质由单张合成图估计，不能从中找回画师的真实图层。
- 区域的 L*、C*、HSV 饱和度按第 10、50、90 百分位排列。S 用百分数，比较 S 的差值用百分点。浓淡同时看 L* 和 C*，避免把暗部因亮度下降产生的 S 上升当成提纯色。角色色系核对使用的是色相角和着色覆盖率。
- 定位彩色发光笔触时，沿面部坐标系寻找相邻发束的成组标记。孤立发夹、单根线或白色刘海不能证明画师有此习惯。低支持区域标记为待定。
- `profiles.npz` 记录横截面位置、线宽、过渡宽度和反差。线宽以暗线两侧较暗一侧的半深位置估算，阴影边宽取 10% 到 90% 的过渡。统计按四分位数报告。阈值 3 和 7 对应长边统一到 1936 像素后的宽度。接近采样极限的线宽不作目标。相邻截面相关，样本数不等于独立笔画数。
- 肤色只在受光条件相似的区域间比较。前腿与后腿的投影面积随姿态和衣摆改变。来源中缺少对应的布料时，保留角色原设计，不套全图直方图。

## 生成后依次检查

角色校色和赛璐珞平涂可直接使用[色彩流程](CALIBRATION.md)。若只需要局部改色或内部描线，沿用下面的分步检查。比例图作为空间参考，重绘时按体块与重心重新刻画面颊、下巴、大腿和脚部轮廓。

下例假定图像模型输出 `drawn.png`。最后一步适合有透明背景的独立立绘。

```sh
python scripts/character.py check run/base drawn.png run/check --brief run/guide
python scripts/character.py repair drawn.png run/candidates
python tests/verify_studio.py --run drawn.png run/candidates/pass-1
python scripts/character.py balance drawn.png run/guide run/check run/colour --studio run/candidates/pass-1
python scripts/character.py ink run/colour/result.png run/pen --guard run/colour
python scripts/character.py smooth run/pen/result.png run/edge --guard run/pen --method compare
python scripts/character.py check run/base run/edge/result.png run/final --brief run/guide
```

`check` 标记定位、遗失、纹理不足和颜色家族变化，`appearance/reading.json` 与 `paint-comparison.json` 比较同类亮面、浅褶、深褶和亮彩。定位误差需查看 `locations.png` 和 `matches.json`。未检出异色不表示所有像素都正确。

`balance` 仅适用于明确迁移画法的任务。它在已存在的亮面和成组发光笔触上校色，将第十一轮候选与保护区取交检查，整块跳过冲突的补笔和仅有明暗变化的膝部候选。可用 `--study` 指向同一参考原图的重新测量结果。角色色系明显改变时先核对图像来源和角色设计。

`ink` 沿暗线提取连续段，在交叉点停笔，拟合三次贝塞尔，按曲线法线调整窄带像素的覆盖。支持轨迹见 `ink.svg`。只保留高频起伏下降且反差保留的调整。`smooth` 比较透明外轮廓的贝塞尔和傅里叶结果。半透明阈值、受保护像素和细线都纳入检查。没有改善时保留原轮廓。两个步骤用不同单位，不能混成一个质量百分比。

## 视觉复核与分层

本地识别器负责基础分区、姿态、深度和眼部。复杂配饰及遮挡可由视觉模型或画师用 JSON 补充。工具检查哈希、坐标和图层顺序。命令本身不附带通用视觉大模型。

- `transfer` 与 `protect` 可加 `--vision details.json` 及 `--scene scene.json`。详情包含 `source_sha256`、分析尺寸 `size` 和 `regions`。每项使用唯一的 `id`、`owner`、`description`、`relation`、`material`、`feature_class` 与多边形数组 `polygons`。另可传 `rigid` 中的中心与半径，保护金属扣等局部比例。
- 层序文件使用相同来源信息，`regions` 保存可见范围，`relations` 中的 `front` 覆盖 `back`。可加四个贝塞尔控制点 `curve` 和宽度 `width`。交错时拆成不同可见段。用 `layers subject.png scene.json run/layers` 导出 OpenRaster。猜测层默认关闭，不能当作已恢复的背面。准备包含层序时，可在 `restyle` 追加一个或多个 `--reserve 图层ID`。
- `review drawn.png run/check verdict.json run/confirmed` 接收同一张生成图的哈希、原生尺寸和 `regions`，每项含 `id`、左上右下坐标 `box` 及 `state`。可用 `present`、`interpreted`、`uncertain` 或 `missing`。用 `balance --guard run/confirmed` 引用复核结果。仅在飘带框误罩皮肤时填写 `exposed_arm`，每项用 `through` 指向已检查的薄纱，`polygon` 指定露肤区域。程序还会验证部位、亮面和透明度。
- `mask` 支持用 `--layers` 限制可见表面，按可用边界向四周各扩 25% 提供上下文。图像模型另行生成局部候选，`apply` 只在蒙版内回贴。`restore` 从角色原稿对指定四边形取样，局部恢复细节时不重采样生成画布。

测试命令为 `python -W error -m unittest discover -s tests -p 'test_*.py'` 和 `python -W error tests/verify_studio.py`。示例模板和异常输入见 `tests/test_character_kit.py` 与 `tests/test_paint_reading.py`。
