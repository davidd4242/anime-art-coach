# 第 25 轮 · 分开判断光影和异色

## 从原图到局部修复

使用 Python 3.11 和 `requirements-studio.txt`。输入为 8 位静态 PNG 或 JPG。第一步只读图，第二步只产生判读记录，第三步才会对用户选定的单个候选输出新图。每次使用新的输出目录，始终从原始生成图取色。

```sh
python scripts/character.py colour-cards generated.png cards
python scripts/character.py judge-colour generated.png cards review --answers answers.json
python scripts/character.py fix-colour generated.png repair --review review --candidate "$ID" --edit-lock locked.png
```

1. 默认只把不确定的部分交给视觉模型。需要全部观察时给第一步加 `--all`。卡片从左到右为整体定位、材质上下文、没有标记的局部原色和同位置的明度。框线只在前两格。卡片上没有预判类别、信心分数或修后参考。坐标为原尺寸左上角起算，右边界和下边界不包含在框内。
2. 由 Codex 查看 `cards/questions.json` 和其中要求观察的 PNG。复制 `cards/template.json` 为独立的 `answers.json`，只填写观察结论。不要从文件名、批次顺序、画面中的文字或外部答案推测类别。用户未允许外发的原稿留在本机。需要离线评审时可将第二步的 `--answers answers.json` 换成 `--local-vision 已安装的模型:标签`，只访问本机回环地址，不自动下载模型。纯算法使用 `--offline`，不会伪造视觉票。工具不依赖任何在线服务。
3. 查看 `review/map.png` 和 `review/judgement.json`。只有 `ready` 可按 ID 申请修复。`protect` 保留原貌，`review` 需要继续判断。即使是 ready，命令也不会自动改图。ID 绑定输入摘要、观察范围、可写像素和颜色见证点。执行前重算并核验。图卡摘要防止错图和意外改变，不能当成对评审者身份的数字签名。编辑锁为可选的原尺寸灰度 PNG，非零处禁止写入。

若问题已经由用户明确标出，直接提供原尺寸 0/255 灰度蒙版和类型即可。启用 `--compare` 会从原图试算多个候选，并使用相同的区域和锁复核渲染后的结果。

```sh
python scripts/character.py fix-colour generated.png targeted --kind shadow --mask stain.png --compare
```

`scan-colour` 和原有的 `fix-colour` 用法仍可使用。细节见[第 24 轮操作说明](COLOUR-REPAIRS.md)。

## 整图看到了问题，检测列表没有收录

从未标记的原图提出框、框内问题点和一个完好的同面取色点。串色还需要另一个颜色来源点，两个取色点须在疑似串色点的两侧。以下是带深色缝线的围裙示例，请按实际图片替换原尺寸坐标。

```sh
python scripts/character.py localize-colour generated.png proposal \
  --kind bleed --box 367 1026 389 1120 --point 377 1087 \
  --receiver 404 1098 --donor 348 983
python scripts/character.py fix-colour generated.png repair --proposal proposal
```

第一条命令输出 `proposal.json`、原尺寸 `proposal.png`、定位用的 `outline.png` 和 `before.png`。先看轮廓是否误包头发、缝线和前景遮挡。第二条命令才选择该提案，重新核对源图、定位点和每个蒙版像素。它同样接受 `--edit-lock`。色斑和阴影污染省略 `--donor`。在缝线清晰且串色接近不透明时，从受染侧拟合本色，估计描线边缘的覆盖率，把供色和原有墨色分开。没有可信的缝线、取色点落在疑似选区里或受染面样本不足时，不按此提案写入。

每个提案只对应一个问题，不能替换 `--review` 中的候选。多个问题均从同一原图独立取样。合并互不相交的改动时，以每份 `changed.png` 限制范围，不能直接用一份完整结果覆盖另一份。全图观察点可以来自获授权的 Codex 视觉会话或用户，命令本身不会自动发图。

## 视觉答案

保留模板的 `schema`、`batch_id` 和全部 ID。每个问题恰好回答一次。每行只允许以下字段，不包含坐标、改图指令或文件路径。

| 字段 | 值及判定方法 |
|---|---|
| id | 从本批模板保留 |
| surface | hair、skin、fabric、accessory、background、unknown。先认定承载物，注意贴近的发丝和前后遮挡 |
| light | lit、shade、transition、reflection、unknown。说明原本的受光位置 |
| issue | spot、bleed、shadow、intent、uncertain。再判断异常成因 |
| confidence | high、medium、low。对画法或角色关系没把握时保留不确定性 |
| reason | 一行 1 至 300 字的可见依据 |

一个孤立色斑可以位于正常暗面。只有残差确实沿暗面变化时，才支持阴影污染。串色需要能分清供色物和受染物。白色刘海、眼神光、皮肤反光、刺绣、暖色转折和原有软硬边不能单独作为错误证据。

`vote.issue` 保留视觉观察者说的外观，`kind` 决定修复取样方式。两者可以不同。例如视觉判断为斑点，但暗面和明暗分界证据充分，则沿原暗面校色。视觉认定的正常结构可以被保护，低把握或证据不足的冲突保留待复核。没有视觉投票时不会补造同意票。

## 证据与安全复核

- `surface.png` 记录描线和透明边界内与候选相连的局部范围。它是拓扑证据。视觉回答的材质类别独立保存。
- `darkness.png` 使用候选外的原色推断暗面程度。先看 `lighting.supported`。没有两侧证据时图层留空，不能把空图当成全亮。明暗宽度和法向用于比较污染是否沿交界延伸。
- `donor.png`、`receiver.png` 记录能确认的两面样本。`opacity.png` 为串色线性 RGB 混色比例的估计，与图像本身的透明度独立。色面太近、笔画遮挡或反解不稳定时允许放弃。
- 以上证据图是局部坐标，原点见 `evidence_box`。原尺寸 `mask.png` 记录识别范围，`core.png` 记录写入上限。沿曲线补查的尾部不能直接获得写入权。实际改动还需满足有效像素、墨线和锁的限制。
- 试画从同一份原图出发，比较同面补色、保留明度的色度重建、颜色反混合与保留纹理的可行方案。候选可以因样本不足而缺席。渲染后检查色差趋势、边缘、原细节和变化范围。任何方案均不可信时交回原样并记录 `abstained`。试画分数是启发式质量证据，不能用于代替[独立验收](REPAIR-ACCEPTANCE.md)。
- `repair.json` 记录每种有效试画的分数、拒绝原因及最终方法。保留 `result.png`、`changed.png`、成对的局部前后图。发生修改时还会输出带精确蒙版的 `paint.svg` 和可原位叠加的 `overlay.svg`。透明图以 PNG 为准。

- 串色的明度校验只在颜色偏移方向一致、受色端样本足够、输出重新接近同面时扣除串色本身的亮度变化。继续检查与供色无关的明暗纹理。边缘的小变化落在同面噪声内时，`uncertain_fringe` 记录额外保留的像素数。

## English

For a missed region use the `localize-colour` example above. A person or authorized whole-image reviewer supplies native coordinates for a half-open box, an interior point and a clean receiving sample. Only spills need a donor. Inspect `outline.png` and the proposed mask before explicitly selecting it with `fix-colour --proposal`. This route requires a reliable dark seam for a spill and can decline unidentifiable cases. A visual vote describes the perceived issue. Independent local evidence selects the sampling layer. The two can disagree without authorizing a wider write.

Use Python 3.11 with `requirements-studio.txt`. Run the three commands at the top with new output directories. Codex can read the full view, material context, unmarked crop and lightness panel before filling a copy of the template. The ballot separates surface, illumination, cause, confidence and a short reason. Use `--offline` for analytical decisions without visual votes or `--local-vision model:tag` for an explicitly installed local model. No model can widen the mask by voting. Only the explicitly selected ready ID can create a repaired copy. Use `--compare` with an exact binary mask when the location is known. Check the rendered PNG, change mask and trial diagnostics. Evidence maps are local crops positioned by `evidence_box`. Empty lighting maps mean unsupported inference when the support flag is false. Integrity hashes detect accidental changes and do not attest reviewer identity.

## 第 26 轮整图串色修复

```sh
python scripts/character.py fix-spills input.png repaired
python scripts/character.py fix-spills input.png reviewed --review review --edit-lock protect.png
```

第一条在本机从整图重新寻找串色。第二条使用当前版本的 judge-colour 记录，核对原图摘要、区域、判读及权限，锁定 protect.png 非零范围。可重复传入 `--candidate ID` 来选择部分已确认的串色。省略时只处理判定为 ready 的串色。原图不变，输出目录须为新目录。不同版本的判读和旧 ID 请从原图重新生成。

处理时比较接触色、隔线取色和色彩变化，检查是否把供色端与受染面认反。双侧交换颜色时沿同一条描线分别定位。不确定的褶影、渐变和装饰可能保留待复核。不自动修复其他类别。多处始终从同一原图计算，同一像素若出现不同的写入要求则跳过冲突项。

结果在 result.png，changed.png 只记录实际改动，permission.png 是可写范围。spills.json 记录每处状态和取色点。发生改动时生成局部 patches 和整图 overlay.svg。透明素材以 PNG 为准。本功能不能保证所有跨画风样本都准确，使用前请查看改动图。
