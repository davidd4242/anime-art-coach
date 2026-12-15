# 第十九轮 · 材质与部件归属

[可见图层](VISIBLE-LAYERS.md) · [指令定位](LOCATE.md) · [English](#visible-ownership)

同一块褶布可以属于头饰，和头发相邻，表面还有亮笔。工具会分别记录这些信息。只看合成图，无法确定真实纤维、作者原来的图层组或遮挡处的颜色。

## 本机使用

在项目根目录使用已准备好的 Studio 环境。已有原稿对应的 `inspect` 目录时直接复用。每个输出目录须为新目录。

```sh
python scripts/character.py inspect examples/momo.png runs/read
python scripts/character.py read-layers examples/momo.png runs/read runs/ownership --cards 0 --ora --clothing-models models/studio
python scripts/character.py verify-layers examples/momo.png runs/read runs/ownership --point 358 488
python scripts/character.py locate examples/momo.png runs/read runs/pendants --layer-map runs/ownership --text "标出画面左侧的绒球，保留描线"
```

省略 `--clothing-models` 时只运行本地视觉规则。指定时先核验目录内的 `parts.onnx`，再对当前角色作一次独立解析。权重不符或缺失时退出，命令不会下载权重或上传原稿。模型的分数只代表它对粗分类的判断。眼部高光、发夹和肤色绑带可能比模型的分辨率还小。

## 怎样看结果

- `verify-layers --point X Y` 输入转正后原图像素，左上角为原点。`native_material` 保留初读，`material` 是当前可见类别。`ownership` 列出外观估计、另一种解释、衣物模型的独立预测及依据。状态为 `retained` 表示没有采用更改，`withheld` 表示有疑问但保留原判，`changed` 表示仅在可见分层里拆分了部件。
- `surfaces.json` 中的 `source_part` 可以追溯原编号。`appearance_pixels` 按外观计数。`attachment_type` 描述有局部证据的细节，`support_candidates` 来自邻接，`attached_to` 只列有局部前后依据的附着推测。相邻不能直接决定遮挡方向。
- `ownership.json` 记录位图解释、工作尺寸、模型摘要和各条线索的像素数。一处可以有多条线索，不能把各行计数相加当总面积。外观依据包括可见类别和局部光学信号。金属感与光泽只在附近同时有明暗跨度和亮点时给出，无法判定时留空或标为未定。

| 原尺寸文件 | 读法 |
| --- | --- |
| `appearance.png` | 8 位外观索引，对应 `appearance` |
| `proposal.png` | 8 位备选部位索引。0 表示没有单一备选。是否采用须结合状态 |
| `ownership_flags.png` | 16 位证据位，使用 `cues` 逐位读取 |
| `clothing_vote.png` | 16 位，高字节为服装模型类别，低字节为最高分乘 255 后取整。值 0 表示没有独立判断 |
| `protect.png` | 新增限制和原有分层限制的并集。独立模型意见本身不算结构性冲突 |

拆分后若一侧色面换了部件，亮笔可能不再满足同一部件两侧都是阴影的条件。此时保留原稿的阴影保护，当前色面判断仍按新边界计算。`inherited_shadow_veto_only` 单列仅因这项依据而增加的保护。

## 归属依据和保护

1. 同一色面内的分类分界要接受描线、局部明暗、色差、深度和内部区域占比的核对。细长区域另沿走向看两侧发束、末端是否收尖、是否有独立勾边。确有连续色面且有旁证时才调整。不能凭近似发色跨过发束。
2. 沿实际投影的膝踝轴核对横向袜口、两侧宽度与脚踝连接。判读绑带间的皮肤时还需可见的裸腿色样、相近肤色和多段深色带。回到原图后，只在同一部件的窄边内用局部肤色重新贴合轮廓，跨度上限为 16 个原图像素。骨骼缺失、大片裙摆或单块暖色鞋面都不足以推断裸腿。
3. 绒球要同时看到窄悬线和外观相似的独立物体。头上褶布需要接近发面、横跨头顶并有重复明暗褶线。训练图、人工坐标和验收答案都不参与推断。
4. 只在同一原部件内回到原尺寸。原生眼部细节、印花、亮笔、已追踪发束和透明边缘保留。分歧和改判加入保护。指定 `--layer-map` 后，定位按当前可见部件拆分，保留要求同时约束原判和复判。涉及争议像素的候选不能通过 `confirm-location`。原稿和读图记录保持只读。

可以用“毛球”“头饰上的褶边”“小腿绑带之间的皮肤”查证结构性细节。未提供第二版图层目录时返回 `needs_ownership_map`。没有找到有依据的细节时返回 `no_supported_detail`。不能用一整件衣服代替缺失的小挂件。旧工程 `local-surfaces-1` 仍可查阅原来的分层和交界。

**适用范围**　毛球需要成对的窄悬线信号，褶边需要可用的眼部位置。绑带规则针对初读为鞋袜、实际能看见皮肤的局部。模糊的小图、无邻接参照的单件饰物和多层半透明材质仍易漏判。查询返回的是可见色面的一部分，复核提示与正确率须分别统计。

## Visible ownership

Run the commands above against a fresh destination. Existing matching inspections can be reused. Omit `--clothing-models` for geometry and pigment analysis alone. With a local directory, the pinned parser runs once and cannot change a class on its own. No files are downloaded by this command.

Inspect the original class, visible class, estimated appearance, supporting neighbours and local order separately. The new planes use the native grid. The high byte of the optional clothing plane holds the model label and the low byte holds its quantized top score. A withheld or changed classification adds a veto. Local masks never imply authorization to change the original. Earlier scenes remain readable.
