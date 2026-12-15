# 跨画风的局部遮挡复核

[整图识别](WHOLE-SCENE.md) · [可见图层](VISIBLE-LAYERS.md) · [定位](LOCATE.md) · [English](#english)

同一只手可以压住身前的衣片，又被袖口盖住。第六版针对**具体位置**回答哪一面在前。它会重读原尺寸交界，保留每个可见部件原有的身份和全部编辑限制。新分区只改变识别结论，原画不变。

## 运行

在仓库根目录使用 Studio 的 Python 环境。以下示例从[整图工作流](WHOLE-SCENE.md)生成的第五版接着做。已有 `momo-world` 时跳过第一条。第一条使用已安装的本机视觉模型，后两条不请求语言模型。新结果目录必须为空缺路径。

```sh
python scripts/character.py read-scene examples/momo.png runs/momo-world --local-vision qwen3.5:9b
python scripts/character.py review-occlusion examples/momo.png runs/momo-world/inspection runs/momo-world/layers runs/momo-contact --ora
python scripts/character.py verify-layers examples/momo.png runs/momo-world/inspection runs/momo-contact --previous runs/momo-world/layers --pair 417 256 437 269
```

复用独立第五版工程时，将 `runs/momo-world/inspection` 换成同一原稿的读图目录，将 `runs/momo-world/layers` 换成该工程目录。需要指定本机解析器时，给 `review-occlusion` 加 `--models`。可传入 `--edit-lock` 指定与原图等大的单通道保护图，非零位置均禁止修改。保护图在判读完成后生效。始终从同一版原画与第五版工程重跑，不递归使用第六版结果。

## 如何读一次查询

`--pair x1 y1 x2 y2` 接受原图整数坐标。左上角是原点。也可以传多个 `--pair` 或 `--point x y`。同一段查询的网格、可见材质与前后证据可结合阅读。

| 字段 | 含义 |
|---|---|
| `state`、`front_point` | 1 代表第一点在前，2 代表第二点在前。未定时是 null。只有近处的直接交界可以作直接判断。 |
| `visible_path` | 沿两点的直线列出穿过的表面和透明空隙。连续色面里有一笔线也可能是衣褶，须结合上下文判断。 |
| `native_evidence` | 本轮采纳的新判断。含原尺寸相邻像素、跨缝取样数、两侧色差、遮断线索、独立投票和局部几何。 |
| `continuous_fragment_of` | 有可见连续性支持的同材质碎片代表编号。单独的发束、面部和饰物不会用这个规则并组。 |
| `review`、`authorizes_edit` | 需要复核的交界保留提示。所有识别结果只读。 |

一条线段只描述沿途像素。它可能穿过袖带，同时附近另一段衣袖确实与手臂直接接触。查看 `banks` 可辨别该判断具体落在哪两个像素。若 `state` 为 `indirect`，方向只来自中间物件的两段关系。若为 `unknown`，结论仍然缺失。两者都不能抵作直接遮挡命中。

对已有的未定交界可以另做[同画参考实验](CONTACT-ADVICE.md)。建议单独保存，不改变原判。

## 算法与限制

1. 先核验原图、读图和上版工程的摘要。复用整图语义。以局部色面、第二套服装解析、眼区、骨架与色差核对交界窄片及袖口。只允许在原来单一表面的可见区域内提出重新分类。
2. 工作分辨率下沿真实相邻的同类色面向内取色。原图再查墨线与有效接触。材料不符、强分界或相反前后关系阻止归组。组号只支持局部解释，保留原分片和间接关系。
3. 从原尺寸四邻接像素重新提取交界。分离不同段，在局部范围内测量轮廓终止、扣除斜率的逆深度变化、附着、刘海与眼轴、衣料开口与可见关节方向。两次深度测量共用一个来源。类别先验不能单独决定前后。最后检查同一细网格内的循环矛盾。
4. `recognition.json` 留下候选、裁决、证据冲突和碎片记录。`relations.json` 保存局部前后方向。`class_changes.png` 只表示本轮归属变化。`protect.png` 累积旧限制、新改判和额外锁定。使用 `--ora` 时，`visible.ora` 只分装已看见的颜色与透明度。

这项复核不猜画师文件中的真实图层树。极短接触、没有笔线的同色配件、错误的面部或肢体位置、只露出一个角的物体仍可能无法区分。新增关系数、通知数以及程序测试数都不能代替原题命中率。使用固定题时，分别记录归属错误、方向相反和证据不足，另列纠正、退步与留出样本成绩。评分表不得作为推理输入。

## English

Run `review-occlusion` with the original image, its inspection, the associated version 5 layers and a fresh output path. The command uses the saved visual profile and native pixels locally. The three commands above show the complete workflow. Add `--ora` for a visible-pixel layer stack or `--edit-lock` for an extra full-size grayscale veto. Repeat from the same original version 5 input. This is a read-only assessment.

Use `verify-layers --previous` with the version 5 parent to check the upgrade. Pass `--pair x1 y1 x2 y2` in original pixel coordinates. Read `visible_path` to see the materials along the transect. New decisions report the measured neighbouring banks in `native_evidence`. A shared fragment group only supplies context. A two-hop order stays indirect and an unsupported order stays unknown. Report both separately from direct contact accuracy.
