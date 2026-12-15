# 整图语义识别与自主纠错

[自动读图](INSPECTION.md) · [局部复核](SEMANTIC-REVIEW.md) · [定位](LOCATE.md) · [English](#english)

先让视觉模型看完整图，记录发型、衣着、部件所在的网格和可见前后关系。程序重新划分整张图的色块，按姿态、同一角色的颜色分布、轮廓、接触和服装解析核对部件。最后才把编辑限制叠加回分层。所有命令保留原图，生成的第五版工程可以独立核验。

## 单张原图

在仓库根目录使用 Studio 的 Python 环境和已安装的识别模型。下例另需本机已有的 Ollama 视觉模型。程序仅访问 127.0.0.1，拒绝云端模型和自动下载。可用 `--vision-port` 指定端口。

```sh
python scripts/character.py read-scene examples/momo.png runs/momo-world --local-vision qwen3.5:9b --ora
python scripts/character.py verify-layers examples/momo.png runs/momo-world/inspection runs/momo-world/layers --previous runs/momo-world/prior
```

首次运行的目录包含 `inspection`、`prior` 和 `layers`。已有同一原稿的读图和第三版或第四版工程时，同时传入 `--inspection` 和 `--previous`，输出路径直接指向新版工程。再次分析从原稿和已核对的基底开始。不要将上一次自动纠错的结果递归当作新证据。

还需要检查服装、发束和肢体的前后关系时，可复用第五版工程运行[跨画风遮挡复核](NATIVE-OCCLUSION.md)，无需再次调用整图视觉模型。

## 两种整图观察

1. 选择本机模型时，命令先读整图，再按需要把最多六处疑点合成一张复核图。未被抽到的区域仍参加算法判读。加 `--single-look` 可以只做一次整图模型推理，保留色块和空间核对。只需要冻结整图观察时，用 `scene-profile 原稿 输出.json --local-vision 模型标签`。
2. 选择当前 Codex 会话时，先确认用户允许查看整幅原图。运行下面第一条命令，读取 `request.json` 和 `whole.png`。把 `template.json` 复制为 `runs/answer.json`，只填写 `profile` 中的画面属性、物件和前后关系。按图中 A 到 D、1 到 6 记录物件所在格。看不清时选不确定或不填该物体。不要查评分表或已生成的分层推断答案。第二条命令只重用这份观察，不调用其他视觉服务。

```sh
python scripts/character.py scene-guide examples/momo.png runs/guide
python scripts/character.py read-scene examples/momo.png runs/from-guide --profile runs/answer.json
```

两条路线都包含整图语义输入。当前会话的答案由会话本身填写。普通 Python 进程没有自动调用当前会话的权限。只允许本机读图的作品使用本机模式。

## 如何自主纠错

每个可见色块与旧的部件边界独立计算。图内取样给出发色、肤色和布料的局部参考。服装与插画解析、可见骨架、颜色连续性、纹理方向和物件附着共同提出候选。第一次判断保留候选分数。第二次判断排除候选自身，再检查周围的支撑和可选的视觉复核。矛盾集中的像素留在原判。此前被保护的部位也可更新识别结论。

饰物与承载物可能共用调色板。程序从接缝两侧向内取样，核对实接比例、封闭轮廓和内部纹理，单独判断小物件是否附着在衣料上。闭合胸针、独立花饰和绒球需要保留自己的物件身份。细绳只有几个像素宽时，局部取样可能没有足够内部空间。证据不足时保留原归属。`recognition.json` 中每项候选的 `objection` 记录未通过的具体检查。

遮挡关系逐段测量。相同两个物体在不同位置可以有不同顺序。法线两侧的逆深度变化先扣除斜坡，结合实际接触、附着证据与整图先验。缩小后看似接触的两侧还要在原图检查。没有真实接触时不新增直接顺序。观察不到的背面保持未知。

重新分区后，旧取点可能离开原来的交界。只有当原图上同一条连续接缝仍有两侧归属未变的像素时，才能沿接缝找到替代取点。两个位置都保留在记录里。短段在中点没有接触时，程序还会核实该段内的四邻接、两侧可见内部和色差。`relations.json` 中带有 `scene_witness.evidence.native_span` 的短接触须结合实测长度复核。极短的接触对分辨率和边界偏移很敏感。

## 识别和编辑权限

- `material.png` 与 `owner.png` 分别标记当前可见类别及部件。它们用于查询和定位。
- `scene_profile.json` 保存整图观察。`recognition.json` 记录各候选的原判、建议、复核、采纳或撤回原因，以及直接交界的证据。工作图坐标对应 `meta.work_size`，实际变更的 `box` 是原图坐标。
- `class_changes.png` 的非零值是实际重判编号，对应 `changes` 记录。这张图只回答“哪些像素的归属改变了”。
- `--edit-lock FILE.png` 接受与原图等大的灰度保护图，任何非零像素都只读。它保存在 `edit_lock.png`。编辑保护 `protect.png` 包含既有保护、额外锁定区域及新增改判。即使识别为正确的目标，仍要通过定位与确认时的保护核对。禁止把自动识别结果当作重绘许可。
- `verify-layers --point X Y` 可同时查询类别、`recognition` 和 `layer_veto`。加 `--previous` 会核对原始部件、改判记录、保护和图层归属。输出 ORA 时还会对解码后的可见像素和透明度逐项核验。

## 复现和验收

重放一份含二次视觉复核的本机结果时使用原有的 `recognition.json`，保留同目录的 `scene.json`。若上次没有二次模型复核，省略 `--replay-feedback`。再次生成图卡时，取点、原图、模型摘要或问题发生变化会导致拒绝重放。文件摘要可用于一致性检查，不证明回答质量或签发者身份。

```sh
python scripts/character.py read-scene examples/momo.png runs/replay --inspection runs/momo-world/inspection --previous runs/momo-world/prior --profile runs/momo-world/layers/scene_profile.json --replay-feedback runs/momo-world/layers/recognition.json
```

在独立评分时先冻结当前分层，再运行 `python tests/score_scene.py SOURCE INSPECTION PRIOR CURRENT QUESTIONS.json OUTPUT.json`。保持相同题目，分开统计新增命中、原命中退步、未解和受保护处的改判。矩形覆盖只表明可能触达某点。命中以对应原尺寸像素和直接关系为准。拟合分数和分区面积不能换算成准确率。

## English

Run `read-scene` with a named local vision model or an approved, source-bound whole-image answer. It computes an independent set of pigment regions, reviews competing explanations and then applies the editing policy. An existing v3 or v4 map and its inspection can be reused together. The optional grayscale edit lock only adds restrictions. Verify the completed map with `verify-layers --previous`. Retain the full result directory for replay. The generated labels describe visible content and never grant editing permission.
