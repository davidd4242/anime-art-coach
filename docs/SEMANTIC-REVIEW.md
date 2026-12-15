# 第二十一轮 · 视觉语义与局部重分割

[交界复核](BOUNDARIES.md) · [自动读图](INSPECTION.md) · [指令定位](LOCATE.md) · [English](#english)

原图中相邻的两块颜色可能属于一个物件，也可能属于装饰和被遮挡的衣料。视觉模型先解释物件和层次，程序再沿原图上的色差与线稿计算边界。所有输入只读。输出是可撤回的分析分层，不会改动原稿。

## 准备一批可复用的图卡

在项目根目录的 Studio 环境运行。已有同一原稿的 `local-surfaces-3` 工程时，直接运行最后一行。每个输出路径要使用新名字。

```sh
python scripts/character.py inspect examples/momo.png runs/read
python scripts/character.py read-layers examples/momo.png runs/read runs/third --review-boundaries --cards 0 --clothing-models models/studio
python scripts/character.py semantic-cards examples/momo.png runs/read runs/third runs/cards --budget 3 --magnify
```

自动选取同一区域内的异物、尚未判清的直接交界、与独立服装解析有分歧的小物件。每处都有原始局部、周围关系与两处自动标记。每侧外扩 25% 留作上下文，超出画布时截到边缘。默认四处，最大八处。`--magnify` 在左下角按原像素放大两个圆心，保留十字线中央的颜色。饰物上的亮线和旁边的白色衣料容易在缩略图中混淆，建议开启。

默认 `--priority balanced` 兼顾这三类问题。实验选项 `--priority conflicts` 把既有结构警告、归属分歧和未定的交界排到前面。被保护的区域也可被询问，但原有保护不解除。两种排序得到的图卡可能不同。比较读图者时，必须使用同一个图卡目录。比较两种排序时，固定图片和每张图片的数量上限。

还可用 `--priority diverse`。先在不同候选类型内独立排序，再考虑提问间距和已有的部件组合。预算允许时，优先安排一个真实交界和一个可能错分的物件，尽量覆盖一种识别冲突。空间相近的相同对象会被去重。同一物件在相隔较远的部位被其他物件反复遮挡时，可以分别提问。新的队列需要独立的答案文件，不要把旧回答套到不同图卡上。

如已有明确的争议部位，在新的输出目录做专项诊断，避免计入自动发现成绩。

- `--focus X1 Y1 X2 Y2` 在原图上指定两个待核对的像素。左上角为原点，单位是像素。模式记为 `focus`。
- `--surface ID` 从第三版的可见面编号中选一个，程序自行在其内部查找有可能被合并的物件。模式记为 `surface`。若没有足够的可见颜色证据，允许返回零张图卡。两个选项互斥。

## 两种看图方式

**当前 Codex 会话。** 在用户授权的范围内，由 Codex 读取 `instructions.json` 和每张 `view-NN.png`。按显示顺序判读两个圆心的类别、谁在前和视觉依据。先看色卡和未标记细节，注意彩色标识不属于原图。不要根据文件名、旧类别、上轮判断、验收题或位置猜测。看不清时选择 `unknown`、`unclear` 或 `tentative`。

Codex 将 `answer-template.json` 复制为单独的 `runs/answers.json`，保留题号、图卡和整批摘要，只填写各题的 `decision`。标记已轮换，按画面上的 A 和 B 填，不要自行换序。这是会话内的视觉操作，离开 Codex 后普通 Python 进程不能自动调用该会话。代码不从环境里取密钥。

**本机视觉模型。** 若要批处理、进行独立对照，或图像只准本机使用，给出已安装并具有视觉能力的模型标签。下面一行单独生成一份本机答案，无需当前会话看图。程序只访问 127.0.0.1 指定端口，拒绝云端模型和自动下载。需要自定义端口时加 `--vision-port`。

```sh
python scripts/character.py semantic-vote runs/cards runs/local.json --local-vision qwen3.5:9b
```

## 计算分区和验证

```sh
python scripts/character.py review-semantics examples/momo.png runs/read runs/third runs/cards runs/answers.json runs/fourth --ora
python scripts/character.py verify-layers examples/momo.png runs/read runs/fourth --previous runs/third --risks 3 --junctions
```

使用离线答案时改用 `runs/local.json` 与独立输出目录。不同读者按同一套规则运行，不能按题挑正确答案合并。只作复核时无需导出 ORA。定位、确认时应传入同一份第四版图层目录。

- `semantics.json` 记录图卡摘要、模型判断、局部证据、拒绝原因和实际拆分。回写到此记录的两侧顺序已还原到物体分析顺序。视觉提示是分析信息，不代表修改许可。
- `semantic_cases.png` 为原尺寸 16 位题号图，0 表示原判未改。新编号只能从一个旧部件拆出，改判本身纳入保护。角色的颜色、透明度、五官、纹样、描线、亮笔、锁定发束及原有保护均须保留。
- `semantic_support.png` 为 8 位的观察范围。它包含重分区的核心，也可能包含与核心连通、因保护而保持原判的周边像素。不同观察范围的重叠处保留已采纳的核心，其余冲突处清空。不得用这张图选区修复，也不把观察面积计作改判。用 `verify-layers --point X Y` 查看某点的 `visual_decision.reassigned`。
- `relations.json` 保存直接交界和判据。模型意见只能和可见证据结合，不能单独把有冲突的旧顺序改成确定结论。间接推测仍分开。
- `locate --layer-map` 提供相关图卡编号。第四版不再递归重分割。重新分析时从原稿绑定的第三版开始。
- `verify-layers` 的 `possible_hosts` 给出受保护小部件可能附属的对象。仅当视觉模型判断两点为同一物件、两侧颜色接近、位置实接、两者受同一条可见肢体支撑且小部件完整可见时才给出。这个提示不会替换像素类别、给出前后顺序或解除保护。用 `--point X Y` 可查 `possible_host`。

### 亮笔和交会处

遇到近白色的取点，程序比较多个法线方向上的底色和亮笔宽度，再沿切线检查连贯性。只接受没有越过描线和载体范围的观察。色相一致的两侧底色可支持亮笔判断。大面积白色刘海或衣料不能仅凭亮度被归为高光。`semantics.json` 的 `glints` 和 `split.state` 分别说明看到了什么、哪条规则最终起作用。

`--junctions` 在已有交界上检查描线是否构成三臂交点。分区交界和墨线骨架都可提出分支，程序沿墨线实际宽度取样，稳健拟合每一臂的局部二次曲线。拟合利用两个方向的切线、曲率、外推偏移与笔宽连续性。再在贯穿线两侧采样，只有可见部件与拟合相符时才能用于顺序判断。自然收尖、对称分叉、交叉、分支不足和相互矛盾的取样都可能触发弃权。两种测量不能给同一笔重复投票。单独核验只报告结果，不重写分层。

### 使用限制

每题须有一侧的可见归属与原读图一致。两侧都要换类、把不同类别说成同一物件、印花或证据不足时保留原分区。程序从原图采样，按 CIELAB 色差与四邻域路径成本细分，局部运算窗口最大 640 × 640。描线隔开两侧时只保留有独立证据的连通内部。开孔露肤需要肢体、肤色和对侧肤色或服装解析的支持。低反差小饰片还需短而完整的墨线轮廓和周围的肢体证据。前后关系需要直接接触和独立的局部证据。

模型仍可能认错附近的小部件。自动提问只覆盖预算内的区域。分割仅处理可见内容，无法恢复画师真正的图层顺序或背面像素。

## 复查自动选区的覆盖

已有原图绑定的独立验收题时，先完成分层并固定结果，再运行以下命令。评分脚本只读已有的图层、题目和结果，无需再次看图。

```sh
python tests/score_semantics.py runs/third runs/fourth runs/cards QUESTIONS.json runs/coverage.json
```

题目格式沿用 `tests/score_inspection.py`。只对原先未命中的题分类。部件点必须在实际局部窗口中且对应被询问的原部件，遮挡题两端还要在同一窗口中并匹配两侧原部件，才计入 `same_surface_in_window`。它是可能覆盖的上限。图中远处的同一部件、窗口内的其他物体、同色但不相接的部位都不能凭此计为命中。用 `tests/score_boundaries.py` 单独统计原题正误的变化。

## English

Prepare a shared deck from a source-bound version 3 scene. For the Codex route, inspect only authorized cards within the current session and fill the copied response template. The local route uses an installed loopback-only vision model. Both routes apply one frozen ballot to the same source and retain the prior veto. A version 4 scene can be queried or exported as an OpenRaster file. Use `--magnify` for exact pixel centres. Report `--focus` and `--surface` diagnostics separately from automatic selection. The read-only `semantic_support.png` includes connected optical context. Only `semantic_cases.png` measures changed labels. Neither grants editing permission.
