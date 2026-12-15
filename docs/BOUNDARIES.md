# 局部交界复核

[可见图层](VISIBLE-LAYERS.md) · [局部归属](OWNERSHIP.md) · [指令定位](LOCATE.md) · [自动读图](INSPECTION.md)

交界复核在已经核对过的第二版图层（local-surfaces-2）上，再看一遍各部件之间的交界，包括语义接缝缺少依据、窄条压在皮肤上、头部外挂件、肢体上的游离布片、连续发束或饰边，以及多个部件争同一处等情况。复核结果为第三版图层（local-surfaces-3）。复核只沿用原有的读图、保护和识别结果，不做第二次分割，也不授权修改原图。

## 两条入口

先读图，再选一条入口。以下命令在项目根目录运行，输出目录必须是新路径。

```sh
python scripts/character.py inspect examples/momo.png runs/read --layers --mechanics
```

第一条入口一次完成，读图层后马上复核交界。复核前的第二版工程（local-surfaces-2）只放在临时目录里，结束后不保留。

```sh
python scripts/character.py read-layers examples/momo.png runs/read runs/bounds --review-boundaries --ora
```

需要按本机已校验的服装模型判断归属时，加 `--clothing-models models/studio`。

第二条入口分两步，先保存复核前的第二版工程（local-surfaces-2），再从它复核。

```sh
python scripts/character.py read-layers examples/momo.png runs/read runs/scene --ora
python scripts/character.py review-boundaries examples/momo.png runs/read runs/scene runs/bounds --ora
```

`review-boundaries` 沿用已保存工程绑定的结构复核和服装判断，不再接受 `--audit` 或 `--clothing-models`。可多次用同一份第二版工程在新目录复核，不可将已复核的第三版作为输入。

## 三个结果层级

用 `verify-layers` 查询单点或两点。分两步时可附加 `--previous runs/scene`，校对原有保护和改判。

```sh
python scripts/character.py verify-layers examples/momo.png runs/read runs/bounds --previous runs/scene --point 478 262 --pair 478 262 481 264
```

- 直接结果表示两点附近有本地交界，`state` 取该交界的判断，`reason` 写明依据，`front_point` 为 1 或 2 表示哪一侧在前。
- 间接结果表示两个部件没有直接相接，但各自贴着同一个中间部件，并且中间部件沿途连续可见。此时 `state` 为 `indirect`，`reason` 为 `two_local_contacts`，`via` 记录中间部件。这只是待复核的假设，不会写回交界表，也不会当成直接接触。
- 未知结果的 `state` 为 `unknown`，`reason` 会说明原因，例如纸面或未归属、缺少发束轨迹、附近没有交界、多个交界给出的前后顺序互相矛盾、间接顺序互相矛盾。

查询结果都带 `authorizes_edit: false`。间接与未知都需要人工判断。

## 保护与定位

复核只在原部件内部拆出新片段。线稿、高光、孤立笔触、发束、五官、图案、已有否决区、已标复核位以及多个部件争同一处的位置都不改动。`boundary_flags.png` 记录各像素的复核原因，`prior_veto.png` 保存沿用的否决区，`boundary_review.csv` 按区域列出锚点、网格、包围框和带 25% 上下文的裁片框。`boundary_overview.png` 是总览图，红色为一般交界问题，蓝色为肢体相关，青绿色为头部外挂件和连续发束。

单点查询会多出 `boundary_warnings`。`verify-layers` 后加 `--risks 5` 可列出五处优先查看的位置，每个部件先展示一处，最多返回 20 处。只有投影不确定而没有其他依据的像素仍受保护，不列为已发现的错点。`locate` 和 `confirm-location` 加 `--layer-map runs/bounds` 后，候选会附带锚点处的复核原因和选区内的复核像素数，便于先避开有争议的交界。

## 复用已保存的图层

- 已经保存的工程可以多次用 `verify-layers`、`locate --layer-map` 查询，不需要重新读图或分割。
- 想保留复核前的第二版工程以便对照或多次复核，就走两步入口，不要用 `--review-boundaries`。
- 工程里的 `scene.json` 记录原图、读图目录和上一版工程的哈希。加载时会逐项核对文件和计数，不一致就拒绝，避免拿错图层。
- 复核途中如果上一版工程被改动，命令会中止，不会生成结果。

## 局限

- 复核只依据可见像素和本地交界，被遮住的部分只给假设，不推断完整轮廓。
- 间接关系只看隔一个中间部件的情况，中间部件沿途要连续可见。中间有空隙或纸面时，不会给出间接结论。
- 原因是规则信号，不代表最终归属。出现多个部件争同一处时，这些像素一律不拆分。
- 分数和验收口径以[验收口径](READING-CHECKS.md)为准，本页不提供数值。
