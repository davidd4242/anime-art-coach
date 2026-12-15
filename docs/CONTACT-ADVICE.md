# 实验功能 · 用同一幅画的其他交界作参考

[跨画风遮挡复核](NATIVE-OCCLUSION.md) · [English](#english)

当第六版已有两侧部件、看得见真实交界、但没有给出方向时，可以另外检查同一幅画里的其他例子。本实验保留第六版原始工程，只输出另一份建议。不会重分配像素、消除旧保护或重绘。

## 本机使用

先按[第六版流程](NATIVE-OCCLUSION.md)生成工程。下面三种用法可独立选择。最后一条重放第二条生成的记录。

```sh
python scripts/character.py advise-occlusion examples/momo.png runs/momo-world/inspection runs/momo-contact runs/momo-advice
python scripts/character.py advise-occlusion examples/momo.png runs/momo-world/inspection runs/momo-contact runs/momo-local --local-vision qwen3.5:9b --limit 6
python scripts/character.py advise-occlusion examples/momo.png runs/momo-world/inspection runs/momo-contact runs/momo-replay --replay runs/momo-local/vision.json --limit 6 --pair 417 256 437 269
```

默认仅运行离线算法。显式指定 `--local-vision` 时，只访问本机已经安装的视觉模型，不会自动下载。每张原画至多请求一次。未选中候选或限制为零时不调用模型。所有输出保存在新目录。复用同一输入、工程和选卡上限才能重放。两点查询在选卡和推理结束后才执行，不用于筛选待测接缝。

## 看结果

- `advice.json` 保存逐条解释。只有 `accepted=true` 才表示建议通过了局部一致性检查。`decision.front` 是表面编号，`queries` 里 `front_point` 是所给两个点中的第 1 点或第 2 点。
- `review.png` 仅在使用视觉复核且有合格候选时产生。每格左边是附近的上下文，右边的蓝色 1 和橙色 2 分别指向两侧内部。它含作品局部，私人作品需在本机保存。
- `vision.json` 保存图卡摘要、绑定关系和经过格式检查的回答。重放时核对原稿、工程、图卡和提示内容。把原来的 `advice.json` 与图卡一起保留，便于校验。
- `review_material` 表示两次材质判断存在分歧。此时不新增遮挡方向。单独出现的明暗差、同图惯例或一条衣褶均不足以决定前后。图卡里的名字和标记不提供真实答案。

同一物件的碎片、同一交界的多次复测、同图例子中共享待查物件的记录都不能用来给自己投票。整图和局部模型意见视作同一路证据。局部实测与外形相冲突、证据单一、存在明显第三物件干扰或会让同一网格内的前后关系循环时，保留未定。

## 适用范围

该工具只补看已有的未定接缝。原分区把两个物体并在一起、没有直接接触、已经给出错误方向或从未选中的局部都可能无法改善。图卡最多八格。遮挡建议没有独立标注时不能当作命中。不要把模型与分区不一致的数量当作找到了同样多的错误。

## English

`advise-occlusion` optionally suggests orders on existing unresolved contacts in a verified version 6 scene. It leaves every confirmed order, original image and editing mask alone. By default it runs locally without a vision request. With an explicitly selected local vision model it sends at most one combined contact sheet to the loopback service. For a private drawing, keep that sheet and the records local. Use the same inputs, sheet size limit and `--replay` for an offline repeat. A class discrepancy is a request for review. A suggestion must have `accepted=true` before it is used even for comparison. Nothing in these records grants editing permission.
