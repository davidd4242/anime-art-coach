# 第十三轮交接与待推进事项

[色彩校准](CALIBRATION.md) · [角色与画法工具](CHARACTER.md) · [局部修色](COLOUR.md) · [English](#next-steps)

## 当前基线

截至 2026-12-14，算法基线为 `bd9fa38`。本轮在本地通过 225 个单元测试和 9 项 Studio 校验。已验证从固定参考准备提示词、生成后按材质校色、批次复用色盘、严格限色、可见细节保护及独立的边缘处理。生图交给外部图像模型。校色模块直接接收解码后的图像。

## 下一轮从哪里开始

1. **优先检查暖色偏移与高亮肤色。** 在公开样例 Starfish 的偏暖副本上，平均 ΔE00 从 3.36 降到 2.52，仍有 5.2% 的采样点误差增加超过 0.1。分别记录通道接近饱和的肤色和其他材质。评估平均误差、95 百分位、局部退化比例和原色对照。先验证能否降低尾部误差，再考虑调整默认值。
2. **检查半透明衣料和发饰。** 对比逐像素限色与连通色面处理，在同一色盘下查看飘带、裙边、印花与细发丝。保留可见层的交叠关系。严格版核对实际色数，细节版单独核对受保护的像素。
3. **补充独立验证。** 先冻结测试位置和评价方法。增加不同发色、侧身和遮挡姿势，检查小尺寸下的眼部高光、线宽与相邻发束。记录新增案例和失败点，避免把同一张图的缩放副本当作多个独立画风。

## 复查入口

从[安装说明](CHARACTER.md)准备 Python 3.11 环境。以下命令在仓库根目录执行。示例使用新输出目录。

```sh
python -W error -m unittest discover -s tests -p 'test_*.py'
python -W error tests/verify_studio.py
python scripts/character.py color-key examples/starfish.png runs/checkpoint-key
python scripts/character.py calibrate examples/starfish.png runs/checkpoint-flat --key runs/checkpoint-key --colors 16 32 64 --filter both
python tests/verify_colour.py examples/starfish.png runs/checkpoint-flat
```

最后三条用于同图对照和文件完整性检查。评估还原能力时，需要另做已知偏色的副本，以干净原稿为基准。用同一角色的原始参考重算几何，比例图只限制整体比例和重心。原始图、模型输出、校色、限色和轮廓结果应分别保存。

## Next steps

The round 13 code baseline is `bd9fa38`. The local suite passed 225 unit tests and nine Studio checks. Start with high-value skin under a warm cast. On one controlled Starfish variant, mean ΔE00 fell from 3.36 to 2.52 while 5.2% of samples became worse by more than 0.1. Track the tail of the error distribution alongside the mean and an unchanged control. Then check overlapping sheer fabric and ornaments with a shared palette. Add independent styles, sizes and occlusions using fixed evaluation criteria.

See [Colour calibration](CALIBRATION.en.md) and [Character studies](CHARACTER.en.md). The commands above include a same-image control. Recovery measurements need a separate perturbed input and a clean reference. Keep the original images, generated frames, calibrated images, palette editions and optional edge treatment distinct.
