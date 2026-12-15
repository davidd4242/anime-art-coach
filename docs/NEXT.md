# 本机验证与待推进事项

第十七轮已增加[读图自查与指令定位](LOCATE.md)。后续逐轮保留[笔触判断和错点自查的验收记录](READING-CHECKS.md)。优先检查跨画风的遮挡、衣褶、孤立亮纹和主动复核，不依靠修复器自行选定要删除的笔触。 [Review and localize](LOCATE.md#review-and-localize)

## 第十四至十六轮资料

当前只读分色与复核入口见[第十六轮原尺寸识别](PAINT-INSPECTION.md)。 [Round 16 paint evidence](PAINT-INSPECTION.md#native-paint-evidence)

后续进展见[第十五轮自动读图与逐项修复](INSPECTION.md)。下文保留原始基线和限制。 [Round 15 inspection guide](INSPECTION.en.md)

[色彩校准](CALIBRATION.md) · [角色与画法工具](CHARACTER.md) · [局部修色](COLOUR.md) · [English](#next-steps)

## 当前状态

2026-12-14。比较基线为第十三轮交接提交 `c4a9b8b`。新增的校色逻辑只作用于离线图像处理。它保留输入的明度和透明度约束，不需要微调生成模型或解码器。

- 自动校色会比较彩度缩放与共同偏色。要纠回已偏移的发肤色相，需多个材质和至少两个相近的明度段共同支持。只有提供证据的发肤分区允许纠偏。严格锁定输入色相用 `--lock-hue`。
- 限色默认保留原有连通色面处理。用 `--cel-mode adaptive` 检查误生接缝和弱化的彩色细线。它可以改变可见图层蒙版外侧的过渡，细节版可能更柔和。严格版仍受色数上限约束。
- 局部修色加入同束窄取样、真实轮廓周围的所有权复核和亮线上的彩色笔触保护。对分界、遮挡及不确定的小图案，继续查看候选记录和原位置裁片。

## 公开复验

使用 [Studio 模型](CHARACTER.md) 和 Python 3.11。在仓库根目录选择新的输出目录。

```sh
python -W error -m unittest discover -s tests -p 'test_*.py'
python -W error tests/verify_studio.py
python tests/benchmark_colour.py examples/starfish.png runs/recovery
python tests/benchmark_colour.py examples/momo.png runs/cross --suite cross --long-side 640
```

下表来自固定的偏暖副本。在原始 8 位图像上对 Lab 的 a* 加 2.5、b* 加 4.25，保持 L*，越界时沿色相压回 sRGB。每个输入重新识别材质。原图参考只提供色彩统计。最后在同一组 130,000 个采样点对干净原图计算 ΔE00。

| 案例与处理 | 平均 ΔE00 | P95 | 比校色前差超过 0.1 的点数 |
| --- | ---: | ---: | ---: |
| Starfish 偏暖副本 | 3.363 | 5.095 | — |
| Starfish 第十三轮 | 2.519 | 5.053 | 6,760 |
| Starfish 第十四轮 | 1.041 | 2.767 | 40 |
| Momo 偏暖副本 | 3.918 | 5.155 | — |
| Momo 第十三轮 | 1.675 | 3.281 | 331 |
| Momo 第十四轮 | 1.245 | 2.857 | 15 |

Starfish 上一轮有 6,388 个退步点位于头发，本轮这一子集为 0。相同条件下，红通道触顶且 L* 至少 80 的肤色子集由 60 个降至 10 个。两张原色对照没有像素变化。结果只衡量已知偏色的恢复。真实生成图的画法、角色身份和画面设计须单独检查。

## 下次优先处理

1. **窄发束与前后交叠。** 分开记录没有可见取样带、遇到交织分界、与既有渐变修复重叠及拟合信号不足。检查短挑染边缘是否仍有误改。保留盲测样本及其失败记录，后续改规则须换新位置复验。
2. **高彩度触顶与低分辨率。** 区分原本饱和的色块和新增偏色导致的压缩。分别记录眼内局部亮点、眼白和附近皮肤。在不同尺寸核验线宽与发束间隙，不把缩图当作新增作品。
3. **独立画风。** 需增加获准测试的侧身、复杂遮挡及新画师样本。原稿始终只读。仅供学习的收藏和分层画稿不进修图测试。比例从原稿重新取样，变形图只约束大比例和重心，保留角色设计。

## Next steps

The comparison baseline is `c4a9b8b`. Reproduce the fixed synthetic controls above with the Studio weights. On the warm Starfish variant, mean ΔE00 fell from 2.519 in round 13 to 1.041 in round 14. The count of samples worsening by more than 0.1 fell from 6,760 to 40 out of 130,000. This measures colour recovery under controlled perturbations. It cannot establish style or character fidelity.

Keep new locations for testing faint spots near occluded hair, preserve the failures and inspect accent edges. Test colour clipping and eye reflections at several sizes without counting resized copies as distinct works. Add independent side views and complex overlaps only with permission. See [Colour calibration](CALIBRATION.en.md), [Pigment repair](COLOUR.en.md) and [Character studies](CHARACTER.en.md).
