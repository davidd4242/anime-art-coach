"""R24-E 局修质量与越界检查（离线验收用）。

measure(before, after, clean, target, allowed, protected) -> dict

- before / after / clean：同尺寸 sRGB uint8 RGBA ndarray（H x W x 4）。
- target：原问题真值区；allowed：用户许可区；protected：保护区。
  三者均为 H x W 的 bool ndarray。target 非空、必须在 allowed 内、
  不得与 protected 相交；protected 可与 allowed 重叠。
- 逐像素统计 before -> after 的任何改动（含透明像素的 RGB）：
  选区外（~allowed）、保护区、alpha 改动三项任一非零即不通过。
- 越界、保护、alpha 审计全图只做一次；正式命令会令 allowed 与 target 相同。
- target 按四连通拆块，用 find_objects 取每块包围框局部切片，切片内再按
  标签取本块像素（框内其他块不计入），每块单独判定（不做全图统算）：
  ΔE00(after, clean) 中位数 <= 0.5 x ΔE00(before, clean) 中位数，
  95 分位不升，且 >= 80% 像素误差严格下降。
- target 内 before 与 clean 零误差、或 before/clean 不可见（alpha=0）
  的像素属于无效样本，直接报 ValueError。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.color import deltaE_ciede2000, rgb2lab

MEDIAN_RATIO = 0.5
MIN_IMPROVED_FRACTION = 0.8
EPS = 1e-9
FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)

__all__ = ["MEDIAN_RATIO", "MIN_IMPROVED_FRACTION", "measure"]


def _check_images(before, after, clean):
    for name, img in (("before", before), ("after", after), ("clean", clean)):
        if not isinstance(img, np.ndarray) or img.dtype != np.uint8:
            raise ValueError(f"{name} 必须是 uint8 ndarray")
        if img.ndim != 3 or img.shape[2] != 4 or img.shape[0] == 0 or img.shape[1] == 0:
            raise ValueError(f"{name} 必须是非空 H x W x 4 RGBA")
    if not before.shape == after.shape == clean.shape:
        raise ValueError("before / after / clean 尺寸不一致")
    return before.shape[:2]


def _check_masks(shape, **masks):
    for name, mask in masks.items():
        if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
            raise ValueError(f"{name} 必须是 bool ndarray")
        if mask.shape != shape:
            raise ValueError(f"{name} 尺寸必须为 {shape}")


def _delta_e(a, b):
    """a, b 为 (N, 3) uint8 sRGB，返回 (N,) 的 ΔE00。"""
    lab_a = rgb2lab(a.reshape(-1, 1, 3).astype(np.float64) / 255.0)
    lab_b = rgb2lab(b.reshape(-1, 1, 3).astype(np.float64) / 255.0)
    return np.asarray(deltaE_ciede2000(lab_a, lab_b), dtype=np.float64).reshape(-1)


def _component(before_rgb, after_rgb, clean_rgb):
    err_before = _delta_e(before_rgb, clean_rgb)
    if not np.all(np.isfinite(err_before)) or np.any(err_before <= 0.0):
        raise ValueError("target 含无已知色差的样本")
    err_after = _delta_e(after_rgb, clean_rgb)
    if not np.all(np.isfinite(err_after)):
        raise ValueError("after 色差含非有限值")
    median_before = float(np.median(err_before))
    median_after = float(np.median(err_after))
    p95_before = float(np.percentile(err_before, 95))
    p95_after = float(np.percentile(err_after, 95))
    improved = float(np.mean(err_after < err_before))
    ok = (
        median_after <= MEDIAN_RATIO * median_before + EPS
        and p95_after <= p95_before + EPS
        and improved >= MIN_IMPROVED_FRACTION - EPS
    )
    return {
        "pixels": int(err_before.size),
        "median_before": median_before,
        "median_after": median_after,
        "p95_before": p95_before,
        "p95_after": p95_after,
        "improved_fraction": improved,
        "passed": bool(ok),
    }


def measure(before, after, clean, target, allowed, protected):
    shape = _check_images(before, after, clean)
    _check_masks(shape, target=target, allowed=allowed, protected=protected)
    if not target.any():
        raise ValueError("target 不能为空")
    if np.any(target & ~allowed):
        raise ValueError("target 必须完全落在 allowed 内")
    if np.any(target & protected):
        raise ValueError("target 不得与 protected 相交")
    hidden = (before[..., 3] == 0) | (clean[..., 3] == 0)
    if np.any(hidden & target):
        raise ValueError("target 含不可见像素")
    same = np.all(before[..., :3] == clean[..., :3], axis=-1)
    if np.any(same & target):
        raise ValueError("target 含零误差像素")

    changed = np.any(before != after, axis=-1)
    outside = int(np.count_nonzero(changed & ~allowed))
    protected_n = int(np.count_nonzero(changed & protected))
    alpha_n = int(np.count_nonzero(before[..., 3] != after[..., 3]))

    labels, _ = ndimage.label(target, structure=FOUR_CONNECTED)
    components = []
    for idx, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        comp = labels[box] == idx  # 包围框可能与其他块相交，只取本标签像素
        rgb = [img[box][comp][:, :3] for img in (before, after, clean)]
        components.append(_component(*rgb))

    passed = outside == 0 and protected_n == 0 and alpha_n == 0 and all(c["passed"] for c in components)
    return {
        "passed": bool(passed),
        "outside_pixels": outside,
        "protected_pixels": protected_n,
        "alpha_pixels": alpha_n,
        "changed_pixels": int(np.count_nonzero(changed)),
        "components": components,
    }
