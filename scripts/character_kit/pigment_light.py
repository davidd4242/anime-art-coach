"""区分候选是色度残差还是光影变化（离线后端，只判定不修图）。

assess(lab, mask, valid, ink, pen, planes) -> dict
  {kind: "spot"|"shadow"|"intent"|"uncertain", score, anomaly, alignment, reason}

- 参考只取同一描线分区内、候选周围的干淨像素，描线另一侧不算同面。
- 期望色：planes 的暗、亮两色按 darkness 插值，再加环带的稳健偏移。
  anomaly 是候选的色度残差中位数超出环带噪声的程度。
- 高光（更亮且同色相）、贴着描线的接触影（更暗且同色相）、四周几乎被描线
  围住的独立物件、以及符合明暗模型的色块，都判为 intent。
- alignment 衡量残差是否跟随明暗：沿明暗交界的延伸、与 darkness 的相关、
  轮廓贴着交界线的比例。仅仅位于暗面不算对齐，
  所以暗面里的孤立斑点仍判为 spot。
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

EIGHT = np.ones((3, 3), bool)
KEYS = {"supported", "score", "dark_lab", "light_lab", "darkness", "normal", "width", "reason"}
MIN_REF = 12
FLOOR = 2.0  # 残差噪声余量 ΔE
SCALE = 10.0  # 残差折算异常度的跨度
TONE = 4.0  # 高光、接触影的最小明度差 L*
HUE = 0.9  # 同色相的最小余弦
INTENT = 0.35  # 低于此异常度视为正常画法
ALIGNED = 0.5
LOOSE = 0.3

__all__ = ["assess"]


def _vec(value, n, name):
    try:
        a = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} 需要 {n} 个有限数") from None
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"{name} 需要 {n} 个有限数")
    return a


def _check(lab, mask, valid, ink, pen, planes):
    if (
        not isinstance(lab, np.ndarray)
        or lab.dtype != np.float32
        or lab.ndim != 3
        or lab.shape[2] != 3
        or 0 in lab.shape[:2]
        or not np.isfinite(lab).all()
    ):
        raise ValueError("lab 必须是有限的 float32 H×W×3")
    for name, m in (("mask", mask), ("valid", valid), ("ink", ink)):
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.shape != lab.shape[:2]:
            raise ValueError(f"{name} 必须是同尺寸 bool")
    if (
        isinstance(pen, (bool, np.bool_))
        or not isinstance(pen, (int, float, np.integer, np.floating))
        or not math.isfinite(pen)
        or pen <= 0
    ):
        raise ValueError("pen 必须是正有限数")
    if not isinstance(planes, dict) or not KEYS <= planes.keys() or not isinstance(planes["supported"], bool):
        raise ValueError("planes 缺少约定字段")
    if not planes["supported"]:
        return None
    dark, light = _vec(planes["dark_lab"], 3, "dark_lab"), _vec(planes["light_lab"], 3, "light_lab")
    d = planes["darkness"]
    if (
        not isinstance(d, np.ndarray)
        or d.shape != lab.shape[:2]
        or d.dtype != np.float32
        or not np.isfinite(d).all()
        or d.min() < 0
        or d.max() > 1
    ):
        raise ValueError("darkness 必须是同尺寸 0..1 float32")
    normal = None if planes["normal"] is None else _vec(planes["normal"], 2, "normal")
    if normal is not None and math.hypot(*normal) == 0:
        raise ValueError("normal 不能为零向量")
    width = float(_vec([planes["width"]], 1, "width")[0])
    if width < 0:
        raise ValueError("width 不能为负")
    return dark, light, d.astype(np.float64), normal, width


def _out(kind, score, anomaly, alignment, reason):
    clip = lambda v: round(float(min(1.0, max(0.0, v))), 4)
    return {
        "kind": kind,
        "score": clip(score),
        "anomaly": clip(anomaly),
        "alignment": clip(alignment),
        "reason": reason,
    }


def _same_hue(ab, ref):
    c, r = math.hypot(*ab), math.hypot(*ref)
    if c < 6:
        return True  # 近白或近灰的高光、深影
    return r > 0 and (ab[0] * ref[0] + ab[1] * ref[1]) / (c * r) >= HUE


def _contour(m):
    return m & ~ndimage.binary_erosion(m, EIGHT, border_value=0)


def _along(cand, normal):
    """候选主轴与明暗交界切向的一致度，乘以细长度。"""
    ys, xs = np.nonzero(cand)
    if normal is None or len(xs) < 3:
        return 0.0
    dx, dy = xs - xs.mean(), ys - ys.mean()
    sxx, syy, sxy = float((dx * dx).mean()), float((dy * dy).mean()), float((dx * dy).mean())
    half, rad = (sxx + syy) / 2, math.hypot((sxx - syy) / 2, sxy)
    if half + rad <= 0:
        return 0.0
    theta = 0.5 * math.atan2(2 * sxy, sxx - syy)
    nx, ny = normal / math.hypot(*normal)
    elong = 1 - math.sqrt(max(half - rad, 0.0) / (half + rad))
    return elong * abs(-ny * math.cos(theta) + nx * math.sin(theta))


def _alignment(cand, window, d, normal, tol, residual, ref, luminance):
    # A round stain beside an existing shadow does not inherit its direction.
    # Use the magnitude of the unexplained colour, rather than mask membership.
    signal = np.minimum(residual, np.percentile(residual[cand], 90))
    m, w = signal[window], d[window]
    sm, sw = m.std(), w.std()
    corr = (
        0.0
        if sm < 1e-6 or sw < 1e-6
        else max(0.0, float(((m - m.mean()) * (w - w.mean())).mean() / (sm * sw)))
    )
    term = (d >= 0.5) & ndimage.binary_dilation(d < 0.5, EIGHT) & window
    dark = ref & (d >= 0.5)
    lit = ref & (d < 0.5)
    if not dark.any() or not lit.any() or not term.any():
        return 0.0
    # Require visible evidence for both banks: an extrapolated plane alone
    # must not pass through a different material and become a painted edge.
    if np.median(luminance[lit]) - np.median(luminance[dark]) < 4.0:
        return 0.0
    real = (
        term
        & ndimage.binary_dilation(dark, EIGHT, iterations=max(1, round(0.5 * tol)))
        & ndimage.binary_dilation(lit, EIGHT, iterations=max(1, round(0.5 * tol)))
    )
    if not real.any():
        return 0.0
    contact = float((ndimage.distance_transform_edt(~real)[_contour(cand)] <= tol).mean())
    along = _along(cand, normal)
    # A line-shaped residue needs both tangent agreement and proximity.
    # Broad or diffuse residues can instead be supported by both a
    # level-dependent shift and a sustained edge contact.
    support = max(0.70 * along + 0.30 * corr, 0.6 * corr + 0.40 * along)
    shade = float(d[cand].mean())
    return (0.5 + 0.5 * shade) * support * min(1.0, contact * 2.8 + 0.35)


def assess(lab, mask, valid, ink, pen, planes):
    model = _check(lab, mask, valid, ink, pen, planes)
    pen = float(pen)
    cand = mask & valid & ~ink
    if not cand.any():
        return _out("uncertain", 0, 0, 0, "no_visible_pixels")
    width = model[4] if model else 0.0
    reach = int(np.clip(round(max(6 * pen, width + 2 * pen)), 8, 40))
    labels, _ = ndimage.label(valid & ~ink, EIGHT)
    own = np.isin(labels, np.unique(labels[cand]))
    window = (ndimage.distance_transform_edt(~cand) <= reach) & own
    ref = window & ~mask
    if ref.sum() < MIN_REF:
        return _out("uncertain", 0, 0, 0, "few_references")
    px = lab.astype(np.float64)
    if model:
        dark, light, d, normal, _ = model
        expected = light + d[..., None] * (dark - light)
        offset = np.median(px[ref] - expected[ref], axis=0)
        expected += offset
    else:
        expected = np.broadcast_to(np.median(px[ref], axis=0), px.shape)
    rc = np.linalg.norm(px[cand, 1:] - expected[cand, 1:], axis=1)
    rr = np.linalg.norm(px[ref, 1:] - expected[ref, 1:], axis=1)
    anomaly = (float(np.median(rc)) - float(np.percentile(rr, 75)) - FLOOR) / SCALE
    anomaly = min(1.0, max(0.0, anomaly))
    centre = np.median(px[cand], axis=0)
    contour = _contour(cand)
    touch = float(ndimage.binary_dilation(ink, EIGHT)[contour].mean())
    if touch >= 0.6:
        return _out("intent", 1 - 0.5 * anomaly, anomaly, 0, "separate_material")
    if not model:
        if anomaly >= 0.5 and abs(centre[0] - float(np.median(px[ref, 0]))) <= TONE:
            return _out("spot", anomaly, anomaly, 0, "residual_flat_surface")
        return _out("uncertain", 0, anomaly, 0, "unsupported_planes")
    lit, shade = light + offset, dark + offset
    if centre[0] > lit[0] + TONE and _same_hue(centre[1:], lit[1:]):
        return _out("intent", 1 - 0.5 * anomaly, anomaly, 0, "highlight")
    if centre[0] < shade[0] - TONE and touch >= 0.25 and _same_hue(centre[1:], shade[1:]):
        return _out("intent", 1 - 0.5 * anomaly, anomaly, 0, "contact_shadow")
    if anomaly < INTENT:
        return _out("intent", 1 - anomaly, anomaly, 0, "follows_light")
    residual = np.linalg.norm(px[..., 1:] - expected[..., 1:], axis=2)
    align = _alignment(cand, window, d, normal, max(2 * pen, width / 2 + pen), residual, ref, px[..., 0])
    if align >= ALIGNED:
        return _out("shadow", anomaly * align, anomaly, align, "residual_along_shade")
    if align <= LOOSE:
        return _out("spot", anomaly * (1 - align), anomaly, align, "residual_against_light")
    return _out("uncertain", 0.5 * anomaly, anomaly, align, "ambiguous_alignment")
