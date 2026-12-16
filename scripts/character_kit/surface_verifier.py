"""Truth-free self-check of one trial colour repair against its own surroundings.

Evidence for ranking candidates, not a safety gate. The seam across the
candidate boundary must weaken while the painted area keeps its fine value
structure, its light trend, its keylines and the surrounding palette.
Smoothness alone never wins: a flatter patch that loses detail is damage.
Arrays are one local crop: Lab is HxWx3 float CIELAB D65, masks are bool.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

from .pigment_scan import distance, grow, norm

KINDS = {"spot": 0.5, "bleed": 0.5, "shadow": 0.35}  # weight of L* in palette distance
CHANGE = 0.05
SEAM_FLOOR = 1.5
DAMAGE_LIMIT = 0.35
MIN_GAIN = 0.3


def _check(before, after, mask, valid, ink, pen, kind):
    if kind not in KINDS:
        raise ValueError("kind must be spot, bleed or shadow")
    if (
        isinstance(pen, bool)
        or not isinstance(pen, (int, float, np.integer, np.floating))
        or not math.isfinite(pen)
        or pen <= 0
    ):
        raise ValueError("pen must be a positive finite number")
    a, b = np.asarray(before), np.asarray(after)
    if not (np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number)):
        raise ValueError("before and after must be numeric Lab")
    if a.ndim != 3 or a.shape[2] != 3 or a.shape != b.shape or not a.size:
        raise ValueError("before and after must be matching HxWx3 Lab")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Lab values must be finite")
    for m in (mask, valid, ink):
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.shape != a.shape[:2]:
            raise ValueError("mask, valid and ink must be bool arrays of the image size")
    if not mask.any():
        raise ValueError("The candidate mask is empty")
    return a.astype(np.float32), b.astype(np.float32)


def _lowpass(values, weight, sigma):
    """Normalised Gaussian blur that only reads pixels of one side."""
    w = weight.astype(np.float32)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    if values.ndim == 3:
        w, den = w[..., None], den[..., None]
    return cv2.GaussianBlur(values * w, (0, 0), sigma) / np.maximum(den, 1e-6)


def _pairs(mask, clean, labels, pen):
    """Inner band pixel, its nearest outside pixel and the mirror point beyond it.

    Pairs never cross ink: all three points must share one clean component.
    """
    outer = ~mask & clean
    if not outer.any():
        return None
    depth = max(3.0, 3.0 * pen)
    inner = mask & clean & (distance(mask) <= depth)
    gap, (oy, ox) = ndimage.distance_transform_edt(~outer, return_indices=True)
    py, px = np.nonzero(inner)
    qy, qx = oy[py, px], ox[py, px]
    keep = (gap[py, px] <= depth + 1.5) & (labels[py, px] == labels[qy, qx])
    py, px, qy, qx = py[keep], px[keep], qy[keep], qx[keep]
    if len(py) < 8:
        return None
    h, w = mask.shape
    my, mx = 2 * qy - py, 2 * qx - px
    ok = (my >= 0) & (my < h) & (mx >= 0) & (mx < w)
    my, mx = np.where(ok, my, qy), np.where(ok, mx, qx)
    ok &= outer[my, mx] & (labels[my, mx] == labels[qy, qx])
    # Without a clean mirror point the outside colour is held constant.
    return (py, px), (qy, qx), (np.where(ok, my, qy), np.where(ok, mx, qx))


def _seam(lab, mask, clean, pairs, sigma):
    """Mean step between the inside and a linear extrapolation of the outside."""
    if pairs is None:
        return math.nan
    p, o, m = pairs
    inner = _lowpass(lab, mask & clean, sigma)
    outer = _lowpass(lab, ~mask & clean, sigma)
    pred = 2 * outer[o] - outer[m]
    return float(np.mean(np.minimum(norm(inner[p] - pred), 80.0)))


def _edge(lab):
    e = np.zeros(lab.shape[:2], np.float32)
    for axis in (0, 1):
        jump = norm(np.diff(lab, axis=axis))
        n = jump.shape[axis]
        for start in (0, 1):
            side = e[start : start + n] if axis == 0 else e[:, start : start + n]
            np.maximum(side, jump, out=side)
    return e


def _slope(values, where):
    y, x = np.nonzero(where)
    if len(x) < 6:
        return None
    v = values[y, x].astype(float)
    x, y = x - x.mean(), y - y.mean()
    sxx, syy, sxy = float(np.sum(x * x)), float(np.sum(y * y)), float(np.sum(x * y))
    det = sxx * syy - sxy * sxy
    if det <= 1e-9:
        return None
    sxv, syv = float(np.sum(x * v)), float(np.sum(y * v))
    return np.array([(syy * sxv - sxy * syv) / det, (sxx * syv - sxy * sxv) / det])


def _nearest(points, palette):
    return norm(points[:, None, :] - palette[None, :, :]).min(axis=1)


def _damage(before, after, mask, valid, ink, clean, labels, changed, pen, kind, sigma):
    """Each part is 0..1; dict order breaks ties (keyline first)."""
    inside = mask & clean
    parts = dict.fromkeys(("line_loss", "new_edge", "new_colour", "trend_loss", "over_smoothed"), 0.0)
    halo = grow(ink, 1) & ~ink & mask & valid
    core = grow(halo, 1) & ink & valid
    if halo.sum() >= 4 and core.any():
        dark = np.median(before[core, 0])
        was = float(np.median(before[halo, 0]) - dark)
        now = float(np.median(after[halo, 0]) - dark)
        if was > 3:
            parts["line_loss"] = float(np.clip((was - now) / was, 0, 1))
    if inside.any():
        ga, gb = _edge(after)[inside], _edge(before)[inside]
        parts["new_edge"] = min(1.0, 3 * float(np.mean((ga > gb + 6) & (ga > 8))))
    touching = np.unique(labels[inside])
    ring = ~mask & clean & (distance(~mask) <= max(4.0, 4.0 * pen)) & np.isin(labels, touching)
    moved = changed & inside
    if moved.any() and ring.sum() >= 6:
        weight = np.array([KINDS[kind], 1, 1], np.float32)
        palette = before[ring][:: math.ceil(ring.sum() / 256)] * weight
        pick = np.flatnonzero(moved)[:: math.ceil(moved.sum() / 4096)]
        da = _nearest(after.reshape(-1, 3)[pick] * weight, palette)
        db = _nearest(before.reshape(-1, 3)[pick] * weight, palette)
        parts["new_colour"] = min(1.0, 2 * float(np.mean(da > np.maximum(db + 3, 8))))
    trend = _slope(before[..., 0], ring)
    sb, sa = _slope(before[..., 0], inside), _slope(after[..., 0], inside)
    if trend is not None and sb is not None and sa is not None:
        radius = math.sqrt(inside.sum() / math.pi)
        worse = float(norm(sa - trend) - norm(sb - trend)) * radius
        parts["trend_loss"] = float(np.clip((worse - 1.5) / 6, 0, 1))
    deep = inside & (distance(mask) > 1.5)
    if deep.sum() >= 8:
        db = (before[..., 0] - _lowpass(before[..., 0], inside, sigma))[deep]
        da = (after[..., 0] - _lowpass(after[..., 0], inside, sigma))[deep]
        energy = float(np.sum(db * db))
        rms = math.sqrt(energy / len(db))
        if rms > 0.8:
            kept = float(np.sum(da * db)) / energy
            parts["over_smoothed"] = float(np.clip(1 - kept, 0, 1)) * min(1.0, (rms - 0.8) / 1.2)
    return parts


def _result(supported, score, seam_before, seam_after, damage, reason):
    return {
        "supported": bool(supported),
        "score": float(np.clip(score, 0, 1)),
        "seam_before": float(seam_before),
        "seam_after": float(seam_after),
        "damage": float(np.clip(damage, 0, 1)),
        "reason": reason,
    }


def _receiver_damage(before, after, mask, valid, ink, clean, labels, changed, pen, sigma, fit, parts):
    """Do not demand that a repair reproduce the neighbouring paint's value pattern.

    Check the opacity against a*b*. Once the pigment direction is supported,
    separate its contribution from independent L* structure by projection.
    Use only uncontaminated receiver samples for the illumination slope.
    """
    field, _, anchors, noise = fit
    moved = changed & mask & ~ink
    anchors = anchors & clean & ~mask
    if noise > 2.75 or anchors.sum() < 10 or moved.sum() < 8:
        return {}
    residual = before - field
    depth = distance(mask)
    core = moved & (depth >= min(2, float(depth[moved].max())))
    if core.sum() < 5:
        core = moved
    drift = np.median(residual[core], axis=0)
    dye = float(norm(drift[1:]))
    amplitude = float(norm(drift))
    if dye < max(2.5, 2.2 * noise, 0.25 * amplitude):
        return {}
    chroma = np.sum(residual[..., 1:] * drift[1:], axis=-1) / (dye * dye)
    # Orthogonal distance avoids magnifying a* and b* noise in a dark
    # spill. Both projections must agree on the sign of the pigment.
    fraction = np.sum(residual * drift, axis=-1) / (amplitude * amplitude)
    error = norm(residual - drift * fraction[..., None])
    tolerance = max(2.8, noise * 3.5, 0.16 * amplitude)
    coherent = (chroma > 0.03) & (fraction > 0.03) & (fraction < 1.5) & (error < tolerance)
    share = float(coherent[moved].mean())
    old = norm(residual[moved])
    new = norm(after[moved] - field[moved])
    if (
        share < 0.70
        or np.median(new) > min(3.8, 0.42 * np.median(old))
        or np.mean(new > old + max(2.5, noise * 3)) > 0.08
    ):
        return {}
    # Do not count the dye's contrast against ink as a real highlight.
    # If a light ridge does not follow the pigment, it stays in reference.
    reference = before.copy()
    # Include untouched spill pixels in the comparison baseline only.
    # The permission check still uses the original input and writes.
    # The support test is regional. Thresholding the correction again on
    # each pixel would invent high-frequency jumps at its own threshold.
    active = mask & ~ink
    reference[active, 0] -= np.clip(fraction[active], 0, 1.5) * drift[0]
    halo = active & grow(ink)
    close = np.abs(reference[..., 0] - field[..., 0]) < max(2.2, 2 * noise)
    reference[halo & close, 0] = field[halo & close, 0]
    receiver = (mask & clean) | anchors
    corrected = _damage(reference, after, mask, valid, ink, receiver, labels, changed, pen, "bleed", sigma)
    previous = parts.copy()
    for name in ("trend_loss", "line_loss", "over_smoothed"):
        parts[name] = corrected[name]
    # Independently check the grain on the intact side. This prevents
    # a broad swatch from flattening fabric even when its pattern is
    # nearly parallel to the donor colour in Lab.
    body = moved & clean & (depth > 1.5)
    if body.sum() >= 8 and anchors.sum() >= 16:

        def texture(x, keep, where):
            high = x[..., 0] - _lowpass(x[..., 0], keep, sigma)
            return float(np.median(np.abs(high[where])))

        expected = texture(before, anchors, anchors)
        original = texture(before, mask & clean, body)
        remaining = texture(after, mask & clean, body)
        floor = min(original, expected)
        if floor > 0.95:
            parts["over_smoothed"] = max(parts["over_smoothed"], float(np.clip(1 - remaining / floor, 0, 1)))
    return {
        "unadjusted_damage": previous,
        "pigment_support": share,
        "receiver_samples": int(anchors.sum()),
        "pigment_light_shift": float(drift[0]),
    }


def assess(before, after, mask, valid, ink, pen, *, kind, breakdown=False, receiver_fit=None):
    """Compare one trial against its own input. Inputs are never modified.

    reason: outside_change | invalid_change | ink_change | unchanged |
    insufficient_context | no_seam | line_loss | new_edge | new_colour |
    trend_loss | over_smoothed | seam_kept | supported.
    """
    before, after = _check(before, after, mask, valid, ink, pen, kind)
    pen = float(pen)
    sigma = max(1.5, pen)
    clean = valid & ~grow(ink, 1)
    _, labels = cv2.connectedComponents(clean.astype(np.uint8), connectivity=4)
    pairs = _pairs(mask, clean, labels, pen)
    seam_before = _seam(before, mask, clean, pairs, sigma)
    seam_after = _seam(after, mask, clean, pairs, sigma)
    changed = norm(after - before) > CHANGE
    for where, reason in ((~mask, "outside_change"), (~valid, "invalid_change"), (ink, "ink_change")):
        if np.any(changed & where):
            return _result(False, 0, seam_before, seam_after, 1, reason)
    if not changed.any():
        return _result(False, 0, seam_before, seam_after, 0, "unchanged")
    parts = _damage(before, after, mask, valid, ink, clean, labels, changed, pen, kind, sigma)
    attribution = {}
    if receiver_fit is not None and kind == "bleed":
        attribution = _receiver_damage(
            before, after, mask, valid, ink, clean, labels, changed, pen, sigma, receiver_fit, parts
        )
    extra = {"parts": parts, **attribution} if breakdown else {}
    damage = max(parts.values())
    if not (math.isfinite(seam_before) and math.isfinite(seam_after)):
        return _result(False, 0, seam_before, seam_after, damage, "insufficient_context") | extra
    if seam_before < SEAM_FLOOR:
        return _result(False, 0, seam_before, seam_after, damage, "no_seam") | extra
    gain = (seam_before - seam_after) / seam_before
    score = max(0.0, min(1.0, gain)) * (1 - damage)
    if damage > DAMAGE_LIMIT:
        reason = max(parts, key=parts.get)
    elif gain < MIN_GAIN:
        reason = "seam_kept"
    else:
        reason = "supported"
    return _result(reason == "supported", score, seam_before, seam_after, damage, reason) | extra
