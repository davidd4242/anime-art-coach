"""Receiver-side evidence for an explicit colour mask, without reference art.

Infer the nearest continuous material and a tangential lightness correction.
All measurements use only the source and the original local selection.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pigment_scan import distance, norm, surface


def contacted_bank(frame, mask, previous):
    """Estimate the immediate host if a wider neighbourhood chose another side."""
    ring = (distance(~mask) <= 1.5) & frame.valid & ~mask & ~frame.ink
    if int(ring.sum()) < 12:
        return None
    lab = frame.lab
    swatch = np.median(lab[ring], axis=0)
    near = norm(lab - swatch) < 7
    if near[ring].mean() < 0.72:
        return None
    if previous is None or np.median(norm(previous[0][mask] - swatch)) < 10:
        return None
    # Check the direction of the emitted pigment against the other
    # observed colour. Return nothing if there is only one plausible face.
    step = previous[0] - swatch
    signal = lab - swatch
    alpha = np.sum(step * signal, axis=2) / np.maximum(0.01, np.sum(step * step, axis=2))
    off = norm(signal - alpha[..., None] * step)
    coherent = (alpha > 0.08) & (alpha < 0.96) & (off < np.maximum(3.5, 0.12 * norm(step)))
    if np.mean(coherent[mask]) < 0.65 or np.median(norm(step[mask, 1:])) < 6:
        return None
    candidate = surface(frame, mask, reference=swatch)
    if candidate is None or candidate[3] > 2.75 or candidate[2].sum() < 8:
        return None
    if np.median(norm(candidate[0][mask] - swatch)) > 4:
        return None
    return candidate


def agree(frame, mask, wide, near, donor, receiver):
    """Both measured colours must agree with the proposed direction."""
    for point, fit in ((donor, wide), (receiver, near)):
        x, y = point
        if frame.ink[y, x] or not frame.valid[y, x] or mask[y, x]:
            return False
        if norm(frame.lab[y, x] - np.median(fit[0][mask], axis=0)) > 6:
            return False
    return True


def _tangent_pairs(inside, outside, alpha, residual, darkness):
    """Opposite endpoints must have the same shade. Slices never wrap around."""
    h, w = inside.shape
    ratios = []
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1), (-1, 1), (-1, -1), (-1, 0), (0, -1)):
        for radius in (1, 2):
            u, v = dx * radius, dy * radius
            y, x = max(0, -v), max(0, -u)
            bottom, right = min(h, h - v), min(w, w - u)
            if bottom <= y or right <= x:
                continue
            a = np.s_[y:bottom, x:right]
            b = np.s_[y + v : bottom + v, x + u : right + u]
            valid = inside[a] & outside[b] & (np.abs(darkness[a] - darkness[b]) < 0.08)
            amount = alpha[a] - alpha[b]
            change = residual[a] - residual[b]
            use = valid & (amount > 0.45) & (np.abs(change) < 4.0)
            if use.any():
                ratios.extend((change[use] / amount[use]).tolist())
    return np.asarray(ratios)


def _tint_slope(lum, mask, outside, alpha):
    """Fit L = a + bx + cy + tint*opacity without flattening the residual."""
    ring = outside & (distance(~mask) < 5)
    if ring.sum() < 12:
        return None
    y, x = np.nonzero(mask | ring)
    values = lum[y, x].astype(float)
    opacity = np.where(mask[y, x], alpha[y, x], 0.0)
    columns = [np.ones_like(values)]
    for axis in (x, y):
        columns.append((axis - axis.mean()) / max(1.0, float(axis.std())))
    design = np.column_stack([*columns, opacity])
    weight = np.ones(len(values))
    for _ in range(4):
        coeff, _, rank, _ = np.linalg.lstsq(weight[:, None] * design, weight * values, rcond=None)
        if rank < 4:
            return None
        error = values - np.einsum("ij,j->i", design, coeff)
        weight = 1 / np.sqrt(1 + (error / 0.75) ** 2)
    if np.median(np.abs(error)) > 1.35:
        return None
    return float(coeff[-1])


def soft_light(frame, mask, active, planes, fit):
    """Subtract only the value tint corroborated along the intact shadow edge."""
    if not planes["supported"] or planes["reason"] != "soft_shadow_plane" or fit is None:
        return None
    field, _, _, sigma = fit
    dark = planes["darkness"]
    if sigma > 2.5 or planes["score"] < 0.55 or np.median(dark[active]) < 0.6:
        return None
    lab = frame.lab
    chroma = lab[..., 1:] - field[..., 1:]
    depth = distance(mask)
    inner = active & (depth >= min(2.0, depth.max()))
    if inner.sum() < 6:
        return None
    axis = np.median(chroma[inner], axis=0)
    if norm(axis) < max(4.0, 3 * sigma):
        return None
    alpha = np.clip(np.sum(chroma * axis, axis=2) / np.sum(axis**2), 0.0, 1.08)
    light = dark * planes["dark_lab"][0] + (1 - dark) * planes["light_lab"][0]
    outside = frame.valid & ~frame.ink & ~mask & (norm(lab - field) < max(4.5, 3 * sigma))
    rates = _tangent_pairs(active, outside, alpha, lab[..., 0] - light, dark)
    if rates.size < 12:
        return None
    bias = float(np.median(rates))
    spread = float(np.median(np.abs(rates - bias)))
    if abs(bias) > 3.1 or spread > 1.65 or abs(bias) < 0.3:
        return None
    independent = _tint_slope(lab[..., 0], mask, outside, alpha)
    if independent is None or independent * bias <= 0 or abs(independent - bias) > max(0.65, 1.5 * spread):
        return None
    tangent = bias
    bias = float(np.clip(independent, -3.1, 3.1))
    # Smoothly turn off at the true light/shade transition. No spatial
    # smoothing of the actual surface or its original texture.
    t = np.clip((dark - 0.5) * 4.0, 0.0, 1.0)
    weight = t * t * (3 - 2 * t)
    estimated = lab[..., 0] - weight * alpha * bias
    # Near a soft ramp, even sub-L* rounding can split one level crossing
    # into several. Correct only the sub-unit residual around its existing
    # slope and never carry a bright plane or an ink pixel across the ramp.
    if sigma < 1.0:
        usable = (active | outside) & (dark > 0.5) & (np.abs(estimated - field[..., 0]) < 2.25)
        scale = max(1.0, frame.pen)
        total = cv2.GaussianBlur(usable.astype("f"), (0, 0), scale)
        trend = cv2.GaussianBlur((estimated - field[..., 0]) * usable, (0, 0), scale) / np.maximum(
            total, 0.01
        )
        correction = field[..., 0] + trend - estimated
        eligible = active & usable & (total > 0.65)
        estimated[eligible] += np.clip(correction[eligible], -0.55, 0.55)
    return np.clip(estimated, 0, 100), {
        "pairs": int(rates.size),
        "bias": bias,
        "tangent": tangent,
        "scatter": spread,
    }
