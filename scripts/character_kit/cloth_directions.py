"""Compare two-dimensional membrane hypotheses with visible tonal evidence."""

from __future__ import annotations

import cv2
import numpy as np

from . import colourspace


def plate(rgba, owners, depth, side=1300):
    """Reduce linear, premultiplied colour without borrowing hidden RGB."""
    h, w = owners.shape
    scale = min(1.0, side / max(w, h))
    shape = max(1, round(w * scale)), max(1, round(h * scale))

    def resize(a):
        return cv2.resize(a, shape, interpolation=cv2.INTER_AREA)

    alpha = colourspace.unit(rgba[:, :, 3])
    coverage = resize(alpha)
    channels = [
        resize(colourspace.decode(rgba[:, :, j]) * alpha) / np.maximum(coverage, 1e-7) for j in range(3)
    ]
    lab = colourspace.lab(np.stack(channels, axis=2).clip(0, 1))
    ids = cv2.resize(owners, shape, interpolation=cv2.INTER_NEAREST_EXACT)
    ids[coverage < 0.96] = 0
    return lab, ids, resize(colourspace.unit(depth))


def mechanical_field(ids, native, panels, field):
    """Sample a triangle only in its own visible piece, without extrapolation."""
    table = np.array([0] + [r["part_id"] for r in panels])
    index = np.zeros_like(ids, np.int32)
    if not len(field["panel_id"]):
        return np.zeros((*ids.shape, 3), "f")
    scale = np.array(ids.shape[::-1]) / native
    points = np.rint((field["vertices"] + 0.5) * scale - 0.5).astype("i")
    for i, triangle in enumerate(points, 1):
        cv2.fillConvexPoly(index, triangle, i)
    row = np.maximum(0, index - 1)
    support = (index > 0) & (table[field["panel_id"][row]] == ids)
    weights = field["quality"][row]
    # Use headless (double-angle) directions. Never smooth across a
    # material boundary or re-enable an unstable cell.
    z = np.dstack([field["axis2"][row], weights]).astype("f")
    z[~support] = 0
    valid = (z[:, :, 2] > 0.2) & (ids > 0)
    z[~valid] = 0
    return z


def _blur(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), max(0.55, sigma), borderType=cv2.BORDER_REPLICATE)


def _interior(ids, r):
    kernel = np.ones((2 * r + 1, 2 * r + 1), "u1")
    return (ids != 0) & (cv2.erode(ids, kernel) == cv2.dilate(ids, kernel))


def visual_field(lab, ids, depth):
    """Dominant local lightness tangent. Chromatic edges are weak cloth cues."""
    unit = max(ids.shape) / 1000
    L = lab[:, :, 0]
    ok = _interior(ids, max(1, round(1.5 * unit)))
    colour = np.float32(lab)
    evidence = np.zeros((*ids.shape, 3), "f")
    z = cv2.dilate(depth, np.ones((3, 3), "u1")) - cv2.erode(depth, np.ones((3, 3), "u1"))
    for radius in (1.0, 2.25, 4.0):
        sigma = radius * unit
        soft = _blur(colour, sigma)
        gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, scale=0.125)
        gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, scale=0.125)
        luma = np.hypot(gx[:, :, 0], gy[:, :, 0])
        tint = np.sqrt((gx[:, :, 1:] ** 2 + gy[:, :, 1:] ** 2).sum(2))
        # Unitless weight. A dark ridge may be a fold, but an isolated,
        # very dark keyline or a depth step cannot establish a fold.
        interior = _interior(ids, max(1, round(1.6 * sigma))) & ok
        bright = (L > 16) & (luma * sigma < 23)
        weight = interior & bright & (z < 0.09)
        score = np.minimum(1, (luma * sigma / 3) ** 0.85) * np.clip(1.6 - tint / (luma + 0.20), 0, 1) * weight
        power = luma * luma + 1e-6
        tx = (gy[:, :, 0] ** 2 - gx[:, :, 0] ** 2) / power
        ty = -2 * gx[:, :, 0] * gy[:, :, 0] / power
        group = _blur(np.dstack([score * tx, score * ty, score]), max(2 * unit, 1.65 * sigma))
        amplitude = np.linalg.norm(group[:, :, :2], axis=2)
        coherence = amplitude / (group[:, :, 2] + 1e-6)
        strength = (coherence**1.4) * np.sqrt(np.maximum(0, score * group[:, :, 2]))
        better = strength > evidence[:, :, 2]
        evidence[better, :2] = group[better, :2] / np.maximum(amplitude[better, None], 1e-6)
        evidence[better, 2] = strength[better]
    return evidence


def combine(visible, physics):
    """Mechanics may reinforce a weak visible mark, never fabricate an edge."""
    v = visible[:, :, :2]
    m = physics[:, :, :2]
    evidence = visible[:, :, 2]
    quality = physics[:, :, 2]
    alignment = np.sum(v * m, axis=2)
    allowed = (evidence > 0.025) & (quality > 0.2) & (alignment > 0.0)
    gain = np.where(allowed, quality * (1 - evidence) * np.sqrt(np.maximum(alignment, 0)), 0)
    weight = 0.35 * gain
    u = v * (1 - weight[:, :, None]) + m * weight[:, :, None]
    fused = np.zeros_like(visible)
    fused[:, :, :2] = u / np.maximum(1e-6, np.linalg.norm(u, axis=2, keepdims=True))
    fused[:, :, 2] = np.minimum(1, evidence * (1 + 0.75 * gain))
    return fused, weight


def segments(field, lab, ids, depth, *, weights=None, original=None):
    """Fit segments around directional responses with same-panel cross sections."""
    size = max(ids.shape)
    unit = size / 1000
    q = field[:, :, 2]
    r = max(2, round(unit * 3))
    # Keep local responses, including weak long shadows in near-white fabric.
    peaks = (q > 0.085) & (cv2.dilate(q, np.ones((r * 2 + 1, r * 2 + 1), "u1")) == q)
    y, x = np.nonzero(peaks)
    if not len(x):
        return []
    theta = 0.5 * np.arctan2(field[y, x, 1], field[y, x, 0])
    tangent = np.column_stack([np.cos(theta), np.sin(theta)])
    normal = tangent[:, ::-1] * [-1, 1]
    centres = np.column_stack([x, y])
    distances = np.arange(-12, 13) * max(0.8, unit)
    samples = centres[:, None, :] + distances[None, :, None] * tangent[:, None, :]

    def addresses(points):
        u, v = np.rint(points).astype(int).transpose(2, 0, 1)
        inside = (u >= 0) & (v >= 0) & (u < ids.shape[1]) & (v < ids.shape[0])
        return (v.clip(0, len(ids) - 1), u.clip(0, ids.shape[1] - 1)), inside

    positions, valid = addresses(samples)
    same = valid & (ids[positions] == ids[y, x, None])
    direction = np.sum(field[positions][:, :, :2] * field[y, x, None, :2], axis=2)
    supported = (direction > 0.35) & (q[positions] > 0.032)
    valid = same & supported
    best = np.zeros(len(y))
    left = np.zeros(len(y), int)
    right = left.copy()
    for radius in (2.5, 5.0):
        a, va = addresses(samples - normal[:, None, :] * radius * unit)
        b, vb = addresses(samples + normal[:, None, :] * radius * unit)
        keep = (
            valid
            & va
            & vb
            & (ids[a] == ids[y, x, None])
            & (ids[b] == ids[y, x, None])
            & (abs(depth[a] - depth[b]) < 0.08)
        )
        za, zb, zc = lab[a], lab[b], lab[positions]
        # A coherent step or a two-bank depression. Reject saturated trim.
        diff = za - zb
        contrast = abs(diff[:, :, 0])
        colour = np.linalg.norm(diff[:, :, 1:], axis=2)
        step = (contrast > 2.2) & (colour < np.minimum(17, 0.70 * contrast + 3)) & (contrast < 52)
        trough = np.minimum(za[:, :, 0], zb[:, :, 0]) - zc[:, :, 0]
        valley = (trough > 2) & (trough < 24) & (colour < 9)
        sign = np.sign(np.sum(np.where(keep & step, np.sign(diff[:, :, 0]), 0), axis=1))
        good = keep & ((step & (diff[:, :, 0] * sign[:, None] > 0)) | valley)
        # Permit isolated weak contrast samples only along a continuous owned path.
        near = good.copy()
        near[:, 1:-1] |= good[:, 2:] & good[:, :-2] & same[:, 1:-1]
        a_count = np.cumprod(near[:, 12::-1], axis=1).sum(1)
        b_count = np.cumprod(near[:, 12:], axis=1).sum(1)
        total = a_count + b_count - 1
        w = np.where((total >= 9) & (np.minimum(a_count, b_count) >= 3), total * q[y, x], 0.0)
        update = w > best
        best[update] = w[update]
        left[update] = 13 - a_count[update]
        right[update] = 11 + b_count[update]
    out = []
    taken = np.zeros_like(ids, "u1")
    for i in np.argsort(-best, kind="stable"):
        if best[i] <= 0:
            break
        if taken[y[i], x[i]]:
            continue
        start, end = np.rint(samples[i, [left[i], right[i]]]).astype(int)
        cv2.line(taken, tuple(start), tuple(end), 1, max(3, round(8 * unit)))
        out.append(
            {
                "part_id": int(ids[y[i], x[i]]),
                "start": start.tolist(),
                "end": end.tolist(),
                "at": [int(x[i]), int(y[i])],
                "visual_strength": round(
                    float((original if original is not None else field)[y[i], x[i], 2]), 4
                ),
                "mechanical_weight": round(float(weights[y[i], x[i]]), 4) if weights is not None else 0.0,
            }
        )
    return out
