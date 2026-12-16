"""R24 paint intent: is a local colour-spot candidate a deliberate mark worth keeping?

assess(lab, mask, valid, ink, pen) studies a 12-40 px context ring around the candidate
and looks for structural reasons to keep it: it already fits a smooth gradient, it is
one piece of a longer strand or of an ink-hugging rim, it belongs to an aligned group of
highlights, or it repeats a regular decorative motif.  Brightness alone never protects.
``confidence`` belongs to the returned verdict; missing context gives a low score.
"""

from __future__ import annotations

import cv2
import numpy as np

_RING = (12, 40)
_ALIGN_DEG = 20.0
_ELONG = 1.8


def _out(protect, confidence, reason):
    value = round(float(np.clip(confidence, 0.0, 1.0)), 4)
    return {"protect": bool(protect), "confidence": value, "reason": reason}


def _check(lab, mask, valid, ink, pen):
    if not isinstance(lab, np.ndarray) or lab.ndim != 3 or lab.shape[2] != 3 or lab.dtype.kind != "f":
        raise ValueError("lab must be a float H x W x 3 array")
    shape = lab.shape[:2]
    named = [("valid", valid), ("ink", ink)] + ([] if mask is None else [("mask", mask)])
    for name, m in named:
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.shape != shape:
            raise ValueError(f"{name} must be a boolean array matching lab")
    if isinstance(pen, (bool, np.bool_)) or not isinstance(pen, (int, float, np.integer, np.floating)):
        raise ValueError("pen must be a number")  # noqa: TRY004 - invalid observation
    if not np.isfinite(pen) or pen <= 0 or not np.isfinite(lab[valid]).all():
        raise ValueError("pen must be positive and lab finite where valid")
    return np.where(valid[..., None], lab.astype(np.float64), 0.0), float(pen)


def _shape(ys, xs):
    """Centroid, principal angle in degrees [0, 180) and elongation of a pixel set."""
    y, x = ys - ys.mean(), xs - xs.mean()
    coords = np.stack((x, y))
    cov = np.einsum("ij,kj->ik", coords, coords) / len(xs) + np.eye(2) / 12.0
    w, v = np.linalg.eigh(cov)
    angle = float(np.degrees(np.arctan2(v[1, 1], v[0, 1])) % 180.0)
    return (
        (float(ys.mean()), float(xs.mean())),
        angle,
        float(np.sqrt(w[1] / w[0])),
        len(xs),
    )


def _gap(a, b):
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _background(lab, fit, where):
    """Robust quadratic Lab field fitted on ``fit`` and evaluated on ``where``."""
    ys, xs = np.nonzero(where)
    cy, cx, s = ys.mean(), xs.mean(), max(int(np.ptp(ys)), int(np.ptp(xs)), 1)

    def basis(yy, xx):
        u, v = (xx - cx) / s, (yy - cy) / s
        return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], 1)

    fy, fx = np.nonzero(fit)
    a, values = basis(fy, fx), lab[fy, fx]
    keep = np.ones(len(fy), bool)
    for _ in range(3):
        coef = np.linalg.lstsq(a[keep], values[keep], rcond=None)[0]
        res = np.linalg.norm(values - np.einsum("ij,jk->ik", a, coef), axis=1)
        sigma = max(0.75, 1.4826 * float(np.median(res[keep])))
        if (res <= 3.0 * sigma).sum() >= 12:
            keep = res <= 3.0 * sigma
    pred = np.zeros_like(lab)
    pred[ys, xs] = np.einsum("ij,jk->ik", basis(ys, xs), coef)
    return pred, sigma


def _auto(lab, free, pen):
    """Without a mask, take the strongest deviation from a smooth local field."""
    if not free.any():
        return np.zeros_like(free)
    w, k = free.astype(np.float64), max(3.0 * pen, 6.0)
    den = np.maximum(cv2.GaussianBlur(w, (0, 0), k), 1e-6)
    bg = np.stack([cv2.GaussianBlur(lab[..., c] * w, (0, 0), k) / den for c in range(3)], 2)
    dev = np.where(free, np.linalg.norm(lab - bg, axis=2), 0.0)
    thr = max(6.0, 4.0 * 1.4826 * float(np.median(dev[free])))
    n, labels = cv2.connectedComponents((dev > thr).astype(np.uint8), connectivity=8)
    if n < 2:
        return np.zeros_like(free)
    sums = np.bincount(labels.ravel(), dev.ravel(), minlength=n)[1:]
    best = labels == 1 + int(np.argmax(sums))
    return best & (dev >= 0.5 * float(dev[best].max()))  # drop the blur halo around the spot


def assess(lab, mask, valid, ink, pen) -> dict:
    lab, pen = _check(lab, mask, valid, ink, pen)
    free = valid & ~ink
    cand = (_auto(lab, free, pen) if mask is None else mask) & free
    if not cand.any():
        return _out(False, 0.05, "no_candidate")
    area = int(cand.sum())
    radius = int(np.clip(round(2.0 * np.sqrt(area / np.pi) + 4.0 * pen), *_RING))
    dist = cv2.distanceTransform((~cand).astype(np.uint8), cv2.DIST_L2, 5)
    near = free & ~cand & (dist <= radius)
    fit = near & (dist > 1.5)
    if fit.sum() < max(30, area):
        return _out(False, 0.1, "insufficient_context")
    pred, sigma = _background(lab, fit, near | cand)
    res = lab - pred
    off = res[cand].mean(0)
    contrast, spread = (
        float(np.linalg.norm(off)),
        float(np.median(np.linalg.norm(res[cand], axis=1))),
    )
    floor = max(3.0 * sigma, 2.0)
    if spread < floor:
        return _out(True, 0.5 + 0.4 * (1.0 - spread / floor), "smooth_gradient")
    if contrast < floor:
        return _out(False, 0.45, "incoherent_spot")
    unit, tol = off / contrast, max(floor, 0.35 * contrast)
    like = near & (np.linalg.norm(res - off, axis=2) <= tol) & (np.sum(res * unit, axis=2) >= 0.5 * contrast)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(like.astype(np.uint8), connectivity=8)
    touch = cv2.dilate(cand.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    centre, angle, elong, _ = _shape(*np.nonzero(cand))
    streak, siblings = cand.copy(), []
    for i in range(1, n):
        part = labels == i
        if (part & touch).any():
            streak |= part
        elif 0.25 * area <= stats[i, cv2.CC_STAT_AREA] <= 4.0 * area:
            siblings.append(_shape(*np.nonzero(part)))
    votes = []
    extra = streak & ~cand
    if extra.any():
        reach = float(dist[extra].max())
        if streak.sum() >= 1.5 * area and _shape(*np.nonzero(streak))[2] >= 2.5 and reach >= 0.4 * radius:
            score = 0.55 + 0.35 * min(1.0, reach / radius)
            near_ink = np.zeros_like(ink)
            if ink.any():
                near_ink = cv2.distanceTransform((~ink).astype(np.uint8), cv2.DIST_L2, 5) <= 2.0 * pen
            hug = near_ink[streak].mean() >= 0.7
            if hug and abs(off[0]) >= 0.6 * contrast:
                votes.append((score, "ink_rim"))
            elif not hug:  # a chroma band hugging ink looks like bleed, not intent
                votes.append((score, "continuous_strand"))
    aligned = [s for s in siblings if s[2] >= _ELONG and _gap(s[1], angle) <= _ALIGN_DEG]
    if elong >= _ELONG and len(aligned) >= 2:
        votes.append((min(0.9, 0.5 + 0.12 * len(aligned)), "aligned_highlight_group"))
    if len(siblings) >= 3:
        pts = np.array([centre] + [s[0] for s in siblings])
        gaps = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(gaps, np.inf)
        nn, sizes = gaps.min(1), np.array([area] + [s[3] for s in siblings], float)
        if nn.std() <= 0.35 * nn.mean() and sizes.std() <= 0.5 * sizes.mean():
            votes.append((min(0.85, 0.45 + 0.08 * len(siblings)), "repeated_texture"))
    if votes:
        return _out(True, *max(votes))
    return _out(False, min(0.8, 0.45 + 0.03 * contrast / sigma), "isolated_spot")
