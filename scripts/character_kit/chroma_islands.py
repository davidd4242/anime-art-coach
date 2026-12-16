"""Vectorized multi-scale detector for isolated chromatic blotches on a tile.

Single entry point ``find(lab, valid, ink, pen) -> list[dict]``.
Uses symmetric opposed-pair chromatic residuals across multiple radii plus
planar local-ring closure verification to detect both low-contrast and obvious
isolated chromatic stains while ignoring luminance/chroma gradients, specular
highlights, lineart, open stripes, and invalid borders. Candidates are
observation proposals only and never authorize colour edits.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_MAX_CANDIDATES = 64
_SEED_THRESH = 3.5
_MIN_PLANE_DAB = 3.8
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def _validate(lab, valid, ink, pen):
    if (
        not isinstance(lab, np.ndarray)
        or lab.ndim != 3
        or lab.shape[2] != 3
        or not np.issubdtype(lab.dtype, np.floating)
    ):
        raise ValueError("lab must be an H x W x 3 floating numpy array")
    h, w = lab.shape[:2]
    if not isinstance(valid, np.ndarray) or valid.shape != (h, w) or valid.dtype != np.bool_:
        raise ValueError("valid must be an H x W bool numpy array")
    if not isinstance(ink, np.ndarray) or ink.shape != (h, w) or ink.dtype != np.bool_:
        raise ValueError("ink must be an H x W bool numpy array")
    if isinstance(pen, (bool, np.bool_)) or not math.isfinite(float(pen)) or float(pen) <= 0.0:
        raise ValueError("pen must be a positive finite float")
    return np.asarray(lab, dtype=np.float32), valid, ink, float(pen)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _masked_smooth(lab: np.ndarray, mask: np.ndarray, sigma: float = 0.7) -> np.ndarray:
    m_f = mask.astype(np.float32)
    safe = np.where(mask[..., None], lab, 0.0).astype(np.float32)
    den = cv2.GaussianBlur(m_f, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    num = cv2.GaussianBlur(safe, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return np.where(den[..., None] > 0.25, num / np.maximum(den[..., None], 1e-6), safe).astype(np.float32)


def _sym_scale(ab: np.ndarray, lum: np.ndarray, clean: np.ndarray, r: int) -> np.ndarray:
    """Symmetric 4-axis opposed-pair chromatic residual at radius r (zero on linear gradients/edges)."""
    h, w = clean.shape
    d = max(1, round(r / math.sqrt(2.0)))
    min_res = np.full((h, w), np.inf, dtype=np.float32)
    ok_cnt = np.zeros((h, w), dtype=np.uint8)
    for dy, dx in ((0, r), (r, 0), (d, d), (d, -d)):
        ay, ax = abs(dy), abs(dx)
        if h <= 2 * ay or w <= 2 * ax:
            continue
        mid = np.s_[ay : h - ay, ax : w - ax]
        p1 = np.s_[ay - dy : h - ay - dy, ax - dx : w - ax - dx]
        p2 = np.s_[ay + dy : h - ay + dy, ax + dx : w - ax + dx]
        ok = clean[mid] & clean[p1] & clean[p2]
        if not ok.any():
            continue
        ab_m, ab_1, ab_2 = ab[mid], ab[p1], ab[p2]
        d1, d2 = ab_m - ab_1, ab_m - ab_2
        n1 = np.hypot(d1[..., 0], d1[..., 1])
        n2 = np.hypot(d2[..., 0], d2[..., 1])
        cos_a = np.clip(
            (d1[..., 0] * d2[..., 0] + d1[..., 1] * d2[..., 1]) / (n1 * n2 + 1e-6),
            0.0,
            1.0,
        )
        res = np.minimum(n1, n2) * cos_a
        ab_b = 0.5 * (ab_1 + ab_2)
        cb = np.hypot(ab_b[..., 0], ab_b[..., 1])
        cp = np.hypot(ab_m[..., 0], ab_m[..., 1])
        cross = np.abs(ab_m[..., 0] * ab_b[..., 1] - ab_m[..., 1] * ab_b[..., 0]) / (cb + 1e-6)
        is_hi = (lum[mid] - 0.5 * (lum[p1] + lum[p2]) > 6.0) & (cp < cb + 1.0) & (cross < 3.0)
        res = np.where(is_hi, 0.0, res)
        cur = min_res[mid]
        min_res[mid] = np.where(ok, np.minimum(cur, res), cur)
        ok_cnt[mid] += ok.astype(np.uint8)
    return np.where(ok_cnt == 4, min_res, 0.0).astype(np.float32)


def _planar_score(
    lab_sub: np.ndarray, comp: np.ndarray, ring_clean: np.ndarray, clean_frac: float
) -> float | None:
    """Verify component chroma residual against a local 1st-order Lab plane fit on ring_clean."""
    ry, rx = np.nonzero(ring_clean)
    cy, cx = np.nonzero(comp)
    if len(ry) < 8 or len(cy) == 0:
        return None
    mx, my = float(cx.mean()), float(cy.mean())
    octants = np.floor((np.arctan2(ry - my, rx - mx) + math.pi) / (math.pi / 4.0)).astype(int) % 8
    if len(np.unique(octants)) < 6:
        return None
    X_r = np.column_stack((np.ones(len(rx)), rx - mx, ry - my))
    Y_r = lab_sub[ry, rx].astype(float)
    beta = np.linalg.lstsq(X_r, Y_r, rcond=None)[0]
    err_r = Y_r - np.einsum("ij,jk->ik", X_r, beta)
    ring_err = float(np.median(np.hypot(err_r[:, 1], err_r[:, 2])))
    pred_c = np.einsum("ij,jk->ik", np.column_stack((np.ones(len(cx)), cx - mx, cy - my)), beta)
    obs_c = lab_sub[cy, cx].astype(float)
    diff_c = obs_c - pred_c
    med_dab = float(math.hypot(float(np.median(diff_c[:, 1])), float(np.median(diff_c[:, 2]))))
    if med_dab < _MIN_PLANE_DAB or med_dab < 2.2 * ring_err + 1.5:
        return None
    ab_hat, ab_obs = np.median(pred_c[:, 1:], axis=0), np.median(obs_c[:, 1:], axis=0)
    c_hat, c_obs = float(math.hypot(*ab_hat)), float(math.hypot(*ab_obs))
    cross = abs(float(ab_obs[0] * ab_hat[1] - ab_obs[1] * ab_hat[0])) / (c_hat + 1e-6)
    if float(np.median(diff_c[:, 0])) > 6.0 and c_obs < c_hat + 1.0 and cross < 3.0:
        return None
    s_de = 1.0 - math.exp(-max(0.0, med_dab - 2.5) / 7.0)
    s_snr = min(1.0, (med_dab / max(ring_err, 0.8)) / 6.0)
    return round(float(np.clip(s_de * (0.55 + 0.45 * s_snr) * clean_frac, 0.01, 1.0)), 4)


def find(lab, valid, ink, pen) -> list[dict]:
    """Return up to 64 isolated chromatic blotch proposals relative to the input tile."""
    lab_f, valid, ink, pw = _validate(lab, valid, ink, pen)
    h, w = valid.shape
    clean = valid & np.isfinite(lab_f).all(axis=2) & ~ink
    valid_area = int(clean.sum())
    if min(h, w) < 12 or valid_area < 36:
        return []
    # Keep the measured core dominant. Otherwise a small stain can be outvoted by its own blur.
    sm = 0.45 * _masked_smooth(lab_f, clean) + 0.55 * np.where(clean[..., None], lab_f, 0)
    lum, ab = sm[..., 0], sm[..., 1:]
    max_r = max(6, min(h, w) // 3)
    radii = sorted(
        {
            int(np.clip(r, 4, max_r))
            for r in (
                round(2.5 * pw),
                round(5.5 * pw),
                round(11.0 * pw),
                round(20.0 * pw),
            )
            if r <= max_r + 2
        }
    )
    if len(radii) < 2:
        radii = sorted({max(4, max_r // 2), max_r})
    res_map = np.zeros((h, w), dtype=np.float32)
    for r in radii:
        res_map = np.maximum(res_map, _sym_scale(ab, lum, clean, r))
    cand = clean & (res_map >= _SEED_THRESH)
    if not cand.any():
        return []
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    min_area, max_area = max(5, round(1.5 * pw)), max(6, int(0.22 * valid_area))
    r_in = max(1, round(0.7 * pw))
    r_out = r_in + max(3, round(1.5 * pw))
    k_in, k_out = _disk(r_in), _disk(r_out)
    out = []
    for idx in range(1, n_cc):
        x, y, bw, bh, area = (int(stats[idx, k]) for k in range(5))
        if area < min_area or area > max_area or x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
            continue
        pad = r_out + 2
        l, t, r_b, b_b = (
            max(0, x - pad),
            max(0, y - pad),
            min(w, x + bw + pad),
            min(h, y + bh + pad),
        )
        comp = cc[t:b_b, l:r_b] == idx
        comp_u8 = comp.astype(np.uint8)
        border = (cv2.dilate(comp_u8, _CROSS) > 0) & ~comp
        if (
            float(ink[t:b_b, l:r_b][border].mean()) >= 0.45
            or float(valid[t:b_b, l:r_b][border].mean()) < 0.85
        ):
            continue
        ring = (cv2.dilate(comp_u8, k_out) > 0) & ~(cv2.dilate(comp_u8, k_in) > 0)
        ring_clean = ring & clean[t:b_b, l:r_b]
        clean_frac = float(ring_clean.sum()) / max(1, int(ring.sum()))
        if clean_frac < 0.65:
            continue
        score = _planar_score(lab_f[t:b_b, l:r_b], comp, ring_clean, clean_frac)
        if score is not None:
            out.append(
                {
                    "x": x,
                    "y": y,
                    "mask": (cc[y : y + bh, x : x + bw] == idx).copy(),
                    "score": score,
                }
            )
    out.sort(key=lambda d: (-d["score"], d["y"], d["x"]))
    return out[:_MAX_CANDIDATES]
