"""Linear-RGB spill unmixing using intact same-side witness gradients.

Estimates smooth local receiver and donor trends from intact pixels outside
the candidate mask, solves per-pixel mixing ratios alpha in linear light, and
applies Tikhonov-regularized restoration strictly inside the fitted subset.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

MIN_SURFACE_LAB = 8.0
MIN_SURFACE_RGB = 0.04
MIN_ALPHA = 0.05
MAX_ALPHA_RAW = 1.20
UNMIX_LAMBDA = 0.04
NEAR_FULL_ALPHA = 0.90


def _norm(arr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(arr * arr, axis=-1))


def _lin_to_lab(rgb_lin: np.ndarray) -> np.ndarray:
    c = np.clip(rgb_lin, 0.0, 1.0)
    srgb = np.where(
        c <= 0.0031308,
        12.92 * c,
        1.055 * np.power(np.maximum(c, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    return cv2.cvtColor(srgb.astype(np.float32), cv2.COLOR_RGB2Lab)


def _edge_map(lab: np.ndarray) -> np.ndarray:
    h, w = lab.shape[:2]
    edge = np.zeros((h, w), dtype=np.float32)
    if h > 1:
        jump = _norm(np.diff(lab, axis=0))
        np.maximum(edge[:-1], jump, out=edge[:-1])
        np.maximum(edge[1:], jump, out=edge[1:])
    if w > 1:
        jump = _norm(np.diff(lab, axis=1))
        np.maximum(edge[:, :-1], jump, out=edge[:, :-1])
        np.maximum(edge[:, 1:], jump, out=edge[:, 1:])
    return edge


def _parse_xy(pt: object, h: int, w: int) -> tuple[int, int] | None:
    if pt is None or not isinstance(pt, (tuple, list, np.ndarray)) or len(pt) != 2:
        return None
    x_raw, y_raw = pt[0], pt[1]
    if isinstance(x_raw, bool) or isinstance(y_raw, bool):
        return None
    if not (isinstance(x_raw, (int, np.integer)) and isinstance(y_raw, (int, np.integer))):
        return None
    x, y = int(x_raw), int(y_raw)
    if x < 0 or x >= w or y < 0 or y >= h:
        return None
    return (x, y)


def _solve_3x3(m: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """Closed-form 3x3 solver avoiding BLAS matmul warnings on macOS."""
    a, b, c = float(m[0, 0]), float(m[0, 1]), float(m[0, 2])
    d, e, f = float(m[1, 0]), float(m[1, 1]), float(m[1, 2])
    g, h, k = float(m[2, 0]), float(m[2, 1]), float(m[2, 2])
    c00, c01, c02 = e * k - f * h, -(d * k - f * g), d * h - e * g
    c10, c11, c12 = -(b * k - c * h), a * k - c * g, -(a * h - b * g)
    c20, c21, c22 = b * f - c * e, -(a * f - c * d), a * e - b * d
    det = a * c00 + b * c01 + c * c02
    if not math.isfinite(det) or abs(det) < 1e-12:
        return None
    inv = np.array([[c00, c10, c20], [c01, c11, c21], [c02, c12, c22]], dtype=np.float64) / det
    return np.sum(inv[:, :, None] * rhs[None, :, :], axis=1)


def _same_side_support(
    clean_out: np.ndarray,
    lab: np.ndarray,
    edge: np.ndarray,
    dist_mask: np.ndarray,
    wit: tuple[int, int],
    other: tuple[int, int],
    mask_diag: float,
    pen: float,
) -> np.ndarray:
    wx, wy = wit
    ox, oy = other
    c_self = lab[wy, wx]
    c_other = lab[oy, ox]
    w_dist = float(_norm(c_other - c_self))
    d_self = _norm(lab - c_self)
    d_other = _norm(lab - c_other)
    same_side = clean_out & (d_self < 0.75 * d_other + 2.0) & (d_self < max(18.0, 0.70 * w_dist))

    comp = np.zeros_like(clean_out)
    for cap in (max(6.0, min(14.0, 0.35 * w_dist)), max(12.0, 0.55 * w_dist)):
        allowed = same_side & (edge < cap)
        allowed[wy, wx] = True
        _, cc = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
        comp = cc == cc[wy, wx]
        if int(comp.sum()) >= 6:
            break

    h, w = clean_out.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    r_local = max(14.0, 6.0 * pen, 0.75 * mask_diag)
    r_wit = max(10.0, 4.0 * pen)
    local = comp & ((dist_mask <= r_local) | (np.hypot(xx - wx, yy - wy) <= r_wit))
    far = local & (dist_mask > 1.2)
    return far if int(far.sum()) >= 6 else local


def _fit_plane(
    rgb_f: np.ndarray,
    pts_mask: np.ndarray,
    dist_mask: np.ndarray,
    eval_y: np.ndarray,
    eval_x: np.ndarray,
    reg: float,
) -> tuple[np.ndarray, float]:
    ys, xs = np.nonzero(pts_mask)
    sample = rgb_f[ys, xs].astype(np.float64)
    xf = xs.astype(np.float64)
    yf = ys.astype(np.float64)
    w0 = 1.0 / (1.0 + (dist_mask[ys, xs].astype(np.float64) / 14.0) ** 2)
    w0_sum = max(float(np.sum(w0)), 1e-12)
    x0 = float(np.sum(w0 * xf)) / w0_sum
    y0 = float(np.sum(w0 * yf)) / w0_sum
    dx = xf - x0
    dy = yf - y0

    w = w0.copy()
    coef = None
    err = np.zeros(len(xs), dtype=np.float64)
    for _ in range(2):
        s00 = float(np.sum(w))
        if s00 <= 1e-12:
            break
        s01 = float(np.sum(w * dx))
        s02 = float(np.sum(w * dy))
        s11 = float(np.sum(w * dx * dx)) + reg * s00
        s12 = float(np.sum(w * dx * dy))
        s22 = float(np.sum(w * dy * dy)) + reg * s00
        mat = np.array([[s00, s01, s02], [s01, s11, s12], [s02, s12, s22]], dtype=np.float64)
        rhs = np.array(
            [
                np.sum(w[:, None] * sample, axis=0),
                np.sum((w * dx)[:, None] * sample, axis=0),
                np.sum((w * dy)[:, None] * sample, axis=0),
            ],
            dtype=np.float64,
        )
        solved = _solve_3x3(mat, rhs)
        if solved is None:
            break
        coef = solved
        pred = coef[0][None, :] + dx[:, None] * coef[1][None, :] + dy[:, None] * coef[2][None, :]
        err = _norm(sample - pred)
        w = w0 / (1.0 + (err / 0.025) ** 2)

    if coef is None:
        c0 = np.median(sample, axis=0)
        err = _norm(sample - c0[None, :])
        vals = np.broadcast_to(c0, (len(eval_y), 3)).copy()
    else:
        ex = eval_x.astype(np.float64) - x0
        ey = eval_y.astype(np.float64) - y0
        vals = coef[0][None, :] + ex[:, None] * coef[1][None, :] + ey[:, None] * coef[2][None, :]
    return np.clip(vals, 0.0, 1.0).astype(np.float32), float(np.median(err))


def _abstain(rgb_f: np.ndarray, reason: str) -> dict[str, object]:
    h, w = rgb_f.shape[:2]
    return {
        "supported": False,
        "score": 0.0,
        "alpha": np.zeros((h, w), dtype=np.float32),
        "restored": rgb_f.copy(),
        "fit": np.zeros((h, w), dtype=bool),
        "reason": reason,
    }


def solve(
    rgb: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    ink: np.ndarray,
    pen: float,
    donor_xy: tuple[int, int] | list[int] | None,
    receiver_xy: tuple[int, int] | list[int] | None,
) -> dict[str, object]:
    """Unmix linear-RGB spill inside `mask` using intact outside witnesses."""
    pen_f = float(pen)
    if not math.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError("pen must be a finite positive number")
    rgb_f = np.asarray(rgb, dtype=np.float32)
    mask_b = np.asarray(mask, dtype=bool)
    valid_b = np.asarray(valid, dtype=bool)
    ink_b = np.asarray(ink, dtype=bool)
    if rgb_f.ndim != 3 or rgb_f.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    h, w = rgb_f.shape[:2]
    if mask_b.shape != (h, w) or valid_b.shape != (h, w) or ink_b.shape != (h, w):
        raise ValueError("mask, valid, and ink must match rgb spatial shape (H, W)")
    if h == 0 or w == 0:
        return _abstain(rgb_f, "no_editable_pixels")

    if donor_xy is None or receiver_xy is None:
        return _abstain(rgb_f, "missing_witness")
    don = _parse_xy(donor_xy, h, w)
    rec = _parse_xy(receiver_xy, h, w)
    if don is None or rec is None or don == rec:
        return _abstain(rgb_f, "invalid_witness")

    finite_rgb = np.all(np.isfinite(rgb_f), axis=2)
    for x, y in (don, rec):
        if mask_b[y, x]:
            return _abstain(rgb_f, "witness_in_mask")
        if not valid_b[y, x] or not finite_rgb[y, x]:
            return _abstain(rgb_f, "witness_invalid")
        if ink_b[y, x]:
            return _abstain(rgb_f, "witness_on_ink")

    writable = mask_b & valid_b & (~ink_b) & finite_rgb
    wy, wx = np.nonzero(writable)
    if not wy.size:
        return _abstain(rgb_f, "no_editable_pixels")

    safe_rgb = np.where(finite_rgb[:, :, None], np.clip(rgb_f, 0.0, 1.0), 0.0)
    lab = _lin_to_lab(safe_rgb)
    edge = _edge_map(lab)
    dist_mask = cv2.distanceTransform((~mask_b).astype(np.uint8), cv2.DIST_L2, 5)
    clean_out = valid_b & (~mask_b) & (~ink_b) & finite_rgb
    mask_diag = math.hypot(float(wx.max() - wx.min() + 1), float(wy.max() - wy.min() + 1))

    rec_pts = _same_side_support(clean_out, lab, edge, dist_mask, rec, don, mask_diag, pen_f)
    if int(rec_pts.sum()) < 4:
        return _abstain(rgb_f, "insufficient_receiver_support")
    don_pts = _same_side_support(clean_out, lab, edge, dist_mask, don, rec, mask_diag, pen_f)
    if int(don_pts.sum()) < 4:
        return _abstain(rgb_f, "insufficient_donor_support")

    r_lab = np.median(lab[rec_pts], axis=0)
    d_lab = np.median(lab[don_pts], axis=0)
    lab_sep = float(_norm(d_lab - r_lab))
    if lab_sep < MIN_SURFACE_LAB:
        return _abstain(rgb_f, "same_surface")

    r0, r_noise = _fit_plane(safe_rgb, rec_pts, dist_mask, wy, wx, reg=0.25)
    d0, d_noise = _fit_plane(safe_rgb, don_pts, dist_mask, wy, wx, reg=2.0)

    vec = d0 - r0
    l2 = np.sum(vec * vec, axis=1)
    l_norm = np.sqrt(l2)
    if float(np.median(l_norm)) < MIN_SURFACE_RGB:
        return _abstain(rgb_f, "same_surface")

    obs = safe_rgb[wy, wx]
    diff = obs - r0
    d_r = _norm(diff)
    alpha_raw = np.sum(diff * vec, axis=1) / np.maximum(l2, 1e-12)
    alpha_clip = np.clip(alpha_raw, 0.0, 1.0)
    r_perp = _norm(diff - alpha_clip[:, None] * vec)

    min_shift = max(0.010, 1.8 * r_noise)
    changed = d_r >= min_shift
    if not np.any(changed):
        return _abstain(rgb_f, "no_contamination")

    tol_abs = max(0.035, 3.0 * (r_noise + d_noise)) + 0.06 * l_norm
    tol_line = np.minimum(tol_abs, np.maximum(0.012, 0.38 * d_r))
    ok = (
        changed
        & (l_norm >= MIN_SURFACE_RGB)
        & (alpha_raw >= MIN_ALPHA)
        & (alpha_raw <= MAX_ALPHA_RAW)
        & (r_perp <= tol_line)
    )

    n_changed = int(changed.sum())
    n_ok = int(ok.sum())
    if n_ok == 0 or (n_ok / n_changed) < 0.50:
        n_rev = int((changed & (alpha_raw < -MIN_ALPHA)).sum())
        n_off = int((changed & (r_perp > tol_line)).sum())
        reason = "reverse_direction" if n_rev >= n_off and n_rev > 0 else "off_color"
        return _abstain(rgb_f, reason)

    med_alpha = float(np.median(alpha_clip[ok]))
    if med_alpha >= NEAR_FULL_ALPHA and r_noise > 0.06:
        return _abstain(rgb_f, "unidentifiable_near_full")

    # Regularized linear-light unmixing: exact on smooth trend, bounded gain as alpha -> 1.
    a_ok = alpha_clip[ok]
    u = 1.0 - a_ok
    gain = u / (u * u + UNMIX_LAMBDA)
    pred_mix = u[:, None] * r0[ok] + a_ok[:, None] * d0[ok]
    r_hat = np.clip(r0[ok] + gain[:, None] * (obs[ok] - pred_mix), 0.0, 1.0).astype(np.float32)

    fit_mask = np.zeros((h, w), dtype=bool)
    alpha_map = np.zeros((h, w), dtype=np.float32)
    restored = rgb_f.copy()
    fy, fx = wy[ok], wx[ok]
    fit_mask[fy, fx] = True
    alpha_map[fy, fx] = a_ok.astype(np.float32)
    restored[fy, fx] = r_hat

    fit_ratio = n_ok / n_changed
    med_perp = float(np.median(r_perp[ok]))
    med_dr = float(np.median(d_r[ok]))
    line_q = min(1.0, max(0.0, 1.0 - med_perp / max(0.025, 0.35 * med_dr)))
    sep_q = min(1.0, lab_sep / 25.0)
    ident_q = 0.70 + 0.30 * (1.0 - min(1.0, max(0.0, (med_alpha - 0.75) / 0.25)))
    noise_q = min(1.0, max(0.3, 1.0 - r_noise / 0.08))
    score = float(min(1.0, max(0.0, round(fit_ratio * line_q * sep_q * ident_q * noise_q, 4))))
    reason = "near_full_spill" if med_alpha >= NEAR_FULL_ALPHA else "unmixed"

    return {
        "supported": True,
        "score": score,
        "alpha": alpha_map,
        "restored": restored,
        "fit": fit_mask,
        "reason": reason,
    }
