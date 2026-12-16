"""Detect single-sided narrow color-spill bands and bleed patches in a local tile."""

from __future__ import annotations

import math

import cv2
import numpy as np

MAX_CANDIDATES = 64
MIN_EDGE_DELTA, MIN_RESIDUAL, MIN_ALPHA = 18.0, 6.0, 0.14
TAU_FLAT, DIFF_FROM_P, MAX_SLOPE_RATIO = 5.0, 5.0, 0.45
_K2 = np.ones((2, 2), dtype=np.uint8)


def _probe_side(lab_f, valid_b, ink_b, clean_b, c_p, y0, x0, dx, dy, s_max):
    h, w = valid_b.shape
    steps = np.arange(1, s_max + 1, dtype=np.float32)
    px = np.floor(x0[:, None] + dx[:, None] * steps[None, :] + 0.5).astype(np.int32)
    py = np.floor(y0[:, None] + dy[:, None] * steps[None, :] + 0.5).astype(np.int32)
    in_b = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px_c, py_c = np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)
    prev_x, prev_y = np.empty_like(px_c), np.empty_like(py_c)
    prev_x[:, 0], prev_y[:, 0] = x0, y0
    prev_x[:, 1:], prev_y[:, 1:] = px_c[:, :-1], py_c[:, :-1]

    is_diag = (px_c != prev_x) & (py_c != prev_y)
    diag_bad = is_diag & (~valid_b[prev_y, px_c]) & (~valid_b[py_c, prev_x])
    stay_valid = np.logical_and.accumulate(in_b & valid_b[py_c, px_c] & (~diag_bad), axis=1)
    diag_ink = is_diag & ink_b[prev_y, px_c] & ink_b[py_c, prev_x]
    cum_ink = np.logical_or.accumulate((ink_b[py_c, px_c] | diag_ink) & stay_valid, axis=1)
    step_clean = stay_valid & clean_b[py_c, px_c]

    pts = np.where(step_clean[:, :, None], lab_f[py_c, px_c], 0.0)
    tri_clean = (
        step_clean[:, :-2]
        & step_clean[:, 1:-1]
        & step_clean[:, 2:]
        & (~diag_ink[:, 1:-1])
        & (~diag_ink[:, 2:])
    )
    d01 = np.linalg.norm(pts[:, 1:-1] - pts[:, :-2], axis=2)
    d12 = np.linalg.norm(pts[:, 2:] - pts[:, 1:-1], axis=2)
    quiet = tri_clean & (d01 <= TAU_FLAT) & (d12 <= TAU_FLAT)
    c_tri = (pts[:, :-2] + pts[:, 1:-1] + pts[:, 2:]) * (1.0 / 3.0)
    diff_q = quiet & (np.linalg.norm(c_tri - c_p[:, None, :], axis=2) >= DIFF_FROM_P)
    has_any = np.any(quiet, axis=1)
    idx = np.where(np.any(diff_q, axis=1), np.argmax(diff_q, axis=1), np.argmax(quiet, axis=1))
    rows = np.arange(y0.shape[0])

    x_a, y_a = px_c[rows, idx], py_c[rows, idx]
    x_b, y_b = px_c[rows, idx + 2], py_c[rows, idx + 2]
    seg_len = np.maximum(np.hypot((x_b - x_a).astype(np.float32), (y_b - y_a).astype(np.float32)), 1.0)
    ref_d = np.hypot(0.5 * (x_a + x_b) - x0, 0.5 * (y_a + y_b) - y0).astype(np.float32)
    ref_g = (pts[rows, idx + 2] - pts[rows, idx]) / seg_len[:, None]
    return has_any, c_tri[rows, idx], ref_g, ref_d, cum_ink[rows, idx]


def find(lab: np.ndarray, valid: np.ndarray, ink: np.ndarray, pen: float) -> list[dict[str, object]]:
    """Return up to 64 single-sided edge spill candidate masks relative to the tile."""
    pen_f = float(pen)
    if not math.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError("pen must be a finite positive number")
    lab_f = np.asarray(lab, dtype=np.float32)
    valid_b, ink_b = np.asarray(valid, dtype=bool), np.asarray(ink, dtype=bool)
    if lab_f.ndim != 3 or lab_f.shape[2] != 3:
        raise ValueError("lab must have shape (H, W, 3)")
    h, w = lab_f.shape[:2]
    if valid_b.shape != (h, w) or ink_b.shape != (h, w):
        raise ValueError("valid and ink must match lab spatial shape (H, W)")
    if h < 5 or w < 5:
        return []

    clean_b = valid_b & (~ink_b) & np.all(np.isfinite(lab_f), axis=2)
    if not np.any(clean_b):
        return []

    span = float(np.clip(pen_f, 1.0, 5.0))
    sigma, t_sigma = max(1.0, 0.75 * span), max(1.5, 1.25 * span)
    num = cv2.GaussianBlur(
        np.where(clean_b[:, :, None], lab_f, 0.0),
        (0, 0),
        sigma,
        borderType=cv2.BORDER_REPLICATE,
    )
    den = cv2.GaussianBlur(clean_b.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    lab_s = num / np.maximum(den[:, :, None], 1e-4)

    jxx = np.zeros((h, w), dtype=np.float32)
    jyy = np.zeros((h, w), dtype=np.float32)
    jxy = np.zeros((h, w), dtype=np.float32)
    for ch in range(3):
        gx = cv2.Sobel(
            lab_s[:, :, ch],
            cv2.CV_32F,
            1,
            0,
            ksize=3,
            scale=0.125,
            borderType=cv2.BORDER_REPLICATE,
        )
        gy = cv2.Sobel(
            lab_s[:, :, ch],
            cv2.CV_32F,
            0,
            1,
            ksize=3,
            scale=0.125,
            borderType=cv2.BORDER_REPLICATE,
        )
        jxx += gx * gx
        jyy += gy * gy
        jxy += gx * gy
    jxx = cv2.GaussianBlur(jxx, (0, 0), t_sigma, borderType=cv2.BORDER_REPLICATE)
    jyy = cv2.GaussianBlur(jyy, (0, 0), t_sigma, borderType=cv2.BORDER_REPLICATE)
    jxy = cv2.GaussianBlur(jxy, (0, 0), t_sigma, borderType=cv2.BORDER_REPLICATE)
    diff = jxx - jyy
    edge_mag = np.sqrt(np.maximum(0.5 * (jxx + jyy + np.sqrt(diff * diff + 4.0 * jxy * jxy)), 0.0))

    y0, x0 = np.nonzero(clean_b & (edge_mag >= 0.6))
    if not y0.size:
        return []
    y0, x0 = y0.astype(np.int32), x0.astype(np.int32)
    theta = 0.5 * np.arctan2(2.0 * jxy[y0, x0], diff[y0, x0])
    nx, ny = np.cos(theta), np.sin(theta)
    c_p = lab_f[y0, x0]
    s_max = min(16, max(10, round(5.5 * span)))

    ok_p, c_pr, g_p, d_p, ink_p = _probe_side(lab_f, valid_b, ink_b, clean_b, c_p, y0, x0, nx, ny, s_max)
    ok_n, c_nr, g_n, d_n, ink_n = _probe_side(lab_f, valid_b, ink_b, clean_b, c_p, y0, x0, -nx, -ny, s_max)
    swap = (
        (c_nr[:, 0] > c_pr[:, 0])
        | ((c_nr[:, 0] == c_pr[:, 0]) & (c_nr[:, 1] > c_pr[:, 1]))
        | ((c_nr[:, 0] == c_pr[:, 0]) & (c_nr[:, 1] == c_pr[:, 1]) & (c_nr[:, 2] > c_pr[:, 2]))
    )
    c_lo, c_hi = (
        np.where(swap[:, None], c_pr, c_nr),
        np.where(swap[:, None], c_nr, c_pr),
    )
    g_lo, g_hi = np.where(swap[:, None], -g_p, -g_n), np.where(swap[:, None], g_n, g_p)
    ink_lo, ink_hi = np.where(swap, ink_p, ink_n), np.where(swap, ink_n, ink_p)

    v = c_hi - c_lo
    dist_ab = np.linalg.norm(v, axis=1)
    span_d = np.maximum(d_p + d_n, 1.0)
    g_sh = np.where((g_lo * g_hi) > 0.0, np.sign(g_lo) * np.minimum(np.abs(g_lo), np.abs(g_hi)), 0.0)
    step_jump = np.linalg.norm(v - g_sh * span_d[:, None], axis=1)
    slope_max = np.maximum(np.linalg.norm(g_lo, axis=1), np.linalg.norm(g_hi, axis=1))
    strong = (
        ok_p
        & ok_n
        & (dist_ab >= MIN_EDGE_DELTA)
        & (step_jump >= MIN_EDGE_DELTA)
        & (slope_max <= MAX_SLOPE_RATIO * (dist_ab / span_d))
        & (~(ink_lo & ink_hi))
    )

    t = np.sum((c_p - c_lo) * v, axis=1) / np.maximum(dist_ab * dist_ab, 1e-6)
    r_perp = np.linalg.norm((c_p - c_lo) - np.clip(t, 0.0, 1.0)[:, None] * v, axis=1)
    res_lo, res_hi = (
        np.linalg.norm(c_p - c_lo, axis=1),
        np.linalg.norm(c_p - c_hi, axis=1),
    )
    res_min = np.minimum(res_lo, res_hi)

    hit_hi_i = (
        strong
        & ink_lo
        & (~ink_hi)
        & ((1.0 - t) >= MIN_ALPHA)
        & ((1.0 - t) <= 1.15)
        & (res_hi >= MIN_RESIDUAL)
        & (r_perp <= np.maximum(5.0, 0.55 * res_hi))
    )
    hit_lo_i = (
        strong
        & ink_hi
        & (~ink_lo)
        & (t >= MIN_ALPHA)
        & (t <= 1.15)
        & (res_lo >= MIN_RESIDUAL)
        & (r_perp <= np.maximum(5.0, 0.55 * res_lo))
    )
    hit_mid = (
        strong
        & (~(ink_lo | ink_hi))
        & (t >= MIN_ALPHA)
        & (t <= 1.0 - MIN_ALPHA)
        & (res_min >= MIN_RESIDUAL)
        & (r_perp <= np.maximum(5.0, 0.55 * res_min))
    )
    hit_hi, hit_lo = hit_hi_i | (hit_mid & (t >= 0.5)), hit_lo_i | (hit_mid & (t < 0.5))

    m_hi, m_lo = np.zeros((h, w), dtype=np.uint8), np.zeros((h, w), dtype=np.uint8)
    m_hi[y0[hit_hi], x0[hit_hi]] = 1
    m_lo[y0[hit_lo], x0[hit_lo]] = 1
    core = (cv2.erode(m_hi, _K2, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0) | (
        cv2.erode(m_lo, _K2, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    )
    if not np.any(core):
        return []

    act_res = np.where(hit_hi, res_hi, res_lo)
    px_s = (
        np.minimum(1.0, step_jump / 36.0)
        * (0.45 + 0.55 * np.minimum(1.0, act_res / 24.0))
        * (0.40 + 0.60 * np.clip(1.0 - r_perp / np.maximum(act_res, 1e-6), 0.0, 1.0))
    )
    strength = np.zeros((h, w), dtype=np.float32)
    any_hit = hit_hi | hit_lo
    strength[y0[any_hit], x0[any_hit]] = px_s[any_hit]

    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats((m_hi | m_lo).astype(np.uint8), connectivity=4)
    min_area = max(6, round(1.5 * span))
    found: list[tuple[float, int, int, int, np.ndarray]] = []
    for idx in range(1, n_cc):
        x, y, bw, bh, area = map(int, stats[idx])
        if area < min_area:
            continue
        comp = cc[y : y + bh, x : x + bw] == idx
        if not np.any(core[y : y + bh, x : x + bw] & comp):
            continue
        med_s = float(np.median(strength[y : y + bh, x : x + bw][comp]))
        area_f = min(1.0, math.sqrt(area / max(16.0, 8.0 * span)))
        score = float(min(1.0, max(0.0, round(med_s * (0.5 + 0.5 * area_f), 4))))
        if score > 0.0:
            found.append((score, area, y, x, comp))

    found.sort(key=lambda r: (-r[0], -r[1], r[2], r[3]))
    return [{"x": x, "y": y, "mask": m, "score": s} for s, _, y, x, m in found[:MAX_CANDIDATES]]
