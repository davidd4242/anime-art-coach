"""Local boundary continuity measurement along real 4-adjacent mask interfaces.

Measures color continuity and ink/color barriers across the shared 4-connected
interface between a candidate small region (`piece`) and an adjacent candidate
host (`host`), stepping inward on both sides by at least one pen width without
crossing any third object.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

MAX_SAMPLES = 128
MAX_CANDIDATES = 1024
DELTA_CLOSE = 10.0
DELTA_BARRIER = 16.0


def _empty_result(coverage: float = 0.0) -> dict[str, int | float]:
    return {
        "samples": 0,
        "continuity": 0.0,
        "barrier": 0.0,
        "median_delta": 0.0,
        "coverage": float(min(1.0, max(0.0, coverage))),
    }


def _extract_contact_and_coverage(piece: np.ndarray, host: np.ndarray) -> tuple[np.ndarray, float]:
    """Return sorted 4-adjacent (py, px, hy, hx) pairs and host perimeter coverage."""
    h, w = piece.shape
    if h == 0 or w == 0 or not np.any(piece):
        return np.empty((0, 4), dtype=np.int32), 0.0

    # Count all 4-connected exterior crack edges of `piece` (image border included).
    total_edges = int(
        np.count_nonzero(piece[0, :])
        + np.count_nonzero(piece[-1, :])
        + np.count_nonzero(piece[:, 0])
        + np.count_nonzero(piece[:, -1])
    )
    edge_chunks: list[np.ndarray] = []

    if h > 1:
        total_edges += int(np.count_nonzero(piece[1:, :] & ~piece[:-1, :]))
        ys, xs = np.nonzero(piece[1:, :] & host[:-1, :])
        if ys.size:
            edge_chunks.append(np.column_stack((ys + 1, xs, ys, xs)))

        total_edges += int(np.count_nonzero(piece[:-1, :] & ~piece[1:, :]))
        ys, xs = np.nonzero(piece[:-1, :] & host[1:, :])
        if ys.size:
            edge_chunks.append(np.column_stack((ys, xs, ys + 1, xs)))

    if w > 1:
        total_edges += int(np.count_nonzero(piece[:, 1:] & ~piece[:, :-1]))
        ys, xs = np.nonzero(piece[:, 1:] & host[:, :-1])
        if ys.size:
            edge_chunks.append(np.column_stack((ys, xs + 1, ys, xs)))

        total_edges += int(np.count_nonzero(piece[:, :-1] & ~piece[:, 1:]))
        ys, xs = np.nonzero(piece[:, :-1] & host[:, 1:])
        if ys.size:
            edge_chunks.append(np.column_stack((ys, xs, ys, xs + 1)))

    if not edge_chunks:
        return np.empty((0, 4), dtype=np.int32), 0.0

    edges = np.vstack(edge_chunks).astype(np.int32, copy=False)
    coverage = float(edges.shape[0] / total_edges) if total_edges > 0 else 0.0
    order = np.lexsort((edges[:, 3], edges[:, 2], edges[:, 1], edges[:, 0]))
    return edges[order], min(1.0, max(0.0, coverage))


def _compute_inward_normals(
    piece: np.ndarray, host: np.ndarray, edges: np.ndarray, pen: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unit normals pointing from `host` into `piece` at each contact edge."""
    signed = piece.astype(np.float32) - host.astype(np.float32)
    sigma = float(max(1.0, min(pen, 4.0)))
    smoothed = cv2.GaussianBlur(signed, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(smoothed, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)

    py, px, hy, hx = edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 3]
    ny = 0.5 * (gy[py, px] + gy[hy, hx])
    nx = 0.5 * (gx[py, px] + gx[hy, hx])

    ey = (py - hy).astype(np.float32)
    ex = (px - hx).astype(np.float32)

    mag = np.hypot(ny, nx)
    has_grad = mag > 1e-6
    safe_mag = np.where(has_grad, mag, 1.0)
    ny_u = ny / safe_mag
    nx_u = nx / safe_mag

    dot = ny_u * ey + nx_u * ex
    use_grad = has_grad & (dot >= 0.25)
    return np.where(use_grad, ny_u, ey), np.where(use_grad, nx_u, ex)


def _march_inward(
    mask: np.ndarray,
    ink: np.ndarray,
    start_y: np.ndarray,
    start_x: np.ndarray,
    ny: np.ndarray,
    nx: np.ndarray,
    d_min: float,
    d_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step inward strictly inside `mask` to >= `d_min`, tracking crossed `ink`."""
    h, w = mask.shape
    max_diag = float(math.hypot(h, w))
    t_limit = min(math.ceil(d_max) + 1.0, math.ceil(max_diag) + 1.0)
    t_steps = np.arange(0.5, t_limit + 1e-4, 0.5, dtype=np.float32)

    ry = np.floor(start_y[:, None] + ny[:, None] * t_steps[None, :] + 0.5).astype(np.int32)
    rx = np.floor(start_x[:, None] + nx[:, None] * t_steps[None, :] + 0.5).astype(np.int32)

    in_bounds = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
    ry_c = np.clip(ry, 0, h - 1)
    rx_c = np.clip(rx, 0, w - 1)

    prev_y = np.empty_like(ry_c)
    prev_x = np.empty_like(rx_c)
    prev_y[:, 0] = start_y
    prev_x[:, 0] = start_x
    prev_y[:, 1:] = ry_c[:, :-1]
    prev_x[:, 1:] = rx_c[:, :-1]

    # Enforce 4-connected stay-in-mask so rays cannot jump across a 1px diagonal third object.
    is_diag = (ry_c != prev_y) & (rx_c != prev_x)
    bridge_ok = (~is_diag) | mask[prev_y, rx_c] | mask[ry_c, prev_x]
    step_ok = in_bounds & mask[ry_c, rx_c] & bridge_ok
    path_ok = np.logical_and.accumulate(step_ok, axis=1)

    dist = np.hypot(
        (ry_c - start_y[:, None]).astype(np.float32),
        (rx_c - start_x[:, None]).astype(np.float32),
    )
    cand = path_ok & (dist >= d_min - 1e-5) & (dist <= d_max + 1e-5)
    step_is_ink = ink[ry_c, rx_c]
    clean_cand = cand & (~step_is_ink)

    has_clean = np.any(clean_cand, axis=1)
    has_any = np.any(cand, axis=1)
    chosen = np.where(has_clean, np.argmax(clean_cand, axis=1), np.argmax(cand, axis=1))

    # Catch 8-connected diagonal ink lines crossed at a 2x2 diagonal step.
    diag_ink = is_diag & ink[prev_y, rx_c] & ink[ry_c, prev_x]
    cum_ink = np.logical_or.accumulate(step_is_ink | diag_ink, axis=1)

    rows = np.arange(start_y.shape[0])
    end_y = ry_c[rows, chosen]
    end_x = rx_c[rows, chosen]
    crossed_ink = ink[start_y, start_x] | cum_ink[rows, chosen]
    return has_any, end_y, end_x, crossed_ink


def compare(
    lab: np.ndarray,
    ink: np.ndarray,
    piece: np.ndarray,
    host: np.ndarray,
    pen: float,
) -> dict[str, int | float]:
    """Measure local surface continuity across the 4-adjacent `piece`/`host` boundary.

    Args:
        lab: Float32 CIE Lab image patch with shape (H, W, 3), L in [0, 100].
        ink: 2D bool lineart mask with shape (H, W).
        piece: 2D bool mask of the candidate small object, shape (H, W).
        host: 2D bool mask of the adjacent candidate host, shape (H, W), mutually
            exclusive with `piece`.
        pen: Positive stroke width in pixels (`pen > 0`).

    Returns:
        JSON-native dict with keys: `samples`, `continuity`, `barrier`,
        `median_delta`, `coverage`.
    """
    pen_f = float(pen)
    if not math.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError("pen must be a positive finite number")

    lab_arr = np.asarray(lab, dtype=np.float32)
    ink_mask = np.asarray(ink, dtype=bool)
    piece_mask = np.asarray(piece, dtype=bool)
    host_mask = np.asarray(host, dtype=bool)

    if lab_arr.ndim != 3 or lab_arr.shape[2] != 3:
        raise ValueError("lab must have shape (H, W, 3)")
    hw = lab_arr.shape[:2]
    if ink_mask.shape != hw or piece_mask.shape != hw or host_mask.shape != hw:
        raise ValueError("ink, piece, and host must match lab spatial dimensions (H, W)")

    h, w = hw
    if h == 0 or w == 0:
        return _empty_result(0.0)

    # Ensure strict mutual exclusivity between piece and host.
    host_clean = host_mask & ~piece_mask
    edges, coverage = _extract_contact_and_coverage(piece_mask, host_clean)
    if edges.shape[0] == 0:
        return _empty_result(coverage)

    d_min = max(1.0, pen_f)
    if d_min > math.hypot(h, w):
        return _empty_result(coverage)
    d_max = d_min + max(1.5, float(math.ceil(pen_f)))

    if edges.shape[0] > MAX_CANDIDATES:
        sel = np.linspace(0, edges.shape[0] - 1, MAX_CANDIDATES, dtype=np.int64)
        edges = edges[sel]

    ny, nx = _compute_inward_normals(piece_mask, host_clean, edges, pen_f)
    py, px, hy, hx = edges[:, 0], edges[:, 1], edges[:, 2], edges[:, 3]

    valid_p, end_py, end_px, ink_p = _march_inward(piece_mask, ink_mask, py, px, ny, nx, d_min, d_max)
    valid_h, end_hy, end_hx, ink_h = _march_inward(host_clean, ink_mask, hy, hx, -ny, -nx, d_min, d_max)

    valid = valid_p & valid_h
    if not np.any(valid):
        return _empty_result(coverage)

    lab_p = lab_arr[end_py[valid], end_px[valid]]
    lab_h = lab_arr[end_hy[valid], end_hx[valid]]
    finite = np.all(np.isfinite(lab_p), axis=1) & np.all(np.isfinite(lab_h), axis=1)
    if not np.any(finite):
        return _empty_result(coverage)

    lab_p = lab_p[finite]
    lab_h = lab_h[finite]
    has_ink = (ink_p[valid] | ink_h[valid])[finite]

    n_valid = lab_p.shape[0]
    if n_valid > MAX_SAMPLES:
        sel = np.linspace(0, n_valid - 1, MAX_SAMPLES, dtype=np.int64)
        lab_p = lab_p[sel]
        lab_h = lab_h[sel]
        has_ink = has_ink[sel]
        n_valid = MAX_SAMPLES

    deltas = np.linalg.norm(lab_p - lab_h, axis=1)
    is_continuous = (~has_ink) & (deltas <= DELTA_CLOSE)
    is_barrier = has_ink | (deltas >= DELTA_BARRIER)

    return {
        "samples": int(n_valid),
        "continuity": float(np.mean(is_continuous)),
        "barrier": float(np.mean(is_barrier)),
        "median_delta": float(max(0.0, float(np.median(deltas)))),
        "coverage": float(coverage),
    }
