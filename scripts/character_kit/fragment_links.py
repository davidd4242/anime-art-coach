"""Whole-image visible interface measurement for same-material fragment pairs.

Measures local color continuity, ink/color/crease barriers, and seam color gap
across real 4-adjacent same-material interfaces between distinct visible part
IDs, stepping inward on both sides while excluding ink, background/outside,
other materials, and third objects. Read-only evidence only; never merges IDs.
"""

from __future__ import annotations

import math

import numpy as np

from . import visible_parts
from .contact_scan import _local_normals

MAX_CANDIDATES = 256
MAX_SAMPLES = 128
DELTA_CLOSE = 10.0
DELTA_BARRIER = 16.0
CREASE_CLOSE = 12.0
CREASE_BARRIER = 16.0
MAX_GRAD_PER_PX = 8.0
MIN_CONTACT_SHARE = 0.03

REASONS = (
    "continuous_surface",
    "ink_barrier",
    "color_barrier",
    "seam_barrier",
    "weak_contact",
    "mixed_boundary",
    "no_support",
)

VALID_MATERIALS = (
    visible_parts.HAIR,
    visible_parts.FACE,
    visible_parts.ARM,
    visible_parts.LEG,
    visible_parts.CLOTH,
    visible_parts.TRIM,
    visible_parts.SHOE,
    visible_parts.EXTRA,
)

_VALID_MAT_LUT = np.zeros(256, dtype=bool)
for _mat_id in VALID_MATERIALS:
    _VALID_MAT_LUT[_mat_id] = True


def _clean_float(value: float) -> float:
    out = float(value)
    if not math.isfinite(out) or abs(out) < 1e-12:
        return 0.0
    return out


def _unit_float(value: float) -> float:
    return float(min(1.0, max(0.0, _clean_float(value))))


def _validate(
    owners: np.ndarray,
    material: np.ndarray,
    lab: np.ndarray,
    ink: np.ndarray,
    pen: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    pen_f = float(pen)
    if not math.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError("pen must be a finite positive number")

    own = np.asarray(owners)
    if own.ndim != 2 or not np.issubdtype(own.dtype, np.integer):
        raise ValueError("owners must be a 2D integer array")
    if own.size and (int(own.min()) < 0 or int(own.max()) > 65535):
        raise ValueError("owners labels must fit in uint16")
    own = own.astype(np.uint16, copy=False)
    h, w = own.shape

    mat = np.asarray(material)
    if mat.ndim != 2 or not np.issubdtype(mat.dtype, np.integer):
        raise ValueError("material must be a 2D integer array")
    if mat.shape != (h, w):
        raise ValueError("material must have shape (H, W)")
    if mat.size and (int(mat.min()) < 0 or int(mat.max()) > 255):
        raise ValueError("material labels must fit in uint8")
    mat = mat.astype(np.uint8, copy=False)

    lab_f = np.asarray(lab, dtype=np.float32)
    if lab_f.shape != (h, w, 3):
        raise ValueError("lab must have shape (H, W, 3)")

    ink_b = np.asarray(ink, dtype=bool)
    if ink_b.shape != (h, w):
        raise ValueError("ink must have shape (H, W)")

    return own, mat, lab_f, ink_b, pen_f


def _part_perimeters(owners: np.ndarray) -> np.ndarray:
    """Count 4-connected exterior crack edges for every non-zero owner ID in one pass."""
    h, w = owners.shape
    max_id = int(owners.max()) if owners.size else 0
    if max_id == 0:
        return np.zeros(1, dtype=np.int64)
    size = max_id + 1
    perim = np.zeros(size, dtype=np.int64)

    for border in (owners[0, :], owners[-1, :], owners[:, 0], owners[:, -1]):
        nz = border[border > 0]
        if nz.size:
            perim += np.bincount(nz.astype(np.intp, copy=False), minlength=size)

    if w >= 2:
        left = owners[:, :-1]
        right = owners[:, 1:]
        diff = left != right
        if np.any(diff):
            lv = left[diff]
            rv = right[diff]
            lnz = lv[lv > 0]
            if lnz.size:
                perim += np.bincount(lnz.astype(np.intp, copy=False), minlength=size)
            rnz = rv[rv > 0]
            if rnz.size:
                perim += np.bincount(rnz.astype(np.intp, copy=False), minlength=size)

    if h >= 2:
        top = owners[:-1, :]
        bot = owners[1:, :]
        diff = top != bot
        if np.any(diff):
            tv = top[diff]
            bv = bot[diff]
            tnz = tv[tv > 0]
            if tnz.size:
                perim += np.bincount(tnz.astype(np.intp, copy=False), minlength=size)
            bnz = bv[bv > 0]
            if bnz.size:
                perim += np.bincount(bnz.astype(np.intp, copy=False), minlength=size)

    perim[0] = 0
    return perim


def _collect_same_material_edges(
    owners: np.ndarray,
    material: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 4-adjacent distinct non-zero same-material pixel pairs in one pass."""
    h, w = owners.shape
    valid_mat = _VALID_MAT_LUT[material]
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    if w >= 2:
        left_o = owners[:, :-1]
        right_o = owners[:, 1:]
        left_m = material[:, :-1]
        right_m = material[:, 1:]
        cond = (left_o != right_o) & (left_o > 0) & (right_o > 0) & (left_m == right_m) & valid_mat[:, :-1]
        hy, hx = np.nonzero(cond)
        if hy.size:
            u = left_o[hy, hx]
            v = right_o[hy, hx]
            m = left_m[hy, hx].astype(np.uint64)
            swap = u > v
            a = np.where(swap, v, u).astype(np.uint64)
            b = np.where(swap, u, v).astype(np.uint64)
            hx32 = hx.astype(np.int32)
            hy32 = hy.astype(np.int32)
            ax = np.where(swap, hx32 + 1, hx32)
            bx = np.where(swap, hx32, hx32 + 1)
            keys = (a << np.uint64(24)) | (b << np.uint64(8)) | m
            chunks.append((keys, ax, hy32, bx, hy32))

    if h >= 2:
        top_o = owners[:-1, :]
        bot_o = owners[1:, :]
        top_m = material[:-1, :]
        bot_m = material[1:, :]
        cond = (top_o != bot_o) & (top_o > 0) & (bot_o > 0) & (top_m == bot_m) & valid_mat[:-1, :]
        vy, vx = np.nonzero(cond)
        if vy.size:
            u = top_o[vy, vx]
            v = bot_o[vy, vx]
            m = top_m[vy, vx].astype(np.uint64)
            swap = u > v
            a = np.where(swap, v, u).astype(np.uint64)
            b = np.where(swap, u, v).astype(np.uint64)
            vx32 = vx.astype(np.int32)
            vy32 = vy.astype(np.int32)
            ay = np.where(swap, vy32 + 1, vy32)
            by = np.where(swap, vy32, vy32 + 1)
            keys = (a << np.uint64(24)) | (b << np.uint64(8)) | m
            chunks.append((keys, vx32, ay, vx32, by))

    if not chunks:
        empty_k = np.empty(0, dtype=np.uint64)
        empty_i = np.empty(0, dtype=np.int32)
        return empty_k, empty_i, empty_i, empty_i, empty_i

    if len(chunks) == 1:
        keys, ax, ay, bx, by = chunks[0]
    else:
        keys = np.concatenate([c[0] for c in chunks])
        ax = np.concatenate([c[1] for c in chunks])
        ay = np.concatenate([c[2] for c in chunks])
        bx = np.concatenate([c[3] for c in chunks])
        by = np.concatenate([c[4] for c in chunks])

    order = np.argsort(keys, kind="mergesort")
    return keys[order], ax[order], ay[order], bx[order], by[order]


def _trace_side(
    owners: np.ndarray,
    material: np.ndarray,
    lab: np.ndarray,
    ink: np.ndarray,
    label: int,
    mat: int,
    start_x: np.ndarray,
    start_y: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    dir_x: np.ndarray,
    dir_y: np.ndarray,
    pen: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """March inward strictly inside `(label, mat)`, avoiding ink and third objects."""
    h, w = owners.shape
    k = int(start_x.shape[0])
    max_diag = float(math.hypot(h, w))
    d_min = max(1.0, pen)
    if d_min > max_diag:
        empty_b = np.zeros(k, dtype=bool)
        empty_f = np.zeros(k, dtype=np.float64)
        empty_3 = np.zeros((k, 3), dtype=np.float64)
        return (
            empty_b,
            empty_b,
            empty_f,
            empty_3,
            empty_b,
            empty_3,
            np.empty((k, 0, 3), dtype=np.float64),
            np.empty((k, 0), dtype=bool),
        )

    d_near_max = min(max_diag, d_min + max(2.0, float(math.ceil(1.5 * pen))))
    d_far_gap = max(1.5, float(round(pen)))
    d_far_span = max(2.0, float(round(2.0 * pen)))
    t_limit = min(math.ceil(d_near_max + d_far_gap + d_far_span) + 2.0, math.ceil(max_diag) + 1.0)
    t_steps = np.arange(0.5, t_limit + 1e-4, 0.5, dtype=np.float64)
    t_len = int(t_steps.shape[0])

    rx = np.floor(start_x[:, None] + dir_x[:, None] * t_steps[None, :] + 0.5).astype(np.int32)
    ry = np.floor(start_y[:, None] + dir_y[:, None] * t_steps[None, :] + 0.5).astype(np.int32)

    in_bounds = (ry >= 0) & (ry < h) & (rx >= 0) & (rx < w)
    ry_c = np.clip(ry, 0, h - 1)
    rx_c = np.clip(rx, 0, w - 1)

    prev_y = np.empty_like(ry_c)
    prev_x = np.empty_like(rx_c)
    prev_y[:, 0] = start_y
    prev_x[:, 0] = start_x
    prev_y[:, 1:] = ry_c[:, :-1]
    prev_x[:, 1:] = rx_c[:, :-1]

    # Enforce 4-connected stay-in-part so rays cannot jump across a 1px diagonal third object.
    same_px = (owners[ry_c, rx_c] == label) & (material[ry_c, rx_c] == mat)
    is_diag = (ry_c != prev_y) & (rx_c != prev_x)
    bridge_ok = (~is_diag) | (
        ((owners[prev_y, rx_c] == label) & (material[prev_y, rx_c] == mat))
        | ((owners[ry_c, prev_x] == label) & (material[ry_c, prev_x] == mat))
    )
    step_ok = in_bounds & same_px & bridge_ok
    path_ok = np.logical_and.accumulate(step_ok, axis=1)

    dist_start = np.hypot(
        (ry_c - start_y[:, None]).astype(np.float64),
        (rx_c - start_x[:, None]).astype(np.float64),
    )
    dist_mid = (rx_c - mx[:, None]) * dir_x[:, None] + (ry_c - my[:, None]) * dir_y[:, None]

    step_ink = ink[ry_c, rx_c]
    diag_ink = is_diag & ink[prev_y, rx_c] & ink[ry_c, prev_x]
    start_ink = ink[start_y, start_x]
    cum_ink = start_ink[:, None] | np.logical_or.accumulate(step_ink | diag_ink, axis=1)

    step_lab = lab[ry_c, rx_c].astype(np.float64)
    lab_finite = np.all(np.isfinite(step_lab), axis=2)

    near_cand = (
        path_ok
        & (~step_ink)
        & lab_finite
        & (dist_start >= d_min - 1e-5)
        & (dist_start <= d_near_max + 1e-5)
        & (dist_mid > 0.0)
    )
    has_near = np.any(near_cand, axis=1)
    near_idx = np.argmax(near_cand, axis=1)

    rows = np.arange(k)
    r_near = np.where(has_near, dist_mid[rows, near_idx], 0.0)
    lab_near = np.where(has_near[:, None], step_lab[rows, near_idx], 0.0)
    crossed_ink = np.where(has_near, cum_ink[rows, near_idx], False)

    # Far interior sample for conservative linear gradient compensation across smooth shading.
    step_cols = np.arange(t_len)[None, :]
    after_near = step_cols > near_idx[:, None]
    ink_after_near = np.logical_or.accumulate(
        np.where(after_near, step_ink | diag_ink, False),
        axis=1,
    )
    is_new = np.ones((k, t_len), dtype=bool)
    is_new[:, 1:] = (rx_c[:, 1:] != rx_c[:, :-1]) | (ry_c[:, 1:] != ry_c[:, :-1])

    far_cand = (
        has_near[:, None]
        & path_ok
        & after_near
        & is_new
        & (~step_ink)
        & (~ink_after_near)
        & lab_finite
        & (dist_mid >= r_near[:, None] + d_far_gap - 1e-5)
        & (dist_mid <= r_near[:, None] + d_far_gap + d_far_span + 1e-5)
    )
    far_cnt = far_cand.sum(axis=1)
    has_far = far_cnt > 0
    far_den = np.maximum(1, far_cnt)
    r_far = np.where(far_cand, dist_mid, 0.0).sum(axis=1) / far_den
    lab_far = np.where(far_cand[:, :, None], step_lab, 0.0).sum(axis=1) / far_den[:, None]
    dr = r_far - r_near
    has_far &= dr >= 1.0
    safe_dr = np.where(has_far, dr, 1.0)
    grad_out = np.where(has_far[:, None], (lab_far - lab_near) / safe_dr[:, None], 0.0)

    # Seam-band non-ink pixels strictly between the boundary and near sample for crease detection.
    start_lab = lab[start_y, start_x].astype(np.float64)
    start_finite = np.all(np.isfinite(start_lab), axis=1)
    start_valid = has_near & (~start_ink) & start_finite
    before_near = has_near[:, None] & path_ok & (step_cols < near_idx[:, None]) & (~step_ink) & lab_finite
    seam_pts = np.concatenate((start_lab[:, None, :], step_lab), axis=1)
    seam_valid = np.concatenate((start_valid[:, None], before_near), axis=1)

    return has_near, crossed_ink, r_near, lab_near, has_far, grad_out, seam_pts, seam_valid


def _max_segment_excursion(
    c_a: np.ndarray,
    c_b: np.ndarray,
    pts: np.ndarray,
    valid: np.ndarray,
) -> np.ndarray:
    """Maximum Lab distance from valid seam pixels to the chord `[c_a, c_b]`."""
    if pts.shape[1] == 0:
        return np.zeros(c_a.shape[0], dtype=np.float64)
    safe_pts = np.where(valid[:, :, None], pts, c_a[:, None, :])
    ab = c_b - c_a
    ab_len2 = np.sum(ab * ab, axis=1, keepdims=True)
    safe_len2 = np.where(ab_len2 > 1e-6, ab_len2, 1.0)
    diff = safe_pts - c_a[:, None, :]
    dot = np.sum(diff * ab[:, None, :], axis=2)
    t = np.where(ab_len2 > 1e-6, dot / safe_len2, 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = c_a[:, None, :] + t[:, :, None] * ab[:, None, :]
    dist = np.linalg.norm(safe_pts - proj, axis=2)
    return dist.max(axis=1)


def _measure_pair(
    owners: np.ndarray,
    material: np.ndarray,
    lab: np.ndarray,
    ink: np.ndarray,
    a: int,
    b: int,
    mat: int,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    contact_share: float,
    pen: float,
) -> dict[str, object]:
    order = np.lexsort((bx, by, ax, ay))
    ax = ax[order]
    ay = ay[order]
    bx = bx[order]
    by = by[order]
    edge_count = int(ax.size)

    if edge_count > MAX_CANDIDATES:
        cand_idx = np.rint(np.linspace(0, edge_count - 1, MAX_CANDIDATES)).astype(np.intp)
    else:
        cand_idx = np.arange(edge_count, dtype=np.intp)

    r_norm = max(3.0, 2.0 * min(pen, 6.0))
    nx, ny = _local_normals(ax, ay, bx, by, cand_idx, r_norm)

    ax_s = ax[cand_idx]
    ay_s = ay[cand_idx]
    bx_s = bx[cand_idx]
    by_s = by[cand_idx]
    mx_s = 0.5 * (ax_s.astype(np.float64) + bx_s.astype(np.float64))
    my_s = 0.5 * (ay_s.astype(np.float64) + by_s.astype(np.float64))

    near_a, ink_a, r_a, lab_a, far_a, grad_a, pts_a, val_a = _trace_side(
        owners, material, lab, ink, a, mat, ax_s, ay_s, mx_s, my_s, -nx, -ny, pen
    )
    near_b, ink_b, r_b, lab_b, far_b, grad_b, pts_b, val_b = _trace_side(
        owners, material, lab, ink, b, mat, bx_s, by_s, mx_s, my_s, nx, ny, pen
    )

    paired = near_a & near_b
    n_paired = int(paired.sum())
    if n_paired == 0:
        return {
            "parts": [int(a), int(b)],
            "material": int(mat),
            "support": 0,
            "continuity": 0.0,
            "barrier": 0.0,
            "gap": 0.0,
            "confidence": 0.0,
            "reason": "no_support",
        }

    idx = np.flatnonzero(paired)
    if n_paired > MAX_SAMPLES:
        sel = np.rint(np.linspace(0, n_paired - 1, MAX_SAMPLES)).astype(np.intp)
        idx = idx[sel]
    support = int(idx.size)

    lab_a = lab_a[idx]
    lab_b = lab_b[idx]
    r_a = r_a[idx]
    r_b = r_b[idx]
    far_a = far_a[idx]
    far_b = far_b[idx]
    grad_a = grad_a[idx]
    grad_b = grad_b[idx]
    is_ink = ink_a[idx] | ink_b[idx]

    # Conservative minmod gradient compensation: removes smooth shared shading ramps
    # without cancelling true steps, opposing creases, or one-sided ramps.
    raw_vec = lab_b - lab_a
    raw_de = np.linalg.norm(raw_vec, axis=1)
    g_a = -grad_a
    g_b = grad_b
    same_sign = (g_a * g_b) > 0.0
    g_shared = np.where(
        same_sign,
        np.sign(g_a) * np.minimum(np.abs(g_a), np.abs(g_b)),
        0.0,
    )
    g_shared = np.clip(g_shared, -MAX_GRAD_PER_PX, MAX_GRAD_PER_PX)
    resid_de = np.linalg.norm(raw_vec - g_shared * (r_a + r_b)[:, None], axis=1)
    eff_de = np.where(far_a & far_b, np.minimum(raw_de, resid_de), raw_de)

    exc_a = _max_segment_excursion(lab_a, lab_b, pts_a[idx], val_a[idx])
    exc_b = _max_segment_excursion(lab_a, lab_b, pts_b[idx], val_b[idx])
    max_exc = np.maximum(exc_a, exc_b)

    is_color_barrier = eff_de >= DELTA_BARRIER
    is_crease_barrier = (~is_ink) & (max_exc >= CREASE_BARRIER)
    is_barrier = is_ink | is_color_barrier | is_crease_barrier
    is_continuous = (~is_ink) & (eff_de <= DELTA_CLOSE) & (max_exc <= CREASE_CLOSE)

    continuity = _unit_float(float(np.mean(is_continuous)))
    barrier = _unit_float(float(np.mean(is_barrier)))
    gap = max(0.0, _clean_float(float(np.median(eff_de))))

    ink_rate = float(np.mean(is_ink))
    color_rate = float(np.mean(is_color_barrier))
    crease_rate = float(np.mean(is_crease_barrier))

    min_support = max(6.0, 3.0 * min(pen, 6.0))
    support_factor = min(1.0, support / min_support)
    share_factor = min(1.0, contact_share / MIN_CONTACT_SHARE)
    barrier_gate = max(0.0, 1.0 - 2.0 * barrier)
    gap_factor = min(1.0, max(0.0, 1.0 - max(0.0, gap - 2.0) / 14.0))
    confidence = _unit_float(continuity * barrier_gate * gap_factor * support_factor * share_factor)

    if barrier >= 0.25:
        if ink_rate > 0.0 and ink_rate >= color_rate and ink_rate >= crease_rate:
            reason = "ink_barrier"
        elif color_rate >= crease_rate:
            reason = "color_barrier"
        else:
            reason = "seam_barrier"
    elif support < min_support or contact_share < MIN_CONTACT_SHARE:
        reason = "weak_contact"
    elif confidence >= 0.60 and continuity >= 0.75 and barrier <= 0.15:
        reason = "continuous_surface"
    else:
        reason = "mixed_boundary"

    return {
        "parts": [int(a), int(b)],
        "material": int(mat),
        "support": support,
        "continuity": continuity,
        "barrier": barrier,
        "gap": gap,
        "confidence": confidence,
        "reason": reason,
    }


def measure_links(
    owners: np.ndarray,
    material: np.ndarray,
    lab: np.ndarray,
    ink: np.ndarray,
    pen: float,
) -> list[dict[str, object]]:
    """Measure visible same-material 4-adjacent interfaces without merging parts."""
    own, mat, lab_f, ink_b, pen_f = _validate(owners, material, lab, ink, pen)
    if own.shape[0] == 0 or own.shape[1] == 0:
        return []

    keys, ax, ay, bx, by = _collect_same_material_edges(own, mat)
    if not keys.size:
        return []

    perims = _part_perimeters(own)
    splits = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [keys.size]))

    records: list[dict[str, object]] = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        key = int(keys[start])
        a = (key >> 24) & 0xFFFF
        b = (key >> 8) & 0xFFFF
        m = key & 0xFF
        min_perim = int(min(perims[a], perims[b]))
        edge_count = end - start
        contact_share = float(edge_count / min_perim) if min_perim > 0 else 0.0
        records.append(
            _measure_pair(
                own,
                mat,
                lab_f,
                ink_b,
                a,
                b,
                m,
                ax[start:end],
                ay[start:end],
                bx[start:end],
                by[start:end],
                contact_share,
                pen_f,
            )
        )

    return records
