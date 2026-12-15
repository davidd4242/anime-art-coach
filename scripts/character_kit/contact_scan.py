"""Whole-image measurement of spatially connected visible part contacts."""

from __future__ import annotations

import math

import numpy as np

MAX_SAMPLES = 96
SAME_DELTA_E = 12.0
MAD_SCALE = 1.4826
STEP_EPS = 1e-6


def _clean_float(value: float) -> float:
    out = float(value)
    if not math.isfinite(out) or abs(out) < 1e-12:
        return 0.0
    return out


def _unit_float(value: float) -> float:
    return float(min(1.0, max(0.0, _clean_float(value))))


def _validate(
    owners: np.ndarray,
    lab: np.ndarray,
    depth: np.ndarray,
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

    lab_f = np.asarray(lab, dtype=np.float32)
    if lab_f.shape != (h, w, 3):
        raise ValueError("lab must have shape (H, W, 3)")

    depth_f = np.asarray(depth, dtype=np.float32)
    if depth_f.shape != (h, w):
        raise ValueError("depth must have shape (H, W)")

    ink_b = np.asarray(ink, dtype=bool)
    if ink_b.shape != (h, w):
        raise ValueError("ink must have shape (H, W)")

    return own, lab_f, depth_f, ink_b, pen_f


def _collect_edges(
    owners: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 4-connected distinct non-zero adjacent pixel pairs (a < b)."""
    h, w = owners.shape
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    if w >= 2:
        left = owners[:, :-1]
        right = owners[:, 1:]
        hy, hx = np.nonzero((left != right) & (left > 0) & (right > 0))
        if hy.size:
            u = left[hy, hx]
            v = right[hy, hx]
            swap = u > v
            a = np.where(swap, v, u).astype(np.uint32)
            b = np.where(swap, u, v).astype(np.uint32)
            hx32 = hx.astype(np.int32)
            hy32 = hy.astype(np.int32)
            ax = np.where(swap, hx32 + 1, hx32)
            bx = np.where(swap, hx32, hx32 + 1)
            chunks.append(((a << 16) | b, ax, hy32, bx, hy32))

    if h >= 2:
        top = owners[:-1, :]
        bot = owners[1:, :]
        vy, vx = np.nonzero((top != bot) & (top > 0) & (bot > 0))
        if vy.size:
            u = top[vy, vx]
            v = bot[vy, vx]
            swap = u > v
            a = np.where(swap, v, u).astype(np.uint32)
            b = np.where(swap, u, v).astype(np.uint32)
            vx32 = vx.astype(np.int32)
            vy32 = vy.astype(np.int32)
            ay = np.where(swap, vy32 + 1, vy32)
            by = np.where(swap, vy32, vy32 + 1)
            chunks.append(((a << 16) | b, vx32, ay, vx32, by))

    if not chunks:
        empty_k = np.empty(0, dtype=np.uint32)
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


def _split_components(
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    width: int,
) -> list[np.ndarray]:
    """Split contact edges of one (a, b) pair into spatially connected components."""
    n = int(ax.size)
    if n <= 1:
        return [np.arange(n, dtype=np.intp)] if n else []

    stride = width + 2
    ax_l = ax.tolist()
    ay_l = ay.tolist()
    bx_l = bx.tolist()
    by_l = by.tolist()

    buckets: dict[int, list[int]] = {}
    for idx in range(n):
        key = ay_l[idx] * stride + ax_l[idx]
        bucket = buckets.get(key)
        if bucket is None:
            buckets[key] = [idx]
        else:
            bucket.append(idx)

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri = find(i)
        rj = find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    forward_offsets = (1, stride - 1, stride, stride + 1)
    for key, idxs in buckets.items():
        m = len(idxs)
        if m > 1:
            for p in range(m - 1):
                i = idxs[p]
                bxi, byi = bx_l[i], by_l[i]
                for q in range(p + 1, m):
                    j = idxs[q]
                    if abs(bxi - bx_l[j]) <= 1 and abs(byi - by_l[j]) <= 1:
                        union(i, j)
        for off in forward_offsets:
            other = buckets.get(key + off)
            if other is None:
                continue
            for i in idxs:
                bxi, byi = bx_l[i], by_l[i]
                for j in other:
                    if abs(bxi - bx_l[j]) <= 1 and abs(byi - by_l[j]) <= 1:
                        union(i, j)

    groups: dict[int, list[int]] = {}
    for idx in range(n):
        root = find(idx)
        grp = groups.get(root)
        if grp is None:
            groups[root] = [idx]
        else:
            grp.append(idx)

    return [np.asarray(g, dtype=np.intp) for g in groups.values()]


def _local_normals(
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    sample_idx: np.ndarray,
    r_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate unit normals pointing from side a to side b at sampled edges."""
    mx = 0.5 * (ax + bx)
    my = 0.5 * (ay + by)
    dx = (bx - ax).astype(np.float64)
    dy = (by - ay).astype(np.float64)

    k = int(sample_idx.size)
    nx = np.empty(k, dtype=np.float64)
    ny = np.empty(k, dtype=np.float64)
    r2 = r_norm * r_norm
    y_pad = math.ceil(r_norm) + 1

    for pos, idx in enumerate(sample_idx.tolist()):
        x0 = float(mx[idx])
        y0 = float(my[idx])
        dx0 = float(dx[idx])
        dy0 = float(dy[idx])
        lo = int(np.searchsorted(ay, math.floor(y0) - y_pad, side="left"))
        hi = int(np.searchsorted(ay, math.ceil(y0) + y_pad, side="right"))

        dmx = mx[lo:hi] - x0
        dmy = my[lo:hi] - y0
        dist2 = dmx * dmx + dmy * dmy
        dxs = dx[lo:hi]
        dys = dy[lo:hi]
        mask = (dist2 <= r2) & ((dxs * dx0 + dys * dy0) >= 0.0)
        if np.any(mask):
            w = 1.0 - np.sqrt(dist2[mask]) / (r_norm + 1e-6)
            ux = float(np.dot(w, dxs[mask]))
            uy = float(np.dot(w, dys[mask]))
            mag = math.hypot(ux, uy)
            if mag > 1e-6 and (ux * dx0 + uy * dy0) / mag > 0.05:
                nx[pos] = ux / mag
                ny[pos] = uy / mag
                continue
        nx[pos] = dx0
        ny[pos] = dy0

    return nx, ny


def _trace_side(
    owners: np.ndarray,
    lab: np.ndarray,
    depth: np.ndarray,
    ink: np.ndarray,
    label: int,
    x0: np.ndarray,
    y0: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    dir_x: np.ndarray,
    dir_y: np.ndarray,
    span: float,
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
    """March inward along local normals, stopping at any other label and avoiding ink."""
    h, w = owners.shape
    max_t0 = max(3, round(2.5 * span))
    near_w = max(2, round(1.5 * span))
    gap = max(1, round(1.0 * span))
    far_w = max(3, round(2.5 * span))
    max_step = max(10, max_t0 + near_w + gap + far_w)

    steps = np.arange(max_step + 1, dtype=np.int32)
    px = np.rint(x0[:, None] + dir_x[:, None] * steps[None, :]).astype(np.int32)
    py = np.rint(y0[:, None] + dir_y[:, None] * steps[None, :]).astype(np.int32)

    in_bounds = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    cx = np.clip(px, 0, w - 1)
    cy = np.clip(py, 0, h - 1)

    same_owner = in_bounds & (owners[cy, cx] == label)
    connected = np.logical_and.accumulate(same_owner, axis=1)
    ray_ink = ink[cy, cx]

    is_new = np.ones_like(connected)
    is_new[:, 1:] = (px[:, 1:] != px[:, :-1]) | (py[:, 1:] != py[:, :-1])

    dist = (px - mx[:, None]) * dir_x[:, None] + (py - my[:, None]) * dir_y[:, None]
    interior = connected & (~ray_ink) & is_new & (steps[None, :] >= 1) & (dist > 0.0)

    has_any = interior.any(axis=1)
    t0 = np.argmax(interior, axis=1)
    ok_start = has_any & (t0 <= max_t0)

    near_mask = (
        interior
        & ok_start[:, None]
        & (steps[None, :] >= t0[:, None])
        & (steps[None, :] < (t0 + near_w)[:, None])
    )
    far_mask = (
        interior
        & ok_start[:, None]
        & (steps[None, :] >= (t0 + near_w + gap)[:, None])
        & (steps[None, :] < (t0 + near_w + gap + far_w)[:, None])
    )

    narrow = ok_start & (~far_mask.any(axis=1))
    if np.any(narrow):
        t_last = max_step - np.argmax(interior[:, ::-1], axis=1)
        splittable = narrow & ((t_last - t0) >= 2)
        if np.any(splittable):
            mid = (t0 + t_last) // 2
            near_split = interior & (steps[None, :] >= t0[:, None]) & (steps[None, :] <= mid[:, None])
            far_split = interior & (steps[None, :] > mid[:, None]) & (steps[None, :] <= t_last[:, None])
            near_mask = np.where(splittable[:, None], near_split, near_mask)
            far_mask = np.where(splittable[:, None], far_split, far_mask)

    ray_depth = depth[cy, cx].astype(np.float64)
    ray_lab = lab[cy, cx].astype(np.float64)

    near_cnt = near_mask.sum(axis=1)
    far_cnt = far_mask.sum(axis=1)
    has_near = near_cnt > 0
    near_den = np.maximum(1, near_cnt)
    far_den = np.maximum(1, far_cnt)

    r_near = np.where(near_mask, dist, 0.0).sum(axis=1, dtype=np.float64) / near_den
    d_near = np.where(near_mask, ray_depth, 0.0).sum(axis=1, dtype=np.float64) / near_den
    lab_near = np.where(near_mask[:, :, None], ray_lab, 0.0).sum(axis=1, dtype=np.float64) / near_den[:, None]

    r_far = np.where(far_mask, dist, 0.0).sum(axis=1, dtype=np.float64) / far_den
    d_far = np.where(far_mask, ray_depth, 0.0).sum(axis=1, dtype=np.float64) / far_den
    dr = r_far - r_near
    has_far = has_near & (far_cnt > 0) & (dr >= 1.5)
    slope = np.where(has_far, (d_far - d_near) / np.where(has_far, dr, 1.0), 0.0)

    return connected, ray_ink, has_near, r_near, d_near, lab_near, has_far, slope


def _measure_component(
    owners: np.ndarray,
    lab: np.ndarray,
    depth: np.ndarray,
    ink: np.ndarray,
    a: int,
    b: int,
    ax: np.ndarray,
    ay: np.ndarray,
    bx: np.ndarray,
    by: np.ndarray,
    pen: float,
) -> dict[str, object]:
    order = np.lexsort((bx, by, ax, ay))
    ax = ax[order]
    ay = ay[order]
    bx = bx[order]
    by = by[order]
    count = int(ax.size)

    left = int(min(int(ax.min()), int(bx.min())))
    top = int(min(int(ay.min()), int(by.min())))
    right = int(max(int(ax.max()), int(bx.max()))) + 1
    bottom = int(max(int(ay.max()), int(by.max()))) + 1

    mx_all = 0.5 * (ax + bx)
    my_all = 0.5 * (ay + by)
    cx = float(mx_all.mean())
    cy = float(my_all.mean())
    center_idx = int(np.argmin((mx_all - cx) ** 2 + (my_all - cy) ** 2))
    banks = [
        [int(ax[center_idx]), int(ay[center_idx])],
        [int(bx[center_idx]), int(by[center_idx])],
    ]

    if count > MAX_SAMPLES:
        sample_idx = np.rint(np.linspace(0, count - 1, MAX_SAMPLES)).astype(np.intp)
    else:
        sample_idx = np.arange(count, dtype=np.intp)

    span = float(np.clip(pen, 1.0, 6.0))
    r_norm = max(3.0, 2.0 * span)
    nx, ny = _local_normals(ax, ay, bx, by, sample_idx, r_norm)

    ax_s = ax[sample_idx].astype(np.float64)
    ay_s = ay[sample_idx].astype(np.float64)
    bx_s = bx[sample_idx].astype(np.float64)
    by_s = by[sample_idx].astype(np.float64)
    mx_s = 0.5 * (ax_s + bx_s)
    my_s = 0.5 * (ay_s + by_s)

    conn_a, ink_a, near_a, r_a, d_a, lab_a, far_a, slope_a = _trace_side(
        owners, lab, depth, ink, a, ax_s, ay_s, mx_s, my_s, -nx, -ny, span
    )
    conn_b, ink_b, near_b, r_b, d_b, lab_b, far_b, slope_b = _trace_side(
        owners, lab, depth, ink, b, bx_s, by_s, mx_s, my_s, nx, ny, span
    )

    r_ink = max(1, round(0.5 * span))
    band_ink = (conn_a[:, : r_ink + 1] & ink_a[:, : r_ink + 1]).any(axis=1) | (
        conn_b[:, : r_ink + 1] & ink_b[:, : r_ink + 1]
    ).any(axis=1)
    ink_ratio = _unit_float(float(band_ink.mean()))

    paired_mask = near_a & near_b
    paired = int(paired_mask.sum())

    if paired == 0:
        delta_e = 0.0
        same = 0.0
        step = 0.0
        consensus = 0.0
        noise = 0.0
    else:
        de = np.linalg.norm(lab_a[paired_mask] - lab_b[paired_mask], axis=1)
        delta_e = max(0.0, _clean_float(float(np.median(de))))
        same = _unit_float(float(np.mean(de <= SAME_DELTA_E)))

        both_far = far_a & far_b
        only_a = far_a & (~far_b)
        only_b = (~far_a) & far_b
        raw = d_a - d_b
        extrap = np.where(
            both_far,
            (d_a - slope_a * r_a) - (d_b - slope_b * r_b),
            np.where(
                only_a,
                raw - slope_a * (r_a + r_b),
                np.where(only_b, raw + slope_b * (r_a + r_b), raw),
            ),
        )
        deltas = extrap[paired_mask]
        med = float(np.median(deltas))
        step = _clean_float(med)
        mad = float(np.median(np.abs(deltas - med)))
        noise = max(0.0, _clean_float(MAD_SCALE * mad))
        if abs(med) <= STEP_EPS:
            consensus = 0.0
        elif med > 0.0:
            consensus = _unit_float(float(np.mean(deltas > STEP_EPS)))
        else:
            consensus = _unit_float(float(np.mean(deltas < -STEP_EPS)))

    return {
        "parts": [int(a), int(b)],
        "banks": banks,
        "box": [left, top, right, bottom],
        "samples": count,
        "paired": paired,
        "delta_e": delta_e,
        "same": same,
        "ink": ink_ratio,
        "step": step,
        "consensus": consensus,
        "noise": noise,
    }


def scan_edges(
    owners: np.ndarray,
    lab: np.ndarray,
    depth: np.ndarray,
    ink: np.ndarray,
    pen: float,
) -> list[dict[str, object]]:
    """Measure every spatially connected non-background contact across the image."""
    own, lab_f, depth_f, ink_b, pen_f = _validate(owners, lab, depth, ink, pen)
    keys, ax, ay, bx, by = _collect_edges(own)
    if not keys.size:
        return []

    width = int(own.shape[1])
    splits = np.flatnonzero(keys[1:] != keys[:-1]) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [keys.size]))

    records: list[dict[str, object]] = []
    for start, end in zip(starts.tolist(), ends.tolist()):
        key = int(keys[start])
        a = key >> 16
        b = key & 0xFFFF
        p_ax = ax[start:end]
        p_ay = ay[start:end]
        p_bx = bx[start:end]
        p_by = by[start:end]
        for comp in _split_components(p_ax, p_ay, p_bx, p_by, width):
            records.append(
                _measure_component(
                    own,
                    lab_f,
                    depth_f,
                    ink_b,
                    a,
                    b,
                    p_ax[comp],
                    p_ay[comp],
                    p_bx[comp],
                    p_by[comp],
                    pen_f,
                )
            )

    records.sort(
        key=lambda r: (
            r["parts"][0],
            r["parts"][1],
            r["box"][1],
            r["box"][0],
            r["box"][3],
            r["box"][2],
            -r["samples"],
            r["banks"],
        )
    )
    return records
