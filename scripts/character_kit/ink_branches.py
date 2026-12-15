"""Extract 3-arm stroke junctions and smoothed branch samples from binary ink patches.

``branches(ink, pen_width)`` returns ``[((x, y), [arm0, arm1, arm2]), ...]`` where each arm is an
``N x 3`` float array ``(dx, dy, local_width)`` ordered from near to far for ``fit_junction``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from skimage.morphology import skeletonize

_MIN_POINTS, _NEAR_PW, _FAR_PW = 6, 1.5, 10.0
_MIN_SPAN_PW, _MIN_SPAN_PX, _SPUR_PW, _MERGE_PW = 1.5, 5.0, 1.5, 2.5


def _step(coords, u, v):
    return math.hypot(float(coords[u, 0] - coords[v, 0]), float(coords[u, 1] - coords[v, 1]))


def _arc(xy, center):
    s0 = math.hypot(float(xy[0, 0] - center[0]), float(xy[0, 1] - center[1]))
    return np.concatenate(([s0], s0 + np.cumsum(np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1])))))


def _build_graph(skel):
    ys, xs = np.nonzero(skel)
    idx = np.full(skel.shape, -1, dtype=np.int32)
    idx[ys, xs] = np.arange(len(ys), dtype=np.int32)
    adj, (h, w) = [set() for _ in range(len(ys))], skel.shape
    for u, (r, c) in enumerate(zip(ys.tolist(), xs.tolist())):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < h
                and 0 <= nc < w
                and idx[nr, nc] >= 0
                and not (dr and dc and (idx[nr, c] >= 0 or idx[r, nc] >= 0))
            ):
                v = int(idx[nr, nc])
                adj[u].add(v)
                adj[v].add(u)
    return adj, np.column_stack([xs, ys]).astype(float), ys, xs


def _walk(adj, coords, prev, curr, stop, limit):
    path, length = [], _step(coords, prev, curr)
    while curr not in stop:
        path.append(curr)
        nxts = [] if length > limit else [w for w in adj[curr] if w != prev]
        if not nxts:
            return path, length, -1
        prev, curr = curr, nxts[0]
        length += _step(coords, prev, curr)
    return path, length, curr


def _prune_spurs(adj, coords, max_len):
    while True:
        j_set, best = {u for u, nbrs in enumerate(adj) if len(nbrs) >= 3}, None
        for tip, nbrs in enumerate(adj):
            if len(nbrs) == 1:
                tail, length, hit = _walk(adj, coords, tip, next(iter(nbrs)), j_set, max_len)
                if hit >= 0 and length <= max_len and (best is None or length < best[0]):
                    best = (length, [tip, *tail], hit)
        if best is None:
            return
        adj[best[2]].discard(best[1][-1])
        for node in best[1]:
            adj[node].clear()


def _merge_junctions(adj, coords, radius):
    j_nodes = [u for u, nbrs in enumerate(adj) if len(nbrs) >= 3]
    j_set, j_adj, bridges = set(j_nodes), {u: set() for u in j_nodes}, {u: set() for u in j_nodes}
    for src in j_nodes:
        for w in adj[src]:
            path, length, hit = _walk(adj, coords, src, w, j_set, radius)
            if hit >= 0 and hit != src and length <= radius:
                j_adj[src].add(hit)
                bridges[src].update(path)
    seen, clusters = set(), []
    for root in j_nodes:
        if root in seen:
            continue
        comp, stack = set(), [root]
        while stack:
            u = stack.pop()
            if u not in comp:
                comp.add(u)
                stack.extend(j_adj[u] - comp)
        seen |= comp
        clusters.append((comp, set(comp).union(*(bridges[u] for u in comp))))
    return clusters


def _smooth_and_sample(path, hit_junc, center, coords, widths, pw):
    if len(path) < 2:
        return None
    p_arr, raw_xy = np.asarray(path, dtype=int), coords[path]
    s_raw = _arc(raw_xy, center)
    end_lim = min(11.5 * pw, s_raw[-1] - _NEAR_PW * pw) if hit_junc else 11.5 * pw
    keep = (s_raw >= 0.85 * pw) & (s_raw <= end_lim)
    if int(keep.sum()) < 2:
        return None
    sub_xy, sub_w = raw_xy[keep], widths[p_arr[keep]]
    sigma = min(max(1.2, 0.4 * pw), 2.5)
    rad = min(math.ceil(2.5 * sigma), len(sub_xy) - 1)
    kern = np.exp(-0.5 * (np.arange(-rad, rad + 1, dtype=float) / sigma) ** 2)
    kern /= kern.sum()
    padded = np.vstack(
        [2.0 * sub_xy[0] - sub_xy[rad:0:-1], sub_xy, 2.0 * sub_xy[-1] - sub_xy[len(sub_xy) - 2 :: -1][:rad]]
    )
    sm_xy = np.column_stack([np.convolve(padded[:, k], kern, mode="valid") for k in (0, 1)])
    sm_w = np.convolve(np.pad(sub_w, rad, mode="edge"), kern, mode="valid")
    s_sm = _arc(sm_xy, center)
    lo, hi = max(_NEAR_PW * pw, float(s_sm[0])), min(_FAR_PW * pw, float(s_sm[-1]))
    span = hi - lo
    if lo > 2.5 * pw + 1.0 or span < max(_MIN_SPAN_PW * pw, _MIN_SPAN_PX):
        return None
    grid = np.linspace(lo, hi, max(_MIN_POINTS, round(span / max(0.5 * pw, 1.0)) + 1))
    return np.column_stack(
        [*(np.interp(grid, s_sm, sm_xy[:, k]) - center[k] for k in (0, 1)), np.interp(grid, s_sm, sm_w)]
    )


def branches(ink: np.ndarray, pen_width: float) -> list[tuple[tuple[float, float], list[np.ndarray]]]:
    if (
        isinstance(pen_width, (bool, np.bool_))
        or not math.isfinite(float(pen_width))
        or float(pen_width) <= 0.0
    ):
        raise ValueError("pen_width must be a positive finite number")
    pw, arr = float(pen_width), np.asarray(ink)
    if arr.ndim != 2:
        raise ValueError("ink must be a 2D boolean array")
    mask = arr.astype(bool, copy=False)
    if mask.size == 0 or not mask.any() or mask.all():
        return []
    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    skel = skeletonize(mask)
    if not skel.any():
        return []
    adj, coords, ys, xs = _build_graph(skel)
    widths = np.maximum(2.0 * dist[ys, xs] - 0.5, 1.0).astype(float)
    _prune_spurs(adj, coords, max(_SPUR_PW * pw, 4.0))
    clusters = _merge_junctions(adj, coords, max(_MERGE_PW * pw, 4.0))
    all_cores = {u for _, core in clusters for u in core}
    max_walk, loop_thresh = 11.5 * pw, max(3.0 * pw, 6.0)
    out: list[tuple[tuple[float, float], list[np.ndarray]]] = []
    for comp, core in clusters:
        traced = []
        for u in core:
            for v in adj[u] - core:
                path, length, hit = _walk(adj, coords, u, v, all_cores, 2.0 * max_walk)
                if hit not in core:
                    traced.append((path, hit >= 0))
                elif length > loop_thresh:
                    traced.append((path[: len(path) // 2], False))
        if len(traced) != 3:
            continue
        m = coords[list(comp)].mean(axis=0)
        center = (float(m[0]), float(m[1]))
        valid = [
            a for p, hj in traced if (a := _smooth_and_sample(p, hj, center, coords, widths, pw)) is not None
        ]
        if len(valid) == 3:
            out.append((center, sorted(valid, key=lambda a: math.atan2(float(a[0, 1]), float(a[0, 0])))))
    return sorted(out, key=lambda item: (item[0][1], item[0][0]))
