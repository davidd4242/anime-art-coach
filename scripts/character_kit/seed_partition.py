"""Bounded offline 2-class geodesic seed partitioning kernel in CIELAB space."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

__all__ = ["MAX_WINDOW_SIDE", "partition"]

MAX_WINDOW_SIDE = 640
_TIE_REL_TOL = 1e-7
_STRUCT_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


def _validate_inputs(
    lab: np.ndarray,
    domain: np.ndarray,
    seeds: np.ndarray,
    barrier: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lab_arr = np.asarray(lab)
    domain_arr = np.asarray(domain)
    seeds_arr = np.asarray(seeds)
    barrier_arr = np.asarray(barrier)

    if lab_arr.ndim != 3 or lab_arr.shape[2] != 3:
        raise ValueError(f"lab must have shape (H, W, 3), got {lab_arr.shape}")
    h, w = lab_arr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Input arrays must be non-empty, got {(h, w)}")
    if max(h, w) > MAX_WINDOW_SIDE:
        raise ValueError(f"Window longest side {max(h, w)} exceeds maximum {MAX_WINDOW_SIDE}")

    expected_2d = (h, w)
    if domain_arr.shape != expected_2d:
        raise ValueError(f"domain must have shape {expected_2d}, got {domain_arr.shape}")
    if seeds_arr.shape != expected_2d:
        raise ValueError(f"seeds must have shape {expected_2d}, got {seeds_arr.shape}")
    if barrier_arr.shape != expected_2d:
        raise ValueError(f"barrier must have shape {expected_2d}, got {barrier_arr.shape}")

    if not np.issubdtype(lab_arr.dtype, np.floating):
        raise ValueError(f"lab must be a floating-point array, got {lab_arr.dtype}")
    if domain_arr.dtype != np.bool_:
        raise ValueError(f"domain must be a bool array, got {domain_arr.dtype}")
    if barrier_arr.dtype != np.bool_:
        raise ValueError(f"barrier must be a bool array, got {barrier_arr.dtype}")
    if not np.issubdtype(seeds_arr.dtype, np.integer):
        raise ValueError(f"seeds must be an integer array, got {seeds_arr.dtype}")

    if np.any((seeds_arr < 0) | (seeds_arr > 2)):
        raise ValueError("seeds values must be in {0, 1, 2}")

    seeded = seeds_arr > 0
    if np.any(seeded & ~domain_arr):
        raise ValueError("Seed pixels must lie within domain")
    if np.any(seeded & barrier_arr):
        raise ValueError("Seed pixels cannot lie on barrier")

    if np.any(domain_arr) and not np.all(np.isfinite(lab_arr[domain_arr])):
        raise ValueError("lab must be finite within domain")

    return lab_arr, domain_arr, seeds_arr, barrier_arr


def _edge_weights(lab_u: np.ndarray, lab_v: np.ndarray) -> np.ndarray:
    diff = lab_u.astype(np.float64, copy=False) - lab_v.astype(np.float64, copy=False)
    de = np.sqrt(np.sum(diff * diff, axis=1))
    return 1.0 + de * de * de


def partition(
    lab: np.ndarray,
    domain: np.ndarray,
    seeds: np.ndarray,
    barrier: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Partition valid domain pixels between two seed classes via 4-connected geodesics.

    Args:
        lab: Floating-point OpenCV CIELAB image of shape (H, W, 3) with L in [0, 100]
            and signed a, b channels.
        domain: Boolean mask of shape (H, W) marking the valid region.
        seeds: Integer (uint8) array of shape (H, W) with values 0 (unassigned),
            1 (object A), and 2 (object B).
        barrier: Boolean mask of shape (H, W) marking impassable lineart/protected pixels.

    Returns:
        (labels, margin):
            labels: uint8 array of shape (H, W) with values in {0, 1, 2}. Pixels outside
                domain, on barrier, unreachable, unassigned in single-class islands, or
                tied between both classes are 0.
            margin: float32 array of shape (H, W) in [0.0, 1.0], representing relative
                geodesic separation |d1 - d2| / (d1 + d2) (1.0 on preserved seeds, 0.0
                where labels == 0).
    """
    lab_arr, domain_arr, seeds_arr, barrier_arr = _validate_inputs(lab, domain, seeds, barrier)
    h, w = domain_arr.shape
    labels = np.zeros((h, w), dtype=np.uint8)
    margin = np.zeros((h, w), dtype=np.float32)

    walkable = domain_arr & ~barrier_arr
    if not np.any(walkable) or not np.any(seeds_arr):
        return labels, margin

    comp_ids, num_comps = ndimage.label(walkable, structure=_STRUCT_4)
    if num_comps == 0:
        return labels, margin

    has_s1 = np.zeros(num_comps + 1, dtype=np.bool_)
    has_s2 = np.zeros(num_comps + 1, dtype=np.bool_)
    has_s1[comp_ids[seeds_arr == 1]] = True
    has_s2[comp_ids[seeds_arr == 2]] = True
    has_s1[0] = False
    has_s2[0] = False

    single_comps = has_s1 ^ has_s2
    if np.any(single_comps):
        single_seed_mask = single_comps[comp_ids] & (seeds_arr > 0)
        labels[single_seed_mask] = seeds_arr[single_seed_mask].astype(np.uint8)
        margin[single_seed_mask] = 1.0

    active_comps = has_s1 & has_s2
    if not np.any(active_comps):
        return labels, margin

    active_mask = active_comps[comp_ids]
    active_ys, active_xs = np.nonzero(active_mask)
    n_nodes = int(active_ys.size)

    node_id = np.full((h, w), -1, dtype=np.int32)
    node_id[active_ys, active_xs] = np.arange(n_nodes, dtype=np.int32)

    h_mask = active_mask[:, :-1] & active_mask[:, 1:]
    hy, hx = np.nonzero(h_mask)
    u_h = node_id[hy, hx]
    v_h = node_id[hy, hx + 1]
    w_h = _edge_weights(lab_arr[hy, hx], lab_arr[hy, hx + 1])

    v_mask = active_mask[:-1, :] & active_mask[1:, :]
    vy, vx = np.nonzero(v_mask)
    u_v = node_id[vy, vx]
    v_v = node_id[vy + 1, vx]
    w_v = _edge_weights(lab_arr[vy, vx], lab_arr[vy + 1, vx])

    rows = np.concatenate((u_h, v_h, u_v, v_v))
    cols = np.concatenate((v_h, u_h, v_v, u_v))
    weights = np.concatenate((w_h, w_h, w_v, w_v))
    graph = csr_matrix((weights, (rows, cols)), shape=(n_nodes, n_nodes))

    s1_nodes = node_id[active_mask & (seeds_arr == 1)]
    s2_nodes = node_id[active_mask & (seeds_arr == 2)]

    d1 = dijkstra(graph, directed=True, indices=s1_nodes, min_only=True)
    d2 = dijkstra(graph, directed=True, indices=s2_nodes, min_only=True)

    denom = d1 + d2
    diff = d2 - d1
    valid = np.isfinite(d1) & np.isfinite(d2) & (denom > 0.0)
    rel_margin = np.zeros(n_nodes, dtype=np.float64)
    rel_margin[valid] = np.abs(diff[valid]) / denom[valid]

    is_tie = (~valid) | (rel_margin <= _TIE_REL_TOL)
    node_labels = np.zeros(n_nodes, dtype=np.uint8)
    node_labels[(~is_tie) & (diff > 0.0)] = 1
    node_labels[(~is_tie) & (diff < 0.0)] = 2

    node_margin = np.zeros(n_nodes, dtype=np.float32)
    node_margin[~is_tie] = np.clip(rel_margin[~is_tie], 0.0, 1.0).astype(np.float32)

    labels[active_ys, active_xs] = node_labels
    margin[active_ys, active_xs] = node_margin
    return labels, margin
