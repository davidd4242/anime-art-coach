"""Offline whole-image pigment cell partitioning from OpenCV CIELAB + ink mask."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph


def _l2(diff: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(diff * diff, axis=-1, dtype=np.float32))


def _normalize_lab(lab: np.ndarray, visible: np.ndarray) -> np.ndarray:
    """Convert OpenCV CIELAB (either float32 CIE scale or 8-bit 0..255 scale) to CIE float32."""
    lab_f = np.ascontiguousarray(lab, dtype=np.float32)
    if lab_f.ndim != 3 or lab_f.shape[2] != 3:
        raise ValueError(f"Expected lab shape (H, W, 3), got {lab_f.shape}")
    if lab_f.shape[:2] != visible.shape:
        raise ValueError(f"lab spatial shape {lab_f.shape[:2]} != mask shape {visible.shape}")
    if not np.all(np.isfinite(lab_f)):
        lab_f = np.nan_to_num(lab_f, nan=0.0, posinf=0.0, neginf=0.0)

    vis = lab_f[visible]
    if (
        vis.size > 0
        and float(vis[:, 0].min()) >= -1e-3
        and float(vis[:, 1:].min()) >= 15.0
        and (float(vis[:, 0].max()) > 100.5 or float(vis[:, 1:].max()) > 110.0)
    ):
        out = np.empty_like(lab_f)
        out[..., 0] = lab_f[..., 0] * (100.0 / 255.0)
        out[..., 1] = lab_f[..., 1] - 128.0
        out[..., 2] = lab_f[..., 2] - 128.0
        return out
    return lab_f


def _denoise_paint(lab: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """Remove single-pixel impulse noise and lightly smooth within 4-connected paint pixels."""
    h, w = paint.shape
    lab_p = np.pad(lab, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
    m_p = np.pad(paint, ((1, 1), (1, 1)), mode="constant", constant_values=False)

    ns = (
        lab_p[:-2, 1:-1],
        lab_p[2:, 1:-1],
        lab_p[1:-1, :-2],
        lab_p[1:-1, 2:],
    )
    vs = (
        m_p[:-2, 1:-1],
        m_p[2:, 1:-1],
        m_p[1:-1, :-2],
        m_p[1:-1, 2:],
    )

    inf = np.float32(1e9)
    d_self = [np.where(vs[k], _l2(ns[k] - lab), inf) for k in range(4)]
    min_d = np.minimum(np.minimum(d_self[0], d_self[1]), np.minimum(d_self[2], d_self[3]))
    n_valid = vs[0].astype(np.int8) + vs[1].astype(np.int8) + vs[2].astype(np.int8) + vs[3].astype(np.int8)

    min_pair = np.full((h, w), inf, dtype=np.float32)
    score = [np.zeros((h, w), dtype=np.float32) for _ in range(4)]
    for i in range(4):
        for j in range(i + 1, 4):
            both = vs[i] & vs[j]
            dij = _l2(ns[i] - ns[j])
            min_pair = np.minimum(min_pair, np.where(both, dij, inf))
            add = np.where(both, dij, np.float32(0.0))
            score[i] += add
            score[j] += add
    for k in range(4):
        score[k] = np.where(vs[k], score[k], inf)

    outlier = paint & (n_valid >= 2) & (min_d > 5.0) & (min_pair < 0.65 * min_d)
    cur = lab.copy()
    if np.any(outlier):
        oy, ox = np.nonzero(outlier)
        sc = np.stack([s[oy, ox] for s in score], axis=0)
        best = np.argmin(sc, axis=0)
        cand = np.stack([n[oy, ox] for n in ns], axis=0)
        cur[oy, ox] = cand[best, np.arange(len(oy))]

    # Edge-stopping masked Tukey-biweight smoothing (strictly 4-connected, zero weight for d >= 3.5).
    inv_ts = np.float32(1.0 / 3.5)
    for _ in range(2):
        cur_p = np.pad(cur, ((1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0.0)
        nbrs = (
            cur_p[:-2, 1:-1],
            cur_p[2:, 1:-1],
            cur_p[1:-1, :-2],
            cur_p[1:-1, 2:],
        )
        num = cur.copy()
        den = np.ones((h, w), dtype=np.float32)
        for n_k, v_k in zip(nbrs, vs):
            d = _l2(n_k - cur)
            u = np.minimum(d * inv_ts, np.float32(1.0))
            t = np.float32(1.0) - u * u
            w_k = np.where(v_k & paint, np.float32(0.25) * t * t, np.float32(0.0))
            num += w_k[..., None] * n_k
            den += w_k
        cur = num / den[..., None]

    return cur


def _detect_horiz_cuts(lab: np.ndarray, paint: np.ndarray) -> np.ndarray:
    """Detect color-step cuts on horizontal 4-connected edges while preserving smooth gradients."""
    h, w = paint.shape
    if w < 2:
        return np.zeros((h, 0), dtype=bool)

    valid = paint[:, :-1] & paint[:, 1:]
    g = lab[:, 1:, :] - lab[:, :-1, :]
    d = _l2(g)
    ew = w - 1

    dev_m1 = np.zeros((h, ew), dtype=np.float32)
    dev_p1 = np.zeros((h, ew), dtype=np.float32)
    dev_m2 = np.zeros((h, ew), dtype=np.float32)
    dev_p2 = np.zeros((h, ew), dtype=np.float32)
    has_l = np.zeros((h, ew), dtype=bool)
    has_r = np.zeros((h, ew), dtype=bool)
    span3 = np.zeros((h, ew), dtype=np.float32)

    if ew >= 2:
        d1 = _l2(g[:, 1:, :] - g[:, :-1, :])
        has_l[:, 1:] = valid[:, :-1]
        has_r[:, :-1] = valid[:, 1:]
        dev_m1[:, 1:] = np.where(valid[:, :-1], d1, np.float32(0.0))
        dev_p1[:, :-1] = np.where(valid[:, 1:], d1, np.float32(0.0))

    if ew >= 3:
        d2 = _l2(g[:, 2:, :] - g[:, :-2, :])
        v_chain = valid[:, :-2] & valid[:, 1:-1] & valid[:, 2:]
        dev_m2[:, 2:] = np.where(valid[:, :-2] & valid[:, 1:-1], d2, np.float32(0.0))
        dev_p2[:, :-2] = np.where(valid[:, 2:] & valid[:, 1:-1], d2, np.float32(0.0))
        span3[:, 1:-1] = np.where(v_chain, _l2(lab[:, 3:, :] - lab[:, :-3, :]), np.float32(0.0))

    dev_l = np.maximum(dev_m1, dev_m2)
    dev_r = np.maximum(dev_p1, dev_p2)
    both = has_l & has_r
    one = has_l ^ has_r
    dev_max = np.maximum(dev_l, dev_r)
    dev_min = np.minimum(dev_l, dev_r)
    only_dev = np.where(has_l, dev_l, dev_r)

    return valid & (
        (d >= 13.0)
        | (
            (d >= 5.0)
            & (
                (both & (dev_max >= 3.5) & (dev_min >= 1.5))
                | (one & (only_dev >= 3.5))
                | ((~has_l) & (~has_r) & (d >= 7.0))
            )
        )
        | (both & (d >= 3.5) & (dev_min >= 2.2) & (span3 >= 9.0))
    )


def _padded_dt(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = mask
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _refine_seeds(parent_seeds: np.ndarray, n_parent: int, finer_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Split a parent seed iff `finer_mask` splits it into >= 2 4-connected sub-cores."""
    n_f_cc, finer_cc = cv2.connectedComponents(finer_mask.astype(np.uint8), connectivity=4, ltype=cv2.CV_32S)
    n_finer = n_f_cc - 1
    if n_finer <= 0 or n_parent <= 0:
        return parent_seeds, n_parent

    fg = finer_cc > 0
    p_vals = parent_seeds[fg].astype(np.int64)
    f_vals = finer_cc[fg].astype(np.int64)
    stride = np.int64(n_finer + 1)
    uniq_pf = np.unique(p_vals * stride + f_vals)
    p_of_uniq = (uniq_pf // stride).astype(np.int32)
    sub_counts = np.bincount(p_of_uniq, minlength=n_parent + 1)
    split_parent = sub_counts >= 2
    if not np.any(split_parent):
        return parent_seeds, n_parent

    is_split = split_parent[parent_seeds]
    raw_new = np.where(
        is_split,
        np.where(finer_cc > 0, finer_cc + np.int32(n_parent), np.int32(0)),
        parent_seeds,
    )
    uniq_ids, inv = np.unique(raw_new, return_inverse=True)
    if uniq_ids[0] == 0:
        return inv.reshape(parent_seeds.shape).astype(np.int32), len(uniq_ids) - 1
    return (inv + 1).reshape(parent_seeds.shape).astype(np.int32), len(uniq_ids)


def _merge_neck_splits(
    labels: np.ndarray,
    n_seeds: int,
    lab_s: np.ndarray,
    open_h: np.ndarray,
    open_v: np.ndarray,
    r_loc: float,
) -> np.ndarray:
    """Re-merge neck-pinched seeds only when colors match smoothly across the neck."""
    h, w = labels.shape
    eh_diff = (
        open_h & (labels[:, :-1] > 0) & (labels[:, 1:] > 0) & (labels[:, :-1] != labels[:, 1:])
        if w > 1
        else np.zeros((h, 0), dtype=bool)
    )
    ev_diff = (
        open_v & (labels[:-1, :] > 0) & (labels[1:, :] > 0) & (labels[:-1, :] != labels[1:, :])
        if h > 1
        else np.zeros((0, w), dtype=bool)
    )
    if not (np.any(eh_diff) or np.any(ev_diff)):
        return labels

    n_lbl = n_seeds + 1
    flat_lbl = labels.ravel()
    counts = np.bincount(flat_lbl, minlength=n_lbl).astype(np.float64)
    safe_cnt = np.maximum(counts, 1.0)
    mean_lab = np.zeros((n_lbl, 3), dtype=np.float64)
    var_sum = np.zeros(n_lbl, dtype=np.float64)
    for ch in range(3):
        vals = lab_s[..., ch].ravel().astype(np.float64)
        s1 = np.bincount(flat_lbl, weights=vals, minlength=n_lbl)
        s2 = np.bincount(flat_lbl, weights=vals * vals, minlength=n_lbl)
        m = s1 / safe_cnt
        mean_lab[:, ch] = m
        var_sum += np.maximum(s2 / safe_cnt - m * m, 0.0)
    std_lab = np.sqrt(var_sum)

    a_parts, b_parts, d_parts = [], [], []
    nh = 0
    if np.any(eh_diff):
        a_h = labels[:, :-1][eh_diff]
        b_h = labels[:, 1:][eh_diff]
        d_h = _l2(lab_s[:, 1:][eh_diff] - lab_s[:, :-1][eh_diff]).astype(np.float64)
        nh = len(a_h)
        a_parts.append(a_h)
        b_parts.append(b_h)
        d_parts.append(d_h)
    if np.any(ev_diff):
        a_v = labels[:-1, :][ev_diff]
        b_v = labels[1:, :][ev_diff]
        d_v = _l2(lab_s[1:, :][ev_diff] - lab_s[:-1, :][ev_diff]).astype(np.float64)
        a_parts.append(a_v)
        b_parts.append(b_v)
        d_parts.append(d_v)

    a_all = np.concatenate(a_parts)
    b_all = np.concatenate(b_parts)
    d_all = np.concatenate(d_parts)

    stride = np.int64(n_lbl)
    lo = np.minimum(a_all, b_all).astype(np.int64)
    hi = np.maximum(a_all, b_all).astype(np.int64)
    uniq_keys, inv = np.unique(lo * stride + hi, return_inverse=True)
    n_pairs = len(uniq_keys)
    pair_cnt = np.bincount(inv, minlength=n_pairs).astype(np.float64)
    iface_dE = np.bincount(inv, weights=d_all, minlength=n_pairs) / np.maximum(pair_cnt, 1.0)
    pair_a = (uniq_keys // stride).astype(np.int32)
    pair_b = (uniq_keys % stride).astype(np.int32)

    # Sample local bulk Lab at distance [2, r_loc] on each side of every neck interface.
    iface_pair = np.full((h, w), -1, dtype=np.int32)
    if nh > 0:
        hy, hx = np.nonzero(eh_diff)
        iface_pair[hy, hx] = inv[:nh]
        iface_pair[hy, hx + 1] = inv[:nh]
    if len(a_all) > nh:
        vy, vx = np.nonzero(ev_diff)
        iface_pair[vy, vx] = inv[nh:]
        iface_pair[vy + 1, vx] = inv[nh:]

    iy_nz, ix_nz = np.nonzero(iface_pair >= 0)
    pad = int(np.ceil(r_loc)) + 2
    y0 = max(0, int(iy_nz.min()) - pad)
    y1 = min(h, int(iy_nz.max()) + pad + 1)
    x0 = max(0, int(ix_nz.min()) - pad)
    x1 = min(w, int(ix_nz.max()) + pad + 1)

    sub_ip = iface_pair[y0:y1, x0:x1]
    sub_lbl = labels[y0:y1, x0:x1]
    sub_lab = lab_s[y0:y1, x0:x1]

    d_if, (ny, nx) = ndimage.distance_transform_edt(sub_ip < 0, return_distances=True, return_indices=True)
    near_mask = (d_if >= 2.0) & (d_if <= r_loc) & (sub_lbl > 0)
    loc_a = mean_lab[pair_a].copy()
    loc_b = mean_lab[pair_b].copy()
    if np.any(near_mask):
        near_pidx = sub_ip[ny[near_mask], nx[near_mask]]
        near_lbl = sub_lbl[near_mask]
        near_lab = sub_lab[near_mask].astype(np.float64)
        is_a = near_lbl == pair_a[near_pidx]
        is_b = near_lbl == pair_b[near_pidx]
        cnt_a = np.bincount(near_pidx[is_a], minlength=n_pairs).astype(np.float64)
        cnt_b = np.bincount(near_pidx[is_b], minlength=n_pairs).astype(np.float64)
        has_a = cnt_a > 0
        has_b = cnt_b > 0
        for ch in range(3):
            sa = np.bincount(near_pidx[is_a], weights=near_lab[is_a, ch], minlength=n_pairs)
            sb = np.bincount(near_pidx[is_b], weights=near_lab[is_b, ch], minlength=n_pairs)
            loc_a[has_a, ch] = sa[has_a] / cnt_a[has_a]
            loc_b[has_b, ch] = sb[has_b] / cnt_b[has_b]

    local_dE = np.linalg.norm(loc_a - loc_b, axis=1)
    global_dE = np.linalg.norm(mean_lab[pair_a] - mean_lab[pair_b], axis=1)
    std_sum = std_lab[pair_a] + std_lab[pair_b]

    do_merge = (
        (iface_dE <= 4.5)
        & (local_dE <= 10.0)
        & ((global_dE <= 12.0) | ((local_dE <= 8.5) & (iface_dE <= 3.5) & (std_sum >= 0.35 * global_dE)))
    )
    if not np.any(do_merge):
        return labels

    ma = pair_a[do_merge]
    mb = pair_b[do_merge]
    m_adj = sparse.coo_matrix((np.ones(len(ma), dtype=np.int8), (ma, mb)), shape=(n_lbl, n_lbl))
    _, comp_m = csgraph.connected_components(m_adj, directed=False, return_labels=True)
    remap = np.zeros(n_lbl, dtype=np.int32)
    remap[1:] = comp_m[1:].astype(np.int32) + 1
    return remap[labels]


def pigment_cells(
    lab: np.ndarray,
    visible: np.ndarray,
    ink: np.ndarray,
    pen: float,
) -> np.ndarray:
    """Partition visible non-ink pixels into 4-connected pigment cell labels (H x W int32).

    Parameters
    ----------
    lab : np.ndarray
        (H, W, 3) float32 OpenCV CIELAB image (CIE float32 or 0..255 uint8-scaled float32).
    visible : np.ndarray
        (H, W) bool mask of non-transparent pixels.
    ink : np.ndarray
        (H, W) bool mask of solid ink / lineart pixels.
    pen : float
        Positive stroke width in pixels for physical-scale adaptation.

    Returns
    -------
    np.ndarray
        (H, W) int32 label map. Background (~visible), ink, and tiny fragments without a clear
        interior are 0; every positive ID 1..K is a single 4-connected color cell.
    """
    vis = np.asarray(visible, dtype=bool)
    ink_m = np.asarray(ink, dtype=bool)
    if vis.ndim != 2 or ink_m.shape != vis.shape:
        raise ValueError(f"Mismatched mask shapes: visible={vis.shape}, ink={ink_m.shape}")
    h, w = vis.shape
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.int32)

    pen_f = float(pen)
    if not np.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError(f"pen must be a positive finite number, got {pen}")

    paint = vis & (~ink_m)
    if not np.any(paint):
        return np.zeros((h, w), dtype=np.int32)

    lab_cie = _normalize_lab(lab, vis)

    # 1. Denoise single-pixel impulse noise and smooth micro-noise strictly inside `paint`.
    lab_s = _denoise_paint(lab_cie, paint)

    # 2. Gradient-aware color-step barrier detection on 4-connected edges.
    cut_h = _detect_horiz_cuts(lab_s, paint)
    cut_v = _detect_horiz_cuts(np.transpose(lab_s, (1, 0, 2)), paint.T).T
    open_h = (paint[:, :-1] & paint[:, 1:] & (~cut_h)) if w > 1 else np.zeros((h, 0), dtype=bool)
    open_v = (paint[:-1, :] & paint[1:, :] & (~cut_v)) if h > 1 else np.zeros((0, w), dtype=bool)

    # 3. 4-connected components on the open-edge graph (C_raw).
    n_paint = int(paint.sum())
    node_id = np.full((h, w), -1, dtype=np.int32)
    node_id[paint] = np.arange(n_paint, dtype=np.int32)
    u_edges, v_edges = [], []
    if w > 1 and np.any(open_h):
        u_edges.append(node_id[:, :-1][open_h])
        v_edges.append(node_id[:, 1:][open_h])
    if h > 1 and np.any(open_v):
        u_edges.append(node_id[:-1, :][open_v])
        v_edges.append(node_id[1:, :][open_v])
    if u_edges:
        u_all = np.concatenate(u_edges)
        v_all = np.concatenate(v_edges)
        adj_raw = sparse.coo_matrix(
            (np.ones(len(u_all), dtype=np.int8), (u_all, v_all)),
            shape=(n_paint, n_paint),
        )
        n_raw, raw_cc = csgraph.connected_components(adj_raw, directed=False, return_labels=True)
    else:
        n_raw = n_paint
        raw_cc = np.arange(n_paint, dtype=np.int32)
    c_raw = np.zeros((h, w), dtype=np.int32)
    c_raw[paint] = raw_cc.astype(np.int32) + 1

    # 4. Physical-scale clearance map and 3-level neck-pinching seed extraction.
    s_pen = max(pen_f, 1.0)
    r_min = max(1.45, 0.75 * s_pen)
    r_pinch1 = max(2.6, 1.3 * s_pen)
    r_pinch2 = max(4.6, 2.3 * s_pen)
    min_area = max(16, round(3.5 * s_pen * s_pen))

    on_cut = np.zeros((h, w), dtype=bool)
    if w > 1 and np.any(cut_h):
        on_cut[:, :-1] |= cut_h
        on_cut[:, 1:] |= cut_h
    if h > 1 and np.any(cut_v):
        on_cut[:-1, :] |= cut_v
        on_cut[1:, :] |= cut_v

    dt_paint = _padded_dt(paint)
    dt_cut = _padded_dt(paint & (~on_cut)) + np.float32(0.5)
    dt = np.where(paint, np.minimum(dt_paint, dt_cut), np.float32(0.0))

    n_s0, seeds = cv2.connectedComponents((dt >= r_min).astype(np.uint8), connectivity=4, ltype=cv2.CV_32S)
    n_seeds = n_s0 - 1
    if n_seeds <= 0:
        return np.zeros((h, w), dtype=np.int32)

    seeds, n_seeds = _refine_seeds(seeds, n_seeds, dt > r_pinch1)
    seeds, n_seeds = _refine_seeds(seeds, n_seeds, dt > r_pinch2)

    # 5. Partition multi-seed C_raw components along open edges via color-weighted Dijkstra.
    s_fg = seeds > 0
    if not np.any(s_fg):
        return np.zeros((h, w), dtype=np.int32)

    c_vals = c_raw[s_fg].astype(np.int64)
    s_vals = seeds[s_fg].astype(np.int64)
    s_stride = np.int64(n_seeds + 1)
    uniq_cs = np.unique(c_vals * s_stride + s_vals)
    c_u = (uniq_cs // s_stride).astype(np.int32)
    s_u = (uniq_cs % s_stride).astype(np.int32)
    seed_cnt = np.bincount(c_u, minlength=n_raw + 1)

    single_seed_of_c = np.zeros(n_raw + 1, dtype=np.int32)
    is_single = seed_cnt[c_u] == 1
    single_seed_of_c[c_u[is_single]] = s_u[is_single]

    labels = single_seed_of_c[c_raw]
    multi_mask = seed_cnt[c_raw] >= 2
    if np.any(multi_mask):
        s_multi = multi_mask & s_fg
        labels[s_multi] = seeds[s_multi]
        ns_mask = multi_mask & (~s_fg)
        if np.any(ns_mask):
            sb_mask = np.zeros((h, w), dtype=bool)
            if w > 1:
                sb_mask[:, :-1] |= open_h & s_multi[:, :-1] & ns_mask[:, 1:]
                sb_mask[:, 1:] |= open_h & ns_mask[:, :-1] & s_multi[:, 1:]
            if h > 1:
                sb_mask[:-1, :] |= open_v & s_multi[:-1, :] & ns_mask[1:, :]
                sb_mask[1:, :] |= open_v & ns_mask[:-1, :] & s_multi[1:, :]

            sub_mask = ns_mask | sb_mask
            n_sub = int(sub_mask.sum())
            if np.any(sb_mask) and n_sub > 0:
                sub_id = np.full((h, w), -1, dtype=np.int32)
                sub_id[sub_mask] = np.arange(n_sub, dtype=np.int32)

                su, sv, sw = [], [], []
                if w > 1:
                    eh_sub = open_h & sub_mask[:, :-1] & sub_mask[:, 1:] & ~(sb_mask[:, :-1] & sb_mask[:, 1:])
                    if np.any(eh_sub):
                        su.append(sub_id[:, :-1][eh_sub])
                        sv.append(sub_id[:, 1:][eh_sub])
                        dh = _l2(lab_s[:, 1:][eh_sub] - lab_s[:, :-1][eh_sub])
                        sw.append((1.0 + 2.0 * dh).astype(np.float64))
                if h > 1:
                    ev_sub = open_v & sub_mask[:-1, :] & sub_mask[1:, :] & ~(sb_mask[:-1, :] & sb_mask[1:, :])
                    if np.any(ev_sub):
                        su.append(sub_id[:-1, :][ev_sub])
                        sv.append(sub_id[1:, :][ev_sub])
                        dv = _l2(lab_s[1:, :][ev_sub] - lab_s[:-1, :][ev_sub])
                        sw.append((1.0 + 2.0 * dv).astype(np.float64))

                if su:
                    graph = sparse.coo_matrix(
                        (np.concatenate(sw), (np.concatenate(su), np.concatenate(sv))),
                        shape=(n_sub, n_sub),
                    ).tocsr()
                    _, _, sources = csgraph.dijkstra(
                        graph,
                        directed=False,
                        indices=sub_id[sb_mask],
                        return_predecessors=True,
                        min_only=True,
                    )
                    sub_seed = seeds[sub_mask]
                    ns_src = sources[sub_id[ns_mask]]
                    valid_ns = ns_src >= 0
                    assigned = np.zeros(len(ns_src), dtype=np.int32)
                    assigned[valid_ns] = sub_seed[ns_src[valid_ns]]
                    labels[ns_mask] = assigned

        # 6. Anti-leakage merge of pinched seeds that genuinely belong to one smooth region.
        r_loc = max(6.0, 1.8 * r_pinch1)
        labels = _merge_neck_splits(labels, n_seeds, lab_s, open_h, open_v, r_loc)

    # 7. Guarantee background=0, ink=0, strict 4-connectivity per label, and clear-interior filter.
    labels[~paint] = 0
    pos = labels > 0
    if not np.any(pos):
        return np.zeros((h, w), dtype=np.int32)

    n_pos = int(pos.sum())
    pid = np.full((h, w), -1, dtype=np.int32)
    pid[pos] = np.arange(n_pos, dtype=np.int32)
    fu, fv = [], []
    if w > 1:
        sh = pos[:, :-1] & pos[:, 1:] & (labels[:, :-1] == labels[:, 1:])
        if np.any(sh):
            fu.append(pid[:, :-1][sh])
            fv.append(pid[:, 1:][sh])
    if h > 1:
        sv = pos[:-1, :] & pos[1:, :] & (labels[:-1, :] == labels[1:, :])
        if np.any(sv):
            fu.append(pid[:-1, :][sv])
            fv.append(pid[1:, :][sv])

    if fu:
        adj_f = sparse.coo_matrix(
            (np.ones(sum(len(x) for x in fu), dtype=np.int8), (np.concatenate(fu), np.concatenate(fv))),
            shape=(n_pos, n_pos),
        )
        n_cc, cc = csgraph.connected_components(adj_f, directed=False, return_labels=True)
    else:
        n_cc = n_pos
        cc = np.arange(n_pos, dtype=np.int32)

    out = np.zeros((h, w), dtype=np.int32)
    out[pos] = cc.astype(np.int32) + 1

    area = np.bincount(out.ravel(), minlength=n_cc + 1)
    max_dt = np.zeros(n_cc + 1, dtype=np.float32)
    np.maximum.at(max_dt, out.ravel(), dt.ravel())

    keep = np.zeros(n_cc + 1, dtype=bool)
    keep[1:] = (area[1:] >= min_area) & (max_dt[1:] >= r_min)
    remap = np.zeros(n_cc + 1, dtype=np.int32)
    remap[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    return remap[out]
