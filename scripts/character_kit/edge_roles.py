"""Local independent evidence for part identities across misaligned boundaries."""

from __future__ import annotations

import cv2
import numpy as np

from .visible_parts import (
    ARM,
    CLOTH,
    EXTRA,
    FACE,
    FAMILIES,
    HAIR,
    LEG,
    OUT,
    SHOE,
    TRIM,
    UNKNOWN,
    disk,
)

_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_VALID_TARGETS = frozenset((HAIR, FACE, ARM, LEG, CLOTH, TRIM, SHOE, EXTRA))
_FOCUS_PAIRS = frozenset(
    (
        frozenset((ARM, CLOTH)),
        frozenset((ARM, TRIM)),
        frozenset((HAIR, FACE)),
        frozenset((EXTRA, FACE)),
        frozenset((LEG, SHOE)),
        frozenset((SHOE, CLOTH)),
        frozenset((SHOE, TRIM)),
    )
)


def _lab_gradients(lab: np.ndarray, pen: float) -> np.ndarray:
    """Compute lightly smoothed CIELAB gradient magnitude in ΔE step units."""
    sigma = float(np.clip(0.35 * pen, 0.45, 1.2))
    smooth = cv2.GaussianBlur(lab, (0, 0), sigma)
    sq = np.zeros(lab.shape[:2], dtype=np.float32)
    for ch in range(3):
        gx = cv2.Sobel(smooth[:, :, ch], cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
        gy = cv2.Sobel(smooth[:, :, ch], cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
        sq += gx * gx + gy * gy
    return np.sqrt(sq)


def _geodesic_band(seeds: np.ndarray, domain: np.ndarray, max_steps: int) -> np.ndarray:
    """4-connected geodesic step distance from seeds inside domain; -1 outside."""
    dist = np.full(domain.shape, -1, dtype=np.int16)
    front = (seeds & domain).astype(np.uint8)
    if not front.any():
        return dist
    dist[front > 0] = 0
    dom_u8 = domain.astype(np.uint8)
    reached = front.copy()
    for step in range(1, max_steps + 1):
        nxt = cv2.dilate(front, _CROSS4) & dom_u8 & (reached == 0)
        if not nxt.any():
            break
        dist[nxt > 0] = step
        reached |= nxt
        front = nxt
    return dist


def _cross_diffs(lab_w: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> np.ndarray:
    """Collect Lab differences for all 4-adjacent (mask_a, mask_b) pixel pairs."""
    chunks = []
    for a, b, la, lb in (
        (mask_a[:, :-1], mask_b[:, 1:], lab_w[:, :-1], lab_w[:, 1:]),
        (mask_a[:, 1:], mask_b[:, :-1], lab_w[:, 1:], lab_w[:, :-1]),
        (mask_a[:-1, :], mask_b[1:, :], lab_w[:-1, :], lab_w[1:, :]),
        (mask_a[1:, :], mask_b[:-1, :], lab_w[1:, :], lab_w[:-1, :]),
    ):
        hit = a & b
        if hit.any():
            chunks.append(la[hit] - lb[hit])
    if not chunks:
        return np.empty((0, 3), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def _internal_step(lab_w: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Median 4-neighbor Lab and chroma step strictly inside mask."""
    chunks = []
    h_hit = mask[:, :-1] & mask[:, 1:]
    if h_hit.any():
        chunks.append(lab_w[:, :-1][h_hit] - lab_w[:, 1:][h_hit])
    v_hit = mask[:-1, :] & mask[1:, :]
    if v_hit.any():
        chunks.append(lab_w[:-1, :][v_hit] - lab_w[1:, :][v_hit])
    if not chunks:
        return 0.0, 0.0
    diffs = np.concatenate(chunks, axis=0)
    full = float(np.median(np.linalg.norm(diffs, axis=1)))
    ab = float(np.median(np.linalg.norm(diffs[:, 1:], axis=1)))
    return full, ab


def _robust_proto(
    lab_w: np.ndarray, grad_w: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, float, float, float, np.ndarray]:
    """Estimate local interior Lab median and robust spreads from low-gradient pixels."""
    use = mask
    if int(mask.sum()) >= 24:
        cut = float(np.percentile(grad_w[mask], 65))
        quiet = mask & (grad_w <= cut)
        if int(quiet.sum()) >= 12:
            use = quiet
    vals = lab_w[use]
    ref = np.median(vals, axis=0).astype(np.float32)
    delta = vals - ref
    spread = float(np.median(np.linalg.norm(delta, axis=1)))
    ab_spread = float(np.median(np.linalg.norm(delta[:, 1:], axis=1)))
    l_spread = float(np.median(np.abs(delta[:, 0])))
    return ref, spread, ab_spread, l_spread, use


def _dominant_material(mat_vals: np.ndarray) -> int:
    valid = mat_vals[(mat_vals > 0) & (mat_vals < len(FAMILIES))]
    if not valid.size:
        return OUT
    return int(np.bincount(valid).argmax())


def _pair_windows(
    owners: np.ndarray,
    material: np.ndarray,
    ink: np.ndarray,
    pad: int,
):
    """Yield (id_a, id_b, slice, seam_mask) windows for non-ink cross-part contacts."""
    h, w = owners.shape
    non_ink = (owners > 0) & ~ink
    h_hit = (
        non_ink[:, :-1]
        & non_ink[:, 1:]
        & (owners[:, :-1] != owners[:, 1:])
        & (material[:, :-1] != material[:, 1:])
    )
    v_hit = (
        non_ink[:-1, :]
        & non_ink[1:, :]
        & (owners[:-1, :] != owners[1:, :])
        & (material[:-1, :] != material[1:, :])
    )

    ys_list, xs_list, ys2_list, xs2_list, keys_list = [], [], [], [], []
    if h_hit.any():
        hy, hx = np.nonzero(h_hit)
        a = owners[hy, hx]
        b = owners[hy, hx + 1]
        lo = np.minimum(a, b).astype(np.uint64)
        hi = np.maximum(a, b).astype(np.uint64)
        ys_list.append(hy)
        xs_list.append(hx)
        ys2_list.append(hy)
        xs2_list.append(hx + 1)
        keys_list.append((lo << np.uint64(16)) | hi)
    if v_hit.any():
        vy, vx = np.nonzero(v_hit)
        a = owners[vy, vx]
        b = owners[vy + 1, vx]
        lo = np.minimum(a, b).astype(np.uint64)
        hi = np.maximum(a, b).astype(np.uint64)
        ys_list.append(vy)
        xs_list.append(vx)
        ys2_list.append(vy + 1)
        xs2_list.append(vx)
        keys_list.append((lo << np.uint64(16)) | hi)
    if not keys_list:
        return

    ys = np.concatenate(ys_list)
    xs = np.concatenate(xs_list)
    ys2 = np.concatenate(ys2_list)
    xs2 = np.concatenate(xs2_list)
    keys = np.concatenate(keys_list)
    order = np.argsort(keys, kind="mergesort")
    ys_s, xs_s = ys[order], xs[order]
    ys2_s, xs2_s = ys2[order], xs2[order]
    keys_s = keys[order]
    uniq, starts, counts = np.unique(keys_s, return_index=True, return_counts=True)

    tile_span = max(160, 5 * pad)
    tile_stride = max(64, tile_span - pad)

    for key, start, count in zip(uniq.tolist(), starts.tolist(), counts.tolist(), strict=True):
        if count < 3:
            continue
        id_a = int(key >> 16)
        id_b = int(key & 0xFFFF)
        py = ys_s[start : start + count]
        px = xs_s[start : start + count]
        py2 = ys2_s[start : start + count]
        px2 = xs2_s[start : start + count]
        y0 = int(min(py.min(), py2.min()))
        x0 = int(min(px.min(), px2.min()))
        y1 = int(max(py.max(), py2.max())) + 1
        x1 = int(max(px.max(), px2.max())) + 1
        bitmap = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        bitmap[py - y0, px - x0] = 1
        bitmap[py2 - y0, px2 - x0] = 1
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(bitmap, connectivity=8)
        for cid in range(1, n_cc):
            cx, cy, cw, ch, carea = map(int, stats[cid])
            if carea < 4:
                continue
            wy0 = max(0, y0 + cy - pad)
            wy1 = min(h, y0 + cy + ch + pad)
            wx0 = max(0, x0 + cx - pad)
            wx1 = min(w, x0 + cx + cw + pad)
            seam_full = np.zeros((wy1 - wy0, wx1 - wx0), dtype=bool)
            sy0 = y0 + cy - wy0
            sx0 = x0 + cx - wx0
            seam_full[sy0 : sy0 + ch, sx0 : sx0 + cw] = cc[cy : cy + ch, cx : cx + cw] == cid
            if wy1 - wy0 <= tile_span and wx1 - wx0 <= tile_span:
                yield id_a, id_b, np.s_[wy0:wy1, wx0:wx1], seam_full
                continue
            row_starts = (
                [wy0]
                if wy1 - wy0 <= tile_span
                else list(range(wy0, wy1 - tile_span, tile_stride)) + [wy1 - tile_span]
            )
            col_starts = (
                [wx0]
                if wx1 - wx0 <= tile_span
                else list(range(wx0, wx1 - tile_span, tile_stride)) + [wx1 - tile_span]
            )
            for ty0 in row_starts:
                ty1 = min(wy1, ty0 + tile_span)
                for tx0 in col_starts:
                    tx1 = min(wx1, tx0 + tile_span)
                    yield (
                        id_a,
                        id_b,
                        np.s_[ty0:ty1, tx0:tx1],
                        seam_full[ty0 - wy0 : ty1 - wy0, tx0 - wx0 : tx1 - wx0],
                    )


def _evaluate_direction(
    ow: np.ndarray,
    mat_w: np.ndarray,
    lab_w: np.ndarray,
    ink_w: np.ndarray,
    parser_w: np.ndarray,
    grad_w: np.ndarray,
    seam_w: np.ndarray,
    id_a: int,
    id_b: int,
    owner_area_a: int,
    pen: float,
    max_depth: int,
    min_area: int,
    ink_k: np.ndarray,
) -> list[tuple[np.ndarray, int, np.ndarray]]:
    """Find verified misaligned slivers inside owner id_a that belong to adjacent owner id_b."""
    mask_a = ow == id_a
    mask_b = ow == id_b
    if not mask_a.any() or not mask_b.any():
        return []

    mat_a = _dominant_material(mat_w[mask_a])
    mat_b = _dominant_material(mat_w[mask_b])
    if mat_b not in _VALID_TARGETS or mat_a == mat_b:
        return []

    open_a = mask_a & ~ink_w
    open_b = mask_b & ~ink_w
    seam_a = open_a & seam_w & (cv2.dilate(open_b.astype(np.uint8), _CROSS4) > 0)
    seam_b = open_b & seam_w & (cv2.dilate(open_a.astype(np.uint8), _CROSS4) > 0)
    min_contact = max(3, round(1.4 * pen))
    if int(seam_a.sum()) < min_contact or int(seam_b.sum()) < min_contact:
        return []

    gdist_a = _geodesic_band(seam_a, open_a, max_depth)
    band = gdist_a >= 0
    gdist_b = _geodesic_band(seam_b, open_b, max(max_depth, 16))

    ink_buf = cv2.dilate(ink_w.astype(np.uint8), ink_k) > 0
    near_reach = max(4, round(2.5 * pen))
    cand_b = (gdist_b >= 1) & (gdist_b <= near_reach) & ~ink_buf
    if int(cand_b.sum()) < 16:
        cand_b = (gdist_b >= 1) & ~ink_buf
    if int(cand_b.sum()) < 12:
        cand_b = (gdist_b >= 0) & ~ink_w
    if int(cand_b.sum()) < 8:
        return []

    core_a = open_a & ~band & ~ink_buf
    if int(core_a.sum()) < 12:
        core_a = open_a & ~band
    if int(core_a.sum()) < 12:
        d_max = int(gdist_a.max())
        if d_max >= 3:
            core_a = open_a & (gdist_a >= max(2, round(0.6 * d_max))) & ~ink_buf
    if int(core_a.sum()) < 8:
        return []

    ref_b, spread_b, ab_spread_b, l_spread_b, sample_b = _robust_proto(lab_w, grad_w, cand_b)
    ref_a, _, _, _, sample_a = _robust_proto(lab_w, grad_w, core_a)
    int_step_b, int_step_ab_b = _internal_step(lab_w, sample_b)

    pair_sep = float(np.linalg.norm(ref_a - ref_b))
    pair_ab_sep = float(np.linalg.norm(ref_a[1:] - ref_b[1:]))
    pair_l_sep = abs(float(ref_a[0] - ref_b[0]))
    is_focus = frozenset((mat_a, mat_b)) in _FOCUS_PAIRS
    low_contrast = pair_sep < 9.0

    spread_b_eff = float(np.clip(spread_b, 2.5, 9.0))
    ab_spread_b_eff = float(np.clip(ab_spread_b, 1.8, 6.5))
    tol_b = max(9.5, min(18.0, 3.0 * spread_b_eff + 4.5))
    tol_ab = max(6.5, min(13.0, 2.8 * ab_spread_b_eff + 3.0))
    max_l_over = max(7.0, 2.2 * l_spread_b)

    diff_b = lab_w - ref_b
    diff_a = lab_w - ref_a
    d_b = np.linalg.norm(diff_b, axis=2)
    d_a = np.linalg.norm(diff_a, axis=2)
    dab_b = np.linalg.norm(diff_b[:, :, 1:], axis=2)
    dab_a = np.linalg.norm(diff_a[:, :, 1:], axis=2)
    dl_b = np.abs(diff_b[:, :, 0])
    dl_a = np.abs(diff_a[:, :, 0])

    if low_contrast:
        match_b = band & (d_b <= 8.5) & (dab_b <= 6.0) & (lab_w[:, :, 0] <= ref_b[0] + max_l_over)
    else:
        d_b_strict = np.hypot(0.85 * dl_b, 1.15 * dab_b)
        d_a_shade = np.hypot(0.35 * dl_a, dab_a)
        margin = max(3.5, 0.22 * pair_sep)
        match_b = (
            band
            & (d_b <= tol_b)
            & (dab_b <= tol_ab)
            & (lab_w[:, :, 0] <= ref_b[0] + max_l_over)
            & (d_b + margin < d_a)
        )
        if pair_ab_sep >= 8.0:
            match_b &= (dab_b + 3.0 < dab_a) & (d_b_strict < 0.92 * d_a_shade)
        else:
            match_b &= (dl_b <= max(7.0, 0.25 * pair_l_sep)) & (d_b < 0.45 * d_a)

    if not (match_b & seam_a).any():
        return []

    _, cc = cv2.connectedComponents(match_b.astype(np.uint8), connectivity=4)
    touch_ids = np.unique(cc[match_b & seam_a])
    touch_ids = touch_ids[touch_ids > 0]
    if not touch_ids.size:
        return []

    sample_a_lab = lab_w[sample_a]
    third_fg = (ow > 0) & (ow != id_a) & (ow != id_b)
    b_l = float(ref_b[0])
    b_c = float(np.hypot(ref_b[1], ref_b[2]))
    a_l = float(ref_a[0])
    a_c = float(np.hypot(ref_a[1], ref_a[2]))

    unreached_a_adj = cv2.dilate((open_a & ~band).astype(np.uint8), _CROSS4) > 0
    wall_zone = (gdist_a == max_depth) & unreached_a_adj

    accepted: list[tuple[np.ndarray, int, np.ndarray]] = []
    for cid in touch_ids.tolist():
        comp = cc == cid
        area = int(comp.sum())
        if area < min_area:
            continue
        if mat_a != UNKNOWN and area >= 0.55 * owner_area_a:
            continue

        contact = comp & seam_a
        contact_len = int(contact.sum())
        if contact_len < min_contact:
            continue
        if area / float(contact_len) > max(3.5, 0.78 * max_depth):
            continue

        hit_wall = int((comp & wall_zone).sum())
        if hit_wall >= 4 and hit_wall > 0.25 * contact_len:
            continue

        outer = (cv2.dilate(comp.astype(np.uint8), _CROSS4) > 0) & ~comp
        ring_ink = outer & ink_w
        ring_a = outer & open_a
        ring_third = outer & third_fg
        far_ink_n = int(ring_ink.sum())
        far_a_n = int(ring_a.sum())
        far_total = far_ink_n + far_a_n
        ink_ratio = far_ink_n / float(max(1, far_total))

        if int(ring_third.sum()) > 2.0 * contact_len and ink_ratio < 0.5:
            continue
        if far_total > 4.5 * contact_len and ink_ratio < 0.55:
            continue

        seam_diffs = _cross_diffs(lab_w, comp, open_b)
        if not len(seam_diffs):
            continue
        seam_step = float(np.median(np.linalg.norm(seam_diffs, axis=1)))
        seam_step_ab = float(np.median(np.linalg.norm(seam_diffs[:, 1:], axis=1)))
        seam_grad = float(np.median(grad_w[contact]))

        seam_tol = float(np.clip(max(4.5, 2.5 * int_step_b + 2.5), 4.5, 12.0))
        seam_ab_tol = float(np.clip(max(3.5, 2.2 * int_step_ab_b + 2.0), 3.5, 9.5))
        if not low_contrast and pair_ab_sep < 8.0 and ink_ratio < 0.65:
            seam_tol = min(seam_tol, max(3.5, 2.0 * int_step_b + 1.5))
        if ink_ratio >= 0.65 and not low_contrast:
            seam_tol = min(13.0, seam_tol + 2.5)
            seam_ab_tol = min(10.5, seam_ab_tol + 2.0)
        if low_contrast:
            seam_tol = min(seam_tol, 6.0)
        if seam_step > seam_tol or seam_step_ab > seam_ab_tol:
            continue

        far_step = 0.0
        far_step_ab = 0.0
        far_grad = 0.0
        if far_a_n > 0:
            far_diffs = _cross_diffs(lab_w, comp, ring_a)
            if len(far_diffs):
                far_step = float(np.median(np.linalg.norm(far_diffs, axis=1)))
                far_step_ab = float(np.median(np.linalg.norm(far_diffs[:, 1:], axis=1)))
            ring_a2 = (cv2.dilate(ring_a.astype(np.uint8), _CROSS4) > 0) & open_a & ~comp & ~ring_a
            if ring_a2.any():
                comp_edge = comp & (cv2.dilate(ring_a.astype(np.uint8), _CROSS4) > 0)
                if comp_edge.any():
                    step2_vec = np.median(lab_w[ring_a2], axis=0) - np.median(lab_w[comp_edge], axis=0)
                    far_step = max(far_step, float(np.linalg.norm(step2_vec)))
                    far_step_ab = max(far_step_ab, float(np.linalg.norm(step2_vec[1:])))
            far_grad = float(np.median(grad_w[ring_a]))

        d_b_med = float(np.median(d_b[comp]))
        d_a_med = float(np.median(d_a[comp]))
        dab_b_med = float(np.median(dab_b[comp]))

        if low_contrast:
            if far_total == 0 or ink_ratio < 0.75:
                continue
        elif far_total == 0:
            if d_b_med > 0.35 * d_a_med or seam_step > 4.5:
                continue
        elif ink_ratio >= 0.55:
            if far_a_n >= 4 and far_step < max(7.0, 1.5 * seam_step):
                continue
        else:
            min_far_step = max(11.0, 2.2 * seam_step + 4.0)
            if pair_ab_sep < 8.0:
                min_far_step = max(min_far_step, 2.5 * seam_step + 6.0)
            if far_step < min_far_step or far_grad < max(5.5, 1.35 * seam_grad + 2.0):
                continue
            if pair_ab_sep >= 8.0 and far_step_ab < max(5.5, 0.45 * pair_ab_sep):
                continue

        comp_lab = lab_w[comp]
        comp_med = np.median(comp_lab, axis=0)
        comp_std = float(np.median(np.linalg.norm(comp_lab - comp_med, axis=1)))
        if comp_std > max(7.5, 1.8 * spread_b_eff + 3.0):
            continue
        if not low_contrast:
            recur_tol = max(8.0, 1.5 * comp_std + 4.0)
            a_recur = float(np.mean(np.linalg.norm(sample_a_lab - comp_med, axis=1) < recur_tol))
            if a_recur >= 0.08 or (a_recur >= 0.05 and ink_ratio < 0.5):
                continue

        comp_l = float(comp_med[0])
        comp_c = float(np.hypot(comp_med[1], comp_med[2]))
        if comp_l > b_l + max(6.5, 2.0 * l_spread_b):
            continue
        if comp_l > a_l + 10.0 and comp_c < 0.70 * a_c and (abs(comp_l - b_l) > 5.5 or dab_b_med > 5.5):
            continue
        if ink_ratio < 0.5 and b_l > a_l + 22.0 and b_c < 12.0 and comp_l > a_l + 15.0:
            if abs(comp_l - b_l) > 5.0 or dab_b_med > 4.5 or far_step < 18.0:
                continue
            comp_inner = comp & (cv2.erode(comp.astype(np.uint8), _CROSS4) > 0)
            if int(comp_inner.sum()) >= 6 and float(np.median(grad_w[comp_inner])) > 0.55 * far_grad:
                continue

        p_vals = parser_w[comp]
        p_voted = p_vals > 0
        agree_b = float(np.mean(p_vals == mat_b))
        agree_a = float(np.mean(p_vals == mat_a))
        agree_other = float(np.mean(p_voted & (p_vals != mat_a) & (p_vals != mat_b)))

        if low_contrast and agree_b < 0.55:
            continue

        if low_contrast:
            s_color = 0.50 * float(np.clip(1.0 - d_b_med / 10.0, 0.4, 1.0))
        else:
            margin_ratio = (d_a_med - d_b_med) / max(d_a_med + d_b_med, 1e-5)
            closeness = float(np.clip(1.0 - d_b_med / max(tol_b, 1e-4), 0.15, 1.0))
            s_color = float(np.clip(0.55 * margin_ratio + 0.45 * closeness, 0.0, 1.0))

        if ink_ratio >= 0.55:
            s_barrier = 0.65 + 0.35 * min(1.0, ink_ratio)
        elif far_total == 0:
            s_barrier = 0.55
        else:
            step_ratio = far_step / max(seam_step + 4.0, 1.0)
            s_barrier = float(np.clip(0.35 + 0.18 * step_ratio + 0.015 * far_grad, 0.45, 0.88))

        s_seam = float(np.clip(1.0 - seam_step / 14.0, 0.25, 1.0))
        s_parser = 0.13 * agree_b - 0.18 * agree_a - 0.15 * agree_other
        if is_focus:
            base_conf = 0.35 * s_color + 0.30 * s_barrier + 0.21 * s_seam + s_parser
            min_conf = 0.38
        else:
            base_conf = 0.33 * s_color + 0.29 * s_barrier + 0.20 * s_seam + s_parser
            min_conf = 0.44
            if frozenset((mat_a, mat_b)) == frozenset((CLOTH, TRIM)) and ink_ratio < 0.55:
                min_conf = 0.52
        if low_contrast:
            base_conf = min(base_conf, 0.72)

        if agree_a >= 0.50 and ink_ratio < 0.55 and s_color < 0.72:
            continue

        pix_fit = np.clip(1.0 - 0.35 * (d_b[comp] / max(tol_b, 1e-4)), 0.65, 1.0)
        pix_conf = np.clip(base_conf * pix_fit, 0.0, 0.99).astype(np.float32)
        if float(pix_conf.mean()) < min_conf:
            continue

        accepted.append((comp, mat_b, pix_conf))
    return accepted


def propose(
    owners: np.ndarray,
    material: np.ndarray,
    lab: np.ndarray,
    ink: np.ndarray,
    parser: np.ndarray,
    pen: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Propose local part-category corrections for misaligned boundary slivers.

    Args:
        owners: (H, W) uint16 region owner IDs (0 = background).
        material: (H, W) uint8 current visible_parts.FAMILIES labels.
        lab: (H, W, 3) float32 CIELAB image.
        ink: (H, W) bool linework barrier mask.
        parser: (H, W) uint8 secondary clothing parser mapped to FAMILIES (0 = no vote).
        pen: Positive pen stroke width in pixels at working resolution.

    Returns:
        (proposal, confidence): (H, W) uint8 new family IDs (0 = keep current) and
        (H, W) float32 confidence scores in [0, 1].
    """
    owners = np.asarray(owners)
    material = np.asarray(material)
    lab = np.asarray(lab, dtype=np.float32)
    ink = np.asarray(ink, dtype=bool)
    parser = np.asarray(parser)

    if owners.ndim != 2:
        raise ValueError("owners must be a 2D array")
    shape = owners.shape
    if material.shape != shape or ink.shape != shape or parser.shape != shape:
        raise ValueError("material, ink, and parser must match owners shape")
    if lab.ndim != 3 or lab.shape != (*shape, 3):
        raise ValueError("lab must have shape (H, W, 3) matching owners")
    pen_val = float(pen)
    if not np.isfinite(pen_val) or pen_val <= 0.0:
        raise ValueError("pen must be a positive finite number")

    proposal = np.zeros(shape, dtype=np.uint8)
    confidence = np.zeros(shape, dtype=np.float32)
    h, w = shape
    if h < 4 or w < 4 or not (owners > 0).any():
        return proposal, confidence

    owners_u16 = owners.astype(np.uint16, copy=False)
    material_u8 = material.astype(np.uint8, copy=False)
    parser_u8 = parser.astype(np.uint8, copy=False)

    side = max(h, w)
    short = min(h, w)
    upper_depth = max(2.0, min(42.0, 0.18 * short))
    max_depth = round(min(upper_depth, max(5.0, 7.0 * pen_val, 0.016 * side)))
    max_depth = max(2, min(max_depth, short // 2))
    min_area = max(8, round(max(2.0 * pen_val * pen_val, 0.000012 * h * w)))
    pad = max(max_depth + max(10, round(4.0 * pen_val)), round(1.6 * max_depth))
    ink_k = disk(max(1.0, 0.6 * pen_val))

    owner_areas = np.bincount(owners_u16.ravel())
    grad_lab = _lab_gradients(lab, pen_val)

    for id_a, id_b, sl, seam_w in _pair_windows(owners_u16, material_u8, ink, pad):
        ow = owners_u16[sl]
        mat_w = material_u8[sl]
        lab_w = lab[sl]
        ink_w = ink[sl]
        parser_w = parser_u8[sl]
        grad_w = grad_lab[sl]

        for src_id, dst_id in ((id_a, id_b), (id_b, id_a)):
            picks = _evaluate_direction(
                ow,
                mat_w,
                lab_w,
                ink_w,
                parser_w,
                grad_w,
                seam_w,
                src_id,
                dst_id,
                int(owner_areas[src_id]),
                pen_val,
                max_depth,
                min_area,
                ink_k,
            )
            if not picks:
                continue
            prop_view = proposal[sl]
            conf_view = confidence[sl]
            for comp, target_mat, pix_conf in picks:
                cur_conf = conf_view[comp]
                better = pix_conf > cur_conf
                if not better.any():
                    continue
                ys, xs = np.nonzero(comp)
                ys = ys[better]
                xs = xs[better]
                prop_view[ys, xs] = target_mat
                conf_view[ys, xs] = pix_conf[better]

    invalid = (owners_u16 == 0) | ink | (proposal == material_u8) | (proposal == OUT) | (proposal == UNKNOWN)
    proposal[invalid] = 0
    confidence[proposal == 0] = 0.0
    np.clip(confidence, 0.0, 1.0, out=confidence)
    return proposal, confidence
