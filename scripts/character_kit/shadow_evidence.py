"""Local directional evidence that a candidate lies inside a real shadow."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d

_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_ANGLES = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False, dtype=np.float32)


def _fail(reason: str, score: float = 0.0) -> dict[str, Any]:
    return {
        "shadow": False,
        "score": float(np.clip(score, 0.0, 1.0)),
        "light_xy": None,
        "dark_xy": None,
        "reason": reason,
    }


def _same_material(ab_d: np.ndarray, ab_l: np.ndarray, dl: float) -> tuple[bool, float]:
    dab = float(np.linalg.norm(ab_l - ab_d))
    if dab > min(26.0, max(14.0, 0.75 * dl)):
        return False, dab
    cd, cl = float(np.hypot(ab_d[0], ab_d[1])), float(np.hypot(ab_l[0], ab_l[1]))
    if cd >= 12.0 and cl >= 12.0 and float(ab_d @ ab_l) / (cd * cl) < 0.50:
        return False, dab
    return True, dab


def _ray_anchors(mask: np.ndarray) -> list[tuple[int, float, float, float, float]]:
    my, mx = np.nonzero(mask)
    mx_f, my_f = mx.astype(np.float32), my.astype(np.float32)
    out: list[tuple[int, float, float, float, float]] = []
    for k, ang in enumerate(_ANGLES):
        ux, uy = float(np.cos(ang)), float(np.sin(ang))
        fwd, lat = mx_f * ux + my_f * uy, -mx_f * uy + my_f * ux
        if float(lat.max() - lat.min()) < 4.0:
            bins = (np.ones(len(mx), dtype=bool),)
        else:
            q25, q33, q67, q75 = np.percentile(lat, (25, 33, 67, 75))
            bins = (lat <= q33, (lat >= q25) & (lat <= q75), lat >= q67)
        for b in bins:
            idx = np.flatnonzero(b)
            if idx.size:
                j = idx[int(np.argmax(fwd[idx]))]
                out.append((k, float(mx_f[j]), float(my_f[j]), ux, uy))
    return out


def assess(
    lab: np.ndarray,
    mask: np.ndarray | None,
    valid: np.ndarray,
    ink: np.ndarray,
    pen: float,
) -> dict[str, Any]:
    """Assess whether mask sits on the dark side of a real surrounding shadow transition."""
    lab_f = np.asarray(lab, dtype=np.float32)
    valid_b, ink_b, pen_v = (
        np.asarray(valid, dtype=bool),
        np.asarray(ink, dtype=bool),
        float(pen),
    )
    if (
        lab_f.ndim != 3
        or lab_f.shape[2] != 3
        or valid_b.shape != lab_f.shape[:2]
        or ink_b.shape != lab_f.shape[:2]
    ):
        raise ValueError("lab, valid, and ink shapes must match (H, W[, 3])")
    if not np.isfinite(pen_v) or pen_v <= 0.0:
        raise ValueError("pen must be positive and finite")
    h, w = valid_b.shape
    if mask is None:
        return _fail("empty_mask")
    mask_b = np.asarray(mask, dtype=bool)
    if mask_b.shape != (h, w):
        raise ValueError("mask shape must match valid")
    if not (mask_b & valid_b).any():
        return _fail("empty_mask")

    open_dom = valid_b & ~ink_b
    _, cc = cv2.connectedComponents(open_dom.astype(np.uint8), connectivity=4)
    seeds = np.unique(cc[mask_b & open_dom])
    seeds = seeds[seeds > 0]
    if not seeds.size:
        return _fail("mask_isolated_by_ink")
    reachable = np.isin(cc, seeds)

    rk = 2 * max(1, round(0.75 * pen_v)) + 1
    ink_guard = (
        cv2.dilate(
            ink_b.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (rk, rk)),
        )
        > 0
    )
    ref = reachable & ~(cv2.dilate(mask_b.astype(np.uint8), _CROSS4) > 0) & ~ink_guard
    if int(ref.sum()) < 16:
        ref = reachable & ~mask_b & ~ink_guard
    if int(ref.sum()) < 16:
        return _fail("insufficient_reference")

    sigma = float(np.clip(0.35 * pen_v, 0.5, 1.2))
    wf = ref.astype(np.float32)
    clean = (
        cv2.GaussianBlur(lab_f * wf[:, :, None], (0, 0), sigma)
        / np.maximum(cv2.GaussianBlur(wf, (0, 0), sigma), 1e-6)[:, :, None]
    )
    lum = clean[:, :, 0]
    dist_m = cv2.distanceTransform((~mask_b).astype(np.uint8), cv2.DIST_L2, 5)
    near_ref = ref & (dist_m <= max(3.0, min(10.0, 2.2 * pen_v)))
    if int(near_ref.sum()) < 8:
        near_ref = ref & (dist_m <= float(np.percentile(dist_m[ref], 25)))
    near_l = float(np.median(lum[near_ref]))

    steps = np.arange(1, max(16, min(64, int(np.hypot(h, w)))) + 1, dtype=np.float32)
    hits: list[tuple[float, int, float, float, float, int, list[int], list[int]]] = []
    rev_hits = 0
    for ang_id, x0, y0, ux, uy in _ray_anchors(mask_b):
        rx, ry = (
            np.rint(x0 + steps * ux).astype(np.int32),
            np.rint(y0 + steps * uy).astype(np.int32),
        )
        inb = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
        if not inb.any():
            continue
        end = int(np.argmin(inb)) if not inb.all() else len(steps)
        rx, ry = rx[:end], ry[:end]
        blk = ~open_dom[ry, rx] | mask_b[ry, rx]
        if blk.any():
            b0 = int(np.argmax(blk))
            rx, ry = rx[:b0], ry[:b0]
        keep = ref[ry, rx]
        if not keep.any():
            continue
        s0 = int(np.argmax(keep))
        rx, ry, keep = rx[s0:], ry[s0:], keep[s0:]
        if not keep.all():
            rx, ry = rx[: int(np.argmin(keep))], ry[: int(np.argmin(keep))]
        if len(rx) < 6:
            continue
        lr, abr = lum[ry, rx], clean[ry, rx, 1:]
        plat = uniform_filter1d(lr, size=3, mode="nearest")[1:-1]
        if len(plat) < 4:
            continue
        if float(plat[0] - plat.min()) >= 6.5:
            rev_hits += 1
        pref_max = np.maximum.accumulate(plat)
        suff_max = np.maximum.accumulate(plat[::-1])[::-1]
        ok_i = (plat[0] - plat[:-2] <= 3.5) & (pref_max[:-2] - plat[:-2] <= 3.5)
        dls = np.where(ok_i, suff_max[2:] - plat[:-2], -1.0)
        i_d = int(np.argmax(dls))
        best_dl = float(dls[i_d])
        if best_dl < 6.5:
            continue
        i_l = i_d + 2 + int(np.argmax(plat[i_d + 2 :]))
        seg = plat[i_d : i_l + 1]
        mono = best_dl / max(float(np.sum(np.abs(np.diff(seg)))), 1e-5)
        if mono < 0.68 or float(lr[i_l : i_l + 3].min()) < float(plat[i_d]) + 0.65 * best_dl:
            continue
        ok_mat, dab = _same_material(
            np.median(abr[i_d : i_d + 3], axis=0),
            np.median(abr[i_l : i_l + 3], axis=0),
            best_dl,
        )
        if not ok_mat:
            continue
        edge_w = int(
            np.sum((seg > float(plat[i_d]) + 0.15 * best_dl) & (seg < float(plat[i_l]) - 0.15 * best_dl))
        )
        r_score = best_dl * mono / (1.0 + 0.08 * abs(float(plat[i_d]) - near_l))
        hits.append(
            (
                r_score,
                ang_id,
                best_dl,
                mono,
                dab,
                edge_w,
                [int(rx[i_l + 1]), int(ry[i_l + 1])],
                [int(rx[i_d + 1]), int(ry[i_d + 1])],
            )
        )

    if len(hits) < 2:
        return _fail("candidate_in_light" if rev_hits >= 2 else "no_light_dark_transition")
    hits.sort(key=lambda t: (-round(t[0], 6), t[1], t[6], t[7]))
    _, _, _, _, _, edge_w, light_xy, dark_xy = hits[0]
    l_dark, l_light = (
        float(lum[dark_xy[1], dark_xy[0]]),
        float(lum[light_xy[1], light_xy[0]]),
    )
    span = l_light - l_dark
    if span < 6.5:
        return _fail("weak_contrast")
    near_pos = (near_l - l_dark) / max(span, 1e-5)
    if near_pos > 0.45:
        return _fail("candidate_in_light")
    ref_l = lum[ref]
    min_zone = max(12, int(0.06 * ref_l.size))
    if (
        int(np.sum(ref_l >= l_dark + 0.65 * span)) < min_zone
        or int(np.sum(ref_l <= l_dark + 0.40 * span)) < min_zone
    ):
        return _fail("insufficient_tone_support")
    score = float(
        np.clip(
            0.32 * np.clip((span - 5.0) / 18.0, 0.0, 1.0)
            + 0.22 * np.clip((float(np.median([t[3] for t in hits])) - 0.55) / 0.40, 0.0, 1.0)
            + 0.18 * np.clip(len({t[1] for t in hits}) / 5.0, 0.25, 1.0)
            + 0.18 * np.clip(1.0 - max(0.0, near_pos) / 0.55, 0.0, 1.0)
            + 0.10
            * np.clip(
                1.0 - max(0.0, float(np.median([t[4] for t in hits])) - 8.0) / 22.0,
                0.35,
                1.0,
            ),
            0.0,
            1.0,
        )
    )
    if score < 0.42:
        return _fail("low_shadow_confidence", score)
    return {
        "shadow": True,
        "score": score,
        "light_xy": light_xy,
        "dark_xy": dark_xy,
        "reason": "shadow_soft_edge" if edge_w >= 5 else "shadow_hard_edge",
    }
