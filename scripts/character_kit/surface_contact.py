"""Compare same-side vs across-ink perimeter contact of a mask with two reference surfaces.

Single entry point ``measure(lab, mask, valid, ink, pen, first, second) -> dict``.
Sweeps outward normals from every perimeter pixel of ``mask`` without crossing
invalid/transparent regions, distinguishing direct same-side contact from
across-ink contact. Strictly equivariant under swapping ``first`` and ``second``.
"""

from __future__ import annotations

import math

import cv2
import numpy as np


def _zero(reason: str) -> dict:
    return {
        "first_contact": 0.0,
        "second_contact": 0.0,
        "first_across": 0.0,
        "second_across": 0.0,
        "support": 0.0,
        "reason": reason,
    }


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(a * a, axis=-1))


def _validate(lab, mask, valid, ink, pen, first, second):
    if (
        not isinstance(lab, np.ndarray)
        or lab.ndim != 3
        or lab.shape[2] != 3
        or not np.issubdtype(lab.dtype, np.floating)
    ):
        raise ValueError("lab must be an H x W x 3 floating CIELAB array")
    h, w = lab.shape[:2]
    for name, arr in (("mask", mask), ("valid", valid), ("ink", ink)):
        if not isinstance(arr, np.ndarray) or arr.shape != (h, w) or arr.dtype != np.bool_:
            raise ValueError(f"{name} must be an H x W bool array aligned with lab")
    if isinstance(pen, (bool, np.bool_)) or not math.isfinite(float(pen)) or float(pen) <= 0.0:
        raise ValueError("pen must be a positive finite float")
    pts = []
    for name, pt in (("first", first), ("second", second)):
        p = np.asarray(pt, dtype=float)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError(f"{name} must be a finite (x, y) coordinate")
        pts.append((float(p[0]), float(p[1])))
    return np.asarray(lab, dtype=np.float32), mask, valid, ink, float(pen), pts[0], pts[1]


def _sample_proto(
    lab_f: np.ndarray, clean: np.ndarray, pt: tuple[float, float], pw: float
) -> np.ndarray | None:
    h, w = clean.shape
    ix, iy = round(pt[0]), round(pt[1])
    if not (0 <= ix < w and 0 <= iy < h):
        return None
    rad = max(1, min(4, round(1.2 * pw)))
    l, r = max(0, ix - rad), min(w, ix + rad + 1)
    t, b = max(0, iy - rad), min(h, iy + rad + 1)
    sub_c = clean[t:b, l:r]
    if not sub_c.any():
        return None
    sub_lab = lab_f[t:b, l:r]
    if clean[iy, ix]:
        anchor = lab_f[iy, ix]
    else:
        sy, sx = np.nonzero(sub_c)
        k = int(np.argmin((sx + l - ix) ** 2 + (sy + t - iy) ** 2))
        anchor = sub_lab[sy[k], sx[k]]
    near = sub_c & (_norm(sub_lab - anchor) <= 6.0)
    return np.median(sub_lab[near], axis=0) if near.any() else anchor.copy()


def measure(lab, mask, valid, ink, pen, first, second) -> dict:
    """Measure same-side and across-ink perimeter contact of ``mask`` with ``first`` and ``second``."""
    lab_f, mask, valid, ink, pw, p1, p2 = _validate(lab, mask, valid, ink, pen, first, second)
    h, w = mask.shape
    if not (mask & valid).any():
        return _zero("empty_mask")

    clean = valid & ~mask & ~ink & np.isfinite(lab_f).all(axis=2)
    c1, c2 = _sample_proto(lab_f, clean, p1, pw), _sample_proto(lab_f, clean, p2, pw)
    if c1 is None or c2 is None:
        return _zero("invalid_sample")
    sep = float(_norm(c2 - c1))
    if sep < 6.0:
        return _zero("same_colour")

    d_in = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    sdf = cv2.GaussianBlur((d_out - d_in).astype(np.float32), (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)
    gx = cv2.Sobel(sdf, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(sdf, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)

    ry, rx = np.nonzero(mask & (d_in <= 1.1))
    n_rim = len(rx)
    if n_rim < 4:
        return _zero("insufficient_support")
    gn = np.hypot(gx[ry, rx], gy[ry, rx])
    ok_g = gn > 1e-4
    if int(ok_g.sum()) < 4:
        return _zero("insufficient_support")
    rx_i, ry_i = rx[ok_g], ry[ok_g]
    nx, ny = gx[ry_i, rx_i] / gn[ok_g], gy[ry_i, rx_i] / gn[ok_g]
    rx, ry = rx_i.astype(np.float32), ry_i.astype(np.float32)
    n_rim = len(rx)

    s_max = max(6, min(28, math.ceil(4.5 * pw + 4.0)))
    s_same = max(4, round(2.5 * pw))
    ink_near = max(2, round(1.5 * pw))
    steps = np.arange(1, s_max + 1, dtype=np.float32)
    px = np.rint(rx[:, None] + nx[:, None] * steps[None, :]).astype(np.int32)
    py = np.rint(ry[:, None] + ny[:, None] * steps[None, :]).astype(np.int32)
    in_b = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    px_c, py_c = np.clip(px, 0, w - 1), np.clip(py, 0, h - 1)

    prev_x = np.concatenate((rx[:, None].astype(np.int32), px_c[:, :-1]), axis=1)
    prev_y = np.concatenate((ry[:, None].astype(np.int32), py_c[:, :-1]), axis=1)
    is_diag = (px_c != prev_x) & (py_c != prev_y)
    diag_bad = is_diag & (~valid[prev_y, px_c]) & (~valid[py_c, prev_x])
    diag_ink = is_diag & ink[prev_y, px_c] & ink[py_c, prev_x]

    start_ink = ink[ry_i, rx_i]
    alive = np.logical_and.accumulate(in_b & valid[py_c, px_c] & (~mask[py_c, px_c]) & (~diag_bad), axis=1)
    hit_ink = (ink[py_c, px_c] | diag_ink) & alive
    seen_ink = np.logical_or.accumulate(hit_ink, axis=1) | start_ink[:, None]
    near_ink = hit_ink[:, :ink_near].any(axis=1) | start_ink

    pts_lab = np.where((alive & clean[py_c, px_c])[..., None], lab_f[py_c, px_c], 0.0)
    d1, d2 = _norm(pts_lab - c1), _norm(pts_lab - c2)
    tol = min(14.0, max(5.5, 0.42 * sep))
    margin = 0.15 * sep
    elig = alive & clean[py_c, px_c]
    m1 = elig & (d1 <= tol) & (d1 < d2 - margin)
    m2 = elig & (d2 <= tol) & (d2 < d1 - margin)

    same_mask = (~seen_ink) & (steps[None, :] <= s_same)
    sm1, sm2 = m1 & same_mask, m2 & same_mask
    has_sm = (sm1 | sm2).any(axis=1)
    idx_sm = np.argmax(sm1 | sm2, axis=1)
    rows = np.arange(n_rim)
    same_1 = has_sm & sm1[rows, idx_sm]
    same_2 = has_sm & sm2[rows, idx_sm]

    acr_mask = seen_ink & near_ink[:, None]
    am1, am2 = m1 & acr_mask, m2 & acr_mask
    has_am = (am1 | am2).any(axis=1)
    idx_am = np.argmax(am1 | am2, axis=1)
    acr_1 = has_am & am1[rows, idx_am]
    acr_2 = has_am & am2[rows, idx_am]

    evid = int((same_1 | same_2 | acr_1 | acr_2).sum())
    if evid < max(4, round(0.12 * n_rim)):
        return _zero("insufficient_support")

    fc, sc = float(same_1.sum()) / n_rim, float(same_2.sum()) / n_rim
    fa, sa = float(acr_1.sum()) / n_rim, float(acr_2.sum()) / n_rim
    sup = float(evid) / n_rim
    if fa == 0.0 and sa == 0.0:
        reason = "direct_contact_only"
    elif (fc > sc and sa > fa) or (sc > fc and fa > sa):
        reason = "ink_separated_contact"
    else:
        reason = "mixed_contact"
    return {
        "first_contact": round(fc, 4),
        "second_contact": round(sc, 4),
        "first_across": round(fa, 4),
        "second_across": round(sa, 4),
        "support": round(sup, 4),
        "reason": reason,
    }
