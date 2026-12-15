"""Depth-independent multi-radius morphological occlusion cues for local contacts.

Single entry point ``estimate(owners, ink, parts, banks, pen) -> dict``.
Uses multi-radius angular coverage, local disk connectivity, and visible ink
boundaries to hypothesize foreground only for (1) an enclosed island/wedge
surrounded by another surface or (2) a narrow foreground strip crossing through
a larger surface from both sides. Abstains on flat, symmetric, paper-edge,
third-object-gapped, or un-inked contacts.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_N_ANGLES = 72
_THETA = np.linspace(0.0, 2.0 * math.pi, _N_ANGLES, endpoint=False)
_COS, _SIN = np.cos(_THETA), np.sin(_THETA)
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


def _abstain(reason: str) -> dict:
    return {"front": None, "confidence": 0.0, "reason": reason, "support": 0}


def _validate(owners, ink, parts, banks, pen):
    if not isinstance(owners, np.ndarray) or owners.ndim != 2 or owners.dtype != np.uint16:
        raise ValueError("owners must be a 2-D uint16 array")
    if not isinstance(ink, np.ndarray) or ink.shape != owners.shape or ink.dtype != np.bool_:
        raise ValueError("ink must be a 2-D bool array aligned with owners")
    pts = list(parts)
    if (
        len(pts) != 2
        or any(isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p <= 0 for p in pts)
        or int(pts[0]) == int(pts[1])
    ):
        raise ValueError("parts must be two distinct positive integers")
    b_arr = np.asarray(banks, dtype=float)
    if b_arr.shape != (2, 2) or not np.isfinite(b_arr).all():
        raise ValueError("banks must be finite [[x, y], [x, y]]")
    if isinstance(pen, (bool, np.bool_)) or not math.isfinite(float(pen)) or float(pen) <= 0.0:
        raise ValueError("pen must be a positive finite float")
    return owners, ink, int(pts[0]), int(pts[1]), b_arr, float(pen)


def _arc_runs(mask: np.ndarray) -> list[float]:
    if mask.all():
        return [1.0]
    if not mask.any():
        return []
    r = np.roll(mask, -int(np.argmin(mask)))
    d = np.diff(np.concatenate(([0], r.astype(np.int8), [0])))
    return [
        float(e - s) / len(mask) for s, e in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True)
    ]


def _disk_comps(mask: np.ndarray, min_area: int) -> tuple[int, np.ndarray, list[int]]:
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    keep = [i for i in range(1, n) if int(stats[i, cv2.CC_STAT_AREA]) >= min_area]
    return len(keep), cc, keep


def _seam_and_checks(owners: np.ndarray, ink: np.ndarray, a: int, b: int, banks: np.ndarray, pw: float):
    h, w = owners.shape
    mid = 0.5 * (banks[0] + banks[1])
    sep = float(np.linalg.norm(banks[1] - banks[0]))
    steps = max(3, math.ceil(sep * 2.0) + 1)
    ts = np.linspace(0.0, 1.0, steps)
    xs = np.clip(np.rint(banks[0, 0] * (1.0 - ts) + banks[1, 0] * ts).astype(int), 0, w - 1)
    ys = np.clip(np.rint(banks[0, 1] * (1.0 - ts) + banks[1, 1] * ts).astype(int), 0, h - 1)
    vals = owners[ys, xs]
    if (vals == 0).any():
        return None, None, "paper_edge"
    if ((vals != a) & (vals != b)).sum() >= 2:
        return None, None, "third_object_gap"

    seam = np.zeros((h, w), dtype=bool)
    ha = ((owners[:, :-1] == a) & (owners[:, 1:] == b)) | ((owners[:, :-1] == b) & (owners[:, 1:] == a))
    va = ((owners[:-1, :] == a) & (owners[1:, :] == b)) | ((owners[:-1, :] == b) & (owners[1:, :] == a))
    seam[:, :-1] |= ha
    seam[:, 1:] |= ha
    seam[:-1, :] |= va
    seam[1:, :] |= va
    sy, sx = np.nonzero(seam)
    if not len(sy) or float(np.hypot(sx - mid[0], sy - mid[1]).min()) > max(3.0 * pw, 0.75 * sep + 2.0, 4.0):
        mx, my = round(mid[0]), round(mid[1])
        if 0 <= mx < w and 0 <= my < h and owners[my, mx] not in (0, a, b):
            return None, None, "third_object_gap"
        return None, None, "no_direct_contact"

    rad = max(1, round(0.75 * pw))
    ink_band = (
        cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1,) * 2)) > 0
    )
    local = np.hypot(sx - mid[0], sy - mid[1]) <= max(6.0 * pw, 12.0)
    if not local.any() or float(ink_band[sy[local], sx[local]].mean()) < 0.5:
        return None, None, "no_visible_edge"
    return mid, ink_band, None


def estimate(owners, ink, parts, banks, pen) -> dict:
    """Return a depth-independent morphological occlusion hypothesis for parts=[a, b]."""
    owners, ink, a, b, banks_arr, pw = _validate(owners, ink, parts, banks, pen)
    mid, ink_band, err = _seam_and_checks(owners, ink, a, b, banks_arr, pw)
    if err is not None:
        return _abstain(err)

    h, w = owners.shape
    radii = (max(4.0 * pw, 8.0), max(7.0 * pw, 14.0), max(11.0 * pw, 22.0))
    min_area = max(4, round(pw))
    votes, flags = [], set()
    for R in radii:
        x0, x1 = math.floor(mid[0] - R) - 1, math.ceil(mid[0] + R) + 2
        y0, y1 = math.floor(mid[1] - R) - 1, math.ceil(mid[1] + R) + 2
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            continue
        ring = owners[np.rint(mid[1] + R * _SIN).astype(int), np.rint(mid[0] + R * _COS).astype(int)]
        if float((ring == 0).mean()) > 0.04:
            flags.add("paper_edge")
            continue
        if float(((ring != 0) & (ring != a) & (ring != b)).mean()) > 0.06:
            flags.add("third_object_present")
            continue
        sub, ib = owners[y0:y1, x0:x1], ink_band[y0:y1, x0:x1]
        yy, xx = np.mgrid[y0:y1, x0:x1]
        disk = (xx - mid[0]) ** 2 + (yy - mid[1]) ** 2 <= R * R
        for s_id, h_id in sorted(((a, b), (b, a))):
            rs, rh = _arc_runs(ring == s_id), _arc_runs(ring == h_id)
            cs, ch = sum(rs), sum(rh)
            s_in, h_in = disk & (sub == s_id), disk & (sub == h_id)
            ns, _, _ = _disk_comps(s_in, min_area)
            nh, h_cc, h_ids = _disk_comps(h_in, min_area)
            if cs == 0.0 and ch >= 0.90 and ns == 1 and nh == 1:
                rim = (cv2.dilate(s_in.astype(np.uint8), _CROSS) > 0) & ~s_in
                if rim.any() and not (sub[rim] == 0).any() and float((sub[rim] == h_id).mean()) >= 0.85:
                    votes.append((s_id, "enclosed_island", ch, int(s_in.sum())))
            elif len(rs) == 1 and len(rh) == 1 and 0.04 <= cs <= 0.34 and ch >= 0.65 and ns == 1 and nh == 1:
                votes.append((s_id, "enclosed_wedge", ch - cs, round(ch * _N_ANGLES)))
            elif (
                len(rs) == 2
                and len(rh) == 2
                and cs <= 0.40
                and ch >= 0.56
                and min(rh) >= 0.12
                and max(rs) <= 0.24
                and ns == 1
                and nh == 2
            ):
                s_dil = cv2.dilate(s_in.astype(np.uint8), _CROSS) > 0
                sides_ink = [float(ib[m].mean()) for k in h_ids if (m := (h_cc == k) & s_dil).any()]
                if len(sides_ink) == 2 and min(sides_ink) >= 0.45:
                    votes.append((s_id, "crossing_strip", ch - cs, round(ch * _N_ANGLES)))

    if not votes:
        return _abstain("paper_edge" if "paper_edge" in flags else "flat_or_symmetric")
    fronts = {v[0] for v in votes}
    if len(fronts) > 1:
        return _abstain("competing_evidence")
    if len(votes) < 2:
        return _abstain("insufficient_radii")
    front = int(next(iter(fronts)))
    kinds = [v[1] for v in votes]
    reason = (
        "crossing_strip"
        if kinds.count("crossing_strip") >= max(1, len(kinds) // 2 + 1)
        else ("enclosed_island" if "enclosed_island" in kinds else "enclosed_wedge")
    )
    margin = sum(v[2] for v in votes) / len(votes)
    conf = round(float(min(0.95, max(0.55, 0.45 + 0.45 * margin + (0.08 if len(votes) >= 3 else 0.0)))), 4)
    return {"front": front, "confidence": conf, "reason": reason, "support": int(sum(v[3] for v in votes))}
