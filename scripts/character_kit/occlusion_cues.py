"""Multi-scale termination and occlusion cues across inked and lineless styles.

Single entry point ``measure(owners, lab, ink, parts, banks, pen) -> dict``.
Uses only local 4-adjacent owner contact geometry, binary ink strokes, and
CIELAB material boundaries—completely independent of depth models.

A side ``front`` in ``parts`` is supported only when:
1. ``parts[0]`` and ``parts[1]`` share a direct 4-adjacent local seam near ``banks``
   (not separated by a third object or gap).
2. At a tripoint or an internal seam junction, ``front``'s contour continues
   smoothly while a real ink stroke or sharp CIELAB material boundary on the
   opposite side terminates right at that contour across at least two scales.
3. No X-crossing continues into ``front``, the terminating stroke is neither
   broken before the contour nor naturally tapering toward it, and all local
   multi-scale junctions agree.
"""

from __future__ import annotations

import math
from itertools import combinations

import cv2
import numpy as np

from .junction_fit import fit_junction

# Nested radial scales in pen-width units with pixel floors: (r_in_pw, r_out_pw, r_in_px, r_out_px).
_SCALES = (
    (1.5, 4.5, 2.5, 8.0),
    (2.8, 7.5, 4.5, 13.0),
    (4.5, 11.5, 7.0, 20.0),
)
_MIN_FIT_CONF = 0.55
_MIN_MAT_DE = 10.0
_MIN_NEAR_DE = 8.0
_MAT_DRIFT_MULT = 2.8
_MAT_DRIFT_BIAS = 4.0
_MIN_ARM_COVERAGE = 0.75
_TAPER_FAR_RATIO = 0.62
_TAPER_PEAK_RATIO = 0.58
_MIN_STEM_ANGLE_SIN = math.sin(math.radians(24.0))
_INK_THRESH = 0.38


def _abstain(reason: str) -> dict:
    return {"front": None, "confidence": 0.0, "support": 0, "scales": 0, "reason": reason}


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else None


def _rot90(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=float)


def _validate(owners, lab, ink, parts, banks, pen):
    if not isinstance(owners, np.ndarray) or owners.ndim != 2 or owners.dtype != np.uint16:
        raise ValueError("owners must be a 2-D uint16 numpy array")
    h, w = owners.shape
    if not isinstance(lab, np.ndarray) or lab.ndim != 3 or lab.shape != (h, w, 3):
        raise ValueError("lab must be an H x W x 3 floating numpy array aligned with owners")
    if not np.issubdtype(lab.dtype, np.floating):
        raise ValueError("lab must have floating dtype")
    if not isinstance(ink, np.ndarray) or ink.ndim != 2 or ink.shape != (h, w) or ink.dtype != np.bool_:
        raise ValueError("ink must be a 2-D bool numpy array aligned with owners")
    parts_list = list(parts)
    if (
        len(parts_list) != 2
        or any(
            isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, np.integer)) or p <= 0
            for p in parts_list
        )
        or int(parts_list[0]) == int(parts_list[1])
    ):
        raise ValueError("parts must be two distinct positive integers")
    a, b = int(parts_list[0]), int(parts_list[1])
    banks_arr = np.asarray(banks, dtype=float)
    if banks_arr.shape != (2, 2) or not np.isfinite(banks_arr).all():
        raise ValueError("banks must be a finite [[x, y], [x, y]] pair")
    if isinstance(pen, (bool, np.bool_)):
        raise ValueError("pen must be a positive finite float")  # noqa: TRY004 - invalid evidence
    pw = float(pen)
    if not math.isfinite(pw) or pw <= 0.0:
        raise ValueError("pen must be a positive finite float")
    lab_f = np.asarray(lab, dtype=np.float32)
    return owners, lab_f, ink, a, b, banks_arr, pw


def _pair_edges(owners: np.ndarray, u: int, v: int, box: tuple[int, int, int, int] | None = None):
    """Subpixel midpoints of direct 4-adjacent (u, v) transitions and normals pointing u -> v."""
    h, w = owners.shape
    l, t, r, b = (
        (0, 0, w, h) if box is None else (max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3]))
    )
    if r - l < 2 and b - t < 2:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    sub = owners[t:b, l:r]
    pts_list = []
    nrm_list = []
    if r - l >= 2:
        left, right = sub[:, :-1], sub[:, 1:]
        for mask, sign in (((left == u) & (right == v), 1.0), ((left == v) & (right == u), -1.0)):
            yy, xx = np.nonzero(mask)
            if len(yy):
                pts_list.append(np.column_stack((xx + l + 0.5, yy + t)).astype(float))
                nrm_list.append(np.column_stack((np.full(len(yy), sign), np.zeros(len(yy)))))
    if b - t >= 2:
        top, bot = sub[:-1, :], sub[1:, :]
        for mask, sign in (((top == u) & (bot == v), 1.0), ((top == v) & (bot == u), -1.0)):
            yy, xx = np.nonzero(mask)
            if len(yy):
                pts_list.append(np.column_stack((xx + l, yy + t + 0.5)).astype(float))
                nrm_list.append(np.column_stack((np.zeros(len(yy)), np.full(len(yy), sign))))
    if not pts_list:
        return np.empty((0, 2), dtype=float), np.empty((0, 2), dtype=float)
    return np.vstack(pts_list), np.vstack(nrm_list)


def _third_owner_between(owners: np.ndarray, banks: np.ndarray, a: int, b: int) -> bool:
    """True if a third non-zero owner lies across the chord connecting the two banks."""
    sep = float(np.linalg.norm(banks[1] - banks[0]))
    if sep < 1.5:
        return False
    h, w = owners.shape
    steps = max(4, math.ceil(sep * 2.0) + 1)
    ts = np.linspace(0.0, 1.0, steps)
    xs = np.rint(banks[0, 0] * (1.0 - ts) + banks[1, 0] * ts).astype(int)
    ys = np.rint(banks[0, 1] * (1.0 - ts) + banks[1, 1] * ts).astype(int)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    if not valid.any():
        return False
    vals = owners[ys[valid], xs[valid]]
    third = (vals != 0) & (vals != a) & (vals != b)
    return int(third.sum()) >= 3


def _local_contact(owners: np.ndarray, a: int, b: int, banks: np.ndarray, pw: float):
    """Locate the direct 4-adjacent (a, b) seam segment closest to banks."""
    h, w = owners.shape
    mid = 0.5 * (banks[0] + banks[1])
    sep = float(np.linalg.norm(banks[1] - banks[0]))
    seam_px = np.zeros((h, w), dtype=bool)
    h_adj = ((owners[:, :-1] == a) & (owners[:, 1:] == b)) | ((owners[:, :-1] == b) & (owners[:, 1:] == a))
    v_adj = ((owners[:-1, :] == a) & (owners[1:, :] == b)) | ((owners[:-1, :] == b) & (owners[1:, :] == a))
    seam_px[:, :-1] |= h_adj
    seam_px[:, 1:] |= h_adj
    seam_px[:-1, :] |= v_adj
    seam_px[1:, :] |= v_adj

    has_third_chord = _third_owner_between(owners, banks, a, b)
    if not seam_px.any():
        if has_third_chord:
            return None, None, None, None, "third_object_gap"
        mx, my = round(mid[0]), round(mid[1])
        if (
            0 <= mx < w
            and 0 <= my < h
            and owners[my, mx] not in (0, a, b)
            and (owners == a).any()
            and (owners == b).any()
        ):
            return None, None, None, None, "third_object_gap"
        return None, None, None, None, "no_direct_contact"

    num_cc, cc = cv2.connectedComponents(seam_px.astype(np.uint8), connectivity=8)
    reach = max(10.0 * pw, 0.85 * sep + 4.0 * pw, 20.0)
    best_cc = None
    best_dist = math.inf
    for idx in range(1, num_cc):
        ys, xs = np.nonzero(cc == idx)
        d = float(np.hypot(xs - mid[0], ys - mid[1]).min())
        if d < best_dist:
            best_dist = d
            best_cc = idx

    if best_cc is None or best_dist > reach:
        return None, None, None, None, ("third_object_gap" if has_third_chord else "no_direct_contact")
    if has_third_chord and best_dist > max(2.0 * pw, 0.5 * sep + 1.5):
        return None, None, None, None, "third_object_gap"

    win_r = math.ceil(max(24.0 * pw, sep + 16.0 * pw, 64.0))
    l = max(0, math.floor(mid[0]) - win_r)
    t = max(0, math.floor(mid[1]) - win_r)
    r = min(w, math.ceil(mid[0]) + win_r + 1)
    bot = min(h, math.ceil(mid[1]) + win_r + 1)
    local_mask = np.zeros((h, w), dtype=bool)
    local_mask[t:bot, l:r] = cc[t:bot, l:r] == best_cc

    pts, nrms = _pair_edges(owners, a, b, (l, t, r, bot))
    if len(pts) == 0:
        return None, None, None, None, "no_direct_contact"
    px_x = np.clip(np.floor(pts[:, 0]).astype(int), 0, w - 1)
    px_y = np.clip(np.floor(pts[:, 1]).astype(int), 0, h - 1)
    keep = local_mask[px_y, px_x]
    pts, nrms = pts[keep], nrms[keep]
    if len(pts) < max(4, round(1.5 * pw)):
        return None, None, None, None, "insufficient_contact"
    return pts, nrms, local_mask, (l, t, r, bot), None


def _ink_profile_hit(ink_f: np.ndarray, p: np.ndarray, nrm: np.ndarray, scan_w: float, max_offset: float):
    """Find the closest perpendicular ink stroke run across point p along nrm."""
    offsets = np.arange(-scan_w, scan_w + 1e-6, 0.5, dtype=np.float32)
    xs = (p[0] + nrm[0] * offsets).astype(np.float32).reshape(1, -1)
    ys = (p[1] + nrm[1] * offsets).astype(np.float32).reshape(1, -1)
    prof = cv2.remap(ink_f, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[0]
    hits = np.flatnonzero(prof >= _INK_THRESH)
    if not len(hits):
        return None
    groups = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
    best = min(groups, key=lambda g: float(np.min(np.abs(offsets[g]))))
    left, right = float(offsets[best[0]]), float(offsets[best[-1]])
    if left <= -scan_w + 0.1 or right >= scan_w - 0.1:
        return None
    center = 0.5 * (left + right)
    if abs(center) > max_offset:
        return None
    width = max(right - left, 0.5)
    return center, width


def _local_ink_connected(
    ink: np.ndarray, p0: np.ndarray, p1: np.ndarray, origin: np.ndarray, pad: float, rad: int = 1
) -> bool:
    """True if ink at p0 and ink at p1 belong to one 8-connected component around origin."""
    h, w = ink.shape
    l = max(0, math.floor(min(p0[0], p1[0], origin[0]) - pad))
    t = max(0, math.floor(min(p0[1], p1[1], origin[1]) - pad))
    r = min(w, math.ceil(max(p0[0], p1[0], origin[0]) + pad) + 1)
    b = min(h, math.ceil(max(p0[1], p1[1], origin[1]) + pad) + 1)
    if r <= l or b <= t:
        return False
    sub = ink[t:b, l:r]
    if not sub.any():
        return False
    _, cc = cv2.connectedComponents(sub.astype(np.uint8), connectivity=8)

    def _labels_near(pt):
        cx, cy = round(pt[0]) - l, round(pt[1]) - t
        x0, x1 = max(0, cx - rad), min(sub.shape[1], cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(sub.shape[0], cy + rad + 1)
        patch = cc[y0:y1, x0:x1]
        return {int(v) for v in np.unique(patch) if v > 0}

    return bool(_labels_near(p0) & _labels_near(p1))


def _material_step(
    lab_f: np.ndarray,
    owners: np.ndarray,
    ink: np.ndarray,
    p: np.ndarray,
    nrm: np.ndarray,
    neg_owner: int | None,
    pos_owner: int | None,
    pw: float,
):
    """Measure cross-edge CIELAB Delta-E and same-side shading drift at p along nrm."""
    h, w = owners.shape
    d0 = max(1.5, 0.65 * pw + 0.5)
    span = max(1.5, 0.8 * pw)
    d_near = np.linspace(d0, d0 + span, 4)
    d_far = np.linspace(d0 + span, d0 + 2.5 * span, 4)

    def _bank(sign: float, expected: int | None):
        near_vals, far_vals = [], []
        for ds, bucket in ((d_near, near_vals), (d_far, far_vals)):
            for d in ds:
                rx = round(p[0] + sign * d * nrm[0])
                ry = round(p[1] + sign * d * nrm[1])
                if not (0 <= rx < w and 0 <= ry < h):
                    continue
                if ink[ry, rx]:
                    continue
                if expected is not None and int(owners[ry, rx]) != expected:
                    continue
                bucket.append(lab_f[ry, rx])
        if len(near_vals) < 2:
            return None, None
        near_arr = np.asarray(near_vals, dtype=float)
        near_med = np.median(near_arr, axis=0)
        if len(far_vals) >= 2:
            far_med = np.median(np.asarray(far_vals, dtype=float), axis=0)
            drift = float(np.linalg.norm(far_med - near_med))
        else:
            drift = float(np.median(np.linalg.norm(near_arr - near_med, axis=1)))
        return near_med, drift

    neg_med, neg_drift = _bank(-1.0, neg_owner)
    pos_med, pos_drift = _bank(1.0, pos_owner)
    if neg_med is None or pos_med is None:
        return None, None
    de = float(np.linalg.norm(pos_med - neg_med))
    return de, max(neg_drift, pos_drift)


def _curve_normals(pts: np.ndarray) -> np.ndarray:
    n = len(pts)
    idx = np.arange(n)
    tang = pts[np.minimum(n - 1, idx + 2)] - pts[np.maximum(0, idx - 2)]
    lens = np.hypot(tang[:, 0], tang[:, 1])
    bad = lens < 1e-6
    if bad.any():
        tang[bad] = pts[-1] - pts[0]
        lens = np.maximum(1e-6, np.hypot(tang[:, 0], tang[:, 1]))
    tang = tang / lens[:, None]
    return np.column_stack((-tang[:, 1], tang[:, 0]))


def _assess_arm_ink(
    ink: np.ndarray,
    ink_f: np.ndarray,
    origin: np.ndarray,
    pts: np.ndarray,
    pw: float,
    contour_has_ink: bool,
):
    """Measure ink coverage, local connectivity (no breaks), and widths along a traced arm."""
    n = len(pts)
    nrms = _curve_normals(pts)
    scan_w = max(3.0, 2.2 * pw)
    max_off = max(1.8, 1.15 * pw)
    refined = []
    widths = []
    hit_indices = []
    for k in range(n):
        hit = _ink_profile_hit(ink_f, pts[k], nrms[k], scan_w, max_off)
        if hit is not None:
            off, width = hit
            refined.append([pts[k, 0] + off * nrms[k, 0], pts[k, 1] + off * nrms[k, 1], width])
            widths.append(width)
            hit_indices.append(k)

    ink_frac = len(hit_indices) / max(1, n)
    if ink_frac < 0.25:
        return {
            "ok": False,
            "status": "no_ink",
            "ink_frac": ink_frac,
            "support": 0,
            "refined": None,
            "widths": [],
        }

    # Check for interior break along the arm samples.
    if ink_frac < _MIN_ARM_COVERAGE or len(refined) < 4:
        return {
            "ok": False,
            "status": "broken",
            "ink_frac": ink_frac,
            "support": len(refined),
            "refined": None,
            "widths": widths,
        }

    ref_arr = np.asarray(refined, dtype=float)
    # Check continuous ink from origin to near end and across the arm (catches 1px gaps).
    near_pt = ref_arr[0, :2]
    far_pt = ref_arr[-1, :2]
    arm_dir = _unit(near_pt - origin)
    if arm_dir is None:
        return {
            "ok": False,
            "status": "weak",
            "ink_frac": ink_frac,
            "support": 0,
            "refined": None,
            "widths": widths,
        }
    near_dist = float(np.linalg.norm(near_pt - origin))
    perp = _rot90(arm_dir)
    gap_tol = max(1.2, 0.75 * pw)
    bridge_steps = np.arange(0.0, near_dist + 0.1, 0.5)
    off_grid = np.arange(-gap_tol, gap_tol + 1e-6, 0.5, dtype=np.float32)
    hit_bridge = []
    for s in bridge_steps:
        q = origin + s * arm_dir
        xs = (q[0] + perp[0] * off_grid).astype(np.float32).reshape(1, -1)
        ys = (q[1] + perp[1] * off_grid).astype(np.float32).reshape(1, -1)
        prof = cv2.remap(ink_f, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[0]
        hit_bridge.append(bool(np.max(prof) >= _INK_THRESH))

    if contour_has_ink:
        if not all(hit_bridge):
            return {
                "ok": False,
                "status": "broken",
                "ink_frac": ink_frac,
                "support": 0,
                "refined": None,
                "widths": widths,
            }
        pad = max(4.0, 2.0 * pw)
        if not _local_ink_connected(ink, near_pt, far_pt, origin, pad, rad=1):
            return {
                "ok": False,
                "status": "broken",
                "ink_frac": ink_frac,
                "support": 0,
                "refined": None,
                "widths": widths,
            }
    else:
        # Lineless contour with an inked stem: stem ink must reach close to the seam without a gap.
        first_hit = next((i for i, flag in enumerate(hit_bridge) if flag), None)
        if (
            first_hit is None
            or bridge_steps[first_hit] > max(1.2, 0.65 * pw)
            or not all(hit_bridge[first_hit:])
        ):
            return {
                "ok": False,
                "status": "broken",
                "ink_frac": ink_frac,
                "support": 0,
                "refined": None,
                "widths": widths,
            }
        pad = max(4.0, 2.0 * pw)
        if not _local_ink_connected(
            ink, origin + bridge_steps[first_hit] * arm_dir, far_pt, origin, pad, rad=1
        ):
            return {
                "ok": False,
                "status": "broken",
                "ink_frac": ink_frac,
                "support": 0,
                "refined": None,
                "widths": widths,
            }

    return {
        "ok": True,
        "status": "ok",
        "ink_frac": ink_frac,
        "support": len(ref_arr),
        "refined": ref_arr,
        "widths": widths,
    }


def _check_stem_taper(
    ink_f: np.ndarray,
    origin: np.ndarray,
    stem_pts_all: list[np.ndarray],
    contour_hw: float,
    sin_alpha: float,
    cos_alpha: float,
    pw: float,
) -> bool:
    """Return True if an inked stem narrows significantly toward the junction."""
    if not stem_pts_all:
        return False
    # Minimum clearance from contour ink along the stem so oblique contour ink does not inflate near width.
    s_min = (contour_hw + 0.5 * pw * abs(cos_alpha)) / max(sin_alpha, 0.45) + 1.0
    s_min = max(s_min, 1.15 * pw, 2.5)
    merged = np.vstack(stem_pts_all)
    radii = np.hypot(merged[:, 0] - origin[0], merged[:, 1] - origin[1])
    order = np.argsort(radii)
    merged, radii = merged[order], radii[order]
    # Also probe just outside s_min along the near stem direction to catch short tapers.
    near_dir = _unit(merged[0, :2] - origin)
    samples = []
    if near_dir is not None:
        perp = _rot90(near_dir)
        scan_w = max(3.0, 2.2 * pw)
        max_off = max(1.8, 1.15 * pw)
        for s in (s_min, s_min + 0.5 * pw, s_min + 1.0 * pw):
            if s < float(radii[0]):
                hit = _ink_profile_hit(ink_f, origin + s * near_dir, perp, scan_w, max_off)
                if hit is not None:
                    samples.append((s, hit[1]))
    for r, w in zip(radii.tolist(), merged[:, 2].tolist(), strict=True):
        if r >= s_min:
            samples.append((r, w))
    if len(samples) < 5:
        return False
    samples.sort(key=lambda item: item[0])
    # Deduplicate overlapping scales into radial bins of 0.5 * pw.
    binned = []
    step = max(1.0, 0.5 * pw)
    cur_r, cur_ws = samples[0][0], [samples[0][1]]
    for r, w in samples[1:]:
        if r - cur_r <= step:
            cur_ws.append(w)
        else:
            binned.append((cur_r, float(np.median(cur_ws))))
            cur_r, cur_ws = r, [w]
    binned.append((cur_r, float(np.median(cur_ws))))
    if len(binned) < 5:
        return False
    ws = np.array([w for _, w in binned], dtype=float)
    near_count = max(2, min(3, len(ws) // 3))
    near_w = float(np.median(ws[:near_count]))
    far_w = float(np.median(ws[len(ws) // 2 :]))
    p85_w = float(np.percentile(ws, 85))
    return near_w < _TAPER_FAR_RATIO * far_w or near_w < _TAPER_PEAK_RATIO * p85_w


def _assess_arm_material(
    lab_f: np.ndarray,
    owners: np.ndarray,
    ink: np.ndarray,
    origin: np.ndarray,
    pts: np.ndarray,
    neg_owner: int | None,
    pos_owner: int | None,
    pw: float,
    check_near_gap: bool = True,
):
    """Measure sharp CIELAB material-step support along a traced arm."""
    nrms = _curve_normals(pts)
    # For owner-pair arms, orient nrms consistently so neg_owner lies on -nrm and pos_owner on +nrm.
    if neg_owner is not None and pos_owner is not None and neg_owner != pos_owner:
        h, w = owners.shape
        d_chk = max(1.5, 0.8 * pw)
        votes = 0
        for k in range(len(pts)):
            px = round(pts[k, 0] + d_chk * nrms[k, 0])
            py = round(pts[k, 1] + d_chk * nrms[k, 1])
            mx = round(pts[k, 0] - d_chk * nrms[k, 0])
            my = round(pts[k, 1] - d_chk * nrms[k, 1])
            if 0 <= px < w and 0 <= py < h and 0 <= mx < w and 0 <= my < h:
                if int(owners[py, px]) == pos_owner and int(owners[my, mx]) == neg_owner:
                    votes += 1
                elif int(owners[py, px]) == neg_owner and int(owners[my, mx]) == pos_owner:
                    votes -= 1
        if votes < 0:
            nrms = -nrms

    good = 0
    des = []
    for k in range(len(pts)):
        de, drift = _material_step(lab_f, owners, ink, pts[k], nrms[k], neg_owner, pos_owner, pw)
        if de is not None and de >= _MIN_MAT_DE and de >= _MAT_DRIFT_MULT * drift + _MAT_DRIFT_BIAS:
            good += 1
            des.append(de)

    if len(pts) < 4 or good / len(pts) < _MIN_ARM_COVERAGE:
        return {"ok": False, "status": "weak", "support": good, "mean_de": 0.0}

    if check_near_gap:
        arm_dir = _unit(pts[0] - origin)
        near_dist = float(np.linalg.norm(pts[0] - origin))
        if arm_dir is not None and near_dist > max(2.0, 1.0 * pw):
            n0 = nrms[0]
            near_states = []
            for s in np.linspace(max(1.5, 0.4 * pw), near_dist, 4):
                q = origin + float(s) * arm_dir
                de, drift = _material_step(lab_f, owners, ink, q, n0, neg_owner, pos_owner, pw)
                if de is not None:
                    near_states.append(de >= _MIN_NEAR_DE and de >= _MAT_DRIFT_MULT * drift + 3.0)
            if near_states and (not near_states[0] or sum(near_states) / len(near_states) < 0.65):
                return {"ok": False, "status": "broken", "support": 0, "mean_de": 0.0}

    return {"ok": True, "status": "ok", "support": good, "mean_de": float(np.mean(des)) if des else 0.0}


def _has_x_crossing(
    owners: np.ndarray,
    lab_f: np.ndarray,
    ink: np.ndarray,
    ink_f: np.ndarray,
    origin: np.ndarray,
    d_stem: np.ndarray,
    through_dir: np.ndarray,
    front_id: int,
    through_pts: np.ndarray,
    pw: float,
    r_in: float,
    r_out: float,
) -> bool:
    """True if an ink stroke or sharp CIELAB material edge continues into front opposite d_stem."""
    h, w = owners.shape
    d_opp = -d_stem
    n_steps = max(6, round((r_out - r_in) / max(1.0, 0.5 * pw)) + 1)
    rs = np.linspace(r_in, r_out, n_steps)
    min_contour_clear = max(3.0, 2.0 * pw)
    scan_w = max(2.5, 1.8 * pw)
    max_off = max(1.2, 0.75 * pw)
    min_ray_sin = math.sin(math.radians(22.0))

    for deg in (-20.0, -10.0, 0.0, 10.0, 20.0):
        rad = math.radians(deg)
        c, s = math.cos(rad), math.sin(rad)
        ray = np.array([c * d_opp[0] - s * d_opp[1], s * d_opp[0] + c * d_opp[1]], dtype=float)
        if abs(float(ray[0] * through_dir[1] - ray[1] * through_dir[0])) < min_ray_sin:
            continue
        nrm = _rot90(ray)
        tested = 0
        ink_hits = 0
        mat_hits = 0
        for r in rs:
            q = origin + r * ray
            rx, ry = round(q[0]), round(q[1])
            if not (0 <= rx < w and 0 <= ry < h):
                continue
            if int(owners[ry, rx]) != front_id:
                continue
            if len(through_pts):
                dist_c = float(np.hypot(through_pts[:, 0] - q[0], through_pts[:, 1] - q[1]).min())
                if dist_c < min_contour_clear:
                    continue
            tested += 1
            if _ink_profile_hit(ink_f, q, nrm, scan_w, max_off) is not None:
                ink_hits += 1
            de, drift = _material_step(lab_f, owners, ink, q, nrm, front_id, front_id, pw)
            if de is not None and de >= _MIN_MAT_DE and de >= _MAT_DRIFT_MULT * drift + _MAT_DRIFT_BIAS:
                mat_hits += 1
        if tested >= 4 and (ink_hits / tested >= 0.55 or mat_hits / tested >= 0.60):
            return True
    return False


def _trace_owner_arm(
    edge_pts: np.ndarray,
    origin: np.ndarray,
    r_in: float,
    r_out: float,
    pw: float,
    init_dir: np.ndarray | None = None,
) -> np.ndarray | None:
    """Walk radially outward along owner-boundary edge points in [r_in, r_out]."""
    if len(edge_pts) < 5:
        return None
    rel = edge_pts - origin
    radii = np.hypot(rel[:, 0], rel[:, 1])
    # Require owner boundary to actually reach close to origin (no disconnected jump).
    near_band = radii <= r_in + max(1.2, 0.6 * pw)
    if not near_band.any():
        return None
    n_steps = max(6, round((r_out - r_in) / max(1.0, 0.45 * pw)) + 1)
    rs = np.linspace(r_in, r_out, n_steps)
    r_tol = max(1.0, 0.5 * pw)
    jump_lim = max(3.5, 2.2 * pw)
    spread_lim = max(2.5, 1.6 * pw)
    path = []
    for idx, r in enumerate(rs):
        mask = np.abs(radii - r) <= r_tol
        if not mask.any():
            continue
        cands = edge_pts[mask]
        if idx == 0 or not path:
            if init_dir is not None:
                proj = np.sum((cands - origin) * init_dir, axis=1)
                cands = cands[proj > 0.25 * r]
                if not len(cands):
                    return None
            center = np.median(cands, axis=0)
            if float(np.hypot(cands[:, 0] - center[0], cands[:, 1] - center[1]).max()) > spread_lim:
                return None
            pt = cands.mean(axis=0)
            if float(np.linalg.norm(pt - origin)) > r_in + max(1.8, 0.8 * pw):
                return None
        else:
            prev = path[-1]
            dists = np.hypot(cands[:, 0] - prev[0], cands[:, 1] - prev[1])
            near = cands[dists <= jump_lim]
            if not len(near):
                break
            center = np.median(near, axis=0)
            if float(np.hypot(near[:, 0] - center[0], near[:, 1] - center[1]).max()) > spread_lim:
                return None
            pt = near.mean(axis=0)
        path.append(pt)

    if len(path) < 5:
        return None
    arr = np.asarray(path, dtype=float)
    span = float(np.linalg.norm(arr[-1] - origin) - np.linalg.norm(arr[0] - origin))
    if span < 0.60 * (r_out - r_in):
        return None
    return arr


def _find_tripoints(owners: np.ndarray, seam_mask: np.ndarray, a: int, b: int, win_box, pw: float):
    """Find distinct 3-owner tripoints touching the local (a, b) seam, flagging 4-way X corners."""
    l, t, r, bot = win_box
    area = owners[t:bot, l:r]
    sm = seam_mask[t:bot, l:r]
    if min(area.shape) < 2:
        return [], False
    corners = np.stack((area[:-1, :-1], area[:-1, 1:], area[1:, :-1], area[1:, 1:]))
    touches_seam = sm[:-1, :-1] | sm[:-1, 1:] | sm[1:, :-1] | sm[1:, 1:]
    cand = (
        touches_seam
        & (corners == a).any(0)
        & (corners == b).any(0)
        & ((corners != a) & (corners != b)).any(0)
    )
    yy, xx = np.nonzero(cand)
    if not len(yy):
        return [], False

    h, w = owners.shape
    x_rad = max(2, math.ceil(1.8 * pw))
    cluster_r = max(4.0, 3.0 * pw)
    found = []
    saw_x = False
    for y_i, x_i in zip(yy.tolist(), xx.tolist(), strict=True):
        ids = sorted({int(v) for v in corners[:, y_i, x_i]})
        pt = np.array([float(x_i + l + 0.5), float(y_i + t + 0.5)], dtype=float)
        if len(ids) >= 4:
            saw_x = True
            continue
        # Reject near-4-way crossings where 4 owners meet within a small disk.
        x0, x1 = max(0, int(pt[0]) - x_rad), min(w, int(pt[0]) + x_rad + 1)
        y0, y1 = max(0, int(pt[1]) - x_rad), min(h, int(pt[1]) + x_rad + 1)
        _, cnts = np.unique(owners[y0:y1, x0:x1], return_counts=True)
        if int((cnts >= 2).sum()) >= 4:
            saw_x = True
            continue
        if any(f["keys"] == ids and float(np.linalg.norm(pt - f["point"])) < cluster_r for f in found):
            continue
        found.append({"point": pt, "keys": ids})
    return found, saw_x


def _eval_scale(
    owners: np.ndarray,
    lab_f: np.ndarray,
    ink: np.ndarray,
    ink_f: np.ndarray,
    origin: np.ndarray,
    arms_xy: list[np.ndarray],
    owner_pairs: list[tuple[int | None, int | None]],
    core_ink: bool,
    pw: float,
    r_in: float,
    r_out: float,
    *,
    expected_through: list[int] | None = None,
    allowed_parts: tuple[int, int] | None = None,
    fixed_front: int | None = None,
):
    """Evaluate 3 traced arms at one scale; return (vote_dict, veto_str, reason_str, stem_ink_info)."""
    ink_res = [_assess_arm_ink(ink, ink_f, origin, arm, pw, core_ink) for arm in arms_xy]
    fit_inputs = []
    for arm, ir in zip(arms_xy, ink_res, strict=True):
        if ir["ok"]:
            arr = ir["refined"].copy()
            arr[:, :2] -= origin
        else:
            arr = np.column_stack((arm - origin, np.full(len(arm), pw, dtype=float)))
        fit_inputs.append(arr)

    fit = fit_junction(fit_inputs, pw)
    if fit["reason"] in ("stem tapers", "through arm tapers"):
        return None, "tapered_stroke", None, None
    if fit["through"] is None or fit["confidence"] < _MIN_FIT_CONF:
        reason = "symmetric_y" if fit["reason"] == "symmetric Y" else fit["reason"].replace(" ", "_")
        return None, None, reason, None
    if expected_through is not None and fit["through"] != expected_through:
        return None, None, "no_continuous_pair", None

    ti, tj = fit["through"]
    sk = fit["stem"]
    if fixed_front is not None:
        front_id = fixed_front
    else:
        shared = next(iter(set(owner_pairs[ti]).intersection(owner_pairs[tj])))
        if allowed_parts is not None and shared not in allowed_parts:
            return None, "third_object_front", None, None
        front_id = int(shared)

    d_i = _unit(fit_inputs[ti][:, :2].mean(axis=0))
    d_j = _unit(fit_inputs[tj][:, :2].mean(axis=0))
    d_s = _unit(fit_inputs[sk][:, :2].mean(axis=0))
    if d_i is None or d_j is None or d_s is None:
        return None, None, "insufficient_support", None
    through_dir = _unit(d_i - d_j)
    if through_dir is None:
        return None, None, "insufficient_support", None
    cos_a = float(np.clip(d_s @ through_dir, -1.0, 1.0))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    if sin_a < _MIN_STEM_ANGLE_SIN:
        return None, None, "parallel_stem", None

    # Never fall back to material mode if an ink stem exists and is broken.
    if ink_res[sk]["status"] == "broken":
        return None, "broken_termination", None, None

    mat_res = [
        _assess_arm_material(
            lab_f,
            owners,
            ink,
            origin,
            arms_xy[idx],
            owner_pairs[idx][0],
            owner_pairs[idx][1],
            pw,
            check_near_gap=(idx == sk),
        )
        for idx in range(3)
    ]
    if mat_res[sk]["status"] == "broken" and not ink_res[sk]["ok"]:
        return None, "broken_termination", None, None

    through_ok = (ink_res[ti]["ok"] or mat_res[ti]["ok"]) and (ink_res[tj]["ok"] or mat_res[tj]["ok"])
    conn_pad = max(4.0, 2.0 * pw)
    if (
        ink_res[ti]["ok"]
        and ink_res[tj]["ok"]
        and not _local_ink_connected(
            ink, ink_res[ti]["refined"][-1, :2], ink_res[tj]["refined"][-1, :2], origin, conn_pad, rad=1
        )
    ):
        return None, "broken_termination", None, None
    if ink_res[sk]["ok"] and (ink_res[ti]["ok"] or ink_res[tj]["ok"]):
        c_ref = ink_res[ti]["refined"][0, :2] if ink_res[ti]["ok"] else ink_res[tj]["refined"][0, :2]
        if not _local_ink_connected(ink, c_ref, ink_res[sk]["refined"][-1, :2], origin, conn_pad, rad=1):
            return None, "broken_termination", None, None

    stem_ink_ok = ink_res[sk]["ok"]
    stem_mat_ok = mat_res[sk]["ok"]
    if not (through_ok and (stem_ink_ok or stem_mat_ok)):
        return None, None, "no_termination_evidence", None

    through_pts = np.vstack((arms_xy[ti], arms_xy[tj]))
    if _has_x_crossing(
        owners, lab_f, ink, ink_f, origin, d_s, through_dir, front_id, through_pts, pw, r_in, r_out
    ):
        return None, "x_crossing", None, None

    stem_info = None
    if stem_ink_ok:
        c_ws = [w for idx in (ti, tj) if ink_res[idx]["ok"] for w in ink_res[idx]["widths"]]
        contour_hw = 0.5 * float(np.median(c_ws)) if c_ws else 0.5 * pw
        stem_info = (ink_res[sk]["refined"], (contour_hw, sin_a, cos_a))

    mode = "both" if (stem_ink_ok and stem_mat_ok) else ("ink" if stem_ink_ok else "material")
    supp = int(
        (ink_res[sk]["support"] if stem_ink_ok else mat_res[sk]["support"])
        + min(
            ink_res[ti]["support"] if ink_res[ti]["ok"] else mat_res[ti]["support"],
            ink_res[tj]["support"] if ink_res[tj]["ok"] else mat_res[tj]["support"],
        )
    )
    vote = {"front": front_id, "confidence": float(fit["confidence"]), "support": supp, "mode": mode}
    return vote, None, None, stem_info


def _eval_tripoint(
    owners: np.ndarray,
    lab_f: np.ndarray,
    ink: np.ndarray,
    ink_f: np.ndarray,
    origin: np.ndarray,
    keys: list[int],
    a: int,
    b: int,
    pw: float,
):
    """Evaluate one tripoint across all scales with ink/material verification and vetoes."""
    h, w = owners.shape
    pairs = list(combinations(keys, 2))
    max_r = max(max(s[1] * pw for s in _SCALES), _SCALES[-1][3])
    pad = math.ceil(max_r + 4)
    box = (int(origin[0]) - pad, int(origin[1]) - pad, int(origin[0]) + pad + 1, int(origin[1]) + pad + 1)
    pair_edges = [_pair_edges(owners, u, v, box)[0] for u, v in pairs]

    core_r = max(2, math.ceil(1.2 * pw))
    cx, cy = round(origin[0]), round(origin[1])
    core_ink = bool(
        ink[
            max(0, cy - core_r) : min(h, cy + core_r + 1), max(0, cx - core_r) : min(w, cx + core_r + 1)
        ].any()
    )

    scale_votes, vetoes, reasons, stem_ink_arms, stem_geom = [], [], [], [], None
    for r_in_pw, r_out_pw, r_in_px, r_out_px in _SCALES:
        r_in, r_out = max(r_in_pw * pw, r_in_px), max(r_out_pw * pw, r_out_px)
        arms_xy = [_trace_owner_arm(pe, origin, r_in, r_out, pw) for pe in pair_edges]
        if any(arm is None for arm in arms_xy):
            reasons.append("insufficient_support")
            continue
        vote, veto, reason, stem_info = _eval_scale(
            owners, lab_f, ink, ink_f, origin, arms_xy, pairs, core_ink, pw, r_in, r_out, allowed_parts=(a, b)
        )
        if veto is not None:
            vetoes.append(veto)
        elif vote is not None:
            scale_votes.append(vote)
            if stem_info is not None:
                stem_ink_arms.append(stem_info[0])
                stem_geom = stem_info[1]
        elif reason is not None:
            reasons.append(reason)

    if (
        stem_ink_arms
        and stem_geom is not None
        and _check_stem_taper(ink_f, origin, stem_ink_arms, *stem_geom, pw)
    ):
        vetoes.append("tapered_stroke")
    return _finalize_junction(scale_votes, vetoes, reasons)


def _internal_grad_map(lab_f: np.ndarray, owners: np.ndarray, ink: np.ndarray, side_id: int) -> np.ndarray:
    """Boundary-respecting CIELAB gradient magnitude strictly inside side_id."""
    h, w = owners.shape
    mask = owners == side_id
    if ink.any():
        k3 = np.ones((3, 3), dtype=np.uint8)
        mask = mask & ~(cv2.dilate(ink.astype(np.uint8), k3) > 0)
    if int(mask.sum()) < 16:
        return np.zeros((h, w), dtype=np.float32)
    m_f = mask.astype(np.float32)
    den = cv2.GaussianBlur(m_f, (0, 0), 1.0, borderType=cv2.BORDER_CONSTANT)
    num = cv2.GaussianBlur(lab_f * m_f[..., None], (0, 0), 1.0, borderType=cv2.BORDER_CONSTANT)
    sm = np.where(den[..., None] > 0.2, num / np.maximum(den[..., None], 1e-6), lab_f)
    valid = np.zeros((h, w), dtype=bool)
    valid[1:-1, 1:-1] = mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    gx = np.zeros_like(sm)
    gy = np.zeros_like(sm)
    gx[:, 1:-1] = 0.5 * (sm[:, 2:] - sm[:, :-2])
    gy[1:-1, :] = 0.5 * (sm[2:, :] - sm[:-2, :])
    return np.where(valid, np.sqrt(np.sum(gx * gx + gy * gy, axis=2)), 0.0).astype(np.float32)


def _project_to_seam(
    comp_xy: np.ndarray, dist_seam: np.ndarray, seam_pts: np.ndarray, d_hi: float, pw: float
):
    """Estimate outward stem axis e and intersection J on the local (a, b) seam."""
    mean_xy = comp_xy.mean(axis=0)
    d = comp_xy - mean_xy
    _eigvals, eigvecs = np.linalg.eigh(np.einsum("ji,jk->ik", d, d))
    e = eigvecs[:, 1].astype(float)
    proj_c = np.sum(d * e, axis=1)
    # Orient e away from the seam (increasing dist_seam).
    ds = dist_seam[comp_xy[:, 1].astype(int), comp_xy[:, 0].astype(int)]
    hi = proj_c >= 0.0
    lo = ~hi
    if hi.any() and lo.any() and float(ds[hi].mean()) < float(ds[lo].mean()):
        e = -e
    v = seam_pts - mean_xy
    along = -np.sum(v * e, axis=1)
    perp = np.abs(np.sum(v * _rot90(e), axis=1))
    ok = (along > 0.0) & (along <= d_hi + 3.0 * pw) & (perp <= max(2.5, 1.3 * pw))
    if not ok.any():
        return None, None
    idx = np.flatnonzero(ok)
    p_sub = perp[idx]
    best_p = float(p_sub.min())
    pick = idx[p_sub <= best_p + 1.0]
    origin = seam_pts[pick].mean(axis=0)
    return origin, e


def _find_internal_candidates(
    owners: np.ndarray,
    lab_f: np.ndarray,
    ink: np.ndarray,
    seam_pts: np.ndarray,
    seam_mask: np.ndarray,
    a: int,
    b: int,
    tripoints: list[dict],
    win_box,
    pw: float,
):
    """Propose internal ink or CIELAB material stems terminating on the local (a, b) seam."""
    h, w = owners.shape
    l, t, r, bot = win_box
    dist_seam = cv2.distanceTransform((~seam_mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    third = (owners != a) & (owners != b)
    if third.any():
        dist_third = cv2.distanceTransform((~third).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    else:
        dist_third = np.full((h, w), 1e6, dtype=np.float32)

    d_lo = max(1.6 * pw, 2.5)
    d_hi = max(5.0 * pw, 10.0)
    third_clear = max(1.5 * pw, 2.5)
    trip_clear = max(4.0, 3.0 * pw)
    win_mask = np.zeros((h, w), dtype=bool)
    win_mask[t:bot, l:r] = True
    k3 = np.ones((3, 3), dtype=np.uint8)

    grad_maps = {}
    cands = []
    for s_back, s_front in sorted(((a, b), (b, a))):
        grad = _internal_grad_map(lab_f, owners, ink, s_back)
        grad_maps[s_back] = grad
        collar = (
            win_mask
            & (owners == s_back)
            & (dist_seam >= d_lo)
            & (dist_seam <= d_hi)
            & (dist_third >= third_clear)
        )
        side_cands = []

        # Generator B1: internal ink strokes inside s_back.
        ink_collar = collar & ink
        if ink_collar.any():
            n_cc, cc = cv2.connectedComponents(ink_collar.astype(np.uint8), connectivity=8)
            min_px = max(3, round(1.5 * pw))
            for idx in range(1, n_cc):
                ys, xs = np.nonzero(cc == idx)
                if len(ys) < min_px:
                    continue
                xy = np.column_stack((xs, ys)).astype(float)
                origin, axis = _project_to_seam(xy, dist_seam, seam_pts, d_hi, pw)
                if origin is None:
                    continue
                if any(float(np.linalg.norm(origin - tp["point"])) < trip_clear for tp in tripoints):
                    continue
                side_cands.append(
                    {"origin": origin, "axis": axis, "back": s_back, "front": s_front, "source": "ink"}
                )

        # Generator B2: internal CIELAB material edges inside s_back (local-ridge thinned).
        ridge = (grad >= 2.4) & (grad >= 0.55 * cv2.dilate(grad, k3))
        mat_collar = collar & ridge
        if mat_collar.any():
            n_cc, cc = cv2.connectedComponents(mat_collar.astype(np.uint8), connectivity=8)
            for idx in range(1, n_cc):
                ys, xs = np.nonzero(cc == idx)
                if len(ys) < 4:
                    continue
                xy = np.column_stack((xs, ys)).astype(float)
                d = xy - xy.mean(axis=0)
                evals = np.linalg.eigh(np.einsum("ji,jk->ik", d, d))[0]
                if evals[1] < max(1.0, 3.0 * evals[0]):
                    continue
                origin, axis = _project_to_seam(xy, dist_seam, seam_pts, d_hi, pw)
                if origin is None:
                    continue
                if any(float(np.linalg.norm(origin - tp["point"])) < trip_clear for tp in tripoints):
                    continue
                if any(
                    float(np.linalg.norm(origin - sc["origin"])) < max(3.5, 2.5 * pw) for sc in side_cands
                ):
                    continue
                side_cands.append(
                    {"origin": origin, "axis": axis, "back": s_back, "front": s_front, "source": "material"}
                )

        cands.extend(side_cands)

    return cands, grad_maps, dist_seam


def _trace_internal_stem(
    owners: np.ndarray,
    grad_map: np.ndarray,
    ink_f: np.ndarray,
    origin: np.ndarray,
    init_dir: np.ndarray,
    s_back: int,
    dist_seam: np.ndarray,
    r_in: float,
    r_out: float,
    pw: float,
    source: str,
) -> np.ndarray | None:
    """Trace an internal ink or material-ridge stem outward inside s_back over [r_in, r_out]."""
    h, w = owners.shape
    ds = max(1.0, 0.45 * pw)
    n_steps = max(6, round((r_out - r_in) / ds) + 1)
    rs = np.linspace(r_in, r_out, n_steps)
    scan_w = max(2.5, 1.8 * pw) if source == "ink" else max(2.0, 1.2 * pw)
    max_off = max(1.5, 1.1 * pw)
    seam_clear = max(1.0, 0.45 * pw)
    offsets = np.arange(-scan_w, scan_w + 1e-6, 0.5, dtype=np.float32)

    path = []
    cur_dir = init_dir.copy()
    cur_pos = origin + r_in * cur_dir
    for idx, r in enumerate(rs):
        pred = cur_pos if idx == 0 else path[-1] + (r - rs[idx - 1]) * cur_dir
        nrm = _rot90(cur_dir)
        if source == "ink":
            hit = _ink_profile_hit(ink_f, pred, nrm, scan_w, max_off)
            if hit is None:
                if len(path) >= 5:
                    break
                return None
            pt = pred + hit[0] * nrm
        else:
            xs = (pred[0] + nrm[0] * offsets).astype(np.float32).reshape(1, -1)
            ys = (pred[1] + nrm[1] * offsets).astype(np.float32).reshape(1, -1)
            prof = cv2.remap(
                grad_map, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )[0]
            peak_i = int(np.argmax(prof))
            if float(prof[peak_i]) < 2.0 or abs(float(offsets[peak_i])) > max_off:
                if len(path) >= 5:
                    break
                return None
            lo_i, hi_i = max(0, peak_i - 1), min(len(offsets), peak_i + 2)
            wts = np.maximum(prof[lo_i:hi_i], 0.0)
            off = float((offsets[lo_i:hi_i] * wts).sum() / max(float(wts.sum()), 1e-6))
            pt = pred + off * nrm

        rx, ry = round(pt[0]), round(pt[1])
        if not (0 <= rx < w and 0 <= ry < h):
            break
        if int(owners[ry, rx]) != s_back or float(dist_seam[ry, rx]) < seam_clear:
            if len(path) >= 5:
                break
            return None
        path.append(pt)
        if len(path) >= 3:
            new_d = _unit(path[-1] - path[-3])
            if new_d is not None and float(new_d @ init_dir) > 0.25:
                cur_dir = new_d

    if len(path) < 5:
        return None
    arr = np.asarray(path, dtype=float)
    span = float(np.linalg.norm(arr[-1] - origin) - np.linalg.norm(arr[0] - origin))
    if span < 0.60 * (r_out - r_in):
        return None
    return arr


def _eval_internal(
    owners: np.ndarray,
    lab_f: np.ndarray,
    ink: np.ndarray,
    ink_f: np.ndarray,
    grad_maps: dict[int, np.ndarray],
    dist_seam: np.ndarray,
    seam_pts: np.ndarray,
    cand: dict,
    pw: float,
):
    """Evaluate an internal termination candidate across all scales."""
    h, w = owners.shape
    origin = cand["origin"]
    axis = cand["axis"]
    s_back, s_front = cand["back"], cand["front"]
    source = cand["source"]

    # Local tangent of the (a, b) seam around origin.
    rel_s = seam_pts - origin
    rad_s = np.hypot(rel_s[:, 0], rel_s[:, 1])
    near_s = seam_pts[(rad_s >= max(1.0, 0.5 * pw)) & (rad_s <= max(5.0, 3.0 * pw))]
    if len(near_s) < 4:
        return _finalize_junction([], [], ["insufficient_support"])
    ds_centered = near_s - near_s.mean(axis=0)
    seam_t = _unit(np.linalg.eigh(np.einsum("ji,jk->ik", ds_centered, ds_centered))[1][:, 1])
    if seam_t is None:
        return _finalize_junction([], [], ["insufficient_support"])

    core_r = max(2, math.ceil(1.2 * pw))
    cx, cy = round(origin[0]), round(origin[1])
    core_ink = bool(
        ink[
            max(0, cy - core_r) : min(h, cy + core_r + 1), max(0, cx - core_r) : min(w, cx + core_r + 1)
        ].any()
    )

    scale_votes, vetoes, reasons, stem_ink_arms, stem_geom = [], [], [], [], None
    owner_pairs = [(s_back, s_front), (s_back, s_front), (s_back, s_back)]

    for r_in_pw, r_out_pw, r_in_px, r_out_px in _SCALES:
        r_in, r_out = max(r_in_pw * pw, r_in_px), max(r_out_pw * pw, r_out_px)
        arm_pos = _trace_owner_arm(seam_pts, origin, r_in, r_out, pw, init_dir=seam_t)
        arm_neg = _trace_owner_arm(seam_pts, origin, r_in, r_out, pw, init_dir=-seam_t)
        arm_stem = _trace_internal_stem(
            owners, grad_maps[s_back], ink_f, origin, axis, s_back, dist_seam, r_in, r_out, pw, source
        )
        if arm_pos is None or arm_neg is None or arm_stem is None:
            reasons.append("insufficient_support")
            continue
        vote, veto, reason, stem_info = _eval_scale(
            owners,
            lab_f,
            ink,
            ink_f,
            origin,
            [arm_pos, arm_neg, arm_stem],
            owner_pairs,
            core_ink,
            pw,
            r_in,
            r_out,
            expected_through=[0, 1],
            fixed_front=s_front,
        )
        if veto is not None:
            vetoes.append(veto)
        elif vote is not None:
            scale_votes.append(vote)
            if stem_info is not None:
                stem_ink_arms.append(stem_info[0])
                stem_geom = stem_info[1]
        elif reason is not None:
            reasons.append(reason)

    if (
        stem_ink_arms
        and stem_geom is not None
        and _check_stem_taper(ink_f, origin, stem_ink_arms, *stem_geom, pw)
    ):
        vetoes.append("tapered_stroke")

    return _finalize_junction(scale_votes, vetoes, reasons)


def _finalize_junction(scale_votes: list[dict], vetoes: list[str], reasons: list[str]) -> dict:
    """Aggregate per-scale evaluations for a single candidate junction."""
    for hard in ("x_crossing", "tapered_stroke", "broken_termination"):
        if hard in vetoes:
            return {"vote": None, "reason": hard}
    if "third_object_front" in vetoes and not scale_votes:
        return {"vote": None, "reason": "third_object_front"}
    if not scale_votes:
        if "symmetric_y" in reasons:
            return {"vote": None, "reason": "symmetric_y"}
        return {"vote": None, "reason": reasons[0] if reasons else "no_termination_evidence"}

    fronts = {v["front"] for v in scale_votes}
    if len(fronts) > 1:
        return {"vote": None, "reason": "competing_scales"}
    n_scales = len(scale_votes)
    if n_scales < 2:
        return {"vote": None, "reason": "single_scale_only"}

    front = next(iter(fronts))
    confs = [v["confidence"] for v in scale_votes]
    base_conf = 0.5 * min(confs) + 0.5 * (sum(confs) / len(confs))
    modes = {v["mode"] for v in scale_votes}
    has_ink = bool(modes & {"ink", "both"})
    has_mat = bool(modes & {"material", "both"})
    scale_factor = 0.88 if n_scales == 2 else 1.0
    mode_factor = 1.0 if has_ink else 0.88
    conf = round(float(np.clip(base_conf * scale_factor * mode_factor, 0.05, 0.99)), 4)
    support = int(sum(v["support"] for v in scale_votes))
    mode = "both" if (has_ink and has_mat) else ("ink" if has_ink else "material")
    return {
        "vote": {
            "front": int(front),
            "confidence": conf,
            "support": support,
            "scales": int(n_scales),
            "mode": mode,
        },
        "reason": None,
    }


def measure(owners, lab, ink, parts, banks, pen) -> dict:
    """Estimate which of ``parts = [a, b]`` is locally in front from multi-scale termination cues."""
    owners, lab_f, ink, a, b, banks_arr, pw = _validate(owners, lab, ink, parts, banks, pen)
    if not np.isfinite(lab_f).all():
        return _abstain("non_finite_lab")

    seam_pts, _seam_nrms, seam_mask, win_box, err = _local_contact(owners, a, b, banks_arr, pw)
    if err is not None:
        return _abstain(err)

    ink_f = ink.astype(np.float32)
    tripoints, saw_x = _find_tripoints(owners, seam_mask, a, b, win_box, pw)

    confirmed = []
    reasons = ["x_crossing"] if saw_x else []

    for tp in tripoints:
        res = _eval_tripoint(owners, lab_f, ink, ink_f, tp["point"], tp["keys"], a, b, pw)
        if res["vote"] is not None:
            confirmed.append(res["vote"])
        elif res["reason"] is not None:
            reasons.append(res["reason"])

    has_tripoint = bool(confirmed)
    internal_cands, grad_maps, dist_seam = _find_internal_candidates(
        owners, lab_f, ink, seam_pts, seam_mask, a, b, tripoints, win_box, pw
    )
    for cand in internal_cands:
        res = _eval_internal(owners, lab_f, ink, ink_f, grad_maps, dist_seam, seam_pts, cand, pw)
        if res["vote"] is not None:
            confirmed.append(res["vote"])
        elif res["reason"] is not None:
            reasons.append(res["reason"])

    if not confirmed:
        priority = (
            "competing_evidence",
            "competing_scales",
            "x_crossing",
            "tapered_stroke",
            "broken_termination",
            "third_object_front",
            "symmetric_y",
            "single_scale_only",
            "insufficient_support",
        )
        for key in priority:
            if key in reasons:
                return _abstain(key)
        return _abstain("no_termination_evidence")

    fronts = {v["front"] for v in confirmed}
    if len(fronts) > 1:
        return _abstain("competing_evidence")

    front = int(next(iter(fronts)))
    max_scales = int(max(v["scales"] for v in confirmed))
    total_support = int(sum(v["support"] for v in confirmed))
    best_conf = max(v["confidence"] for v in confirmed)
    if len(confirmed) >= 2:
        best_conf = min(0.99, best_conf + 0.04 * (1.0 - best_conf))
    # A fold on the foreground object can end on its own contour. That
    # drawing is locally indistinguishable from a crease on the rear side.
    # Retain the observation, but require independent evidence for an order.
    if not has_tripoint or saw_x:
        best_conf = min(0.55, best_conf)
    modes = {v["mode"] for v in confirmed}
    if "both" in modes or ({"ink", "material"} <= modes):
        reason = "ink_and_material_termination"
    elif "ink" in modes:
        reason = "ink_t_termination"
    else:
        reason = "material_t_termination"

    return {
        "front": front,
        "confidence": round(float(best_conf), 4),
        "support": total_support,
        "scales": max_scales,
        "reason": reason,
    }
