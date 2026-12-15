"""Local read-only pigment witness for thin near-white glints on colored carriers."""

from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

_NUM_ORIENTATIONS = 16
_NUM_RAYS = _NUM_ORIENTATIONS * 2
_RAY_STEP = 0.5
_MAX_NORMAL_STEPS = 1024
_MAX_TANGENT_STEPS = 512

# Perceptual CIE Lab thresholds (hue-agnostic, relative to local seed/flank colors).
_SEED_MIN_L = 78.0
_SEED_MAX_CHROMA = 20.0
_MIN_FLANK_DE = 18.0
_MIN_FLANK_CHROMA = 14.0
_MIN_CHROMA_GAIN = 5.0
_MAX_FLANK_L_EXCESS = 3.0
_MAX_FLANK_PAIR_DE = 35.0
_MAX_FLANK_PAIR_RATIO = 0.55
_MIN_FLANK_HUE_COS = 0.50
_MIN_FLANK_UNIQUE_PX = 2
_MIN_ASPECT_RATIO = 1.60


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (min(value, hi))


def _r4(value: float) -> float:
    return round(float(value), 4)


def _make_result(
    glint: bool,
    confidence: float,
    reason: str,
    evidence: dict[str, Any],
) -> dict[str, Any]:
    return {
        "glint": bool(glint),
        "confidence": _r4(_clamp(float(confidence), 0.0, 1.0)),
        "reason": str(reason),
        "evidence": evidence,
    }


def _parse_point(point: Any) -> tuple[int, int] | None:
    if isinstance(point, np.ndarray):
        if point.ndim != 1 or point.shape[0] != 2:
            return None
        if not np.issubdtype(point.dtype, np.integer):
            return None
        return int(point[0]), int(point[1])
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return None
    px, py = point[0], point[1]
    if isinstance(px, (bool, np.bool_)) or isinstance(py, (bool, np.bool_)):
        return None
    if not isinstance(px, (int, np.integer)) or not isinstance(py, (int, np.integer)):
        return None
    return int(px), int(py)


def _parse_pen_width(pen_width: Any) -> float | None:
    if isinstance(pen_width, (bool, np.bool_)):
        return None
    if not isinstance(pen_width, (int, float, np.integer, np.floating)):
        return None
    val = float(pen_width)
    if not math.isfinite(val) or val <= 0.0:
        return None
    return val


def _segment_valid(
    patch_valid: np.ndarray,
    ax: int,
    ay: int,
    bx: int,
    by: int,
) -> bool:
    """Check discrete 4/8-connected validity from (ax, ay) to (bx, by) without barrier tunneling."""
    ph, pw = patch_valid.shape
    if bx < 0 or bx >= pw or by < 0 or by >= ph:
        return False
    if not bool(patch_valid[by, bx]):
        return False

    dx = bx - ax
    dy = by - ay
    steps = max(abs(dx), abs(dy))
    if steps == 0:
        return True
    if steps == 1:
        if dx != 0 and dy != 0:
            return bool(patch_valid[ay, bx]) or bool(patch_valid[by, ax])
        return True

    prev_x, prev_y = ax, ay
    sub = steps * 2
    for i in range(1, sub + 1):
        t = i / sub
        qx = math.floor(ax + dx * t + 0.5)
        qy = math.floor(ay + dy * t + 0.5)
        if qx == prev_x and qy == prev_y:
            continue
        if qx < 0 or qx >= pw or qy < 0 or qy >= ph:
            return False
        if not bool(patch_valid[qy, qx]):
            return False
        if (
            qx != prev_x
            and qy != prev_y
            and not (bool(patch_valid[prev_y, qx]) or bool(patch_valid[qy, prev_x]))
        ):
            return False
        prev_x, prev_y = qx, qy
    return True


def _trace_normal_ray(
    patch_valid: np.ndarray,
    patch_lab: np.ndarray,
    lx0: int,
    ly0: int,
    dx: float,
    dy: float,
    max_dist: float,
) -> tuple[list[float], list[tuple[int, int]], list[np.ndarray], bool]:
    """Walk outward along a normal ray, stopping immediately before any barrier."""
    ph, pw = patch_valid.shape
    dists: list[float] = [0.0]
    coords: list[tuple[int, int]] = [(lx0, ly0)]
    labs: list[np.ndarray] = [patch_lab[ly0, lx0]]

    prev_x, prev_y = lx0, ly0
    hit_barrier = False
    n_steps = min(math.floor(max_dist / _RAY_STEP), _MAX_NORMAL_STEPS)

    for i in range(1, n_steps + 1):
        s = i * _RAY_STEP
        qx = math.floor(lx0 + dx * s + 0.5)
        qy = math.floor(ly0 + dy * s + 0.5)
        if qx < 0 or qx >= pw or qy < 0 or qy >= ph:
            hit_barrier = True
            break
        if not bool(patch_valid[qy, qx]):
            hit_barrier = True
            break
        if (
            qx != prev_x
            and qy != prev_y
            and not (bool(patch_valid[prev_y, qx]) or bool(patch_valid[qy, prev_x]))
        ):
            hit_barrier = True
            break
        prev_x, prev_y = qx, qy
        dists.append(s)
        coords.append((qx, qy))
        labs.append(patch_lab[qy, qx])

    return dists, coords, labs, hit_barrier


def _analyze_flank(
    dists: list[float],
    coords: list[tuple[int, int]],
    labs: list[np.ndarray],
    hit_barrier: bool,
    seed_lab: np.ndarray,
    seed_c: float,
    flank_window: float,
) -> dict[str, Any]:
    """Extract stroke half-width and median colored base pigment along one normal ray."""
    n = len(labs)
    reach = dists[-1] if n > 0 else 0.0
    if n < 2:
        return {"found": False, "hit_barrier": hit_barrier, "reach": reach}

    des: list[float] = [0.0] * n
    chromas: list[float] = [0.0] * n
    pigment_idx = -1

    for i in range(n):
        diff = labs[i] - seed_lab
        de = float(math.sqrt(float(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])))
        chroma = math.hypot(float(labs[i][1]), float(labs[i][2]))
        des[i] = de
        chromas[i] = chroma
        if (
            pigment_idx < 0
            and i >= 1
            and de >= _MIN_FLANK_DE
            and chroma >= _MIN_FLANK_CHROMA
            and chroma >= seed_c + _MIN_CHROMA_GAIN
        ):
            pigment_idx = i

    if pigment_idx < 0:
        return {"found": False, "hit_barrier": hit_barrier, "reach": reach}

    s_start = dists[pigment_idx]
    s_end = s_start + flank_window
    seen_coords: set[tuple[int, int]] = set()
    unique_labs: list[np.ndarray] = []

    for j in range(pigment_idx, n):
        if dists[j] > s_end:
            break
        if des[j] < 12.0 and chromas[j] < seed_c + 4.0:
            break
        coord = coords[j]
        if coord not in seen_coords:
            seen_coords.add(coord)
            unique_labs.append(labs[j])

    if len(unique_labs) < _MIN_FLANK_UNIQUE_PX:
        return {"found": False, "hit_barrier": hit_barrier, "reach": reach}

    # Skip the leading transition pixel when enough flank pixels exist to avoid AA dilution.
    sample_labs = unique_labs[1:] if len(unique_labs) >= 3 else unique_labs
    flank_lab = np.median(np.stack(sample_labs, axis=0), axis=0).astype(np.float32)

    flank_diff = flank_lab - seed_lab
    flank_de = float(
        math.sqrt(
            float(
                flank_diff[0] * flank_diff[0] + flank_diff[1] * flank_diff[1] + flank_diff[2] * flank_diff[2]
            )
        )
    )
    flank_c = math.hypot(float(flank_lab[1]), float(flank_lab[2]))
    seed_l = float(seed_lab[0])
    flank_l = float(flank_lab[0])

    if (
        flank_de < _MIN_FLANK_DE
        or flank_c < _MIN_FLANK_CHROMA
        or flank_c < seed_c + _MIN_CHROMA_GAIN
        or seed_l < flank_l - _MAX_FLANK_L_EXCESS
    ):
        return {"found": False, "hit_barrier": hit_barrier, "reach": reach}

    # Sub-pixel FWHM half-width from seed to half of the flank contrast.
    half_de = 0.5 * flank_de
    half_width = dists[pigment_idx]
    for i in range(1, pigment_idx + 1):
        if des[i] >= half_de:
            de_prev = des[i - 1]
            de_curr = des[i]
            if de_curr > de_prev + 1e-6:
                frac = _clamp((half_de - de_prev) / (de_curr - de_prev), 0.0, 1.0)
                half_width = dists[i - 1] + frac * (dists[i] - dists[i - 1])
            else:
                half_width = dists[i]
            break

    return {
        "found": True,
        "hit_barrier": hit_barrier,
        "reach": reach,
        "flank_lab": flank_lab,
        "flank_de": flank_de,
        "flank_c": flank_c,
        "half_width": half_width,
        "unique_px": len(unique_labs),
    }


def _trace_tangent_half(
    patch_valid: np.ndarray,
    patch_lab: np.ndarray,
    lx0: int,
    ly0: int,
    tx: float,
    ty: float,
    nx: float,
    ny: float,
    seed_lab: np.ndarray,
    base_lab: np.ndarray,
    base_c: float,
    max_dist: float,
    pen_width: float,
) -> float:
    """Trace bright glint continuation along one tangent half-direction without crossing barriers."""
    cx, cy = lx0, ly0
    max_proj = 0.0
    max_steps = min(math.ceil(max_dist), _MAX_TANGENT_STEPS)
    lat_offsets = (0.0, 0.75, -0.75, 1.25, -1.25)

    for step in range(1, max_steps + 1):
        max_lat_drift = max(1.5, 0.45 * pen_width) + 0.18 * step
        best: tuple[float, float, int, int, float] | None = None

        for lat in lat_offsets:
            qx = math.floor(cx + tx + lat * nx + 0.5)
            qy = math.floor(cy + ty + lat * ny + 0.5)
            step_proj = (qx - cx) * tx + (qy - cy) * ty
            if step_proj <= 0.2:
                continue
            total_lat = abs((qx - lx0) * nx + (qy - ly0) * ny)
            if total_lat > max_lat_drift:
                continue
            proj = (qx - lx0) * tx + (qy - ly0) * ty
            if proj > max_dist + 0.5:
                continue
            if not _segment_valid(patch_valid, cx, cy, qx, qy):
                continue

            lab = patch_lab[qy, qx]
            ds_vec = lab - seed_lab
            db_vec = lab - base_lab
            d_seed = float(
                math.sqrt(float(ds_vec[0] * ds_vec[0] + ds_vec[1] * ds_vec[1] + ds_vec[2] * ds_vec[2]))
            )
            d_base = float(
                math.sqrt(float(db_vec[0] * db_vec[0] + db_vec[1] * db_vec[1] + db_vec[2] * db_vec[2]))
            )
            c_val = math.hypot(float(lab[1]), float(lab[2]))
            is_glint_px = (d_seed < 0.65 * d_base and d_seed < 26.0) or (
                float(lab[0]) >= 76.0 and c_val <= max(20.0, 0.5 * base_c) and d_seed < d_base
            )
            if not is_glint_px:
                continue

            cand = (d_seed, abs(lat), qx, qy, proj)
            if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                best = cand

        if best is None:
            break
        cx, cy, max_proj = best[2], best[3], best[4]

    return max_proj


def inspect_glint(
    rgb: np.ndarray,
    owner: np.ndarray,
    ink: np.ndarray,
    point: tuple[int, int],
    pen_width: float,
) -> dict[str, Any]:
    """Inspect whether a near-white point sits on a thin elongated glint flanked by matching pigment.

    Read-only local witness: never modifies input arrays or crosses ink, owner, or image boundaries.
    """
    if (
        not isinstance(rgb, np.ndarray)
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.shape[0] <= 0
        or rgb.shape[1] <= 0
        or rgb.dtype != np.uint8
    ):
        return _make_result(False, 0.0, "invalid_rgb", {"detail": "rgb must be HxWx3 uint8"})

    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    if (
        not isinstance(owner, np.ndarray)
        or owner.ndim != 2
        or owner.shape != (h, w)
        or owner.dtype != np.bool_
    ):
        return _make_result(False, 0.0, "invalid_owner", {"detail": "owner must be HxW bool"})

    if not isinstance(ink, np.ndarray) or ink.ndim != 2 or ink.shape != (h, w) or ink.dtype != np.bool_:
        return _make_result(False, 0.0, "invalid_ink", {"detail": "ink must be HxW bool"})

    parsed_pt = _parse_point(point)
    if parsed_pt is None:
        return _make_result(False, 0.0, "invalid_point", {"detail": "point must be (int, int)"})
    x, y = parsed_pt

    if x < 0 or x >= w or y < 0 or y >= h:
        return _make_result(
            False,
            0.0,
            "point_out_of_bounds",
            {"point": [x, y], "shape": [h, w]},
        )

    pw = _parse_pen_width(pen_width)
    if pw is None:
        return _make_result(
            False,
            0.0,
            "invalid_pen_width",
            {"detail": "pen_width must be a finite positive float"},
        )

    if not bool(owner[y, x]):
        return _make_result(False, 0.0, "outside_owner", {"point": [x, y]})

    if bool(ink[y, x]):
        return _make_result(False, 0.0, "on_ink", {"point": [x, y]})

    max_stroke_width = max(3.0 * pw + 1.5, 4.0)
    max_half_width = max(2.2 * pw + 1.5, 3.0)
    flank_window = max(2.5 * pw, 4.0)
    diag = float(math.hypot(h, w))
    normal_reach = min(max_half_width + flank_window + 2.0, diag, _MAX_NORMAL_STEPS * _RAY_STEP)
    tangent_reach = min(max(6.0 * pw, 12.0), diag, float(_MAX_TANGENT_STEPS))
    min_tangent_len = max(2.0 * pw, 3.0)

    roi_r = math.ceil(max(normal_reach, tangent_reach)) + 3
    x_min = max(0, x - roi_r)
    x_max = min(w, x + roi_r + 1)
    y_min = max(0, y - roi_r)
    y_max = min(h, y + roi_r + 1)

    patch_rgb = np.array(rgb[y_min:y_max, x_min:x_max], dtype=np.float32, copy=True)
    patch_rgb /= np.float32(255.0)
    patch_lab = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2LAB)
    patch_valid = owner[y_min:y_max, x_min:x_max] & (~ink[y_min:y_max, x_min:x_max])

    lx0 = x - x_min
    ly0 = y - y_min
    seed_lab = patch_lab[ly0, lx0]
    seed_l = float(seed_lab[0])
    seed_c = math.hypot(float(seed_lab[1]), float(seed_lab[2]))

    if seed_l < _SEED_MIN_L or seed_c > _SEED_MAX_CHROMA:
        return _make_result(
            False,
            0.0,
            "not_near_white",
            {"point": [x, y], "seed_l": _r4(seed_l), "seed_chroma": _r4(seed_c)},
        )

    ray_angles = [r * (math.pi / _NUM_ORIENTATIONS) for r in range(_NUM_RAYS)]
    ray_dirs = [(math.cos(a), math.sin(a)) for a in ray_angles]
    ray_flanks: list[dict[str, Any]] = []

    for dx, dy in ray_dirs:
        dists, coords, labs, hit_barrier = _trace_normal_ray(
            patch_valid, patch_lab, lx0, ly0, dx, dy, normal_reach
        )
        ray_flanks.append(_analyze_flank(dists, coords, labs, hit_barrier, seed_lab, seed_c, flank_window))

    best_pass: tuple[float, dict[str, Any]] | None = None
    has_weak_tangent = False
    has_too_wide = False
    has_color_mismatch = False
    best_fail_evidence: dict[str, Any] = {}
    blocked_orientations = 0

    for k in range(_NUM_ORIENTATIONS):
        n_pos_idx = (k + _NUM_ORIENTATIONS // 2) % _NUM_RAYS
        n_neg_idx = (n_pos_idx + _NUM_ORIENTATIONS) % _NUM_RAYS
        f_pos = ray_flanks[n_pos_idx]
        f_neg = ray_flanks[n_neg_idx]

        if not (f_pos["found"] and f_neg["found"]):
            pos_blocked = (not f_pos["found"]) and f_pos["hit_barrier"]
            neg_blocked = (not f_neg["found"]) and f_neg["hit_barrier"]
            if pos_blocked or neg_blocked:
                blocked_orientations += 1
            continue

        lab_pos = f_pos["flank_lab"]
        lab_neg = f_neg["flank_lab"]
        pdiff = lab_pos - lab_neg
        flank_pair_de = float(
            math.sqrt(float(pdiff[0] * pdiff[0] + pdiff[1] * pdiff[1] + pdiff[2] * pdiff[2]))
        )
        min_de = min(float(f_pos["flank_de"]), float(f_neg["flank_de"]))
        min_c = min(float(f_pos["flank_c"]), float(f_neg["flank_c"]))
        pair_ratio = flank_pair_de / max(min_de, 1e-6)
        hue_cos = (float(lab_pos[1]) * float(lab_neg[1]) + float(lab_pos[2]) * float(lab_neg[2])) / max(
            float(f_pos["flank_c"]) * float(f_neg["flank_c"]), 1e-6
        )

        if (
            flank_pair_de > _MAX_FLANK_PAIR_DE
            or pair_ratio > _MAX_FLANK_PAIR_RATIO
            or hue_cos < _MIN_FLANK_HUE_COS
        ):
            has_color_mismatch = True
            if not best_fail_evidence:
                best_fail_evidence = {
                    "flank_pair_de": _r4(flank_pair_de),
                    "flank_hue_cos": _r4(hue_cos),
                }
            continue

        w_pos = float(f_pos["half_width"])
        w_neg = float(f_neg["half_width"])
        stroke_width = w_pos + w_neg
        if stroke_width > max_stroke_width or max(w_pos, w_neg) > max_half_width:
            has_too_wide = True
            prev_w = best_fail_evidence.get("best_stroke_width")
            if prev_w is None or stroke_width < prev_w:
                best_fail_evidence["best_stroke_width"] = _r4(stroke_width)
            continue

        tx, ty = ray_dirs[k]
        nx, ny = ray_dirs[n_pos_idx]
        base_lab = 0.5 * (lab_pos + lab_neg)
        base_c = math.hypot(float(base_lab[1]), float(base_lab[2]))

        t_pos = _trace_tangent_half(
            patch_valid,
            patch_lab,
            lx0,
            ly0,
            tx,
            ty,
            nx,
            ny,
            seed_lab,
            base_lab,
            base_c,
            tangent_reach,
            pw,
        )
        t_neg = _trace_tangent_half(
            patch_valid,
            patch_lab,
            lx0,
            ly0,
            -tx,
            -ty,
            nx,
            ny,
            seed_lab,
            base_lab,
            base_c,
            tangent_reach,
            pw,
        )
        tangent_len = t_pos + t_neg + 1.0
        aspect = tangent_len / max(stroke_width, 1.0)

        if tangent_len < min_tangent_len or aspect < _MIN_ASPECT_RATIO:
            has_weak_tangent = True
            prev_t = best_fail_evidence.get("best_tangent_length", 0.0)
            if tangent_len > prev_t:
                best_fail_evidence["best_tangent_length"] = _r4(tangent_len)
                best_fail_evidence["best_aspect_ratio"] = _r4(aspect)
            continue

        white_score = 0.5 * _clamp((seed_l - _SEED_MIN_L) / 18.0, 0.0, 1.0) + 0.5 * _clamp(
            (_SEED_MAX_CHROMA - seed_c) / 16.0, 0.0, 1.0
        )
        contrast_score = 0.6 * _clamp((min_de - _MIN_FLANK_DE) / 32.0, 0.0, 1.0) + 0.4 * _clamp(
            (min_c - _MIN_FLANK_CHROMA) / 26.0, 0.0, 1.0
        )
        symmetry_score = 0.65 * _clamp((_MAX_FLANK_PAIR_RATIO - pair_ratio) / 0.45, 0.0, 1.0) + 0.35 * _clamp(
            (hue_cos - _MIN_FLANK_HUE_COS) / 0.45, 0.0, 1.0
        )
        morphology_score = 0.45 * _clamp(
            (max_stroke_width - stroke_width) / max(0.6 * max_stroke_width, 1.0), 0.0, 1.0
        ) + 0.55 * _clamp((aspect - _MIN_ASPECT_RATIO) / 2.4, 0.0, 1.0)

        confidence = 0.50 + 0.50 * (
            0.20 * white_score + 0.30 * contrast_score + 0.25 * symmetry_score + 0.25 * morphology_score
        )
        confidence = _clamp(confidence, 0.50, 1.0)

        evidence = {
            "point": [x, y],
            "tangent_deg": _r4(math.degrees(ray_angles[k])),
            "normal_deg": _r4(math.degrees(ray_angles[n_pos_idx]) % 180.0),
            "stroke_width": _r4(stroke_width),
            "tangent_length": _r4(tangent_len),
            "aspect_ratio": _r4(aspect),
            "seed_l": _r4(seed_l),
            "seed_chroma": _r4(seed_c),
            "flank_de_pos": _r4(float(f_pos["flank_de"])),
            "flank_de_neg": _r4(float(f_neg["flank_de"])),
            "flank_chroma_pos": _r4(float(f_pos["flank_c"])),
            "flank_chroma_neg": _r4(float(f_neg["flank_c"])),
            "flank_pair_de": _r4(flank_pair_de),
            "flank_hue_cos": _r4(hue_cos),
            "flank_pixels_pos": int(f_pos["unique_px"]),
            "flank_pixels_neg": int(f_neg["unique_px"]),
        }
        if best_pass is None or confidence > best_pass[0]:
            best_pass = (confidence, evidence)

    if best_pass is not None:
        return _make_result(True, best_pass[0], "glint_detected", best_pass[1])

    if has_weak_tangent:
        reason = "weak_tangent_continuity"
    elif has_too_wide:
        reason = "stroke_too_wide"
    elif has_color_mismatch:
        reason = "flank_color_mismatch"
    elif blocked_orientations == _NUM_ORIENTATIONS:
        reason = "barrier_blocked"
    else:
        reason = "no_colored_flanks"

    fail_evidence: dict[str, Any] = {
        "point": [x, y],
        "seed_l": _r4(seed_l),
        "seed_chroma": _r4(seed_c),
        "blocked_orientations": int(blocked_orientations),
        "orientations_tested": int(_NUM_ORIENTATIONS),
    }
    fail_evidence.update(best_fail_evidence)
    return _make_result(False, 0.0, reason, fail_evidence)


__all__ = ["inspect_glint"]
