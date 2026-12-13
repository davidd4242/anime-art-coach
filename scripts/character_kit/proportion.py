"""A monotone body cage and a local facial mesh, both in original coordinates."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from studio_grid import PART_NAMES

from .geometry import basis, fit_grid, remap


def ease(t):
    u = np.clip(t, 0, 1)
    return u * u * (3 - 2 * u)


def spans(row):
    return np.flatnonzero(np.diff(np.pad(np.int8(row), 1))).reshape(-1, 2)


def _slices(info, raw, labels, station, leg_mask):
    """Measure visible widths only. Touching, overlapping legs are marked."""
    joints = info["joints"]
    H = info["body_xywh"][3]
    out = []
    for side in ("left", "right"):
        xy = np.array([joints[side + "_" + key]["xy"] for key in ("hip", "knee", "ankle")])
        out.append(np.interp(station, xy[:, 1], xy[:, 0]))
    x0, x1 = sorted(out)
    mid = 0.5 * (x0 + x1)
    widths = []
    coverage = []
    gaps = []
    for y in range(max(0, round(station - 0.005 * H)), min(len(labels), round(station + 0.005 * H) + 1)):
        legs = [
            (l, r)
            for l, r in spans(leg_mask[y])
            if l < mid + 0.125 * H and r > mid - 0.125 * H and r - l > 0.017 * H
        ]
        # A clear alpha split gives the full leg width, including its ink
        # and any band which interrupted the skin classifier.
        clusters = [(l, r) for l, r in spans(raw[y, :, 3] > 130) if r - l > 0.017 * H and r - l < 0.116 * H]
        separate = [next(((l, r) for l, r in clusters if l <= x < r), None) for x in (x0, x1)]
        if None not in separate and separate[0] != separate[1]:
            legs = separate
        if len(legs) >= 2:
            a, b = sorted(legs, key=lambda d: abs((d[0] + d[1]) / 2 - mid))[:2]
            a, b = sorted((a, b))
            if a[1] <= mid + 0.016 * H and b[0] >= mid - 0.016 * H:
                coverage.append("separate")
                widths.append([(a[1] - a[0]) / H, (b[1] - b[0]) / H])
                gaps.append((b[0] - a[1]) / H)
                continue
        if len(legs) == 1 and legs[0][0] < x0 and legs[0][1] > x1:
            width = (legs[0][1] - legs[0][0]) * 0.5 / H
            widths.append([width, width])
            coverage.append("overlap_estimate")
    return {
        "y_px": round(float(station), 2),
        "widths": np.round(np.median(widths, 0), 5).tolist() if widths else None,
        "gap": round(float(np.median(gaps)), 5) if gaps else None,
        "reading": max(set(coverage), key=coverage.count) if coverage else "hidden",
    }


def body_measures(info, raw, labels):
    j = info["joints"]
    f = info["face"]
    if (
        not all(i + "_" + k in j for i in ("left", "right") for k in ("shoulder", "hip", "knee", "ankle"))
        or "points" not in f
    ):
        return {"state": "insufficient"}
    _l, top, _width, H = info["body_xywh"]
    px = {}
    wide = {}
    confidence = {}
    for name in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle"):
        if not all(side + "_" + name in j for side in ["left", "right"]):
            continue
        a, b = [j[side + "_" + name] for side in ["left", "right"]]
        x, y, _, v = (*a["xy"], *b["xy"])
        px[name] = (y + v) / 2
        wide[name] = abs(x - b["xy"][0]) / H
        confidence[name] = [a["status"], b["status"]]
    px.update(eye=float(f["eye_mid"][1]), chin=float(f["points"][2][1]))
    px["waist"] = px["hip"] * 0.59 + px["shoulder"] * 0.41
    if any(
        k == "uncertain" for c in ["shoulder", "hip", "knee", "ankle"] for k in confidence[c]
    ) or not np.all(
        np.diff(
            [top, *[px[k] for k in ["eye", "chin", "shoulder", "waist", "hip", "knee", "ankle"]], top + H]
        )
        > 0.012 * H
    ):
        return {"state": "uncertain", "levels_px": px, "joint_states": confidence}
    leg = np.isin(labels, [i for i, name in enumerate(PART_NAMES) if name == "leg"])
    hip, knee, ankle = [px[k] for k in ("hip", "knee", "ankle")]
    hipx = np.mean([j[s + "_hip"]["xy"][0] for s in ("left", "right")])
    x = max(0, int(hipx - 0.105 * H))
    r = int(hipx + 0.105 * H)
    visible = leg[:, x:r].sum(1) > 0.040 * H
    length = max(3, round(0.008 * H))
    solid = np.flatnonzero(np.convolve(visible.astype(float), np.ones(length), "valid") >= 0.75 * length)
    usable = solid[(solid > hip) & (solid < knee - 0.02 * H)]
    hem = float(usable[0]) if len(usable) else hip + 0.6 * (knee - hip)
    # A clear gap between legs locates the central hem, even when a
    # choker-like strap or overskirt occludes one thigh.
    center = int(hipx)
    opening = (raw[:, max(0, center - 3) : center + 4, 3] < 50).all(1)
    clear = np.flatnonzero(np.convolve(opening.astype(float), np.ones(length), "valid") == length)
    marks = clear[(clear > hip + 0.025 * H) & (clear < knee - 0.02 * H)]
    if len(marks) and abs(marks[0] - hem) < 0.065 * H:
        hem = float(marks[0])
    px["hem"] = hem
    heights = {key: round(float((y - top) / H), 6) for key, y in px.items()}
    scans = {}
    for k, pos in [("upper_thigh", 0.15), ("mid_thigh", 0.52), ("lower_thigh", 0.85), ("knee", 1.0)]:
        scans[k] = _slices(info, raw, labels, hem + (knee - hem) * pos, leg)
    for k, pos in [("upper_calf", 0.17), ("calf", 0.38), ("lower_calf", 0.65), ("ankle", 0.91)]:
        scans[k] = _slices(info, raw, labels, knee + (ankle - knee) * pos, leg)
    return {
        "state": "measured",
        "levels": heights,
        "widths": wide,
        "joint_states": confidence,
        "sections": scans,
        "visible_thigh": round((knee - hem) / H, 5),
        "hip_to_knee": round((knee - hip) / H, 5),
        "knee_to_ankle": round((ankle - knee) / H, 5),
        "waist_method": "shoulder-hip interpolation, adjusted by garment anchors in guide",
        "hem_method": "projected leg coverage and middle alpha gap" if len(usable) else "inferred",
    }


def _ratio(reference, current, low, high):
    return float(np.clip(reference / max(1e-6, current), low, high))


def _face_map(info, reference, weight, shape):
    """Move individual landmarks into the reference face frame before the full-body warp."""
    f, s = info["face"], reference["face"]
    p = np.float64(f["points"])
    q = np.float64(s["points"])
    width = f["face_width"]
    center = np.array(f["eye_mid"])
    B = basis(f)
    C = basis(s)
    local = (p[:, :2] - center) @ B.T / width
    target = (q[:, :2] - s["eye_mid"]) @ C.T / s["face_width"]
    delta = target - local
    # Remove much of the reference perspective but retain slant, spacing,
    # inner-to-outer eyelid taper and the three distinct eyebrow controls.
    for pair in [
        (0, 4),
        (1, 3),
        (5, 10),
        (6, 9),
        (7, 8),
        (11, 19),
        (12, 18),
        (13, 17),
        (14, 22),
        (15, 21),
        (16, 20),
    ]:
        a, b = pair
        sym = (delta[a] + delta[b] * [-1, 1]) / 2
        delta[a] = 0.38 * delta[a] + 0.62 * sym
        delta[b] = 0.38 * delta[b] + 0.62 * sym * [-1, 1]
    delta[23:, 0] -= np.mean(delta[23:, 0]) * 0.6
    delta[:5] *= 0.65
    delta[5:11, 0] *= 0.64
    delta = np.clip(delta, -0.115, 0.115)
    desired = local + delta * weight
    controls = []
    for i, point in enumerate(p):
        if min(point[2], q[i, 2]) < 0.22 or i == 27:
            continue
        if i >= 24 and any(np.linalg.norm(point[:2] - c[1]) < 0.02 * width for c in controls):
            continue
        controls.append((str(i), point[:2], center + desired[i] @ B * width))
    # Independent pupil centers and radii keep the two pupils concentric
    # with their respective iris, without borrowing the other person's hue.
    for side, (i, j) in enumerate(zip(f["eyes"], s["eyes"])):
        eye = i["study"]
        ref = j["study"]
        if "iris" not in eye or "iris" not in ref:
            continue
        sx, sy, rx, ry = eye["iris"]
        x, y, _, _ = i["box"]
        a, b, rw, rh = ref["iris"]
        u, v, _, _ = j["box"]
        origin = np.array([x + sx, y + sy])
        ref_center = np.array([u + a, v + b])
        ix = np.arange(11 + 6 * side, 17 + 6 * side)
        reference_offset = (ref_center - q[ix, :2].mean(0)) @ C.T / s["face_width"]
        offset = (origin - p[ix, :2].mean(0)) @ B.T / width
        change = np.clip(reference_offset - offset, -0.012, 0.012) * weight
        dest = center + (desired[ix].mean(0) + offset + change) @ B * width
        kx = _ratio(rw / s["face_width"], rx / width, 0.68, 1.18)
        ky = _ratio(rh / s["face_width"], ry / width, 0.66, 1.18)
        for key, vec in [
            ("center", [0, 0]),
            ("inner", [-0.72 * rx, 0]),
            ("outer", [0.72 * rx, 0]),
            ("base", [0, 0.52 * ry]),
        ]:
            a = origin + vec @ B
            b = dest + (np.asarray(vec) * (1 + (np.array([kx, ky]) - 1) * weight)) @ B
            if not any(
                np.linalg.norm(a - c[1]) < 0.018 * width or np.linalg.norm(b - c[2]) < 0.014 * width
                for c in controls
            ):
                controls.append((f"iris{side}_{key}", a, b))
    for t in np.arange(20) * np.pi / 10:
        a = center + width * np.array([0.78 * np.cos(t), 0.68 * np.sin(t)])
        controls.append(("boundary", a, a))
    src = np.array([t[1] for t in controls])
    dest = np.array([t[2] for t in controls])
    h, w = shape
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    l, t = np.maximum(0, np.floor(center - width * 0.85).astype(int))
    r, b = np.minimum([w, h], np.ceil(center + width * 0.85).astype(int))
    a = src - [l, t]
    d = dest - src
    for factor in [1, 0.92, 0.8, 0.68, 0.54, 0.35]:
        mx, my = fit_grid((r - l, b - t), a, a + d * factor, smoothing=0.00019)
        ox, oy = x[t:b, l:r], y[t:b, l:r]
        weightmap = 1 - ease((np.hypot(ox - center[0], oy - center[1]) / width - 0.54) / 0.23)
        fx = ox + weightmap * (mx + l - ox)
        fy = oy + weightmap * (my + t - oy)
        xy, xx = np.gradient(fx)
        yy, yx = np.gradient(fy)
        if (xx * yy - xy * yx).min() > 0.12:
            x[t:b, l:r] = fx
            y[t:b, l:r] = fy
            return (
                (x, y),
                [
                    {"key": k, "source": src[i].round(3), "guide_local": (src[i] + factor * d[i]).round(3)}
                    for i, (k, _, _) in enumerate(controls)
                    if k != "boundary"
                ],
                factor,
            )
    raise ValueError("The face mesh would fold. Reduce the transfer strength.")


def _leg_controls(A, B):
    sections = []
    for key in (
        "upper_thigh",
        "mid_thigh",
        "lower_thigh",
        "knee",
        "upper_calf",
        "calf",
        "lower_calf",
        "ankle",
    ):
        cur = A["sections"][key]
        ref = B["sections"][key]
        if not cur["widths"] or cur["reading"] != "separate":
            continue
        width = np.mean(cur["widths"])
        target = np.mean(ref["widths"]) if ref["widths"] else width * 0.94
        factor = _ratio(target, width, 0.82, 1.13)
        gap = cur["gap"]
        target_gap = ref["gap"] if ref["gap"] is not None else gap * 0.66
        # A crossed leg pair in the reference must not collapse two
        # separate legs in the character into one connected surface.
        gap_ratio = _ratio(target_gap, gap, 0.58, 1.18)
        sections.append([cur["y_px"], width, gap, factor, gap_ratio])
    return sections


def _landmarks(info, style, strength):
    A, B = info["body"], style["body"]
    H, _h = info["body_xywh"][3], style["body_xywh"][3]
    levels = dict(A["levels"])
    ref = B["levels"]
    target = {
        k: levels[k] + strength * (ref[k] - levels[k])
        for k in ("eye", "chin", "shoulder", "waist", "hip", "knee", "ankle")
    }
    # Preserve the original skirt pattern and enough room for all of its
    # layers. Measure the hem independently from the projected hip.
    cover = (levels["hem"] - levels["hip"]) / (levels["knee"] - levels["hip"])
    reference = (ref["hem"] - ref["hip"]) / (ref["knee"] - ref["hip"])
    target_cover = cover + strength * (np.clip(reference, max(0.39, cover * 0.66), 0.82) - cover)
    target["hem"] = target["hip"] + (target["knee"] - target["hip"]) * target_cover
    ordered = ["top", "eye", "chin", "shoulder", "waist", "hip", "hem", "knee", "ankle", "sole"]
    target.update(top=0.0, sole=1.0)
    levels.update(top=0.0, sole=1.0)
    # Stabilise coincident hem and hip estimates.
    if min(levels["hem"] - levels["hip"], target["hem"] - target["hip"]) < 0.02:
        ordered.remove("hem")
    if np.min(np.diff([target[k] for k in ordered])) < 0.005:
        raise ValueError("Non-monotone height map")
    p = info["body_xywh"][1]
    source = p + H * np.array([levels[k] for k in ordered])
    dest = p + H * np.array([target[k] for k in ordered])
    return levels, target, source, dest, ordered


def _widths(info, ref, levels, keys, source, strength):
    A = info["body"]
    B = ref["body"]
    head = _ratio(ref["body_ratios"]["face_width"], info["body_ratios"]["face_width"], 0.75, 1.25)
    shoulder = _ratio(B["widths"]["shoulder"], A["widths"]["shoulder"], 0.76, 1.18)
    hip = _ratio(B["widths"]["hip"], A["widths"]["hip"], 0.81, 1.15)
    ratios = {
        "top": head,
        "eye": head,
        "chin": head,
        "shoulder": shoulder,
        "waist": (shoulder + hip) * 0.5,
        "hip": hip,
        "hem": hip,
        "knee": 1.0,
        "ankle": 1.0,
        "sole": 1.0,
    }
    values = [1 + strength * (ratios[k] - 1) for k in keys]
    return PchipInterpolator(source, values), dict(zip(keys, values, strict=True))


def _leg_map(content, style, source_y, dx, width, weight):
    H = content["body_xywh"][3]
    sections = _leg_controls(content["body"], style["body"])
    hem = content["body_xywh"][1] + H * content["body"]["levels"]["hem"]
    # Blend measured sections rather than resizing the thigh as a rectangle.
    if len(sections) < 4:
        return dx / width, sections
    p, w, g, ratio, k = np.array(sections).T
    if len(p) > 1:
        # The far side of a foreshortened thigh may be mostly hidden.
        # Restrict isolated, inconsistent estimates before interpolating.
        for i in range(len(sections)):
            window = slice(max(i - 1, 0), min(i + 2, len(sections)))
            ratio[i] = np.median(ratio[window])
            k[i] = np.median(k[window])
    ankle = content["body_xywh"][1] + H * content["body"]["levels"]["ankle"]
    if p[-1] < ankle:
        p = np.r_[p, ankle + 0.045 * H]
        w = np.r_[w, w[-1]]
        g = np.r_[g, g[-1]]
        ratio = np.r_[ratio, 0.96]
        k = np.r_[k, 0.83]

    def f(a):
        return PchipInterpolator(p, a)(np.clip(source_y, p[0], p[-1]))

    a, b = f(g) * H * 0.5, f(w) * H
    sx, sg = 1 + weight * (f(ratio) - 1), 1 + weight * (f(k) - 1)
    distance = abs(dx)
    mid_gap = a * sg
    across = np.minimum(distance, mid_gap) / sg + np.maximum(0, distance - mid_gap) / sx
    # Relax back to the width of the outer drapery outside the limb.
    fade = ease((distance - (mid_gap + b * sx)) / (0.092 * H))
    low = across * (1 - fade) + distance / width * fade
    onset = ease((source_y - (hem - 0.042 * H)) / (0.067 * H))
    return dx / width * (1 - onset) + np.sign(dx) * low * onset, sections


def full_map(info, style, strength=1.0, stations=None):
    if not 0 <= strength <= 1.18:
        raise ValueError("Guide strength must be between 0 and 1.18")
    w, h = info["analysis_size"]
    if any(entry.get("body", {}).get("state") != "measured" for entry in (info, style)):
        raise ValueError("Body proportions require resolved upright keypoints")
    levels, target, sy, dy, keys = _landmarks(info, style, strength)
    width, scale = _widths(info, style, levels, keys, sy, strength)
    if stations:
        keys = [item["key"] for item in stations]
        if len(set(keys)) != len(keys) or not {
            "shoulder",
            "hip",
            "eye",
            "chin",
            "hem",
            "knee",
            "ankle",
        }.issubset(keys):
            raise ValueError("Incomplete or duplicate character stations")
        sy = np.array([item["source"] for item in stations], float)
        dy = sy + strength * (np.array([item["guide"] for item in stations], float) - sy)
        scales = 1 + strength * (np.array([item["width"] for item in stations], float) - 1)
        if (
            not np.isfinite(sy + dy + scales).all()
            or np.min(np.diff(sy)) < 1
            or np.min(np.diff(dy)) < 1
            or min(scales) < 0.52
            or max(scales) > 1.6
            or min(sy[0], dy[0]) < 0
            or max(sy[-1], dy[-1]) > h
        ):
            raise ValueError("Invalid body stations")
        width = PchipInterpolator(sy, scales)
        scale = dict(zip(keys, scales, strict=True))
        target = {key: float((pos - dy[0]) / (dy[-1] - dy[0])) for key, pos in zip(keys, dy, strict=True)}
    y, x = np.indices((h, w), dtype=np.float32)
    src_y = PchipInterpolator(dy, sy)(np.arange(h, dtype=float).clip(dy[0], dy[-1]))
    src_y = np.where(np.arange(h) < dy[0], np.arange(h), np.where(np.arange(h) > dy[-1], np.arange(h), src_y))
    syy = src_y[:, None]
    mid = np.mean([v["xy"][0] for k, v in info["joints"].items() if k.endswith("_hip")])
    dx = x - mid
    normal_width = width(np.clip(syy, sy[0], sy[-1]))
    xx, sections = _leg_map(info, style, syy, dx, normal_width, strength)
    # Shoulders follow skeletal width. Loose sleeves retain the projected
    # length of each arm; do not copy a bent reference wrist onto a straight one.
    limb_factors = {}
    source_x = mid + xx
    source_y = np.broadcast_to(syy, (h, w)).copy()
    H = info["body_xywh"][3]
    for side in ["left", "right"]:
        joints = info["joints"]
        p = joints[side + "_shoulder"]
        prev = np.float64(p["xy"])
        dst = np.array([mid + (prev[0] - mid) * scale["shoulder"], PchipInterpolator(sy, dy)(prev[1])])
        controls = []
        for j, key in [("elbow", "upper_arm"), ("wrist", "forearm")]:
            point = joints.get(side + "_" + j)
            segment = side + "_" + key
            if not point or point["status"] == "uncertain" or segment not in style["body_ratios"]:
                break
            end = np.float64(point["xy"])
            length = _ratio(style["body_ratios"][segment], info["body_ratios"][segment], 0.8, 1.23)
            confidence = 0.68 if not info["both_endpoints_projected"][segment] else 1.0
            delta = end - prev
            dest = dst + delta * (1 + strength * confidence * (length - 1))
            expected = np.array([mid + (end[0] - mid) * width(end[1]), PchipInterpolator(sy, dy)(end[1])])
            controls.append((dest, (expected - dest).clip(-0.03 * H, 0.03 * H)))
            limb_factors[segment] = {
                "factor": length,
                "confidence": confidence,
                "end": dest.round(3).tolist(),
            }
            prev, dst = end, dest
        for dest, adjust in controls:
            radius = 0.104 * H
            distance = np.hypot(x - dest[0], y - dest[1])
            influence = np.exp(-2.3 * (distance / radius) ** 2)
            source_x += influence * adjust[0]
            source_y += influence * adjust[1]
    center = np.array(info["face"]["eye_mid"])
    radius = info["face"]["face_width"]
    ax, ay = source_x - center[0], source_y - center[1]
    roll = np.clip(style["face"]["angle"] - info["face"]["angle"], -0.16, 0.16) * strength
    angle = -roll * (1 - ease((np.hypot(ax, ay) / radius - 0.53) / 0.57))
    base_x = center[0] + np.cos(angle) * ax - np.sin(angle) * ay
    base_y = center[1] + np.sin(angle) * ax + np.cos(angle) * ay
    gx = np.float32(base_x)
    gy = np.float32(base_y)
    # Compose the local feature displacement with the full-body cage.
    if all(
        a["face"]["state"] == "measured" and not any(e["closed_or_narrow"] for e in a["face"]["eyes"])
        for a in (info, style)
    ):
        (fx, fy), points, face_weight = _face_map(info, style, min(1.1, strength), (h, w))
        mx = gx + remap(fx - x, (gx, gy))
        my = gy + remap(fy - y, (gx, gy))
    else:
        mx, my = gx, gy
        points = []
        face_weight = 0
    xy, xx = np.gradient(mx)
    yy, yx = np.gradient(my)
    jac = xx * yy - xy * yx
    if not np.isfinite(jac).all() or jac.min() <= 0.045:
        raise ValueError("Proportion cage folded or collapsed")
    report = {
        "size": [w, h],
        "effect": "reference_cage",
        "strength": strength,
        "accepted_strength": strength,
        "min_jacobian": round(float(jac.min()), 5),
        "max_jacobian": round(float(jac.max()), 5),
        "levels": levels,
        "guide_levels": target,
        "width_multipliers": scale,
        "leg_sections": sections,
        "arms": limb_factors,
        "roll_change_degrees": float(np.degrees(roll)),
        "face_control_weight": face_weight,
        "points": points,
    }
    return report, (mx, my)


def rigid_details(grid, annotations):
    """Move beads and clasps with their carrier while retaining local aspect."""
    xx, yy = (p.copy() for p in grid)
    h, w = xx.shape
    records = []
    if not annotations or not annotations.get("rigid"):
        return grid, records
    factor = np.array([w, h]) / annotations["size"]
    for pin in annotations.get("rigid", []):
        centre = np.asarray(pin["center"]) * factor
        extent = np.asarray(pin["radii"]) * factor
        if (
            extent.shape != (2,)
            or not np.isfinite(extent).all()
            or min(extent) < 2
            or max(extent) > 0.28 * max(h, w)
        ):
            raise ValueError("Unsupported size of rigid detail")
        if not np.isfinite(centre).all() or not (1 < centre[0] < w - 1 and 1 < centre[1] < h - 1):
            raise ValueError("Rigid detail centre falls outside image")
        # Coarse nearest lookup then exact local search in the inverse grid.
        i, j = np.unravel_index(
            np.argmin((xx[::5, ::5] - centre[0]) ** 2 + (yy[::5, ::5] - centre[1]) ** 2), xx[::5, ::5].shape
        )
        l, t = max(0, 5 * j - 10), max(0, 5 * i - 10)
        tile = np.s_[t : 5 * i + 11, l : 5 * j + 11]
        row, col = np.unravel_index(
            np.argmin((xx[tile] - centre[0]) ** 2 + (yy[tile] - centre[1]) ** 2), xx[tile].shape
        )
        x, y = int(l + col), int(t + row)
        if not 2 <= x < w - 2 or not 2 <= y < h - 2:
            continue
        d = np.array([[(p[y, x + 2] - p[y, x - 2]) / 4, (p[y + 2, x] - p[y - 2, x]) / 4] for p in (xx, yy)])
        u, s, v = np.linalg.svd(d)
        rigid = (u @ v) * float(np.clip(np.sqrt(np.prod(s)), 0.89, 1.23))
        inv = np.linalg.inv(d)
        shift = inv @ (centre - [xx[y, x], yy[y, x]])
        if np.linalg.norm(shift) > 3:
            continue
        cx, cy = np.array([x, y]) + shift
        pad = int(np.ceil(3.6 * max(extent)))
        l, t = max(0, x - pad), max(0, y - pad)
        crop = np.s_[t : y + pad + 1, l : x + pad + 1]
        sy, sx = np.indices(xx[crop].shape, dtype=np.float32)
        sx += l - cx
        sy += t - cy
        a = rigid[0, 0] * sx + rigid[0, 1] * sy
        b = rigid[1, 0] * sx + rigid[1, 1] * sy
        radius = np.hypot(a / extent[0], b / extent[1])
        weight = 1 - ease((radius - 0.8) / 1.8)
        for amount in (1.0, 0.8, 0.55, 0.25):
            mx = xx[crop] + amount * weight * (centre[0] + a - xx[crop])
            my = yy[crop] + amount * weight * (centre[1] + b - yy[crop])
            mxy, mxx = np.gradient(mx)
            myy, myx = np.gradient(my)
            if (mxx * myy - mxy * myx).min() > 0.09:
                xx[crop] = mx
                yy[crop] = my
                records.append(
                    {
                        "key": pin["key"],
                        "source": centre.round(3),
                        "guide": [float(cx), float(cy)],
                        "amount": amount,
                        "original_anisotropy": round(float(s[0] / max(s[1], 1e-9)), 3),
                    }
                )
                break
    return (xx, yy), records
