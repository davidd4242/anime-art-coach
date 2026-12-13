"""Plan pigment on existing contours. No coordinates or reference images enter this module."""

from __future__ import annotations

import numpy as np
from arm_pose import shoulder_frame
from fold_study import _unit, relation
from form_color import _normals, _sample
from scipy.ndimage import gaussian_filter1d


def _point(v):
    return np.rint(v).astype(int).tolist()


def cloth_supports(edges, pins, ids, pose, grid):
    """Use observed narrowing, the supported forearm and the directions of rolled hems."""
    frame = shoulder_frame(pose["joints"])
    if not frame:
        return
    _, span = frame
    for key, anchor in list(pins.items()):
        if anchor["origin"] != "silhouette":
            continue
        part = anchor["part_id"]
        near, far = np.array([anchor["at"], anchor["towards"]], float)
        length = np.linalg.norm(far - near)
        axis = _unit(far - near)
        # A covered hand may suggest the direction. Move the support only to a
        # point observed in this piece, well inside its proximal cross section.
        joints = [
            (name, np.float64(p["xy"]))
            for name, p in pose["joints"].items()
            if name.endswith(("wrist", "elbow")) and p["status"] in ("projected", "inferred")
        ]
        if joints:
            name, joint = min(joints, key=lambda p: np.linalg.norm(p[1] - near))
            if np.linalg.norm(joint - near) < 0.49 * length and (joint - near) @ axis < 0:
                line = np.linspace(near, joint, 40)
                count = np.cumprod(_sample(ids, line) == part).sum()
                if count >= 10:
                    near = line[int(0.82 * (count - 1))]
                    anchor.update(at=_point(near), joint=name, joint_status=pose["joints"][name]["status"])
                    axis = _unit(far - near)
                    length = np.linalg.norm(far - near)
                    anchor["reach"] = round(min(length * 1.37, max(ids.shape)), 2)
        perp = np.array([-axis[1], axis[0]])
        for edge in edges:
            if edge["part_id"] != part:
                continue
            a, b = np.array([edge["start"], edge["end"]], float)
            middle = (a + b) / 2
            progress = float((middle - near) @ axis / length)
            transverse = abs(float(_unit(b - a) @ perp))
            rel = relation(a, b, {key: anchor}, max(ids.shape))
            edge.update(rel)
            if not (
                0.61 < progress < 1.53
                and transverse > 0.78
                and 10 < abs(edge["signed_bank_gap"]) < 76
                and edge["agreement_banks"] > 0.81
            ):
                continue
            if np.linalg.norm(middle - far) > 0.70 * length:
                continue
            normal_facing = 1 if perp @ (b - a) > 0 else -1
            # Require transverse support from the sleeve silhouette, not just
            # from the edge that will be painted.
            tip = _point(middle + normal_facing * perp * min(0.18 * span, edge["length_px"] * 0.48))
            if not (0 <= tip[0] < grid.width and 0 <= tip[1] < grid.height):
                continue
            name = "lip" + str(edge["id"])
            pin = {
                "at": _point(middle),
                "towards": tip,
                "origin": "edge",
                "role": "overlap",
                "part_id": part,
                "parent": key,
                "reach": float(round(0.4 * span, 2)),
            }
            pins[name] = pin
            edge.update(relation(a, b, {name: pin}, max(ids.shape)))
            edge["distal_fraction"] = round(progress, 3)
    # A white gathered hem is supported by the garment edge immediately
    # above it. A vertical fold should start at a real contact with that seam.
    for edge in edges:
        if edge["part"] != "frill":
            continue
        a, b = sorted((edge["start"], edge["end"]), key=lambda p: p[1])
        if abs(b[0] - a[0]) > 0.53 * (b[1] - a[1]):
            continue
        x, y = a
        seq = ids[max(0, y - int(0.24 * span)) : y + 1, x][::-1]
        i = np.flatnonzero(seq != edge["part_id"])
        if not len(i) or not seq[i[0]] or i[0] < 1:
            continue
        at = [x, y - int(i[0]) + 1]
        name = "hem" + str(edge["id"])
        pin = {
            "at": at,
            "towards": [x, b[1]],
            "role": "hang",
            "part_id": edge["part_id"],
            "origin": "edge",
            "reach": float(round(span * 0.35, 2)),
        }
        pins[name] = pin
        edge.update(relation(a, b, {name: pin}, max(ids.shape)))


def _cloth_paths(edges, pins, short):
    """Link nearby aligned segments only on the same piece and same dark bank."""
    pending = []
    for row in edges:
        kind = row["kind"]
        support = pins.get(row.get("support"))
        if (
            kind == "unknown"
            or not support
            or "towards" not in support
            or row["part"] not in ("sleeve", "frill", "dress", "skirt", "top", "pants")
            or row["length_px"] < 0.018 * short
            or row["agreement_banks"] < 0.82
            or row["agreement"] < 0.50
            or not 5 < abs(row["signed_bank_gap"]) < 55
        ):
            continue
        if row["part"] not in ("sleeve", "frill") and (
            row["length_px"] < 0.042 * short or row["agreement"] < 0.68
        ):
            continue
        if support["origin"] == "silhouette" and row["axis_angle_deg"] > 37:
            continue
        q = np.float64([row["start"], row["end"]])
        normal = 1 if row["signed_bank_gap"] > 0 else -1
        if (q[1] - q[0]) @ np.subtract(support["towards"], support["at"]) < 0:
            q = q[::-1]
            normal = -normal
        pending.append((row, q, normal))
    used = set()
    for row, pts, side in pending:
        idx = row["id"]
        if idx in used:
            continue
        used.add(idx)
        links = [idx]
        mode = "contact" if row["kind"] in ("overlap", "compression") else "turn"
        if mode == "turn":
            for other, segment, sign in pending:
                if (
                    other["id"] in used
                    or other["support"] != row["support"]
                    or side != sign
                    or other["part_id"] != row["part_id"]
                ):
                    continue
                axis = _unit(pts[-1] - pts[0])
                if (axis @ _unit(segment[-1] - segment[0])) < 0.91:
                    continue
                for left, right in ((pts, segment), (segment, pts)):
                    gap = right[0] - left[-1]
                    if (
                        np.linalg.norm(gap) < short * 0.037
                        and -0.004 * short < gap @ axis
                        and abs(gap @ [-axis[1], axis[0]]) < 0.009 * short
                    ):
                        combined = np.vstack([left, right])
                        pts = combined[np.r_[True, np.linalg.norm(np.diff(combined, axis=0), axis=1) > 1]]
                        links.append(other["id"])
                        used.add(other["id"])
                        break
        # A pair of nearly coincident endpoints on neighbouring tangents
        # creates an artificial kink. Replace the gap by one shared knot.
        if len(pts) > 2:
            reduced = [pts[0]]
            for pt in pts[1:-1]:
                if np.linalg.norm(pt - reduced[-1]) < 0.013 * short:
                    reduced[-1] = (pt + reduced[-1]) * 0.5
                else:
                    reduced.append(pt)
            pts = np.array([*reduced, pts[-1]])
        length = np.linalg.norm(pts[-1] - pts[0])
        if length < (0.022 if mode == "contact" else 0.020) * short:
            continue
        amount = 0.72 if row["part"] == "sleeve" else 0.49
        width = min(
            length * (0.155 if mode == "contact" else 0.108), short * (0.010 if mode == "contact" else 0.019)
        )
        yield {
            "id": f"F{idx}",
            "mode": mode,
            "part": row["part"],
            "pin": row["support"],
            "points": np.int32(pts).tolist(),
            "width": max(3, round(width)),
            "side": side,
            "amount": amount,
            "edges": links,
        }


def _runs(valid):
    return np.flatnonzero(np.diff(np.pad(np.int8(valid), 1))).reshape(-1, 2)


def _profiles(row, rgb, locks, ink, depth, blocked):
    """Sample variable-width normal sections and retain uninterrupted runs."""
    axis = np.float64(row["axis"])
    normal = _normals(gaussian_filter1d(axis, 1, axis=0))
    centre = axis[:, None, :]
    width = row["median_width"]
    offsets = np.linspace(0.04, 1.04, 26) * width
    halves = []
    for sign in [-1, 1]:
        pts = centre + sign * normal[:, None, :] * offsets[None, :, None]
        allowed = _sample(locks, pts) == row["id"]
        radii = np.cumprod(allowed, axis=1).sum(1)
        halves.append(sign * np.maximum(0, radii - 0.5) * (offsets[1] - offsets[0]))
    a, b = halves
    # Bound the stroke at the first interruption.
    span = b - a
    steps = np.linspace(0.13, 0.87, 11)
    coord = a[:, None] + (b - a)[:, None] * steps
    probes = centre + normal[:, None, :] * coord[:, :, None]
    ok = (_sample(locks, probes) == row["id"]) & ~_sample(blocked, probes) & (_sample(ink, probes) < 0.08)
    z = _sample(depth, probes)
    ok &= np.abs(z - np.median(z, 1, keepdims=True)) < 0.038
    stable = np.r_[True, np.abs(np.diff(np.median(z, 1))) < 0.04]
    light = np.sum(_sample(rgb, probes) * np.array([0.299, 0.587, 0.114]), 2) * 255
    valid = (ok.mean(1) >= 0.82) & (span > 0.48 * width) & stable
    return probes, light, valid, span


def _strands(records, rgb, locks, ink, depth, blocked, short):
    for row in records:
        if (
            row.get("interlaced")
            or row["part"] != "hair"
            or len(row["axis"]) < 7
            or row["median_width"] < max(6, 0.008 * short)
        ):
            continue
        points, light, valid, widths = _profiles(row, rgb, locks, ink, depth, blocked)
        # Follow the peak itself. Several short, consistent samples are
        # better evidence than a long band that bridges a change of lighting.
        profile = gaussian_filter1d(light, 0.61, axis=1)
        peak = profile[:, 2:9].argmax(1) + 2
        crest = profile[np.arange(len(peak)), peak]
        prominence = crest - np.maximum(profile[:, 0], profile[:, -1])
        glint = valid & (prominence > 0.50) & (crest < 250)
        for start, stop in _runs(glint):
            if stop - start < 5:
                continue
            index = np.arange(start, stop)
            j = round(np.median(peak[index]))
            if np.mean(abs(peak[index] - j) > 1) > 0.30:
                continue
            path = points[index, j]
            length = np.linalg.norm(path[0] - path[-1])
            width = np.median(widths[index])
            strength = float(np.median(prominence[index]))
            if (
                length < max(1.00 * width, 0.025 * short)
                or strength < 1.10
                or length < 0.88 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
            ):
                continue
            yield (
                np.sqrt(length * width) * min(strength, 9.0),
                row,
                path,
                (1 if j >= 5 else -1),
                width * 0.225,
                "highlight",
                strength,
            )
        for first, last in _runs(valid):
            if last - first < 6:
                continue
            # Use a short window for changes in shading direction, e.g. an S curve.
            for k in range(first, last - 5, 18):
                end = min(last, k + 21)
                band = slice(k, end)
                paths = points[band]
                width = float(np.median(widths[band]))
                lum = light[band]
                axis = paths[:, 5]
                length = float(np.linalg.norm(axis[-1] - axis[0]))
                if (
                    length < max(0.036 * short, 1.38 * width)
                    or length < 0.83 * np.linalg.norm(np.diff(axis, axis=0), axis=1).sum()
                ):
                    continue
                diff = np.median(lum[:, :3], 1) - np.median(lum[:, -3:], 1)
                side = 1 if np.median(diff) > 0 else -1
                gap = float(np.median(diff * side))
                consistency = float(np.mean((diff * side > 1.65) & (diff * side < 44)))
                if consistency > 0.68 and 2.5 < gap < 37:
                    path = paths[:, 5 + side * 2]
                    score = np.sqrt(length * width) * min(13.0, gap) * consistency
                    yield score, row, path, side, width * 0.23, "turn", gap
                # A highlight needs a local maximum along the cross section,
                # brighter than BOTH banks and visible on several adjacent rows.
                profile = gaussian_filter1d(lum, 0.72, axis=1)
                j = int(np.argmax(np.median(profile, 0)[2:9])) + 2
                prominence = profile[:, j] - np.maximum(profile[:, 0], profile[:, -1])
                strength = float(np.median(prominence))
                ceiling = float(np.median(profile[:, j]))
                if strength > 1.05 and np.mean(prominence > 0.62) > 0.60 and ceiling < 248:
                    score = np.sqrt(length * width) * min(10.0, strength)
                    yield score, row, paths[:, j], side, width * 0.195, "highlight", strength


def ribbon_profile(row, points, light):
    """Estimate changing width and which side of a bend faces the source light."""
    axis = np.asarray(row["axis"])
    main = 0 if row.get("scan_axis") == "x" else 1
    widths = np.asarray(row.get("width_profile", [row["median_width"]] * len(axis)), float)
    along = points[:, main]
    profile = np.interp(along, axis[:, main], gaussian_filter1d(widths, 1.1))
    factors = np.clip(np.sqrt(profile / max(1, np.median(profile))), 0.45, 1.18)
    normals = _normals(points.astype(float))
    radiance = np.sum(normals * np.float32(light), axis=1)
    return factors, np.median(radiance)


def suggest(
    proposal,
    folds,
    records,
    pins,
    grid,
    rgb,
    ids,
    names,
    locks,
    depth,
    ink,
    blocked,
    pose,
    light=(0, -1),
    material=None,
):
    """The proposal uses exactly the editable schema used by the guided painter."""
    out = {
        "schema": proposal["schema"],
        "source_sha256": proposal["source_sha256"],
        "pins": {},
        "strokes": [],
    }
    short = min(grid.width, grid.height)
    centers = []
    for stroke in _cloth_paths(folds, pins, short):
        center = np.mean(stroke["points"], axis=0)
        if any(np.linalg.norm(center - point) < 0.032 * short for point in centers):
            continue
        if len(centers) >= 15:
            break
        key = stroke["pin"]
        pin = pins[key]
        support = {k: v for k, v in pin.items() if k not in ("part_id", "origin")}
        support.setdefault("reach", 0.16 * max(grid.width, grid.height))
        if pin["origin"] == "pose":
            support["joint"] = key
            key = "axis_" + key
            stroke["pin"] = key
        out["pins"][key] = support
        out["strokes"].append(stroke)
        centers.append(center)
    candidates = sorted(_strands(records, rgb, locks, ink, depth, blocked, short), key=lambda x: -x[0])
    used = set()
    for mode, limit in [("highlight", 6), ("turn", 9)]:
        taken = 0
        for _, row, path, side, w, action, contrast in candidates:
            if action != mode or (mode, row["id"]) in used:
                continue
            points = gaussian_filter1d(path, 1.35 if len(path) >= 9 else 0.60, axis=0, mode="nearest")
            center = points.mean(0)
            if any(np.linalg.norm(center - other) < 0.056 * short for other in centers):
                continue
            points = np.rint(points).astype(int)
            if (
                (points < 0).any()
                or (points >= [grid.width, grid.height]).any()
                or np.any(np.all(np.diff(points, axis=0) == 0, axis=1))
            ):
                continue
            if mode == "highlight" and material is not None:
                from hair_material import PALE

                if np.any(_sample(material, points) == PALE):
                    continue
            width_ratio, facing = ribbon_profile(row, points, light)
            on_lit_bank = side * facing
            base = 0.70 if mode == "highlight" else 0.61
            response = base + (0.11 if mode == "highlight" else -0.085) * on_lit_bank
            key = ("light" if mode == "highlight" else "root") + str(row["id"])
            out["pins"][key] = {
                "at": points[0].tolist(),
                "towards": points[-1].tolist(),
                "role": "root",
                "reach": round(min(max(ids.shape), max(8, w * 4)), 2),
            }
            out["strokes"].append(
                {
                    "id": ("L" if mode == "highlight" else "H") + str(row["id"]),
                    "mode": mode,
                    "part": "hair",
                    "pin": key,
                    "points": points.tolist(),
                    "width": max(3, min(round(w), round(0.012 * short))),
                    "side": side,
                    "amount": round(float(response), 3),
                    "lock": row["id"],
                    "width_ratio": width_ratio.round(3).tolist(),
                    "facing": round(float(on_lit_bank), 3),
                    "profile_contrast": round(contrast, 2),
                }
            )
            centers.append(center)
            used.add((mode, row["id"]))
            taken += 1
            if taken >= limit:
                break
    return out
