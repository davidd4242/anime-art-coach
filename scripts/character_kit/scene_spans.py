"""Locate an occluding contour along its extent instead of at a single midpoint."""

from __future__ import annotations

import numpy as np

from .contact_scan import _collect_edges, _split_components


def _stretches(ids, step):
    """Split pixel contacts into separately connected, bounded arcs."""
    keys, x, y, u, v = _collect_edges(ids)
    if not len(keys):
        return
    width = ids.shape[1]
    cols = 1 + width // step
    tile = (y // step) * cols + x // step
    order = np.lexsort((tile, keys))
    k = keys[order]
    t = tile[order]
    cuts = np.flatnonzero((k[1:] != k[:-1]) | (t[1:] != t[:-1])) + 1
    for idx in np.split(order, cuts):
        if len(idx) < 5:
            continue
        a, b = divmod(int(keys[idx[0]]), 65536)
        for comp in _split_components(x[idx], y[idx], u[idx], v[idx], width):
            if len(comp) < 5:
                continue
            i = idx[comp]
            left, right = np.column_stack((x[i], y[i])), np.column_stack((u[i], v[i]))
            mid = (left + right) * 0.5
            if np.linalg.norm(np.ptp(mid, axis=0)) < 3:
                continue
            j = int(np.argmin(np.linalg.norm(mid - np.mean(mid, axis=0), axis=1)))
            lo = np.minimum(left.min(0), right.min(0))
            hi = np.maximum(left.max(0), right.max(0)) + 1
            yield (a, b), [left[j].tolist(), right[j].tolist()], np.r_[lo, hi].tolist(), mid


def _vertical(ids, points, above, below, pen):
    """Measure a visible horizontal opening across multiple columns."""
    yy, xx = points[:, 1], points[:, 0]
    if np.ptp(xx) < max(3 * pen, 0.62 * np.ptp(yy)):
        return 0.0
    steps = np.arange(1, max(4, round(4 * pen)) + 1)
    col = np.rint(xx).astype(int)
    y0 = np.floor(yy[:, None] - steps + 0.5).astype(int)
    y1 = np.floor(yy[:, None] + steps + 0.5).astype(int)
    inside = (y0[:, -1] >= 0) & (y1[:, -1] < ids.shape[0])
    if inside.sum() < 4:
        return 0.0
    x = col[inside, None]
    up = ids[y0[inside], x]
    down = ids[y1[inside], x]
    continuous = (up == above).all(1) & (down == below).all(1)
    return float(continuous.mean())


def _terminal(f, ids, parts, names, mid, boxes, profile):
    by_name = dict(zip(names, parts, strict=True))
    x, y = np.mean(mid, axis=0)
    if set(names) == {"hair", "face"}:
        hair = by_name["hair"]
        l, t, r, _b = boxes[hair]
        if not (
            t < y - 4 * f.pen
            and l <= x <= r
            and np.linalg.norm([x - f.head[0], y - f.head[1]]) < f.face_width * 0.76
        ):
            return None
        upper = y <= f.head[1] + 0.18 * f.face_width
        supported = ("hair", "face") in profile or f.context((x, y), ("hair", "braid")) >= 0.6
        if upper and supported:
            return hair, "visible_fringe", 1.0
    if "leg" in by_name and ("shoe" in by_name or "cloth" in by_name):
        bottom = "shoe" in by_name
        garment = by_name["shoe" if bottom else "cloth"]
        skin = by_name["leg"]
        top, bottom_id = (skin, garment) if bottom else (garment, skin)
        span = _vertical(ids, mid, top, bottom_id, f.pen)
        if span < 0.5 or y < f.hips[1] - 0.08 * f.height:
            return None
        bare = boxes[skin]
        reach = max(6 * f.pen, 0.24 * min(bare[2] - bare[0], bare[3] - bare[1]))
        end = bare[3] if bottom else bare[1]
        if abs(y - end) > reach and span < 0.8:
            return None
        if boxes[top][1] < y - 3 * f.pen and boxes[bottom_id][3] > y + 3 * f.pen:
            return garment, "visible_cuff" if bottom else "visible_hem", round(span, 3)
    return None


def _nearby_mass(ids, parts, midpoint, radius):
    """Measure cross-surface direction, including along short oblique hems."""
    x, y = midpoint
    l, t = max(0, int(x - radius)), max(0, int(y - radius))
    region = ids[t : int(y + radius) + 1, l : int(x + radius) + 1]
    centre = []
    for key in parts:
        yy, xx = np.nonzero(region == key)
        if len(xx) < region.size * 0.17:
            return None
        centre.append([xx.mean(), yy.mean()])
    return np.subtract(centre[1], centre[0]) / radius


def constrained(f, ids, labels, nodes, measurements):
    """Verify direct seams against their two neighbourhoods and body support.

    A short seam may straddle a tile corner. Use its unsplit connected
    component, requiring consistent material banks at two radii. Neither a
    body axis nor an object category is sufficient by itself.
    """
    by_id = {n["id"]: n for n in nodes}
    support = {n["id"]: {s["bone"] for s in n.get("supports", []) if s["direct"]} for n in nodes}
    for m in measurements:
        a, b = m["parts"]
        names = {labels[a]: a, labels[b]: b}
        if len(names) != 2 or m["samples"] < 5 or m["paired"] < 4:
            continue
        if m["same"] > 0.6 or (m["ink"] < 0.25 and m["delta_e"] < 12):
            continue
        shared = support[a] & support[b]
        if not shared:
            continue
        pos = np.mean(m["banks"], axis=0)
        radii = (max(4, round(4 * f.pen)), max(8, round(7 * f.pen)))
        axes = [_nearby_mass(ids, (a, b), pos, k) for k in radii]
        if any(axis is None for axis in axes):
            continue
        if min(np.linalg.norm(axis) for axis in axes) < 0.62 or np.dot(*axes) < 0.35:
            continue
        if "leg" in names and ("cloth" in names or "shoe" in names):
            upper = "cloth" in names
            part = names["cloth" if upper else "shoe"]
            leg = names["leg"]
            if not any(x.endswith("thigh" if upper else "calf") for x in shared):
                continue
            sign = 1 if (part == a) == upper else -1
            if any(axis[1] * sign < 0.60 or abs(axis[0]) > abs(axis[1]) for axis in axes):
                continue
            _x0, y0, _x1, y1 = np.array(by_id[leg]["box"]) * np.tile(f.scale, 2)
            end = (pos[1] - y0 if upper else y1 - pos[1]) / max(1, y1 - y0)
            if end > 0.35 or pos[1] < f.hips[1] - 0.10 * f.height:
                continue
            cue = "limb_opening"
        elif set(names) == {"trim", "cloth"}:
            part = names["trim"]
            base = by_id[names["cloth"]]
            detail = by_id[part]
            # Small high-contrast appliqué, carried over the interior of
            # the same garment. Distrust an edge at the garment silhouette.
            l, t, r, bottom = np.array(base["box"]) * np.tile(f.scale, 2)
            if not (
                detail["pixels"] < 0.15 * base["pixels"]
                and m["delta_e"] >= 20
                and m["samples"] >= max(8, 4 * f.pen)
                and m["paired"] >= m["samples"] * 0.45
                and min(pos[0] - l, r - pos[0], pos[1] - t, bottom - pos[1]) > radii[-1]
            ):
                continue
            if (m["step"] if part == a else -m["step"]) < -0.025 and m["consensus"] >= 0.75:
                continue
            cue = "mounted_detail"
        else:
            continue
        yield {
            "parts": [a, b],
            "banks": m["banks"],
            "box": m["box"],
            "samples": m["samples"],
            "ink": m["ink"],
            "delta_e": m["delta_e"],
            "front": part,
            "evidence": {
                "terminal": cue,
                "directions": [np.round(v, 3).tolist() for v in axes],
                "shared_limb": sorted(shared),
                "paired": m["paired"],
            },
        }


def measure(f, ids, labels, nodes):
    """Only emit independently measured seam sections, never an indirect order."""
    boxes = {r["id"]: np.asarray(r["box"]) * np.tile(f.scale, 2) for r in nodes}
    priors = {(x["front"], x["back"]) for x in f.profile["layers"] if x["strength"] == "clear"}
    step = max(12, round(f.height * 0.025))
    for parts, banks, box, mid in _stretches(ids, step):
        names = tuple(labels[key] for key in parts)
        physical = _terminal(f, ids, parts, names, mid, boxes, priors)
        if not physical:
            continue
        a, cue, span = physical
        x, y = mid.T
        u, v = np.floor(x).astype(int), np.floor(y).astype(int)
        p, q = np.ceil(x).astype(int), np.ceil(y).astype(int)
        delta = np.linalg.norm(f.lab[v, u] - f.lab[q, p], axis=1)
        ink = float((f.ink[v, u] | f.ink[q, p]).mean())
        step_colour = float(np.median(delta))
        if ink < 0.2 and step_colour < 4:
            continue
        yield {
            "parts": list(parts),
            "banks": banks,
            "box": box,
            "samples": len(mid),
            "ink": ink,
            "delta_e": step_colour,
            "evidence": {"terminal": cue, "support": span},
            "front": a,
        }
