"""Optical and body-frame checks for *visible* crossings on a single illustration."""

from __future__ import annotations

import numpy as np


def _unit(p):
    return p / max(1e-6, float(np.linalg.norm(p)))


def _faces(f, pos, table, pair):
    """Work in the eye frame, not a fixed band at the top of the canvas."""
    eyes = f.original.landmarks.get("face", {}).get("eyes", [])
    if len(eyes) != 2 or any(not eye.get("box") for eye in eyes):
        return None
    centres = np.array([np.mean(np.reshape(eye["box"], (2, 2)), axis=0) for eye in eyes])
    left, right = centres[np.argsort(centres[:, 0])]
    scale = float(np.linalg.norm(right - left))
    if scale < max(6, 4 * f.original.pen):
        return None
    horizontal = (right - left) / scale
    vertical = np.array([-horizontal[1], horizontal[0]])
    delta = (pos - np.mean(centres, axis=0)) / scale
    u, v = float(np.dot(delta, horizontal)), float(np.dot(delta, vertical))
    x, y = pos
    face, hair = table[pair["face"]], table[pair["hair"]]
    l, t, r, b = face["box"]
    # A side lock can reach from the corner of the eye toward the cheek.
    # Do not extend the central forehead test into the nose or the chin.
    temple = 0.42 < abs(u) < 1.02 and 0.26 <= v < 0.83
    if not (l <= x < r and t <= y < b and ((abs(u) < 1.14 and -1.55 < v < 0.26) or temple)):
        return None
    if hair["box"][1] > y - max(4 * f.original.pen, 0.18 * scale):
        return None
    return {"eye_offset": [round(u, 3), round(v, 3)], "axis": vertical, "temple": bool(temple)}


def _limb(f, pos, skin, kind):
    """Find the closest actually observed bone of the relevant limb."""
    matches = []
    seen = {x["bone"] for x in skin.get("supports", ()) if x["direct"]}
    for bone in f.bones:
        if not bone["direct"] or not bone["bone"].endswith(kind):
            continue
        start = np.asarray(bone["start"])
        vector = bone["end"] - start
        length = np.linalg.norm(vector)
        if length < 2 * f.original.pen:
            continue
        axis = vector / length
        t = float(np.dot(pos - start, axis) / length)
        distance = float(np.linalg.norm(pos - (start + np.clip(t, 0, 1) * vector)) / bone["radius"])
        if distance <= 1.65 and -0.33 < t < 1.32:
            matches.append((distance + 0.5 * (bone["bone"] not in seen), bone["bone"], t, axis))
    if not matches:
        return None
    distance, name, t, axis = min(matches, key=lambda x: x[0])
    return {"bone": name, "offset": round(distance, 3), "t": round(t, 3), "axis": axis}


def _support(ids, groups, pair, points, pen):
    """Read the across-seam direction from two nested areas.

    Each sample ray starts at the observed banks and stops at another
    material, an intervening object or a hole. Grouping only extends a
    ray inside a continuous panel. It cannot create the first contact.
    """
    a, b = (groups[k] for k in pair)
    step = max(1.0, pen)
    # Follow the direction of the two masses at both scales rather than
    # trust staircase normals on a shallow oblique contour.
    centre = points.mean(axis=0)
    vectors = []
    for radius in (max(4, round(4 * step)), max(8, round(8 * step))):
        x, y = np.rint(centre).astype(int)
        l, t = max(0, x - radius), max(0, y - radius)
        region = groups[ids[t : y + radius + 1, l : x + radius + 1]]
        masses = []
        for tag in (a, b):
            yy, xx = np.nonzero(region == tag)
            if len(xx) < 0.095 * region.size:
                return None
            masses.append([xx.mean(), yy.mean()])
        vector = np.subtract(masses[1], masses[0]) / radius
        if np.linalg.norm(vector) < 0.38:
            return None
        vectors.append(_unit(vector))
    if np.dot(*vectors) < 0.76:
        return None
    normal = _unit(vectors[0] + vectors[1])
    tangent = np.asarray([-normal[1], normal[0]])
    extent = float(np.ptp(np.sum(points * tangent, axis=1)))
    if extent < max(2, 1.7 * pen):
        return None
    chosen = points[np.linspace(0, len(points) - 1, min(len(points), 48)).astype(int)]
    steps = np.arange(1, max(5, round(5 * step)) + 1) - 0.21
    supported = np.ones((len(chosen), len(steps)), bool)
    for sign, tag in ((-1, a), (1, b)):
        pixels = np.rint(chosen[:, None, :] + sign * normal * steps[:, None]).astype(int)
        x, y = pixels[..., 0], pixels[..., 1]
        h, w = ids.shape
        inward = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        inward &= groups[ids[y.clip(0, h - 1), x.clip(0, w - 1)]] == tag
        supported &= np.logical_and.accumulate(inward, axis=1)
    short = float(supported[:, max(1, round(1.5 * step)) - 1].mean())
    far = float(supported[:, -1].mean())
    if short < 0.35 or far < 0.18:
        return None
    return normal, {"short": round(short, 3), "far": round(far, 3), "extent_pen": round(extent / step, 3)}


def infer(f, window, record, owners, groups, table):
    """Require a physical opening or an occluding contour, never just a class."""
    a, b = window.pair
    names = {table[k]["material"]: k for k in (a, b)}
    classes = set(names)
    if len(names) != 2 or record["samples"] < 5:
        return None
    if record["ink"] < 0.14 and (record["delta_e"] < 6 or record["same"] > 0.75):
        return None
    pos = np.mean(record["banks"], axis=0)
    pen = float(f.original.pen)
    pt = (pos + 0.5) * f.scale - 0.5
    expected = None
    if classes == {"face", "hair"}:
        front, reason = names["hair"], "fringe_over_face"
        frame = _faces(f, pos, table, names)
        if not frame:
            return None
        expected = frame.pop("axis")
        line = (front, names["face"])
    elif classes in ({"leg", "cloth"}, {"leg", "shoe"}, {"arm", "cloth"}):
        foot, arm = "shoe" in names, "arm" in names
        skin = names["arm" if arm else "leg"]
        front = names["shoe" if foot else "cloth"]
        kind = ("upper_arm", "forearm") if arm else ("calf" if foot else "thigh")
        frame = _limb(f, pos, table[skin], kind)
        if not frame:
            return None
        expected = frame.pop("axis")
        reason = "boot_opening" if foot else "sleeve_opening" if arm else "skirt_opening"
        line = (skin, front) if foot else (front, skin)
    elif classes == {"hair", "cloth"}:
        front, reason = names["hair"], "draped_lock"
        if table[front]["box"][1] >= pos[1] - max(6 * pen, 0.18 * f.face_width / f.scale[1]):
            return None
        if not any(
            layer["front"] == "hair" and layer["back"] == "cloth" and layer["strength"] == "clear"
            for layer in f.profile["layers"]
        ):
            return None
        line, frame = (front, names["cloth"]), {}
    else:
        return None
    observation = _support(owners, groups, line, window.centres, pen)
    if observation is None:
        return None
    normal, proof = observation
    if reason == "draped_lock":
        # Look for the lock itself continuing *across* a garment at both ends.
        # No broad back-hair masses inferred from the VLM prior alone.
        tangent = np.array([-normal[1], normal[0]])
        side = pos - normal * (2.0 + 1.5 * pen)
        radius = max(6, 7 * pen)
        checks = side + np.linspace(-radius, radius, 17)[:, None] * tangent
        x, y = np.rint(checks).astype(int).T
        if min(x.min(), y.min()) < 0 or x.max() >= owners.shape[1] or y.max() >= owners.shape[0]:
            return None
        through = float(np.mean(owners[y, x] == front))
        if through < 0.78 or proof["extent_pen"] < 3:
            return None
        proof["through"] = round(through, 3)
    else:
        along = float(np.dot(normal, expected))
        if reason == "fringe_over_face":
            offset = frame["eye_offset"][0]
            # Side bangs can be oblique at the temple.
            horizontal = np.array([expected[1], -expected[0]])
            inward = float(-np.sign(offset) * np.dot(normal, horizontal))
            if frame["temple"] and (
                inward < 0.6
                or proof["far"] < 0.52
                or proof["extent_pen"] < 5
                or not any(
                    x["front"] == "hair" and x["back"] == "face" and x["strength"] == "clear"
                    for x in f.profile["layers"]
                )
            ):
                return None
            if max(along, inward if abs(offset) > 0.4 else -1.0) < 0.23:
                return None
        elif along < 0.52 or proof["extent_pen"] < 3 or proof["far"] < 0.3:
            return None
        proof["along"] = round(along, 3)
    context = f.context(pt, target=table[front]["material"])
    return {"front": front, "reason": reason, "context": round(context, 3), **proof, **frame}
