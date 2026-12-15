"""Visible paint evidence on the analysis grid. Never infer hidden paint pixels."""

from __future__ import annotations

import cv2
import eye_study
import numpy as np
from scipy.ndimage import find_objects

from . import eye_parts
from .visible_parts import ARM, FACE, LEG, UNKNOWN, disk

TONES = ("outside", "base", "shadow", "highlight", "line", "transition", "uncertain")
OUT, BASE, SHADOW, HIGHLIGHT, LINE, TRANSITION, UNCERTAIN = range(len(TONES))


def small_lids(raw, face, larger, size):
    """Estimate eyelid state only if the native and enlarged views agree.

    A tiny face may have stable landmarks but too few pixels for the native
    iris detector. Never infer pupil detail, reflections or swatches here.
    """
    if any(f.get("face_count") != 1 or "points" not in f for f in (face, larger)):
        return []
    secondary = sorted(larger["eyes"], key=lambda e: e["box"][0])
    if len(secondary) != 2:
        return []
    if len(face["eyes"]) == 2 and all(e["closed_or_narrow"] or e["study"].get("iris") for e in face["eyes"]):
        return []
    points = np.asarray(face["points"])[11:23].reshape(2, 6, 3)
    xy = points[:, :, :2]
    centres = xy.mean(1)
    axis = centres[1] - centres[0]
    span = np.linalg.norm(axis)
    if span < 7 or axis[0] <= 0:
        return []
    along = axis / span
    normal = np.array([-along[1], along[0]])
    scale = np.array(raw.shape[1::-1]) / size
    result = []
    for native, group, centre, eye in zip(points, xy, centres, secondary, strict=True):
        width = np.ptp(group @ along)
        if (
            min(np.median(native[:, 2]), eye["landmark_peak"]) < 0.6
            or not 0.17 * span < width < 0.86 * span
            or width < 4
        ):
            return []
        opening = float(np.median((group[3:] - group[:3]) @ normal) / width)
        if not -0.12 <= opening <= 1.65 or abs(opening - eye["lid_ratio"]) > 0.18:
            return []
        if (opening < 0.18) != eye["closed_or_narrow"]:
            return []
        bigger = (np.array(eye["landmarks"]).mean(0) + 0.5) * scale - 0.5
        if np.linalg.norm(centre - bigger) > max(1.5, 0.10 * span):
            return []
        origin = np.array(eye["box"][:2])
        l, t = np.floor(origin * scale).astype(int)
        r, b = np.ceil(np.array(eye["box"][2:]) * scale).astype(int)
        tile = raw[t:b, l:r]
        if not tile.size or (tile[:, :, 3] < 192).mean() > 0.2:
            return []
        visible = tile[:, :, :3][tile[:, :, 3] >= 192]
        if np.ptp(np.percentile(visible.mean(1), [5, 95])) < 25:
            return []
        record = {
            "box": [int(l), int(t), int(r), int(b)],
            "state": "cross_scale_lid",
            "source": "cross_scale",
            "review": True,
            "closed_or_narrow": opening < 0.18,
            "lid_ratio": round(opening, 3),
            "zoom_lid_ratio": eye["lid_ratio"],
            "tones": {},
        }
        if opening >= 0.18:
            iris = eye["study"].get("iris")
            if not iris or min(np.array(iris[2:]) * scale) < 1.5:
                return []
            x, y = np.floor((origin + np.array(iris[:2]) + 0.5) * scale).astype(int)
            if not (l <= x < r and t <= y < b and raw[y, x, 3] >= 192):
                return []
            record["iris"] = [int(x), int(y)]
            record["iris_evidence"] = "enlarged_candidate_only"
        result.append(record)
    return result


def eyes(raw, info):
    """Keep eye landmarks separate from pigment evidence and winking lids."""
    result = np.zeros(raw.shape[:2], "u1")
    names = ["unassigned"]

    def insert(name, mask):
        if mask.any():
            result[mask] = len(names)
            names.append(name)

    glints = np.zeros_like(result, bool)
    # A lone window may be the image-right eye. Do not assign its
    # pigment to the left lid after a detector dropped one side.
    if len(info.get("face", {}).get("eyes", [])) != 2:
        return result, names, glints
    for name, mask, _ in eye_parts.masks(raw, info):
        insert(name, mask & (raw[:, :, 3] >= 192))
    for number, eye in enumerate(info.get("face", {}).get("eyes", []), 1):
        a, b, c, d = eye["box"]
        if eye.get("closed_or_narrow") or eye["study"]["status"] != "iris":
            continue
        tile = raw[b:d, a:c]
        rec, mask = eye_study.analyze_eye(np.float32(tile[:, :, :3]) / 255)
        if rec["status"] != "iris":
            continue
        for code, role in enumerate(eye_study.ZONE_NAMES[1:], 1):
            m = (mask == code) & (tile[:, :, 3] >= 192)
            if not m.any():
                continue
            result[b:d, a:c][m] = len(names)
            names.append(f"eye_{number}_{role}")
            if role == "catchlight":
                glints[b:d, a:c][m] = True
    return result, names, glints


def opposed(luma, owners, support, radius):
    """Look for a local trough or peak between *two* painted banks."""
    trough = np.zeros_like(luma)
    peak = np.zeros_like(luma)
    h, w = owners.shape
    for reach in sorted({max(1, radius // 2), radius}):
        diagonal = max(1, round(reach / np.sqrt(2)))
        for dy, dx in ((reach, 0), (0, reach), (diagonal, diagonal), (diagonal, -diagonal)):
            l = abs(dx)
            end = w - l
            if h <= 2 * dy or end <= l:
                continue
            middle = np.s_[dy : h - dy, l:end]
            a, b = np.s_[0 : h - 2 * dy, l - dx : end - dx], np.s_[2 * dy : h, l + dx : end + dx]
            valid = support[a] & support[b] & support[middle]
            low = np.minimum(luma[a], luma[b]) - luma[middle]
            high = luma[middle] - np.maximum(luma[a], luma[b])
            trough[middle] = np.maximum(trough[middle], np.where(valid, low, 0))
            same = (owners[a] == owners[b]) & (owners[middle] == owners[b]) & (owners[middle] > 0)
            # Do not bridge a gap or a different piece of the same material.
            for step in range(1, max(dy, l)):
                uy, ux = round(dy * step / max(dy, l)), round(dx * step / max(dy, l))
                for sign in (-1, 1):
                    part = np.s_[dy + sign * uy : h - dy + sign * uy, l + sign * ux : end + sign * ux]
                    same &= (owners[part] == owners[middle]) & support[part]
            peak[middle] = np.maximum(peak[middle], np.where(valid & same, high, 0))
    return trough, peak


def _reference(pixels, skin):
    """Smoothly condition the lit value on pigment, except on skin.

    On pale skin a shadow can be substantially redder than its base.
    In a dyed lock a whole change of pigment can have the same hue angle.
    """
    L = pixels[:, 0]
    upper = np.percentile(L, 80)
    if skin or len(L) < 128:
        return upper
    # Smooth a small 2-D distribution of lightness histograms. A hard hue
    # bin boundary would introduce horizontal bands in a continuous wash.
    u, v = (pixels[:, 1:] / 8 + 16).clip(0, 32).T
    light = np.rint(L / 2).astype(int).clip(0, 50)
    codes = (np.rint(v).astype(int) * 33 + np.rint(u).astype(int)) * 51 + light
    hist = np.bincount(codes, minlength=33 * 33 * 51).reshape(33, 33, 51).astype("f")
    hist = cv2.GaussianBlur(hist, (9, 9), 1.6, borderType=cv2.BORDER_REPLICATE)
    cdf = np.cumsum(hist, axis=2)
    peak = 2 * np.argmax(cdf >= 0.80 * cdf[:, :, -1, None], axis=2).astype("f")
    field = np.where(cdf[:, :, -1] > 0.01, peak, upper).astype("f")
    x = u.astype(int)
    y = v.astype(int)
    a = np.minimum(x + 1, 32)
    b = np.minimum(y + 1, 32)
    dx = u - x
    dy = v - y
    return (1 - dy) * ((1 - dx) * field[y, x] + dx * field[y, a]) + dy * (
        (1 - dx) * field[b, x] + dx * field[b, a]
    )


def paint_roles(raw, family, ids, info, eye_glints):
    vis = (raw[:, :, 3] >= 192) & (family > 0) & (family != UNKNOWN)
    lab = cv2.cvtColor(raw[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    L = lab[:, :, 0]
    width = info.get("face", {}).get("face_width", 0.105 * info["body_xywh"][3])
    r = max(2, min(9, round(width * 0.024)))
    dark, bright = opposed(L, ids, vis, r)
    line = vis & (dark > 6.5) & (L < 92)
    # A contour at the silhouette has only one visible bank. Require
    # local dark ink relative to the adjacent interior. Do not read matte RGB.
    solid = cv2.erode(np.uint8(vis), disk(1)) > 0
    near = cv2.dilate(np.where(vis, L, 0.0), disk(r))
    line |= vis & ~solid & ((near - L) > 12) & (L < 80)
    high = (bright > 7.5) & (L > 69) & solid & ~line
    # Continuous white flats are not catchlights. Exclude wide strokes
    # and white pigment with no local contrast within the visible surface.
    broad = cv2.morphologyEx(np.uint8((L > 91) & vis), cv2.MORPH_OPEN, disk(r))
    high &= ~broad.astype(bool)
    high |= eye_glints & vis
    tone = np.zeros(family.shape, "u1")
    tone[family != 0] = UNCERTAIN
    # Estimate local base values separately for neutral and dyed pigment
    # families within each connected owner. The original artwork is untouched.
    for k, sl in enumerate(find_objects(ids), 1):
        if sl is None:
            continue
        m = (ids[sl] == k) & vis[sl] & ~line[sl] & ~high[sl]
        if m.sum() < 8:
            continue
        skin = family[sl][m][0] in (FACE, ARM, LEG)
        pixels = lab[sl][m]
        diff = _reference(pixels, skin) - pixels[:, 0]
        if skin:
            well_lit = diff < 3
            if well_lit.any():
                warmth = pixels[:, 1] - np.median(pixels[well_lit, 1])
                diff += 0.4 * np.clip(warmth, 0, 8)
        tone[sl][m] = np.where(diff > (7 if skin else 12), SHADOW, np.where(diff > 6, TRANSITION, BASE))
    tone[line] = LINE
    tone[high] = HIGHLIGHT
    return tone, np.clip(dark / 40, 0, 1)
