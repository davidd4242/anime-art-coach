"""Generate visible-only, disjoint localization candidates without any image writeback."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import reading_paint as paint
from . import repair
from . import visible_parts as vp
from .observe import read
from .pieces import bbox
from .streak import _red

FACIAL = {"eye", "brow", "iris", "pupil", "nose", "mouth", "sclera", "corner"}


@dataclass
class Candidate:
    box: list
    mask: np.ndarray
    anchor: list
    score: float
    kind: str
    stroke: dict | None = None

    @property
    def area(self):
        return int(self.mask.sum())

    @property
    def sl(self):
        l, t, r, b = self.box
        return np.s_[t:b, l:r]


def _candidate(box, mask, kind, *, point=None, score=0, stroke=None):
    x, y, _, _ = box
    l, t, r, b = bbox(mask)
    mask = mask[t:b, l:r].copy()
    if point is None:
        dist = cv2.distanceTransform(np.pad(mask.astype("u1"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        yy, xx = map(int, np.unravel_index(dist.argmax(), mask.shape))
        point = [x + l + xx, y + t + yy]
    return Candidate([x + l, y + t, x + r, y + b], mask, list(point), score, kind, stroke)


def _pair(landmarks, name):
    joints = landmarks["joints"]
    pair = [joints.get(side + "_" + name, {}) for side in ("left", "right")]
    if any(j.get("state") != "projected" for j in pair):
        return None
    return [j["xy"] for j in pair]


def _side(view, request, landmarks, evidence=None):
    side = request["side"]
    w, _h = view.size
    if not side or request["orientation"] == "unspecified":
        return None, None
    target = request["target"]
    key = {"leg": "knee", "shoe": "ankle", "arm": "elbow"}.get(target, "shoulder")
    pair = _pair(landmarks, key)
    eyes = landmarks["face"]["eyes"]
    if request["orientation"] == "character":
        if not pair or abs(pair[0][0] - pair[1][0]) < 0.025 * w or target in FACIAL:
            return "orientation_unverified", None
        if evidence and "structure" in evidence:
            joints = evidence["structure"]["items"]["joints"]
            if any(r["id"].endswith("_" + key) and r["status"] != "consistent" for r in joints):
                return "orientation_unverified", None
        # In a crossed pose use the corresponding joint, never a universal flip.
        side = "left" if (pair[0][0] < pair[1][0]) == (side == "left") else "right"
    if target in FACIAL and len(eyes) == 2:
        mid = round(np.mean([(e["box"][0] + e["box"][2]) / 2 for e in eyes]))
    elif pair:
        mid = round((pair[0][0] + pair[1][0]) / 2)
    else:
        l, _, r, _ = bbox(view["material"] > 0)
        mid = (l + r) // 2
    return side, int(np.clip(mid, 0, w))


def _features(view, predicate):
    lookup = np.array([predicate(name) for name in view.report["feature_names"]], bool)
    return lookup[view["feature_id"]]


def _face(view, landmarks, topic):
    result = np.zeros(view.size[::-1], "u1")
    face = landmarks["face"]
    if topic in ("sclera", "corner"):
        name = "white" if topic == "sclera" else "corner"
        result[_features(view, lambda label: name in label)] = 1
    elif topic in ("eye", "pupil", "iris"):
        for e in face["eyes"]:
            l, t, r, b = e["box"]
            if topic == "eye":
                result[t:b, l:r] = 1
            elif not e.get("closed_or_narrow") and e.get("iris"):
                if topic == "iris" and e.get("radii"):
                    cv2.ellipse(
                        result,
                        tuple(e["iris"]),
                        tuple(max(1, round(a)) for a in e["radii"]),
                        0,
                        0,
                        360,
                        1,
                        -1,
                    )
                elif topic == "pupil" and e.get("pupil_candidate") and e.get("radii"):
                    cv2.ellipse(
                        result,
                        tuple(e["pupil_candidate"]),
                        tuple(max(1, round(a * 0.3)) for a in e["radii"]),
                        0,
                        0,
                        360,
                        1,
                        -1,
                    )
    else:
        for name, f in face["features"].items():
            if name.split("_")[0] != topic or not f.get("grid"):
                continue
            points = np.int32(f["points"])
            width = max(2, round(max(view.size) * (0.008 if topic == "mouth" else 0.005)))
            if len(points) > 1:
                cv2.polylines(result, [points], False, 1, width)
            else:
                cv2.circle(result, tuple(f["xy"]), width, 1, -1)
    return (result > 0) & (view["material"] == vp.FACE)


def protection(view, landmarks, keys, review, material=None):
    keep = np.zeros(view.size[::-1], bool)
    material = view["material"] if material is None else material
    for key in keys:
        if key in vp.FAMILIES:
            keep |= material == vp.FAMILIES.index(key)
        elif key in paint.TONES:
            keep |= view["paint"] == paint.TONES.index(key)
        elif key in FACIAL:
            keep |= _face(view, landmarks, key)
        elif key == "skin":
            keep |= np.isin(material, [vp.ARM, vp.LEG, vp.FACE])
        elif key == "motif":
            keep |= view["motif_id"] > 0
        elif key == "fringe":
            front = material == vp.HAIR
            _area(front, "fringe", landmarks, view)
            keep |= front
        elif key == "streak":
            keep |= review["stroke_id"] > 0
        else:
            raise ValueError("Unknown protection constraint")
    return keep


def _area(scope, area, landmarks, view):
    if area in {"thigh", "calf", "knee", "hand", "shoulder"}:
        name = {"hand": "wrist", "shoulder": "shoulder"}.get(area, "knee")
        pair = _pair(landmarks, name)
        if not pair:
            return False
        w, h = view.size
        zone = np.zeros((h, w), "u1")
        for i, (x, y) in enumerate(sorted(pair, key=lambda xy: xy[0])):
            if area in {"thigh", "calf"}:
                mid = (pair[0][0] + pair[1][0]) // 2
                a, b = (0, mid) if not i else (mid, w)
                if area == "thigh":
                    zone[:y, a:b] = 1
                else:
                    zone[y:, a:b] = 1
            else:
                cv2.circle(zone, (x, y), max(4, round(0.047 * h)), 1, -1)
        scope &= zone != 0
    elif area in {"tips", "fringe"}:
        face = landmarks["face"]
        if not face["eyes"]:
            return False
        y = max(e["box"][3] for e in face["eyes"])
        if area == "tips":
            box = bbox(view["material"] == vp.HAIR)
            scope[0 : round(y + 0.44 * (box[3] - y))] = False
        else:
            left = min(e["box"][0] for e in face["eyes"])
            right = max(e["box"][2] for e in face["eyes"])
            padding = round(0.25 * (right - left))
            scope[y:] = False
            scope[:, : max(0, left - padding)] = False
            scope[:, right + padding :] = False
    return True


def _strokes(view, evidence, scope, point, red):
    candidates = []
    index = evidence["stroke_id"]
    for mark in evidence["strokes"]:
        if mark["pixels"] < 4:
            continue
        l, t, r, b = mark["box"]
        if point is not None and index[point[1], point[0]] != mark["id"]:
            continue
        inside = np.s_[t:b, l:r]
        selection = (index[inside] == mark["id"]) & scope[inside]
        if not selection.any():
            continue
        pad = max(4, round(view.width * 4))
        sl = np.s_[max(0, t - pad) : b + pad, max(0, l - pad) : r + pad]
        core = index[sl] == mark["id"]
        material = view["material"][sl]
        rgb = view.raw[sl]
        surround = (cv2.dilate(core.astype("u1"), vp.disk(pad)) > 0) & ~core & (rgb[:, :, 3] >= 230)
        has_hair = (surround & (material == vp.HAIR)).any() or np.any(material[core] == vp.HAIR)
        possible = (evidence["owner_alert"][sl][core] & 16).any()
        if not (has_hair or possible):
            continue
        reddish = float(np.mean(_red(rgb[surround, :3]))) if surround.any() else 0
        if red and reddish < 0.25:
            continue
        if np.max(rgb[core, :3].min(axis=1)) < 165:
            continue
        strong = mark["decision"] == "suspect"
        score = 100 * strong + np.log1p(selection.sum()) + min(2, mark.get("aspect", 0) / 12) + 1.5 * reddish
        info = dict(mark, red_surround=round(reddish, 4), partial=int(selection.sum()) != mark["pixels"])
        anchor = point
        if anchor is None and not info["partial"]:
            anchor = mark["anchor"]
        candidates.append(
            _candidate(mark["box"], selection, "streak", point=anchor, stroke=info, score=float(score))
        )
    return candidates


def _colour_filter(raw, active, name):
    """Coarse colour words describe the visible hair, not an instruction to recolour it."""
    if name not in ("白", "银", "灰", "黑", "蓝", "紫", "棕", "绿", "金", "粉", "橙"):
        raise ValueError("Unsupported hair colour")
    hues = {"蓝": (85, 128), "紫": (121, 159), "绿": (30, 91), "金": (13, 38), "橙": (4, 23)}
    for top in range(0, len(active), 192):
        sl = np.s_[top : top + 192]
        if not active[sl].any():
            continue
        h, s, v = cv2.split(cv2.cvtColor(raw[sl], cv2.COLOR_RGB2HSV))
        if name in hues:
            l, r = hues[name]
            select = (h >= l) & (h <= r) & (s >= 30) & (v >= 60)
        elif name == "粉":
            select = ((h >= 149) | (h <= 6)) & (s >= 20) & (s < 180) & (v >= 166)
        elif name == "棕":
            select = (h <= 26) & (s >= 42) & (v < 207)
        elif name == "黑":
            select = v < 92
        else:
            lower, upper = {"白": (215, 255), "银": (135, 245), "灰": (72, 201)}[name]
            select = (v >= lower) & (v <= upper) & (s < 46)
        active[sl] &= select


def _components(mask, point, kind, limit):
    if not mask.any():
        return []
    l, t, r, b = bbox(mask)
    _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask[t:b, l:r]), connectivity=8)
    order = np.argsort(-stats[1:, 4], kind="stable")[:limit] + 1
    if point is not None:
        x, y = point
        if not mask[y, x]:
            return []
        order = [int(cc[y - t, x - l])]
    result = []
    for n in order:
        x, y, a, d, area = map(int, stats[n])
        selected = cc[y : y + d, x : x + a] == n
        result.append(
            _candidate([l + x, t + y, l + x + a, t + y + d], selected, kind, point=point, score=float(area))
        )
    return result


def candidates(view, evidence, request, scope, guard, *, point=None, limit=6, layers=None):
    """An unresolved request returns no writable result, even for a unique match."""
    marks = read(view.folder / "landmarks.json")
    target, role = request["target"], request["role"]
    side, mid = _side(view, request, marks, evidence)
    if side == "orientation_unverified":
        return [], side
    active = scope & (view["material"] > 0) & (view["part_id"] > 0) & (view.raw[:, :, 3] > 0)
    if guard is not None:
        active &= ~guard
    active &= ~protection(view, marks, request["protect"], evidence)
    revised = layers is not None and layers.ownership is not None
    material = layers.material if revised else view["material"]
    owners = layers.owners if revised else view["part_id"]
    if revised and request["protect"]:
        active &= ~protection(view, marks, request["protect"], evidence, material)
    if request.get("detail"):
        if not revised:
            return [], "needs_ownership_map"
        supported = layers.ownership.detail_mask(request["detail"], material)
        if not supported.any():
            return [], "no_supported_detail"
        active &= supported
    if side == "left":
        active[:, mid:] = False
    elif side == "right":
        active[:, :mid] = False
    if not _area(active, request["area"], marks, view):
        return [], "missing_landmark"
    if point is not None and not active[point[1], point[0]]:
        return [], "protected_or_incompatible_point"
    if role == "streak" or (
        not target and not role and point is not None and evidence["stroke_id"][point[1], point[0]]
    ):
        rows = _strokes(view, evidence, active, point, request["red_hair"])
    else:
        if target in FACIAL:
            active &= _face(view, marks, target)
        elif target == "skin":
            active &= np.isin(material, [vp.FACE, vp.ARM, vp.LEG])
        elif target:
            active &= material == vp.FAMILIES.index(target)
        if role in paint.TONES:
            active &= view["paint"] == paint.TONES.index(role)
        elif role == "motif":
            active &= view["motif_id"] > 0
        if request["red_hair"] and not request["colour_spot"]:
            for top in range(0, len(active), 192):
                sl = np.s_[top : top + 192]
                if active[sl].any():
                    active[sl] &= _red(view.raw[sl][:, :, :3])
        if request.get("hair_colour") and target == "hair":
            _colour_filter(view.raw, active, request["hair_colour"])
        if point is not None and not active[point[1], point[0]]:
            return [], "protected_or_incompatible_point"
        if request["colour_spot"]:
            if point is None:
                return [], "needs_colour_sample"
            x, y = point
            part = view["part_id"][y, x]
            if not part or view["review"][y, x] or view.raw[y, x, 3] != 255:
                return [], "unverified_colour_sample"
            if revised and layers.veto[y, x]:
                return [], "unverified_colour_sample"
            active &= (view["part_id"] == part) & (view["review"] == 0)
            active &= owners == owners[y, x]
            if target == "hair":
                lock = view["lock_id"][y, x]
                if not lock:
                    return [], "no_supported_track"
                active &= view["lock_id"] == lock
            seed = {"xy": [x, y], "delta_e76": 6.0}
            active = repair._colour_component(view.raw, active, seed)
            if np.count_nonzero(active) > max(128, round(active.size * 0.035)):
                return [], "colour_sample_not_local"
        rows = []
        counts = np.bincount(owners[active])
        if point is not None:
            codes = [int(owners[point[1], point[0]])]
        else:
            codes = np.argsort(-counts, kind="stable")
        table = {r["id"]: r for r in read(view.folder / "parts.json")}
        for i in codes:
            if not i or counts[i] == 0:
                continue
            original = layers.nodes[i]["source_part"] if revised else i
            label = table[original]["part"]
            if request["area"] == "sleeve" and label != "sleeve":
                continue
            if request["area"] == "skirt" and label not in ("skirt", "dress", "frill"):
                continue
            if target in ("leg", "shoe") and side and point is None:
                # A tiny piece of the other leg beyond the midline is not
                # a second limb. Keep whole candidates on the requested side.
                anchor_x = table[original]["anchor"][0]
                if (anchor_x < mid) != (side == "left") and counts[i] < table[original]["pixels"] * 0.2:
                    continue
            mask = active & (owners == i)
            if target == "hair" and point is not None:
                lock = view["lock_id"][point[1], point[0]]
                if not lock and original == i:
                    continue
                if lock:
                    mask &= view["lock_id"] == lock
            rows.extend(_components(mask, point, target or role or label, max(limit, 2)))
            # No later component can have more pixels than its owner.
            if len(rows) >= max(limit, 2):
                top = sorted((r.area for r in rows), reverse=True)[max(limit, 2) - 1]
                if top >= counts[i]:
                    break
    rows.sort(key=lambda c: (-c.score, c.box))
    if not rows:
        return [], "no_supported_target"
    return rows[:limit], "needs_choice" if len(rows) > 1 else "needs_confirmation"
