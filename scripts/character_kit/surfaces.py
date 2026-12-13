"""Separate comparable surfaces for style measurements, independent of the repair parser."""

from __future__ import annotations

import cv2
import numpy as np
from studio_grid import PART_NAMES

from .observe import materials

NAMES = (
    "outside",
    "front_hair",
    "back_hair",
    "face",
    "arm",
    "leg_left",
    "leg_right",
    "leg",
    "white_cloth",
    "coloured_cloth",
    "trim",
    "footwear",
    "other",
    "draped_cloth",
)
ID = {name: i for i, name in enumerate(NAMES)}


def _joint(info, name):
    j = info.get("joints", {}).get(name)
    if not j or j.get("status") == "uncertain":
        return None
    return np.float32(j["xy"])


def _path_distance(x, y, a, b):
    v = b - a
    pos = np.clip(((x - a[0]) * v[0] + (y - a[1]) * v[1]) / max(1.0, float(v @ v)), 0, 1)
    return np.hypot(x - a[0] - pos * v[0], y - a[1] - pos * v[1])


def _legs(info, x, y):
    points = []
    for side in ("left", "right"):
        chain = [_joint(info, side + "_" + s) for s in ("hip", "knee", "ankle")]
        if any(v is None for v in chain):
            return []
        points.append(chain)
    # Keep image sides stable under anatomical left/right reversals by pose models.
    points.sort(key=lambda c: c[1][0])
    return [
        (*a, np.minimum(_path_distance(x, y, a[0], a[1]), _path_distance(x, y, a[1], a[2]))) for a in points
    ]


def _full_width(info, mask):
    f = info.get("face", {}).get("face_width")
    return float(f) if f else max(8.0, 0.095 * info.get("body_xywh", [0, 0, 0, len(mask)])[3])


def _dominant_hue(hsv, m):
    use = m & (hsv[:, :, 1] > 0.07)
    if use.sum() < 40:
        return None
    hsv2 = hsv[use]
    avg = np.mean(np.exp(1j * np.deg2rad(hsv2[:, 0])))
    if abs(avg) < 0.65:
        return None
    return float(np.rad2deg(np.angle(avg)) % 360)


def zones(raw, labels, info, depth=None):
    """Only estimate material ownership here. No permissions to edit individual pixels."""
    h, w = labels.shape
    if raw.shape != (h, w, 4):
        raise ValueError("Material map and figure must be aligned")
    alpha = raw[:, :, 3]
    visible = (alpha >= 90) & (labels > 0)
    x, y = np.meshgrid(np.arange(w, dtype="f"), np.arange(h, dtype="f"))
    hh = info.get("body_xywh", [0, 0, w, h])[3]
    fw = _full_width(info, labels)
    zone = np.where(visible, ID["other"], 0).astype(np.uint8)
    names = materials(labels)
    rgb = np.float32(raw[:, :, :3]) / 255
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    light = lab[:, :, 0]
    C = np.linalg.norm(lab[:, :, 1:], axis=2)
    legs = _legs(info, x, y)
    oldfeet = names["foot"] & visible
    feet = oldfeet.copy()
    neutral = C <= np.clip(9.0 + (100.0 - light) * 0.23, 10, 23)
    if legs:
        # A horizontal "below knees" cut catches long trains, streamers and
        # petticoats. Require an ankle/leg corridor before calling it footwear.
        corridor = np.zeros_like(visible)
        under_ankle = np.zeros_like(visible)
        for hip, knee, ankle, dist in legs:
            span = np.linalg.norm(ankle - knee)
            radius = float(np.clip(0.23 * span, 0.028 * hh, 0.054 * hh))
            ankle_area = ((x - ankle[0]) / (radius * 1.05)) ** 2 + ((y - ankle[1]) / (0.14 * hh)) ** 2 < 1
            shank_area = (dist < radius * 0.74) & (y > knee[1] - 0.1 * span)
            corridor |= shank_area | ankle_area
            # A narrow platform can extend just below the end of the ankle
            # ellipse. It follows the foot vertically, unlike a lateral train.
            under_ankle |= (
                (np.abs(x - ankle[0]) < 0.81 * radius) & (y > ankle[1]) & (y < ankle[1] + 0.155 * hh)
            )
        corridor |= under_ankle
        feet &= corridor
        # Let long folds cross the ankle corridor when both sides of that
        # artificial boundary demonstrably belong to one continuous wash.
        # Exposed skin seen through sandal lacing should not connect a pale
        # train to a foot. Stop propagation at an ink edge or a warm skin run.
        warm = (lab[:, :, 1] > 4.0) & (lab[:, :, 2] > -5.0)
        pieces = (oldfeet | names["fabric"] | names["hardware"]) & visible & neutral & (light > 35) & ~warm
        pieces = cv2.morphologyEx(np.uint8(pieces), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        n, cc, _stats, _ = cv2.connectedComponentsWithStats(np.uint8(pieces), connectivity=4)
        # Only include the portion that was labelled footwear. A stocking
        # continuing up the same leg is outside the *lower* leg test by
        # definition. It must not vote for reclassifying the ankle as a train.
        members = oldfeet & pieces
        exterior = np.bincount(cc[~corridor & members], minlength=n)
        lower = np.bincount(cc[members], minlength=n)
        shared = (exterior >= 0.18 * lower) & (exterior > max(40, 0.002 * fw**2))
        shared[0] = False
        feet &= ~shared[cc]
    zone[feet] = ID["footwear"]
    cloth = names["fabric"] & visible
    trim = names["hardware"] & visible
    detached = oldfeet & ~feet
    # A broad neutral accessory abutting a drape is evidence of cloth.
    # Metallic or saturated trimmings stay out of the white fabric sample.
    likely_fabric = (detached | trim) & neutral & (light >= 40)
    radius = max(1, round(0.024 * fw))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    broad = cv2.morphologyEx(np.uint8(likely_fabric), cv2.MORPH_OPEN, k) > 0
    if legs:
        broad &= y > min(j[0][1] for j in legs) - 0.19 * hh
    zone[trim | detached] = ID["trim"]
    cloth |= broad
    zone[cloth & neutral] = ID["white_cloth"]
    zone[cloth & ~neutral] = ID["coloured_cloth"]
    # Do not use long extensions or the train as a contrast model for
    # the lit panel over the torso. This is a sampling partition only.
    shoulders = [_joint(info, k + "_shoulder") for k in ("left", "right")]
    if legs and all(v is not None for v in shoulders):
        upper = np.mean(shoulders, axis=0)
        lower = 0.5 * (legs[0][0] + legs[1][0])
        span = float(np.linalg.norm(shoulders[1] - shoulders[0]))
        if span > 0.04 * hh and lower[1] > upper[1]:
            u = np.clip((y - upper[1]) / (lower[1] - upper[1]), 0, 1)
            spine = upper[0] + u * (lower[0] - upper[0])
            off_body = (np.abs(x - spine) > 1.24 * span) | (y > lower[1] + 0.124 * hh)
            zone[off_body & (zone == ID["white_cloth"])] = ID["draped_cloth"]
    skin = names["skin"] & visible
    face = skin & np.isin(labels, [i for i, k in enumerate(PART_NAMES) if k in ("face", "neck")])
    leg = skin & np.isin(labels, [i for i, k in enumerate(PART_NAMES) if k == "leg"])
    zone[skin] = ID["arm"]
    zone[face] = ID["face"]
    zone[leg] = ID["leg"]
    if legs:
        nearer = legs[0][3] <= legs[1][3]
        zone[leg & nearer] = ID["leg_left"]
        zone[leg & ~nearer] = ID["leg_right"]
    hair = names["hair"] & visible
    focus = info.get("face", {})
    if "eye_mid" in focus:
        cx, cy = focus["eye_mid"]
        radius = np.hypot((x - cx) / fw, (y - cy + 0.32 * fw) / (1.08 * fw))
        head = radius < 0.94
        if depth is not None and depth.shape == labels.shape:
            central = hair & (radius < 0.72)
            far = hair & (radius > 1.25)
            if central.sum() >= 64 and far.sum() >= 64:
                near_d, far_d = np.median(depth[central]), np.median(depth[far])
                if near_d > far_d + 0.06:
                    # Reject long locks behind the face. Keep a braid hanging
                    # in front of the chest when nearer than the rear mass.
                    forward = depth > far_d + 0.61 * (near_d - far_d)
                    head = (forward & (radius < 1.94)) | (
                        (radius < 0.82) & (depth > far_d + 0.26 * (near_d - far_d))
                    )
        # The face parser sometimes owns the tips of a lock over the cheek.
        # Only take them back when the lock's hue and adjacency both agree.
        ref = _dominant_hue(hsv, hair & head)
        skin_ref = _dominant_hue(hsv, skin)
        if ref is not None and (skin_ref is None or abs((ref - skin_ref + 180) % 360 - 180) > 45):
            supported = (np.abs((hsv[:, :, 0] - ref + 180) % 360 - 180) < 31) & (hsv[:, :, 1] > 0.115)
            eyes = np.zeros_like(face)
            for item in focus.get("eyes", []):
                l, t, r, b = item["box"]
                eyes[t:b, l:r] = True
            edge = cv2.distanceTransform(np.uint8(~hair), cv2.DIST_L2, 5)
            hair |= supported & face & head & ~eyes & (edge < 0.095 * fw)
        zone[hair & head] = ID["front_hair"]
        zone[hair & ~head] = ID["back_hair"]
    else:
        zone[hair] = ID["back_hair"]
    return zone, {
        "leg_corridor": bool(legs),
        "face_located": "eye_mid" in focus,
        "prior_foot_pixels": int((oldfeet & (alpha >= 230)).sum()),
        "foot_pixels": int((feet & (alpha >= 230)).sum()),
        "foot_to_white_cloth": int(
            (detached & np.isin(zone, [ID["white_cloth"], ID["draped_cloth"]]) & (alpha >= 230)).sum()
        ),
        "foot_to_draped_cloth": int((detached & (zone == ID["draped_cloth"]) & (alpha >= 230)).sum()),
        "foot_to_unresolved_trim": int((detached & (zone == ID["trim"]) & (alpha >= 230)).sum()),
        "opaque_foreground": int((visible & (alpha >= 230)).sum()),
    }
