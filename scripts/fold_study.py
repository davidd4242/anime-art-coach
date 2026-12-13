"""Inspect visible cloth edges in relation to projected joints and attachment points."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import ImageDraw, ImageFont
from studio_grid import badge

CLOTH = frozenset(
    ("top", "dress", "skirt", "sleeve", "frill", "scarf", "bodice", "apron", "ribbon", "collar", "pants")
)
STYLES = {
    "pull": "#017c77",
    "compression": "#aa4769",
    "drape": "#4c61be",
    "overlap": "#994807",
    "unknown": "#576271",
}


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-6)


def anchors(joints, guide):
    """Joint axes are priors. Reject unreliable links rather than extrapolating hidden arms."""
    result = {}
    for side in ("left", "right"):
        for part, other in (("shoulder", "elbow"), ("elbow", "wrist"), ("hip", "knee"), ("knee", "ankle")):
            name = side + "_" + part
            point = joints.get(name, {})
            if point.get("status") != "projected":
                continue
            entry = {
                "at": point["xy"],
                "origin": "pose",
                "role": "bend" if part in ("elbow", "knee") else "support",
            }
            endpoint = joints.get(side + "_" + other, {})
            if endpoint.get("status") == "projected":
                entry["towards"] = endpoint["xy"]
            result[name] = entry
    for label, pin in guide.get("pins", {}).items():
        result[label] = {**pin, "origin": "guide"}
    return result


def attach(pins, ids, names):
    """Associate guide supports with their own piece, including pins placed near a seam."""
    for pin in pins.values():
        if pin["origin"] != "guide" or pin["role"] == "root":
            continue
        x, y = pin["at"]
        r = max(5, round(min(ids.shape) * 0.009))
        z = ids[max(y - r, 0) : y + r + 1, max(x - r, 0) : x + r + 1]
        counts = np.bincount(z.ravel())
        parts = [k for k, v in enumerate(counts) if v and names.get(k) in CLOTH]
        if parts:
            pin["part_id"] = int(max(parts, key=lambda k: counts[k]))


def _flare(mask, ink=None):
    """Estimate the narrow support and open end of a downward flared, contiguous sleeve."""
    ys, xs = np.nonzero(mask)
    if len(xs) < max(400, mask.size * 0.001):
        return None
    # Use the main axis instead of canvas rows so an angled cuff has true cross sections.
    xy = np.column_stack((xs, ys)).astype(np.float64)
    center = xy.mean(axis=0)
    xy -= center
    values, axes = np.linalg.eigh(np.cov(xy.T))
    axis = axes[:, 1]
    if abs(axis[1]) < 0.68 or values[1] < 1.85 * values[0]:
        return None
    if axis[1] < 0:
        axis = -axis
    across = np.array([-axis[1], axis[0]])
    height = np.sum(xy * axis, axis=1)
    lateral = np.sum(xy * across, axis=1)
    low, high = np.percentile(height, [0.5, 99.5])
    step = (high - low) / 20
    if step < 3:
        return None
    # The rounded end caps bias widths down. Exclude the first/last two strips.
    widths, midpoints = {}, {}
    rows = np.floor((height - low) / step).astype(int)
    lines = None if ink is None else ink[ys, xs] >= 0.08
    for i in range(2, 18):
        take = rows == i
        strip = lateral[take]
        # A coarse sleeve polygon can enclose a bracelet. Stop above the
        # open section when dense linework interrupts an otherwise solid strip.
        if len(strip) < 5 * step or (lines is not None and np.mean(lines[take]) > 0.22):
            continue
        a, b = np.percentile(strip, [2, 98])
        width = b - a
        if width < 5 or len(strip) < 0.72 * width * step:
            continue
        mid = np.rint(center + (low + (i + 0.5) * step) * axis + (a + b) / 2 * across).astype(int)
        if 0 <= mid[0] < mask.shape[1] and 0 <= mid[1] < mask.shape[0] and mask[mid[1], mid[0]]:
            widths[i], midpoints[i] = width, mid
    # Do not project across a gap, decoration, or the junction of two silhouettes.
    first = 1 + max((i for i in range(2, 18) if i not in widths), default=1)
    if first > 8:
        return None
    neck = min(widths[i] for i in range(first, 10))
    start = next(i for i in range(first, 10) if widths[i] <= 1.12 * neck)
    near = np.median([widths[i] for i in range(start, start + 3)])
    far = np.median([widths[i] for i in range(14, 18)])
    if far < 1.24 * near or far > (high - low) * 0.92:
        return None
    tip = midpoints[16]
    delta = tip - midpoints[start]
    span = float(np.linalg.norm(delta))
    if span < 0.32 * (high - low) or delta[1] < 0.66 * span:
        return None
    # A short constriction at a cuff or a bent silhouette can mimic a flare.
    # Require a sustained increase along a continuous corridor inside the cloth.
    sequence = np.array([widths[i] for i in range(start, 18)])
    if np.median(sequence[len(sequence) // 2 :]) < 1.15 * np.median(sequence[: len(sequence) // 2]):
        return None
    x, y = np.rint(np.linspace(midpoints[start], tip, 1 + math.ceil(span))).astype(int).T
    if not np.all(mask[y, x]):
        return None
    return {
        "at": midpoints[start].tolist(),
        "towards": tip.tolist(),
        "reach": round(min(1.26 * span, max(mask.shape)), 2),
        "widths_px": [round(float(near), 1), round(float(far), 1)],
    }


def sleeve_supports(pins, ids, names, eligible, ink=None):
    """Only an eligible sleeve can provide a local support. An artist pin takes precedence."""
    occupied = {p.get("part_id") for p in pins.values() if p["origin"] == "guide"}
    for part, label in names.items():
        if label != "sleeve" or part in occupied:
            continue
        mask = ids == part
        if np.any(mask & ~eligible):
            continue
        info = _flare(mask, ink)
        if info is None:
            continue
        near_shoulder = any(
            p["origin"] == "pose"
            and key.endswith("_shoulder")
            and np.linalg.norm(np.subtract(p["at"], info["at"])) < 0.32 * info["reach"]
            for key, p in pins.items()
        )
        name = f"flare{part}"
        if name not in pins:
            pins[name] = dict(
                info, role="support" if near_shoulder else "hang", origin="silhouette", part_id=part
            )


def possible_pins(pins, part_id, name, midpoint, scale):
    local = {
        k: p
        for k, p in pins.items()
        if p.get("part_id") == part_id and p["origin"] in ("guide", "silhouette")
    }
    if local:
        return local
    allow = {
        "sleeve": ("shoulder", "elbow"),
        "pants": ("hip", "knee"),
        "skirt": ("hip",),
        "apron": ("hip",),
        "dress": ("shoulder", "hip"),
        "top": ("shoulder", "elbow"),
        "scarf": ("shoulder",),
    }.get(name, ())
    return {
        k: p
        for k, p in pins.items()
        if p["origin"] == "pose"
        and k.endswith(allow)
        and (not k.endswith("hip") or midpoint[1] >= p["at"][1] - 0.10 * scale)
    }


def relation(start, end, pins, scale):
    """Measure the angle to the radial tension direction and to the limb axis."""
    p, q = np.float64(start), np.float64(end)
    middle = (p + q) / 2
    aim = _unit(q - p)
    candidates = []
    for name, pin in pins.items():
        a = np.float64(pin["at"])
        r = middle - a
        distance = float(np.linalg.norm(r))
        limit = float(pin.get("reach", 0.16 * scale))
        if distance > limit:
            continue
        radial = abs(float(aim @ _unit(r)))
        axis = _unit(np.float64(pin.get("towards", a + [0, 1])) - a)
        along = abs(float(aim @ axis))
        vertical = abs(float(aim[1]))
        role = pin["role"]
        if role == "bend":
            score = max((1 - along) * 0.9, radial * 0.72)
            kind = "compression" if along < 0.57 else "pull"
        elif role == "hang":
            score = 0.5 * vertical + 0.5 * along
            kind = "drape"
        elif role == "overlap":
            score = along
            kind = "overlap"
        else:
            score = radial * 0.74 + along * 0.26
            kind = "pull"
        confidence = score * (1 - 0.48 * distance / limit)
        if pin["origin"] == "pose":
            confidence *= 0.84
        candidates.append((confidence, name, kind, distance, radial, along))
    if not candidates:
        return {"kind": "unknown", "support": None, "agreement": 0.0}
    confidence, name, kind, distance, radial, along = max(candidates)

    def angle(c):
        return round(math.degrees(math.acos(float(np.clip(c, 0, 1)))), 1)

    return {
        "kind": kind if confidence >= 0.40 else "unknown",
        "support": name,
        "agreement": round(confidence, 3),
        "distance_px": round(distance, 2),
        "radial_angle_deg": angle(radial),
        "axis_angle_deg": angle(along),
    }


def folds(rgb, ids, names, depth, ink, pins, grid, eligible=None):
    """Extract line-supported tonal transitions. A single edge is not proof of force."""
    attach(pins, ids, names)
    if eligible is not None:
        sleeve_supports(pins, ids, names, eligible, ink)
    size = min(grid.width, grid.height)
    scale = min(1.0, 1250 / max(grid.width, grid.height))
    w, h = max(1, round(scale * grid.width)), max(1, round(scale * grid.height))
    gray = cv2.cvtColor(cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), 0.78)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD, 0.8, 0.6, 2.0, 22.5, 0.0, 0.45, 1024)
    lines = detector.detect(np.uint8(np.rint(255 * smooth)))[0]
    if lines is None:
        return []
    final = []
    eligibility = np.isin(ids, [k for k, t in names.items() if t in CLOTH])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    for raw in lines.reshape(-1, 4):
        p, q = raw.reshape(2, 2) * [grid.width / w, grid.height / h]
        length = float(np.linalg.norm(q - p))
        if length < max(13, 0.014 * size):
            continue
        delta = _unit(q - p)
        normal = np.array([-delta[1], delta[0]]) * max(3.0, 0.0037 * size)
        steps = np.linspace(p, q, 21)[2:-2]

        def sample(off, steps=steps, normal=normal):
            x, y = np.rint(steps + off * normal).astype(int).T
            return y.clip(0, grid.height - 1), x.clip(0, grid.width - 1)

        center = sample(0)
        if np.mean(eligibility[center]) < 0.88:
            continue
        part = int(np.bincount(ids[center]).argmax())
        if names.get(part) not in CLOTH:
            continue
        a, b = sample(-1), sample(1)
        same = (ids[a] == part) & (ids[b] == part) & (np.abs(depth[a] - depth[b]) < 0.075)
        if same.sum() < 12:
            continue
        bank = (gray[a] - gray[b])[same] * 255
        gap = float(np.median(bank))
        consistency = float(np.mean(bank * np.sign(gap) > 2))
        if not 4 <= abs(gap) <= 90 or consistency < 0.7:
            continue
        ink_fraction = float(np.mean(ink[center] > 0.3))
        if ink_fraction > 0.7:
            continue
        span = max(grid.width, grid.height)
        support = possible_pins(pins, part, names[part], (p + q) / 2, span)
        record = relation(p, q, support, span)
        cx, cy = np.rint((p + q) / 2).astype(int)
        if not (0 <= cx < grid.width and 0 <= cy < grid.height):
            continue
        record.update(
            start=np.rint(p).astype(int).tolist(),
            end=np.rint(q).astype(int).tolist(),
            length_px=round(length, 1),
            grid=grid.locate(int(cx), int(cy)),
            part=names[part],
            part_id=part,
            signed_bank_gap=round(gap, 2),
            agreement_banks=round(consistency, 3),
        )
        final.append(record)
    # Suppress duplicate parallel edges of a narrow line, retaining the longer example.
    chosen = []
    for rec in sorted(final, key=lambda r: -r["length_px"]):
        p, q = np.asarray(rec["start"]), np.asarray(rec["end"])
        midpoint = (p + q) / 2
        duplicate = False
        for old in chosen:
            if old["part_id"] != rec["part_id"]:
                continue
            a, b = np.array(old["start"]), np.array(old["end"])
            axis = _unit(b - a)
            if abs(float(axis @ _unit(q - p))) < 0.94:
                continue
            if (
                abs(float((midpoint - a) @ np.array([-axis[1], axis[0]]))) < 0.006 * size
                and 0 < (midpoint - a) @ axis < old["length_px"]
            ):
                duplicate = True
                break
        if not duplicate:
            rec["id"] = len(chosen) + 1
            chosen.append(rec)
        if len(chosen) >= 160:
            break
    return chosen


def preview(plate, segments, pins):
    im = plate.copy()
    d = ImageDraw.Draw(im, "RGBA")
    pen = max(2, round(min(im.size) / 600))
    font = ImageFont.load_default(size=max(10, min(21, round(min(im.size) / 90))))
    for rec in segments:
        if rec["kind"] == "unknown":
            continue
        ab = [tuple(rec["start"]), tuple(rec["end"])]
        d.line(ab, fill="white", width=2 * pen)
        d.line(ab, fill=STYLES[rec["kind"]], width=pen)
    for name, pin in pins.items():
        x, y = pin["at"]
        radius = pen * (2 if pin["origin"] == "pose" else 3)
        color = {"pose": "#127684", "guide": "#ad4a20", "silhouette": "#74509f", "edge": "#b44272"}[
            pin["origin"]
        ]
        d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline="white", width=2)
        if pin["origin"] != "pose":
            if "towards" in pin:
                end = np.float64(pin["towards"])
                for u in np.arange(0, 1, 0.095):
                    a = np.float64(pin["at"])
                    d.line(
                        [tuple(a + (end - a) * u), tuple(a + (end - a) * (u + 0.055))], fill=color, width=pen
                    )
            badge(d, min(x + radius, im.width - 70), max(0, y - 25), name, font)
    return im
