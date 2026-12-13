"""Fit a variable-width SVG wash to one observed cloth edge or hair lock.

Coordinates in a job are always on the original canvas. Resampling, separation of
the two banks and colour fitting happen exclusively in the expanded local crop.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from colorfix import from_lab, to_lab
from fold_study import CLOTH, relation
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shadow_color import remove_islands, screening
from svg_repair import Skip, color, document, point, render

MODES = ("turn", "contact", "bounce", "highlight")
STYLES = ("hybrid", "cel", "wash")
HAIR = ("hair", "braid", "bangs")


def read_guide(path, digest, size):
    if path is None:
        return {"pins": {}, "strokes": []}
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(spec, dict)
        or spec.get("schema") != "paint-form-1"
        or spec.get("source_sha256") != digest
    ):
        raise ValueError("Form guide belongs to a different source or schema")
    pins, strokes = spec.get("pins"), spec.get("strokes")
    if (
        not isinstance(pins, dict)
        or not isinstance(strokes, list)
        or not all(isinstance(v, dict) for v in strokes)
    ):
        raise ValueError("Form guide requires pins and strokes")

    def valid_point(xy):
        return (
            isinstance(xy, list)
            and len(xy) == 2
            and all(type(x) is int and 0 <= x < n for x, n in zip(xy, size))
        )

    def valid_id(name):
        return isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,24}", name)

    def number(v):
        return type(v) in (float, int) and np.isfinite(v)

    for name, pin in pins.items():
        if not valid_id(name) or not isinstance(pin, dict) or not valid_point(pin.get("at")):
            raise ValueError("Invalid form support")
        if (
            not valid_point(pin.get("towards"))
            or pin["towards"] == pin["at"]
            or pin.get("role") not in ("support", "bend", "overlap", "hang", "root")
            or not number(pin.get("reach"))
            or not 0 < pin["reach"] <= max(size)
            or "part_id" in pin
            or "origin" in pin
            or not isinstance(pin.get("joint", ""), str)
        ):
            raise ValueError(f"Check support geometry: {name}")
    seen = set()
    for s in strokes:
        if not isinstance(s, dict) or not valid_id(s.get("id")) or s["id"] in seen:
            raise ValueError("Each stroke needs a unique ID")
        seen.add(s["id"])
        pts = s.get("points")
        if (
            not isinstance(pts, list)
            or not 2 <= len(pts) <= 64
            or not all(map(valid_point, pts))
            or any(a == b for a, b in itertools.pairwise(pts))
        ):
            raise ValueError("Expected a path of 2..64 distinct consecutive in-canvas points")
        if "width_ratio" in s and (
            not isinstance(s["width_ratio"], list)
            or len(s["width_ratio"]) != len(pts)
            or any(not number(v) or not 0.35 <= v <= 1.25 for v in s["width_ratio"])
        ):
            raise ValueError("Invalid local width profile")
        if "lock" in s and (type(s["lock"]) is not int or not 0 < s["lock"] <= 65535):
            raise ValueError("Invalid lock ID")
        if (
            not isinstance(s.get("pin"), str)
            or s.get("pin") not in pins
            or s.get("part") not in (*HAIR, *CLOTH)
            or s.get("mode") not in MODES
            or type(s.get("side")) is not int
            or s.get("side") not in (-1, 1)
            or not number(s.get("width"))
            or not 1 <= s["width"] <= min(size) * 0.16
            or not number(s.get("amount"))
            or not 0 <= s["amount"] <= 1
        ):
            raise ValueError(f"Check form stroke {s['id']}")
    return spec


@dataclass
class Stroke:
    spec: dict
    pin: dict
    box: tuple
    address: str

    def mask(self):
        l, t, r, b = self.box
        target = np.zeros((b - t, r - l), np.uint8)
        path = np.int32(self.spec["points"]) - np.int32([l, t])
        cv2.polylines(target, [path], False, 1, 2 * int(np.ceil(self.spec["width"] * 1.6 + 2)))
        return target != 0


def jobs(guide, pins, grid):
    result = []
    for s in guide["strokes"]:
        pts = np.int32(s["points"])
        pad = int(np.ceil(s["width"] * 1.6 + 2))
        l, t = np.maximum(pts.min(0) - pad, 0)
        r, b = np.minimum(pts.max(0) + pad + 1, [grid.width, grid.height])
        box = tuple(map(int, (l, t, r, b)))
        address = grid.locate(*map(int, pts[len(pts) // 2]))
        stroke = Stroke(s, pins[s["pin"]], box, address)
        result.append((s["mode"], box, stroke, address))
    return result


def _resample(points, step):
    dist = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    if dist[-1] < max(7, step * 3):
        raise Skip("short path")
    if dist[-1] > np.linalg.norm(points[-1] - points[0]) * 2.4:
        raise Skip("split the path at its turning point")
    t = np.linspace(0, 1, min(512, max(9, round(dist[-1] / step))))
    line = PchipInterpolator(dist / dist[-1], points)(t)
    return t, line


def _normals(line):
    v = np.gradient(line, axis=0)
    return np.stack((-v[:, 1], v[:, 0]), axis=1) / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)


def _sample(image, xy):
    h, w = image.shape[:2]
    x = np.rint(xy[..., 0]).astype(int).clip(0, w - 1)
    y = np.rint(xy[..., 1]).astype(int).clip(0, h - 1)
    return image[y, x]


def _align(line, lab, region, width, bank=0):
    """Dynamic programming across short normals, with a displacement and curvature cost."""
    radius = max(2, min(24, round(0.5 * width)))
    if bank:
        radius = max(3, min(44, round(0.90 * width)))
    offsets = np.arange(-radius, radius + 1)
    n = _normals(line)
    grid = line[:, None, :] + n[:, None, :] * offsets[None, :, None]
    blur = cv2.GaussianBlur(lab, (0, 0), max(0.65, width * 0.045))
    step = n[:, None, :] * max(1.3, width * 0.11)
    difference = _sample(blur, grid + step) - _sample(blur, grid - step)
    edge = np.sqrt(difference[..., 0] ** 2 + 0.24 * np.sum(difference[..., 1:] ** 2, axis=2))
    evidence = np.minimum(edge / 7.0, 1.0) - 0.42 * (offsets / radius) ** 2
    if bank:
        drop = np.clip(-difference[..., 0] * bank / 5.5, -0.7, 1.0)
        evidence = drop - 0.24 * (offsets / radius) ** 2
    evidence[~_sample(region, grid)] -= 2.0
    prev = evidence[0].copy()
    penalties = 0.09 * (offsets[:, None] - offsets[None, :]) ** 2 / max(1.0, radius * 0.22)
    history = []
    for row in evidence[1:]:
        choices = prev[:, None] - penalties
        history.append(np.argmax(choices, axis=0))
        prev = choices.max(axis=0) + row
    idx = [int(prev.argmax())]
    for links in reversed(history):
        idx.append(int(links[idx[-1]]))
    idx = np.array(idx[::-1])
    shift = gaussian_filter1d(offsets[idx].astype(float), 1.2)
    return (
        line + n * shift[:, None],
        float(np.median(edge[np.arange(len(line)), idx])),
        float(abs(shift).max()),
    )


def _support(patch, line, n, spec, part_names):
    width = spec["width"]
    samples = line[:, None, :] + n[:, None, :] * np.float64([0.12, 0.32, 0.57])[None, :, None] * width
    labels = _sample(patch.parts, samples)
    ids = [i for i, nm in part_names.items() if nm == spec["part"]]
    chosen = labels[np.isin(labels, ids)]
    if chosen.size < 0.58 * labels.size:
        raise Skip("requested material is not dominant on this bank")
    part_id = int(np.bincount(chosen).argmax())
    which = labels == part_id
    if which.mean() < 0.52:
        raise Skip("path crosses independent parts")
    z = _sample(patch.depth, samples)
    depth_reference = np.median(z, axis=1)
    if np.max(np.abs(np.diff(depth_reference))) > 0.065:
        raise Skip("path crosses a depth discontinuity")
    return part_id, depth_reference


def _curve(coords):
    """A smooth open cubic spline with endpoint tangents in crop coordinates."""
    tangent = np.gradient(coords, axis=0) / 3.0
    blocks = []
    for i, end in enumerate(coords[1:]):
        blocks.append(f"C{point(coords[i] + tangent[i])} {point(end - tangent[i + 1])} {point(end)}")
    return " ".join(blocks)


def _ribbon_svg(shape, inner, outer, paints):
    p, q = inner[0], inner[-1]
    starts = []
    for fraction, shade in zip(np.linspace(0, 1, len(paints)), paints):
        starts.append(f'<stop offset="{fraction:.5f}" stop-color="{color(shade)}"/>')
    path = f"M{point(p)} {_curve(inner)} L{point(outer[-1])} {_curve(outer[::-1])} Z"
    body = (
        f'<defs><linearGradient id="wash" gradientUnits="userSpaceOnUse" '
        f'x1="{p[0]:.2f}" y1="{p[1]:.2f}" x2="{q[0]:.2f}" y2="{q[1]:.2f}">\n'
        + "\n".join(starts)
        + "\n</linearGradient></defs>\n"
        + f'<path fill="url(#wash)" d="{path}"/>'
    )
    return document(shape, body)


def _pigment(lab, line, normal, width, surface, mode, hair, profiles, part_id):
    """Fit local coloured shadows and reflected light. The reference never supplies literal RGB."""
    samples = line[:, None, :] + normal[:, None, :] * (width * np.linspace(0.16, 0.85, 9)[None, :, None])
    paint = _sample(lab, samples)
    valid = _sample(surface, samples)
    if valid.mean() < 0.30:
        raise Skip("not enough unprotected pigment")
    # Use both banks for the hue shift, avoiding outlines and specular whites.
    opposite = line[:, None, :] - normal[:, None, :] * (width * np.linspace(0.15, 0.6, 9)[None, :, None])
    across = _sample(lab, opposite)
    use = valid & _sample(surface, opposite)
    diff = (paint - across)[use]
    chroma = np.zeros(2)
    if len(diff) > 8:
        sign = np.sign(np.median(diff[:, 0]))
        chroma = np.clip(-sign * np.median(diff[:, 1:], axis=0), -4, 4)
    local = np.empty((len(line), 3))
    good = valid.any(axis=1)
    for i in np.flatnonzero(good):
        local[i] = np.median(paint[i, valid[i]], axis=0)
    for i in range(3):
        local[:, i] = np.interp(np.arange(len(line)), np.flatnonzero(good), local[good, i])
    local = gaussian_filter1d(local, 1.35, axis=0)
    # Colour follows the gradient along the ribbon even for a curved stroke.
    axis = line[-1] - line[0]
    projected = np.sum((line - line[0]) * axis, axis=1) / np.sum(axis**2)
    if np.min(np.diff(projected)) < -0.08:
        raise Skip("non-monotonic shading axis")
    order = projected.argsort()
    bins = np.linspace(0, 1, min(18, max(5, len(line) // 3)))
    base = np.stack([np.interp(bins, projected[order], v[order]) for v in local.T], axis=1)
    native = "chromatic" if np.linalg.norm(np.median(base[:, 1:], axis=0)) > 15 else "neutral"
    profile = profiles.get(f"{part_id}-{native}")
    chromatic_weight = 0.0
    if profile:
        noisy = np.mean(profile["dispersion_ab"])
        chromatic_weight = float(np.clip(0.72 - 0.11 * noisy, 0.16, 0.65))
    target = base.copy()
    if mode in ("bounce", "highlight"):
        if mode == "highlight":
            target[:, 0] += 16
            target[:, 1:] *= 0.73
        else:
            target[:, 0] += 11
            target[:, 1:] -= chroma * 0.32
    else:
        drop = 15 if mode == "contact" else (10 if hair else 12)
        target[:, 0] -= drop
        target[:, 1:] += chroma * 0.42
        # Maintain the hue in deeper values. For neutral hair, favour the
        # existing cool shadow bias if one is visible in the sampled paint.
        tint = np.clip(np.median(base[:, 1:], axis=0) * 0.075, -2.3, 2.3)
        target[:, 1:] += tint
        if profile:
            tint = np.asarray(profile["shadow_ab_per_10L"]) * drop / 10
            target[:, 1:] = (1 - chromatic_weight) * target[:, 1:] + chromatic_weight * (base[:, 1:] + tint)
    target[:, 0] = np.clip(target[:, 0], 2, 100)
    paint = from_lab(target[None])[0]
    return paint, np.round(np.median(target - base, axis=0), 2).tolist(), native


def _field(shape, line, normal):
    # Propagate a nearest centreline index to every point of the local wash.
    h, w = shape
    scale = max(2, int(np.ceil(np.max(np.linalg.norm(np.diff(line, axis=0), axis=1)))) * 2)
    axis = np.arange(len(line))
    dense = np.linspace(0, len(line) - 1, scale * (len(line) - 1) + 1)
    px, py = np.rint([np.interp(dense, axis, v) for v in line.T]).astype(int)
    px, py = px.clip(0, w - 1), py.clip(0, h - 1)
    seed = np.ones((h, w), np.uint8)
    seed[py, px] = 0
    _, labels = cv2.distanceTransformWithLabels(seed, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    offsets = np.zeros(int(labels.max()) + 1)
    offsets[labels[py, px]] = dense
    positions = offsets[labels]
    yy, xx = np.indices(shape)
    signed = sum(
        (grid - np.interp(positions, axis, x)) * np.interp(positions, axis, n)
        for grid, x, n in zip((xx, yy), line.T, normal.T)
    )
    return positions, signed


def paint(patch, stroke, origin, part_names, locks, profiles, style="hybrid"):
    if style not in STYLES:
        raise ValueError("Unknown shadow style")
    spec = stroke.spec
    control = np.float64(spec["points"]) - origin
    width = spec["width"]
    t, line = _resample(control, max(1.5, width * 0.14))
    lab = to_lab(patch.rgb)
    allowed = patch.allowed & (patch.ink < 0.08)
    hair = spec["part"] in HAIR
    region = np.isin(patch.parts, [i for i, n in part_names.items() if n == spec["part"]])
    automated = "edges" in spec or "lock" in spec
    align_side = spec["side"] if "edges" in spec and spec["mode"] == "turn" else 0
    initial = line
    line, edge, _ = _align(line, lab, region, width, align_side)
    if spec["mode"] == "highlight" or "lock" in spec:
        # The detected ridge follows a lock profile. Do not shift it to a competing stripe.
        line = initial
    if automated:
        line = gaussian_filter1d(line, 1.15 if not hair else 1.9, axis=0, mode="nearest")
    normal = _normals(line) * spec["side"]
    part_id, z = _support(patch, line, normal, spec, part_names)
    surface = allowed & (patch.parts == part_id)
    mode = spec["mode"]
    # A blue stripe on a white dress can have the same brightness jump as
    # a fold. Require a modest chromatic change across an unbroken cloth face.
    side_samples = normal * (0.37 * width)
    across = _sample(lab, line + side_samples) - _sample(lab, line - side_samples)
    light_step = abs(float(np.median(across[:, 0])))
    pigment_step = float(np.median(np.linalg.norm(across[:, 1:], axis=1)))
    if not hair and mode == "turn" and pigment_step > np.clip(0.50 * light_step + 1.5, 6.5, 12.0):
        raise Skip("colour boundary stronger than the cloth shading cue")
    if mode == "contact" and edge < 1.4:
        raise Skip("no supported contact edge")
    start = np.float64(line[0]) + origin
    end = np.float64(line[-1]) + origin
    pin = stroke.pin
    distance = min(np.linalg.norm(start - pin["at"]), np.linalg.norm(end - pin["at"]))
    if distance > pin["reach"]:
        raise Skip("outside support reach")
    evidence = relation(start, end, {spec["pin"]: pin}, 1)
    direction = _normals(line)[..., ::-1] * np.array([1.0, -1.0])
    matches = []
    if not hair:
        if pin.get("part_id") and pin["part_id"] != part_id:
            raise Skip("support belongs to a different piece of cloth")
        if evidence["kind"] == "unknown":
            raise Skip("direction unsupported by seam or bend")
    else:
        if pin["role"] != "root":
            raise Skip("missing lock root")
        axis = np.subtract(pin["towards"], pin["at"])
        axis = axis / np.linalg.norm(axis)
        alignment = float(np.median(np.abs(np.sum(direction * axis, axis=1))))
        if alignment < 0.60:
            raise Skip("stroke does not follow the hair flow")
        probes = _sample(locks, line + normal * width * 0.35)
        hits = probes[probes > 0]
        if hits.size < 0.3 * len(probes):
            raise Skip("weak lock coverage")
        matches = [int(i) for i in np.unique(hits) if np.sum(hits == i) >= 0.08 * len(probes)]
        if not matches:
            raise Skip("fragmented locks")
        if "lock" in spec:
            if spec["lock"] not in matches:
                raise Skip("fitted path left its detected lock")
            matches = [spec["lock"]]
        surface &= np.isin(locks, matches)
        evidence = {"kind": "hair", "support": spec["pin"], "agreement": round(alignment, 3)}
    surface = screening(lab, surface, line, normal, width, _sample)
    palette, delta, family = _pigment(lab, line, normal, width, surface, mode, hair, profiles, part_id)
    # Asymmetry keeps hard contact on the shadow-facing side. The opposite
    # shoulder feathers smoothly and both ends taper to a point.
    taper = np.sin(np.pi * t).clip(0) ** (0.75 if hair else 0.56)
    taper *= 1.06 - 0.22 * t
    if mode in ("bounce", "highlight"):
        taper = taper**1.35
    if "width_ratio" in spec:
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(control, axis=0), axis=1))]
        taper *= np.interp(t, arc / arc[-1], spec["width_ratio"])
    # Hold registration and palette constant. Only the edge envelope changes.
    # Cel shapes separate planes; broader washes fade across the shadow bank.
    span = {"cel": 0.72, "wash": 1.17, "hybrid": 1.0}[style]
    extent = span * width * taper
    inner = line + 0.5
    outer = inner + normal * extent[:, None]
    if mode in ("bounce", "highlight"):
        inner -= normal * extent[:, None] * 0.5
        outer -= normal * extent[:, None] * 0.5
    keys = np.unique(np.rint(np.linspace(0, len(line) - 1, min(42, len(line)))).astype(int))
    svg = _ribbon_svg(surface.shape, inner[keys], outer[keys], palette)
    vector = render(svg)
    positions, d = _field(surface.shape, line, normal)
    u = positions / (len(line) - 1)
    band = np.interp(positions, np.arange(len(line)), extent)
    if mode in ("bounce", "highlight"):
        d += 0.5 * band
    fraction = np.clip(d / np.maximum(band, 1), 0, 1)
    softness = 0.052 if mode == "contact" else (0.1 if hair else 0.14)
    if mode == "contact" and automated:
        # Crisp paired edges support a steeper contact. A soft existing
        # penumbra should not gain a new hard seam.
        softness = float(np.clip(0.17 - 0.008 * edge, 0.045, 0.14))
    rise = np.clip((d + 0.35) / np.maximum(1, band * softness), 0, 1)
    fall = (1 - fraction**1.42) ** 2
    if mode in ("bounce", "highlight"):
        fall = np.sin(np.pi * fraction) ** 1.25
    if style == "cel":
        rise = np.clip((d + 0.15) / 1.2, 0, 1)
        fall = np.clip((band - d + 0.15) / 1.55, 0, 1)
        weight = rise * fall * np.sin(np.pi * u).clip(0) ** 0.28 * 0.9
    elif style == "wash":
        rise = np.clip((d + 0.15) / np.maximum(2, band * 0.22), 0, 1)
        fall = (1 - fraction**1.2) ** 2.6
        if mode in ("bounce", "highlight"):
            fall = np.sin(np.pi * fraction) ** 1.8
        weight = rise * fall * np.sin(np.pi * u).clip(0) ** 0.56 * 0.82
    else:
        weight = rise * fall * np.sin(np.pi * u).clip(0) ** 0.46
    # Taper against protection and avoid crossing depth or pigment boundaries.
    local_z = np.interp(positions, np.arange(len(line)), z)
    safe = surface & (np.abs(patch.depth - local_z) < 0.062)
    dist = cv2.distanceTransform(np.uint8(safe), cv2.DIST_L2, 5)
    weight *= np.clip(dist / max(2, width * 0.18), 0, 1)
    brush = vector[..., :3]
    rgb_delta = (brush - patch.rgb) * 255
    change = np.sum(rgb_delta * [0.299, 0.587, 0.114], axis=2)
    wanted = change if mode in ("bounce", "highlight") else -change
    cap = 20 if mode == "contact" else 15
    weight *= np.minimum(1, cap / np.maximum(wanted, 1))
    weight *= (wanted > 1.5) & (wanted < 66) & (np.max(abs(rgb_delta), axis=2) < 86)
    weight *= vector[..., 3] * spec["amount"]
    if automated and mode == "turn":
        # A fitted path can drift by a few pixels where the line bends.
        # Fade out any sample that still has the lit bank's value.
        offsets = normal * max(2, width * 0.37)
        dark = _sample(lab, line + offsets)[:, 0]
        lit = _sample(lab, line - offsets)[:, 0]
        lit_y = np.interp(positions, np.arange(len(line)), lit)
        step = np.interp(positions, np.arange(len(line)), lit - dark)
        valid = np.clip((lit_y - lab[..., 0] - 0.07 * step) / np.maximum(1.0, 0.6 * step), 0, 1)
        weight *= np.where(step > 1.45, valid, np.clip(0.64 + 0.13 * step, 0.08, 1.0))
    weight *= safe & patch.target
    weight = remove_islands(weight, width)
    if np.sum(weight > 0.035) < 8:
        raise Skip("insufficient tonal or geometric evidence")
    return (
        svg,
        brush,
        weight.astype(np.float32),
        {
            "stroke_id": spec["id"],
            "style": style,
            "material": spec["part"],
            "part_id": part_id,
            "lock_ids": matches,
            "alignment": evidence,
            "edge_L": round(edge, 3),
            "max_shift_px": round(float(np.max(np.linalg.norm(line - initial, axis=1))), 2),
            "pigment_delta_lab": delta,
            "bank_delta_chroma": round(pigment_step, 3),
            "colour_family": family,
            "measured_palette": f"{part_id}-{family}" in profiles,
            "matched_path": np.round(line[keys] + origin, 2).tolist(),
            "width": width,
            "amount": spec["amount"],
        },
    )
