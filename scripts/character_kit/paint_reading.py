"""Measure lighting locally, treating depth, material colour and drawing as distinct evidence."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import accents, brush
from .observe import digest, hex_value, models_at, observe, read, rgba, save, write
from .surfaces import ID, NAMES, _full_width, zones

ROLES = (
    "excluded",
    "light",
    "modelled",
    "shade",
    "deep",
    "line",
    "light_accent",
    "chroma_accent",
    "facial_detail",
    "unconfirmed",
)
ROLE = {s: i for i, s in enumerate(ROLES)}


def channels(rgb):
    rgb = np.float32(rgb) / 255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    return lab[:, :, 0], np.linalg.norm(lab[:, :, 1:], axis=2), cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 1]


def _inner(mask, w):
    return cv2.erode(np.uint8(mask), np.ones((2 * w + 1,) * 2, np.uint8)) > 0


def accent_fields(raw, ids, info, ink):
    """Return a lighting-role plate and supporting local colour contrasts."""
    L, C, S = channels(raw[:, :, :3])
    h, w = ids.shape
    solid = (raw[:, :, 3] >= 230) & (ids > 0)
    fw = _full_width(info, ids)
    r = max(2, round(0.024 * fw))
    support = np.zeros_like(ids)
    axes = np.zeros_like(ids)
    if ink.size:
        x, y = ink[:, :2].astype(int).T
        axes[y, x] = 1
    axes = cv2.dilate(axes, np.ones((3, 3), np.uint8)) > 0
    # A contour has a dark centre and a lighter bank on each side.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r * 2 + 1,) * 2)
    trough = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, kernel)
    line = (trough > 7) & axes & solid
    face = info.get("face", {})
    points = np.asarray(face.get("points", []))
    if len(points) >= 23:
        for group in (points[11:17], points[17:23]):
            hull = cv2.convexHull(np.int32(np.rint(group[:, :2])))
            cv2.fillConvexPoly(support, hull, 1)
        # Avoid labelling the cheek below a rectangular eye crop as iris.
        pad = max(1, round(0.012 * fw))
        support = cv2.dilate(support, np.ones((2 * pad + 1,) * 2, np.uint8))
    else:
        for eye in face.get("eyes", []):
            l, t, x1, y1 = eye["box"]
            support[t:y1, l:x1] = 1
    roles = np.zeros_like(ids)
    # Same-surface averages exclude neighbouring metal, skin, the page and ink.
    # An annulus, not a square containing the dab, is the comparison colour.
    contrasts = np.zeros((h, w, 3), np.float32)
    inner = max(2, round(0.04 * fw))
    outer = max(inner + 3, round(0.14 * fw))

    def ring(f):
        def sums(radius):
            return cv2.boxFilter(
                f, -1, (2 * radius + 1,) * 2, normalize=False, borderType=cv2.BORDER_CONSTANT
            )

        return sums(outer) - sums(inner)

    for k, key in enumerate(NAMES[1:], 1):
        mask = (ids == k) & solid
        usable = mask & ~line & ~(support > 0)
        if not usable.any():
            continue
        js, is_ = np.nonzero(mask)
        sl = np.s_[js.min() : js.max() + 1, is_.min() : is_.max() + 1]
        valid = usable[sl]
        den = ring(valid.astype("f"))
        enough = (den > max(12, ((2 * outer + 1) ** 2 - (2 * inner + 1) ** 2) * 0.27)) & valid
        for j, v in enumerate((L, C, S)):
            plane = v[sl]
            local = ring(plane * valid) / np.maximum(den, 1)
            contrasts[sl][enough, j] = plane[enough] - local[enough]
        q = float(np.percentile(L[usable], 80))
        gap = q - L[sl]
        band = roles[sl]
        band[valid] = ROLE["light"]
        band[valid & (gap > (8.0 if "hair" in key else 4.5))] = ROLE["modelled"]
        band[valid & (gap > 17)] = ROLE["shade"]
        band[valid & (gap > 33)] = ROLE["deep"]
        dl, dc, ds = contrasts[sl].transpose(2, 0, 1)
        # Darker pigment may have higher S only because V fell. A chromatic
        # glint must independently increase C* and remain close in L*.
        vivid = enough & (dl >= -2.5) & (dc > 7.0) & (ds > 0.093) & (L[sl] > max(q - 14, 60))
        # A pale glint is compact on at least one axis, not an ordinary
        # fill adjoining a dark edge.
        light = enough & (dl > 5.5) & (L[sl] > max(67, q - 2)) & (ds < 0.045)
        white = cv2.morphologyEx(L[sl], cv2.MORPH_TOPHAT, kernel)
        light &= white > 3.7
        interior = _inner(mask[sl], max(1, r // 2))
        band[light & interior] = ROLE["light_accent"]
        band[vivid & interior] = ROLE["chroma_accent"]
    # Exclude eyes and eyelashes from skin and hair statistics.
    roles[line] = ROLE["line"]
    roles[(support > 0) & solid] = ROLE["facial_detail"]
    front = (ids == ID["front_hair"]) & (roles == ROLE["chroma_accent"])
    roles[front & ~accents.coherent(front, info)] = ROLE["unconfirmed"]
    return roles, contrasts


def _stats(rgb):
    L, C, S = channels(rgb[:, None])

    def q(v):
        return np.percentile(v, [10, 50, 90]).round(3).tolist()

    lp = q(L)
    # A real swatch nearest the joint median, not a fabricated average.
    target = np.median(rgb, axis=0)
    x = np.argmin(np.abs(rgb - target).sum(1))
    return {
        "n": len(rgb),
        "sample": hex_value(rgb[x]),
        "L": lp,
        "C": q(C),
        "S": q(100 * S),
        "contrast_L": round(lp[2] - lp[0], 3),
    }


def _summarize(native, ids, roles, contrasts, info):
    sx, sy = native.shape[1] / ids.shape[1], native.shape[0] / ids.shape[0]
    y, x = np.where(roles > 0)
    ny = np.floor((y + 0.5) * sy).astype(int)
    nx = np.floor((x + 0.5) * sx).astype(int)
    pixels = native[ny, nx]
    valid = pixels[:, 3] >= 230
    role = roles[y, x]
    mark = ids[y, x]
    areas = {}
    for k, key in enumerate(NAMES[1:], 1):
        use = valid & (mark == k)
        if use.sum() < 50:
            continue
        base = use & (role <= ROLE["deep"])
        if base.sum() < 32:
            continue
        area = {"samples": int(use.sum()), "body": _stats(pixels[base, :3]), "roles": {}}
        for j, rname in enumerate(ROLES[1:], 1):
            at = use & (role == j)
            if at.sum() < 6:
                continue
            item = _stats(pixels[at, :3])
            item["fraction"] = round(float(at.sum() / use.sum()), 6)
            if rname in ("chroma_accent", "light_accent"):
                change = contrasts[y[at], x[at]]
                item["local_delta_L_C_S"] = np.median(change * [1, 1, 100], axis=0).round(3).tolist()
            area["roles"][rname] = item
        areas[key] = area
    return areas


def _side_lighting(areas):
    # Side here always means screen side, not anatomical laterality.
    rows = [areas.get("leg_" + k, {}) for k in ("left", "right")]
    if not all(rows):
        return {"state": "insufficient"}
    dark = [sum(q["roles"].get(key, {}).get("fraction", 0.0) for key in ("deep", "shade")) for q in rows]
    return {
        "state": "asymmetric" if abs(dark[0] - dark[1]) > 0.16 else "comparable",
        "darker_side": ("left" if dark[0] > dark[1] else "right") if abs(dark[0] - dark[1]) > 0.16 else None,
        "fraction_left": round(dark[0], 5),
        "fraction_right": round(dark[1], 5),
        "transfer": "Do not reproduce a shadow location without matching overlap and a receiving surface.",
    }


def study(master, raw, labels, info, depth=None, output=None, reserved=None):
    native = np.asarray(master)
    if list(native.shape[:2][::-1]) != list(info["original_size"]) or list(labels.shape[::-1]) != list(
        info["analysis_size"]
    ):
        raise ValueError("Mismatched appearance profile")
    ids, correction = zones(raw, labels, info, depth)
    if reserved is not None:
        if reserved.shape != ids.shape:
            raise ValueError("Misaligned object mask")
        correction["reserved_pixels"] = int((reserved & (ids > 0)).sum())
        ids[reserved] = 0
    pens, ink, edges = brush.measure(native, raw, ids)
    roles, local = accent_fields(raw, ids, info, ink)
    areas = _summarize(native, ids, roles, local, info)
    doc = {
        "source_sha256": info["source_sha256"],
        "analysis_size": info["analysis_size"],
        "original_size": info["original_size"],
        "units": "sRGB, native pixel centres, L* and C* in Lab, HSV saturation in percent",
        "rank_order": [10, 50, 90],
        "ink_edge_order": [25, 50, 75],
        "profiles": "Coordinates on analysis grid. Native line width at half of the darker bank. Shadow width at 10-90 percent of transition.",
        "surface_names": NAMES,
        "role_names": ROLES,
        "ownership": correction,
        "regions": areas,
        "strokes": pens,
        "leg_lighting": _side_lighting(areas),
        "fringe_accent": accents.geometry((ids == ID["front_hair"]) & (roles == ROLE["chroma_accent"]), info),
        "limits": "Paint roles are measured candidates, not recovered layers. Point counts are correlated profile samples. Only shared surfaces are comparable.",
    }
    if output is not None:
        out = Path(output)
        out.mkdir(parents=True, exist_ok=False)
        save(out / "surfaces.png", ids)
        save(out / "roles.png", roles)
        np.savez_compressed(
            out / "profiles.npz",
            ink=ink,
            shadow=edges,
            columns=np.array(["x", "y", "region", "width_native", "width_at_1936", "delta_L"]),
        )
        doc["files"] = {name: digest(out / name) for name in ("surfaces.png", "roles.png", "profiles.npz")}
        write(out / "reading.json", doc)
    return doc, ids, roles


def analyze(source, out, models):
    master, raw, maps, info = observe(source, models_at(models))
    doc, _, _ = study(master, raw, maps["labels"], info, maps["depth"], out)
    return {
        "regions": list(doc["regions"]),
        "ownership": doc["ownership"],
        "leg_lighting": doc["leg_lighting"],
    }


def prepared(folder, path, out=None, reserved=None):
    base = Path(folder)
    info = read(base / "reading.json")
    if digest(path) != info["source_sha256"]:
        raise ValueError("The study needs the original file")
    with Image.open(base / "material_id.png") as f, Image.open(base / "depth.png") as d:
        return study(
            rgba(path),
            np.asarray(rgba(base / "working.png")),
            np.asarray(f),
            info,
            np.float32(d) / 65535,
            out,
            reserved,
        )


def differences(reference, observed):
    """Report like-for-like evidence. A missing surface has no numerical score."""
    pairs = {}
    for name, src in reference["regions"].items():
        dst = observed["regions"].get(name)
        if not dst:
            pairs[name] = {"state": "unresolved"}
            continue
        rows = {}
        for role, anchor in src["roles"].items():
            sample = dst["roles"].get(role)
            if not sample or min(anchor["n"], sample["n"]) < 16:
                rows[role] = {"state": "unresolved"}
                continue
            values = {k: round(sample[k][1] - anchor[k][1], 3) for k in ("L", "S", "C")}
            rows[role] = {
                "state": "observed",
                "median_output_minus_reference": values,
                "support": [anchor["n"], sample["n"]],
            }
        pairs[name] = rows
    return {
        "style_sha256": reference["source_sha256"],
        "output_sha256": observed["source_sha256"],
        "method": "Matching optical roles. S differences in percentage points. Diagrammatic comparisons only.",
        "regions": pairs,
    }
