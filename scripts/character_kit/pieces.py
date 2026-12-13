"""Source-bound semantic cutouts, feature masks and garment ownership."""

from __future__ import annotations

import re

import cv2
import eye_study
import numpy as np
from studio_grid import PART_NAMES, Grid

from .eye_parts import masks as eye_parts
from .geometry import remap, reshape_rgba
from .observe import FEATURES, materials, save, write
from .pigments import palette


def bbox(area):
    x, y, w, h = cv2.boundingRect(np.uint8(area))
    return [x, y, x + w, y + h]


def poly(size, points):
    mask = np.zeros(size, np.uint8)
    cv2.fillPoly(mask, [np.int32(np.rint(points))], 255)
    return mask > 0


def _dilate(mask, r):
    return cv2.dilate(np.uint8(mask), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0


def _stroke(size, points, r):
    mask = np.zeros(size, np.uint8)
    p = np.int32(np.rint(points))
    if len(points) > 1:
        cv2.polylines(mask, [p], False, 1, 2 * r)
    for x, y in p:
        cv2.circle(mask, (int(x), int(y)), int(r), 1, -1)
    return mask > 0


def _region(size, box):
    x, y, r, b = box
    mask = np.zeros(size, bool)
    mask[max(0, int(y)) : max(0, int(b)), max(0, int(x)) : max(0, int(r))] = True
    return mask


def face_masks(raw, info):
    f = info["face"]
    sz = raw.shape[:2]
    if "points" not in f:
        return
    p = np.array(f["points"])
    scale = f["face_width"]
    for name, idx in FEATURES.items():
        if np.median(p[list(idx), 2]) < 0.23:
            continue
        shape = p[list(idx), :2]
        if name.startswith("eye"):
            mask = _dilate(poly(sz, shape[[0, 1, 2, 5, 4, 3]]), max(2, round(0.07 * scale)))
        else:
            mask = _stroke(sz, shape, max(2, round(scale * (0.048 if name == "nose" else 0.04))))
        yield (
            name,
            mask,
            {"kind": "feature", "owner": "face", "method": "28_point_landmarks", "critical": True},
        )
    for j, e in enumerate(f["eyes"]):
        if e["closed_or_narrow"]:
            continue
        x, y, r, b = e["box"]
        rec, zones = eye_study.analyze_eye(np.float32(raw[y:b, x:r, :3]) / 255.0)
        if rec["status"] != "iris":
            continue
        side = "l" if np.mean([x, r]) < f["eye_mid"][0] else "r"
        for key, mask in [("iris", zones > 0), ("pupil", zones == 4), ("catchlight", zones == 5)]:
            if not mask.any():
                continue
            full = np.zeros(sz, bool)
            full[y:b, x:r] = mask
            yield (
                key + "_" + side,
                full,
                {"kind": "eye_detail", "owner": "eye_" + side, "method": "iris_photometry", "critical": True},
            )


def limb_masks(raw, info, labels):
    joints = info["joints"]
    h, w = raw.shape[:2]
    height = info["body_xywh"][3]
    fore = raw[:, :, 3] > 25
    # Split long limbs at their joints, then retain only visible pixels
    # whose material can belong to the selected segment.
    for side in ("left", "right"):
        for name, start, end, width in (
            ("upper_arm", "shoulder", "elbow", 0.04),
            ("forearm", "elbow", "wrist", 0.048),
            ("thigh", "hip", "knee", 0.043),
            ("shin", "knee", "ankle", 0.041),
            ("hand", "elbow", "wrist", 0.033),
            ("foot", "knee", "ankle", 0.043),
        ):
            l, r = [joints.get(side + "_" + k) for k in (start, end)]
            if not l or not r or "uncertain" in (l["status"], r["status"]):
                continue
            a, b = [np.asarray(o["xy"], float) for o in (l, r)]
            v = b - a
            length = np.linalg.norm(v)
            if length < 4:
                continue
            v /= length
            if name in ("foot", "hand"):
                a, b = b - v * 0.012 * height, b + v * (0.098 if name == "foot" else 0.065) * height
            region = _stroke((h, w), [a, b], max(2, round(width * height))) & fore
            if name == "hand":
                keys = ("arm", "hand", "sleeve")
            elif name == "foot":
                keys = ("leg", "boot", "shoe")
            elif name in ("upper_arm", "forearm"):
                keys = ("arm", "sleeve", "ornament", "ribbon", "hand")
            else:
                keys = ("leg", "boot", "shoe")
            owner = np.isin(labels, [i for i, k in enumerate(PART_NAMES) if k in keys])
            yy, xx = np.where(region)
            proj = (xx - a[0]) * v[0] + (yy - a[1]) * v[1]
            region[yy, xx] = (proj > -0.006 * height) & (proj < np.linalg.norm(b - a) + 0.006 * height)
            clipped = region & owner
            if clipped.sum() < 12:
                continue
            yield (
                side + "_" + name,
                clipped,
                {
                    "kind": "limb",
                    "owner": side,
                    "method": "pose_and_material",
                    "critical": False,
                    "position_state": [l["status"], r["status"]],
                    "direction": v.round(4).tolist(),
                    "visible_fraction": round(float(clipped.sum() / max(1, region.sum())), 4),
                },
            )


def objects(raw, maps, info):
    valid = raw[:, :, 3] > 110
    h, w = valid.shape
    n, c, stats, _ = cv2.connectedComponentsWithStats(np.uint8(valid))
    # Preserve disconnected companions and tassels. A new object is
    # distinguished by support, not guessed to be another person.
    if n > 1:
        primary = 1 + np.argmax(stats[1:, 4])
        for j in sorted(range(1, n), key=lambda i: -stats[i, 4])[:18]:
            if j == primary or stats[j, 4] < 0.00027 * h * w:
                continue
            yield (
                "satellite_" + str(j),
                c == j,
                {"kind": "detached", "owner": "figure", "method": "alpha_island", "critical": True},
            )
    layers = maps["labels"]
    hard = np.isin(
        layers,
        [
            i
            for i, k in enumerate(PART_NAMES)
            if k in ("ornament", "ribbon", "tassel", "lace", "collar", "belt")
        ],
    )
    _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(hard & valid))
    for j in sorted(range(1, len(stats)), key=lambda i: -stats[i, 4])[:32]:
        if stats[j, 4] < max(12, 0.000025 * h * w):
            continue
        mask = cc == j
        k = PART_NAMES[int(np.bincount(layers[mask]).argmax())]
        halo = _dilate(mask, max(2, round(h * 0.002))) & ~mask & valid
        near = sorted(
            ((int(v), PART_NAMES[i]) for i, v in enumerate(np.bincount(layers[halo])) if i and v > 0),
            reverse=True,
        )
        yield (
            k + "_" + str(j),
            mask,
            {
                "kind": "accessory",
                "owner": near[0][1] if near else "figure",
                "touches": [s for _, s in near[:4]],
                "method": "segmentation_contact",
                "critical": True,
            },
        )
    garment = materials(layers)["fabric"] | hard
    edges = cv2.Canny(raw[:, :, :3].copy(), 40, 115)
    texture = _dilate((edges > 0) & garment & valid, max(1, round(h / 950)))
    if texture.any():
        yield (
            "garment_lines",
            texture & valid,
            {"kind": "textile", "owner": "garment", "method": "local_contrast", "critical": True},
        )


def vision_masks(raw, observations, source_sha):
    if not observations:
        return
    if observations.get("source_sha256") != source_sha:
        raise ValueError("Vision observations belong to a different source")
    size = np.asarray(observations["size"], float)
    if size.shape != (2,) or not np.isfinite(size).all() or min(size) < 1:
        raise ValueError("Invalid observation size")
    h, w = raw.shape[:2]
    for row in observations["regions"]:
        name = row["id"]
        if not re.fullmatch("[a-z][a-z0-9_-]{0,63}", name):
            raise ValueError("Unsafe region identifier")
        area = np.zeros((h, w), bool)
        for points in row["polygons"]:
            p = np.array(points, float)
            if (
                p.ndim != 2
                or p.shape[1] != 2
                or len(p) < 3
                or not np.isfinite(p).all()
                or np.any((p < 0) | (p > size))
            ):
                raise ValueError("Out-of-frame detail: " + name)
            area |= poly((h, w), p * [w, h] / size)
        if row.get("island"):
            _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(raw[:, :, 3] > 60))
            idx = np.bincount(cc[area], minlength=len(stats))
            idx[0] = 0
            if idx.max() > 0:
                hit = cc == np.argmax(idx)
                if hit.sum() < 2.5 * area.sum():
                    area = hit
        if not (area & (raw[:, :, 3] > 0)).any():
            raise ValueError("Empty detail: " + name)
        yield (
            name,
            area,
            {
                "kind": "vision",
                "owner": row["owner"],
                "method": "vision_polygon",
                "critical": True,
                "relation": row["relation"],
                "description": row["description"],
                "material": row.get("material", "unspecified"),
                "feature_class": row.get("feature_class", "detail"),
            },
        )


def _cut(master, mask, box):
    x, y, r, b = box
    area = mask[y:b, x:r]
    kx = master.width / mask.shape[1]
    ky = master.height / mask.shape[0]
    region = (int(x * kx), int(y * ky), int(np.ceil(r * kx)), int(np.ceil(b * ky)))
    piece = np.array(master.crop(region))
    weight = cv2.resize(np.uint8(area) * 255, piece.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    piece[:, :, 3] = np.minimum(piece[:, :, 3], weight)
    piece[piece[:, :, 3] == 0, :3] = 0
    return piece, list(map(int, region))


def extract(master, raw, maps, info, folder, grid, observations=None):
    pieces = folder / "cutouts"
    pieces.mkdir()
    warped = folder / "deformed"
    warped.mkdir()
    guide = reshape_rgba(raw, grid)
    save(folder / "guide.png", guide)
    guard = np.zeros(raw.shape[:2], bool)
    items = []
    locator = Grid(*info["analysis_size"])
    from itertools import chain

    for name, mask, meta in chain(
        face_masks(raw, info),
        eye_parts(raw, info),
        limb_masks(raw, info, maps["labels"]),
        objects(raw, maps, info),
        vision_masks(raw, observations, info["source_sha256"]),
    ):
        if (pieces / (name + ".png")).exists():
            raise ValueError("Duplicate detail: " + name)
        mask &= raw[:, :, 3] > 0
        if not mask.any():
            continue
        region = bbox(mask)
        cropped, native = _cut(master, mask, region)
        save(pieces / (name + ".png"), cropped)
        if meta["critical"]:
            guard |= mask
        target = remap(np.uint8(mask), grid, True) > 0
        if not target.any():
            target = remap(np.uint8(mask) * 255, grid) > 0
            if not target.any():
                raise ValueError("Detail vanished in deformation: " + name)
        x, y, r, b = bbox(target)
        cut = guide[y:b, x:r].copy()
        cut[~target[y:b, x:r]] = 0
        save(warped / (name + ".png"), cut)
        l, t, a, d = region
        colour = palette(raw[t:d, l:a, :3], mask[t:d, l:a], 5)
        for sw in colour:
            sw["xy"] = [sw["xy"][0] + l, sw["xy"][1] + t]
        summary = dict(
            id=name,
            source_box=region,
            native_box=native,
            guide_box=[x, y, r, b],
            grid=locator.locate((a + l) // 2, (d + t) // 2),
            cutout="cutouts/" + name + ".png",
            guide_cutout="deformed/" + name + ".png",
            source_mask_pixels=int(mask.sum()),
            guide_mask_pixels=int(target.sum()),
            swatches=colour,
            **meta,
        )
        items.append(summary)
    save(folder / "protect.png", guard)
    save(folder / "guide_protect.png", remap(np.uint8(guard), grid, True) > 0)
    write(folder / "parts.json", items)
    return items
