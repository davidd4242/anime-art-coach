"""Stage 1 inventory, bound to one unmodified source. No editing primitives."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects
from studio_grid import Grid

from . import (
    brush,
    colourspace,
    observe,
    paint_native,
    pigments,
    reading_paint,
    reading_structure,
)
from . import visible_parts as vp
from .observe import digest, hex_value, read, save, write

VERSION = "visible-inventory-1"
PLANES = (
    "material",
    "part_id",
    "lock_id",
    "feature_id",
    "motif_id",
    "paint",
    "review",
    "inverse_depth",
    "boundaries",
)


class Coordinates:
    """Analysis pixel centres to original pixel centres, boxes end-exclusive."""

    def __init__(self, size, shape):
        self.size = tuple(size)
        self.shape = tuple(shape)
        self.grid = Grid(*size)
        self.sx = size[0] / shape[1]
        self.sy = size[1] / shape[0]
        self.scale = (self.sx * self.sy) ** 0.5
        self.x, self.y = [
            np.minimum(n - 1, np.floor((np.arange(q) + 0.5) * n / q).astype(int))
            for q, n in zip(size, shape[::-1], strict=True)
        ]

    def point(self, p):
        return [int(np.floor((p[0] + 0.5) * self.sx)), int(np.floor((p[1] + 0.5) * self.sy))]

    def box(self, box):
        a, b, c, d = box
        return [
            int(np.clip(np.floor(a * self.sx), 0, self.size[0])),
            int(np.clip(np.floor(b * self.sy), 0, self.size[1])),
            int(np.clip(np.ceil(c * self.sx), 0, self.size[0])),
            int(np.clip(np.ceil(d * self.sy), 0, self.size[1])),
        ]

    def expand(self, arr):
        if arr.shape != self.shape:
            raise ValueError("Unmatched analysis grid")
        return arr[self.y[:, None], self.x]

    def address(self, p):
        x, y = (round(v) for v in p)
        return self.grid.locate(x, y) if 0 <= x < self.size[0] and 0 <= y < self.size[1] else None


def landmarks(info, c):
    joints = {}
    for name, j in info["joints"].items():
        p = c.point(j["xy"])
        spread = j.get("spread_p90_px")
        row = {
            "xy": p,
            "grid": c.address(p),
            "state": j["status"],
            "source": j.get("source", "pose"),
            "under": j.get("under"),
            "model_score": j.get("score"),
            "spread": None if spread is None else round(spread * c.scale, 2),
        }
        if row["grid"] is None:
            row["state"] = "uncertain"
        joints[name] = row
    face = info.get("face", {})
    rec = {"state": face.get("state", "no_reliable_face"), "eyes": [], "features": {}}
    if "points" in face:
        pts = np.asarray(face["points"])
        x, y, w, h = face["box_xywh"]
        rec.update(box=c.box([x, y, x + w, y + h]), score=face["face_score"], face_count=face["face_count"])
        for name, idx in observe.FEATURES.items():
            group = pts[list(idx)]
            mid = c.point(group[:, :2].mean(0))
            rec["features"][name] = {
                "xy": mid,
                "grid": c.address(mid),
                "points": [c.point(p) for p in group],
                "min_peak": float(np.min(group[:, 2])),
            }
        for e in face["eyes"]:
            l, t = e["box"][:2]
            study = e["study"]
            eye = {
                "box": c.box(e["box"]),
                "state": study["status"],
                "lid_ratio": e["lid_ratio"],
                "closed_or_narrow": bool(e["closed_or_narrow"]),
                "tones": e.get("tones", {}),
            }
            if not e["closed_or_narrow"] and study.get("iris"):
                ix, iy, rx, ry = study["iris"]
                eye.update(
                    iris=c.point((ix + l, iy + t)),
                    radii=[round(rx * c.sx, 2), round(ry * c.sy, 2)],
                    reflection_count=study.get("spots", 0),
                )
                if study.get("pupil"):
                    eye["pupil_candidate"] = c.point(np.add(study["pupil"], (l, t)))
            rec["eyes"].append(eye)
    if info.get("assisted_lids"):
        rec["native_eyes"] = rec["eyes"]
        rec["eyes"] = info["assisted_lids"]
    return {
        "face": rec,
        "joints": joints,
        "side": "Anatomical joint names. Eye features use image left/right.",
    }


def native_structure(geometry, c):
    for row in geometry["tracks"]:
        if "observed_axis" in row:
            row["observed_axis"] = [c.point(q) for q in row["observed_axis"]]
        row["axis"] = [
            [round((x + 0.5) * c.sx - 0.5, 3), round((y + 0.5) * c.sy - 0.5, 3)] for x, y in row["axis"]
        ]
        cross = c.sx if row["scan_axis"] == "y" else c.sy
        row["width_profile"] = [round(x * cross, 2) for x in row["width_profile"]]
        row["median_width"] = round(row["median_width"] * cross, 2)
        row["arc_length"] = round(float(np.linalg.norm(np.diff(row["axis"], axis=0), axis=1).sum()), 2)
        row["grid"] = c.address(row["axis"][len(row["axis"]) // 2])
    for row in geometry["motifs"]:
        row["box"] = c.box(row["box"])
    for row in geometry["excluded_edges"] + geometry["pleats"]:
        for attr in ("start", "end"):
            row[attr] = c.point(row[attr])
    for row in geometry["folds"]:
        for attr in ("start", "end"):
            row[attr] = c.point(row[attr])
        row["length_px"] = round(float(np.linalg.norm(np.subtract(row["start"], row["end"]))), 2)
        if "distance_px" in row:
            row["distance_px"] = round(row["distance_px"] * c.scale, 2)
        row["grid"] = c.address(np.floor(np.mean([row["start"], row["end"]], 0)).astype(int).tolist())
    for pin in geometry["pins"].values():
        for attr in ("at", "towards"):
            if attr in pin:
                pin[attr] = c.point(pin[attr])
        if "reach" in pin:
            pin["reach"] = float(pin["reach"]) * c.scale
        if "widths_px" in pin:
            pin["widths_px"] = (np.array(pin["widths_px"]) * c.scale).tolist()
    for row in geometry["contacts"] + geometry["hair_contacts"]:
        row["box"] = c.box(row["box"])
        if "banks" in row:
            row["banks"] = [c.point(v) for v in row["banks"]]
            row["grid"] = c.address(row["banks"][0])
        else:
            mid = np.reshape(row["box"], (2, 2)).mean(0)
            row["grid"] = c.address(np.floor(mid).astype(int).tolist())
    return geometry


def _areas(labels):
    return np.bincount(labels.ravel(), minlength=int(labels.max()) + 1)


def _supported_contacts(records, owners, c):
    """An analysis cell may span a transparent pinhole at native resolution.

    Resolve its bank within that exact cell, never by jumping to an adjacent
    object. Drop contacts without two visible supporting pixels.
    """
    kept = []
    for row in records:
        banks = []
        for k, (x, y) in zip(row["parts"], row["banks"], strict=True):
            if owners[y, x] != k:
                i, j = c.x[x], c.y[y]
                l, r = np.searchsorted(c.x, [i, i + 1])
                t, b = np.searchsorted(c.y, [j, j + 1])
                yy, xx = np.nonzero(owners[t:b, l:r] == k)
                if not len(xx):
                    break
                nearest = np.argmin((xx + l - x) ** 2 + (yy + t - y) ** 2)
                x, y = int(xx[nearest] + l), int(yy[nearest] + t)
            banks.append([x, y])
        if len(banks) == 2:
            kept.append(dict(row, banks=banks, grid=c.address(banks[0])))
    return kept


def _swatches(master, mask, roles, sl):
    yy, xx = np.nonzero(mask & (master[sl][:, :, 3] >= 230))
    tone = roles[sl][yy, xx]
    values = []
    for code, name in enumerate(reading_paint.TONES[1:-1], 1):
        chosen = np.flatnonzero(tone == code)
        if len(chosen) < 4:
            continue
        n = len(chosen)
        chosen = chosen[:: max(1, (n + 24999) // 25000)]
        y, x = yy[chosen] + sl[0].start, xx[chosen] + sl[1].start
        rgb = master[y, x, :3][None]
        for chip in pigments.palette(rgb, np.ones(rgb.shape[:2], bool), 3 if name == "base" else 1):
            i = chip["xy"][0]
            values.append({"role": name, "xy": [int(x[i]), int(y[i])], "hex": chip["hex"], "role_pixels": n})
    return values


def _part_table(master, ids, names, family, roles, review, depth, coords):
    rows = []
    for k, sl in enumerate(find_objects(ids), 1):
        if sl is None:
            continue
        mask = ids[sl] == k
        # Use an interior anchor, even for a crescent or a ring.
        distance = cv2.distanceTransform(np.pad(np.uint8(mask), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        y, x = np.unravel_index(distance.argmax(), distance.shape)
        y, x = int(y + sl[0].start), int(x + sl[1].start)
        n = int(mask.sum())
        count = int(np.count_nonzero(review[sl][mask]))
        box = [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop]
        rows.append(
            {
                "id": k,
                "part": names[k],
                "family": vp.FAMILIES[family[y, x]],
                "box": box,
                "anchor": [x, y],
                "grid": coords.address((x, y)),
                "anchor_rgb": hex_value(master[y, x, :3]),
                "swatches": _swatches(master, mask, roles, sl),
                "pixels": n,
                "review_pixels": count,
                "depth": round(float(np.median(depth[sl][mask])) / 65535, 4),
            }
        )
    return rows


def _native_planes(c, analysis, alpha, background):
    # Only the native alpha determines whether a pixel is visible. On
    # opaque paper retain the declared outer-background estimate separately.
    visible = alpha > 0
    if background == "edge_connected_paper_estimate":
        visible &= c.expand(analysis["estimated_foreground"])
    native = {}
    for name in PLANES:
        plane = c.expand(analysis[name])
        plane[~visible] = 0
        native[name] = plane
    material = native["material"]
    material[visible & (material == 0)] = vp.UNKNOWN
    unknown = visible & ((material == vp.UNKNOWN) | (native["part_id"] == 0))
    native["review"][unknown] |= 1
    native["review"][visible & (alpha < 0.9 * np.iinfo(alpha.dtype).max)] |= 16
    native["paint"][visible & (native["paint"] == 0)] = reading_paint.UNCERTAIN
    native["review"][native["paint"] == reading_paint.UNCERTAIN] |= 64
    return native


def _visible_samples(folder, source, roles):
    folder.mkdir()
    for code, name in enumerate(reading_paint.TONES[1:], 1):
        data = np.zeros_like(source)
        keep = roles == code
        data[keep] = source[keep]
        colourspace.save_srgb(folder / f"{name}.png", data)
        del data


def _hair_context(folder, planes, stamp, size):
    """Minimal contract for the optional isolated-streak locator.

    1 is the only positive class (hair). All other values explicitly
    supply no hair support. This does not assert a full external ontology.
    """
    dest = folder / "context"
    dest.mkdir()
    save(dest / "classes.png", np.uint8(planes["material"] == vp.HAIR))
    save(dest / "uncertain.png", np.uint8(planes["review"] != 0) * 255)
    write(
        dest / "detection.json",
        {
            "source_sha256": stamp,
            "size": size,
            "version": VERSION,
            "scope": "hair_veto_only",
            "authorizes_edit": False,
            "mask_sha256": {name: digest(dest / name) for name in ("classes.png", "uncertain.png")},
        },
    )


def _enlarge_for_materials(plate):
    """One auxiliary view in premultiplied linear light. Never sample it for swatches."""
    h, w = plate.shape[:2]
    size = tuple(round(1200 * x / max(h, w)) for x in (w, h))
    alpha = colourspace.unit(plate[:, :, 3])

    def scaled(channel):
        return cv2.resize(channel, size, interpolation=cv2.INTER_CUBIC)

    coverage = scaled(alpha).clip(0, 1)
    out = np.empty((*coverage.shape, 4), np.uint8)
    for j in range(3):
        weighted = scaled(colourspace.decode(plate[:, :, j]) * alpha)
        value = (weighted / np.maximum(coverage, 1e-7)).clip(0, 1)
        out[:, :, j] = np.rint(colourspace.encode(value) * 255)
    out[:, :, 3] = np.rint(coverage * 255)
    out[~out[:, :, 3].astype(bool), :3] = 0
    return out


def _apply_scale_check(family, review, secondary):
    """Record every disagreement even when the enlarged view abstains."""
    alt, alt_review = secondary
    visible = family != vp.OUT
    changed = visible & (family != alt)
    review[changed] |= 4
    review[visible] |= alt_review[visible]
    usable = changed & (alt != vp.OUT) & (alt != vp.UNKNOWN)
    family[usable] = alt[usable]
    return {"disagreed_pixels": int(changed.sum()), "reassigned_pixels": int(usable.sum())}


def analyze(master, raw, maps, info):
    """Only the v14 observation fields are consumed. No annotations or answers."""
    # The stored RGB of an invisible pixel is arbitrary. It must not
    # influence neighbourhoods at the edge of a strand or a garment.
    raw = raw.copy()
    raw[raw[:, :, 3] == 0, :3] = 225
    links = []
    family, prior, review, zone = vp.read_materials(raw, maps, info, links=links)
    if "secondary" in maps:
        info["scale_check"].update(_apply_scale_check(family, review, maps["secondary"]))
        for record in info.get("assisted_lids", []):
            l, t, r, b = record["box"]
            review[t:b, l:r] |= 64
    ids, names = vp.number_regions(family, maps["labels"], zone)
    eye, features, glints = reading_paint.eyes(raw, info)
    roles, ink = reading_paint.paint_roles(raw, family, ids, info, glints)
    geo, locks, conflict, bound, marks = reading_structure.structure(raw, maps, info, family, ids, names, ink)
    geo["occluded_hair"] = []
    for link in links:
        parts = [int(ids[y, x]) for x, y in link["banks"]]
        if all(parts) and parts[0] != parts[1] and all(names[i] == "hair" for i in parts):
            geo["occluded_hair"].append(dict(link, parts=parts))
    review[conflict] |= 32
    radius = max(3, round(info["body_xywh"][3] * 0.012))
    for j in info.get("joints", {}).values():
        if j["status"] != "projected":
            mark = np.zeros(review.shape, "u1")
            cv2.circle(mark, tuple(map(int, j["xy"])), radius, 1, -1)
            review[mark != 0] |= 128
    profiles, _, _ = brush.measure(master, raw, zone)
    planes = {
        "material": family,
        "part_id": ids,
        "lock_id": locks,
        "feature_id": eye,
        "motif_id": marks,
        "paint": roles,
        "review": review,
        "inverse_depth": np.uint16(np.rint(np.clip(maps["depth"], 0, 1) * 65535)),
        "boundaries": np.uint8(bound) * 255,
        "estimated_foreground": raw[:, :, 3] >= 64,
    }
    return planes, geo, names, features, profiles, int(np.sum(family != prior))


def export(folder, source, model_hashes, colour, data, raw, maps, info, layers):
    from . import reading_views

    master = data if data.dtype == np.uint8 else np.uint8((data.astype(np.uint32) + 128) // 257)
    h, w = master.shape[:2]
    c = Coordinates((w, h), raw.shape[:2])
    low, geo, names, features, profiles, reassigned = analyze(master, raw, maps, info)
    planes = _native_planes(c, low, data[:, :, 3], info["canvas"])
    measures = landmarks(info, c)
    evidence, paint_info = paint_native.refine(
        master, raw, planes, low, features, profiles, measures["face"]["eyes"], geo["hair_contacts"]
    )
    save(folder / "paint_evidence.png", evidence)
    parts = _part_table(
        master,
        planes["part_id"],
        names,
        planes["material"],
        planes["paint"],
        planes["review"],
        planes["inverse_depth"],
        c,
    )
    geometry = native_structure(geo, c)
    contacts = geometry["contacts"]
    geometry["contacts"] = _supported_contacts(contacts, planes["part_id"], c)
    geometry["unmapped_contacts"] = len(contacts) - len(geometry["contacts"])
    for link in geometry["occluded_hair"]:
        link["banks"] = [c.point(p) for p in link["banks"]]
    geometry["occluded_hair"] = _supported_contacts(geometry["occluded_hair"], planes["part_id"], c)
    counts = _areas(planes["lock_id"])
    for row in geometry["tracks"]:
        row["pixels"] = int(counts[row["id"]]) if row["id"] < len(counts) else 0
    for name, plane in planes.items():
        save(folder / (name + ".png"), plane)
    _hair_context(folder, planes, info["source_sha256"], [w, h])
    if layers:
        _visible_samples(folder / "layers", data, planes["paint"])
    write(folder / "parts.json", parts)
    write(folder / "structure.json", geometry)
    write(folder / "landmarks.json", measures)
    write(folder / "brush.json", profiles)
    with (folder / "swatches.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["part_id", "family", "role", "hex", "x", "y", "grid", "role_pixels"])
        for row in parts:
            for swatch in row["swatches"]:
                out.writerow(
                    [
                        row["id"],
                        row["family"],
                        swatch["role"],
                        swatch["hex"],
                        *swatch["xy"],
                        c.address(swatch["xy"]),
                        swatch["role_pixels"],
                    ]
                )
    with (folder / "parts.csv").open("x", encoding="utf-8-sig", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(
            [
                "id",
                "part",
                "family",
                "grid",
                "x",
                "y",
                "anchor_rgb",
                "visible_pixels",
                "review_pixels",
                "inverse_depth",
            ]
        )
        for row in parts:
            out.writerow(
                [
                    row["id"],
                    row["part"],
                    row["family"],
                    row["grid"],
                    *row["anchor"],
                    row["anchor_rgb"],
                    row["pixels"],
                    row["review_pixels"],
                    row["depth"],
                ]
            )
    reading_views.draw(folder, master, planes, parts, geometry, measures)
    reading_views.marks(folder, planes, evidence)
    subject = planes["material"] > 0
    visible = int(subject.sum())
    info_counts = {
        "visible": visible,
        "classified": int(np.count_nonzero(subject & (planes["material"] != vp.UNKNOWN))),
        "review": int(np.count_nonzero(planes["review"])),
        "parts": len(parts),
        "tracks": len(geo["tracks"]),
        "folds": len(geo["folds"]),
        "pleats": len(geo["pleats"]),
        "motifs": len(geo["motifs"]),
        "excluded_edges": len(geo["excluded_edges"]),
        "supported_folds": sum(r["state"] == "support_hypothesis" for r in geo["folds"]),
        "review_by_reason": {
            name: int(np.count_nonzero(planes["review"] & bit)) for bit, name in vp.REASONS.items()
        },
        "contacts": dict(Counter(r["state"] for r in geo["contacts"])),
        "occluded_hair": len(geo["occluded_hair"]),
        "hair_contacts": dict(Counter(r["order"] for r in geo["hair_contacts"])),
        "joints": dict(Counter(r["state"] for r in measures["joints"].values())),
    }
    report = {
        "version": VERSION,
        "source_sha256": info["source_sha256"],
        "size": [w, h],
        "analysis_size": info["analysis_size"],
        "coordinates": "EXIF-oriented native pixels, origin top left, [left,top,right,bottom) boxes",
        "colour": colour,
        "background": info["canvas"],
        "model_sha256": model_hashes,
        "read_only": True,
        "authorizes_edit": False,
        "material_names": vp.FAMILIES,
        "paint_names": reading_paint.TONES,
        "paint_analysis": paint_info,
        "feature_names": features,
        "review_bits": vp.REASONS,
        "counts": info_counts,
        "layers": layers,
        "analysis_adjusted_pixels": reassigned,
        "views": info["views"],
        "conventions": {
            "depth": "relative, larger is nearer, compare only inside the same image",
            "layers": "visible colours grouped by estimated role, no reconstruction behind occlusions",
            "uncertainty": "independent review signals, not calibrated probabilities",
            "front": "local proposal or attachment; unknown where support conflicts",
        },
        "files": {
            p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()
        },
    }
    if "scale_check" in info:
        report["scale_check"] = info["scale_check"]
    if digest(source) != info["source_sha256"]:
        raise ValueError("Source changed during analysis")
    write(folder / "inspection.json", report)
    return info_counts


def run(source, output, models, *, layers=False, mechanics=None):
    """Analyze a single original. A failed run never publishes a partial inventory."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Use a new output directory")
    stamp = digest(source)
    image = colourspace.load(source)
    models = observe.models_at(models)
    data = image.rgba
    plate = data if data.dtype == np.uint8 else np.uint8((data.astype(np.uint32) + 128) // 257)
    Grid(plate.shape[1], plate.shape[0])
    _, raw, maps, info = observe.observe_master(source, models, Image.fromarray(plate))
    if 240 <= max(plate.shape[:2]) < 640:
        # Upsampling can help a parser recognise a cuff but cannot
        # reconstruct detail. Retain the primary pose, ink and native eye evidence.
        larger = _enlarge_for_materials(plate)
        _, tile, fields, metadata = observe.observe_master(source, models, Image.fromarray(larger))
        tile[tile[:, :, 3] == 0, :3] = 225
        extra, _, flags, _ = vp.read_materials(tile, fields, metadata)
        scale = Coordinates(raw.shape[1::-1], tile.shape[:2])
        maps["secondary"] = (scale.expand(extra), scale.expand(flags))
        info["assisted_lids"] = reading_paint.small_lids(
            raw, info["face"], metadata["face"], metadata["analysis_size"]
        )
        info["scale_check"] = {
            "analysis_size": metadata["analysis_size"],
            "views": metadata["views"],
            "scope": "material_and_lid_check",
            "assisted_lids": len(info["assisted_lids"]),
            "review_on_disagreement": True,
        }
    if info["source_sha256"] != stamp:
        raise ValueError("Source changed during reading")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".read-") as temp:
        folder = Path(temp) / "atlas"
        folder.mkdir()
        counts = export(
            folder,
            source,
            {k: digest(v) for k, v in models.items()},
            image.metadata,
            data,
            raw,
            maps,
            info,
            layers,
        )
        if mechanics is not None:
            from . import fold_evidence

            target = folder / "mechanics"
            summary = fold_evidence.build(
                source,
                folder,
                target,
                acceleration=mechanics["acceleration_g"],
                compare=mechanics["compare"],
                rgba=data,
            )
            report = read(folder / "inspection.json")
            report["mechanics"] = mechanics
            report["counts"]["mechanics"] = summary
            report["files"].update({"mechanics/" + k: digest(target / k) for k in fold_evidence.FILES})
            write(folder / "inspection.json", report)
            counts["mechanics"] = summary
        if output.exists():
            raise FileExistsError("Output appeared during reading")
        folder.rename(output)
    return {"read_only": True, "report": str(output / "inspection.json"), "counts": counts}


def verify(source, folder):
    """Independent readback of evidence. Area counts do not measure accuracy."""

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    folder = Path(folder)
    report = read(folder / "inspection.json")
    check(
        report.get("version") == VERSION
        and report.get("read_only") is True
        and report.get("authorizes_edit") is False,
        "Unexpected inventory version or permissions",
    )
    check(report["source_sha256"] == digest(source), "Source image changed")
    check(
        report["material_names"] == list(vp.FAMILIES)
        and report["paint_names"] == list(reading_paint.TONES)
        and report["review_bits"] == {str(k): v for k, v in vp.REASONS.items()},
        "Changed vocabulary",
    )
    required = {f"{name}.png" for name in PLANES} | {
        "parts.json",
        "landmarks.json",
        "structure.json",
        "brush.json",
        "parts.csv",
        "swatches.csv",
        "context/detection.json",
        "context/classes.png",
        "context/uncertain.png",
        "views/numbered.png",
        "views/grid.png",
        "views/skeleton.png",
        "views/locks.png",
        "views/folds.png",
        "views/contacts.png",
        "views/lighting.png",
        "views/materials.png",
        "views/review.png",
    }
    if report["layers"]:
        required.update(f"layers/{n}.png" for n in reading_paint.TONES[1:])
    if "paint_analysis" in report:
        required.update({"paint_evidence.png", "views/marks.png"})
    if "mechanics" in report:
        from . import fold_evidence

        required.update("mechanics/" + k for k in fold_evidence.FILES)
    check(set(report["files"]) == required, "Incomplete inventory")
    for name in sorted(required):
        f = folder / name
        check(f.is_file() and digest(f) == report["files"][name], "Changed or missing evidence: " + name)
    original = colourspace.load(source).rgba
    if "mechanics" in report:
        study = fold_evidence.verify(source, folder, folder / "mechanics", rgba=original)
        options = read(folder / "mechanics/folds.json")["settings"]
        check(
            report["counts"]["mechanics"] == study and report["mechanics"] == options,
            "Wrong fold study summary",
        )
    h, w = original.shape[:2]
    check([w, h] == report["size"], "Mismatched image size")
    grid = Grid(w, h)
    with Image.open(folder / "views/numbered.png") as pic:
        check(pic.size == (w, h), "Numbered atlas not native size")
    planes = {}
    invisible = original[:, :, 3] == 0
    for name in PLANES:
        with Image.open(folder / f"{name}.png") as f:
            a = np.asarray(f)
        check(a.shape == (h, w) and a.dtype.kind == "u", f"Invalid {name} map")
        check(not a[invisible].any(), f"Hidden pixels in {name}")
        planes[name] = a
    mat = planes["material"]
    context = read(folder / "context/detection.json")
    check(
        context["source_sha256"] == report["source_sha256"]
        and context["size"] == [w, h]
        and context["authorizes_edit"] is False
        and context["scope"] == "hair_veto_only",
        "Inconsistent hair context",
    )
    for name, expected in (
        ("classes.png", np.uint8(mat == vp.HAIR)),
        ("uncertain.png", np.uint8(planes["review"] != 0) * 255),
    ):
        check(context["mask_sha256"][name] == report["files"]["context/" + name], "Unbound hair context")
        with Image.open(folder / "context" / name) as image:
            check(np.array_equal(np.asarray(image), expected), "Context does not match inventory")
    tone = planes["paint"]
    vis = mat != 0
    check(
        int(mat.max()) < len(vp.FAMILIES) and int(tone.max()) < len(reading_paint.TONES), "Unexpected label"
    )
    check(np.array_equal(tone > 0, vis), "Paint coverage mismatch")
    if "paint_analysis" in report:
        with Image.open(folder / "paint_evidence.png") as f:
            paint_native.validate(
                np.asarray(f), planes, report["paint_analysis"], read(folder / "brush.json")
            )
    if report["background"] != "edge_connected_paper_estimate":
        check(np.array_equal(vis, ~invisible), "Missing visible pixels")
    check(int(planes["feature_id"].max()) < len(report["feature_names"]), "Unknown eye feature")
    check(not np.any((planes["lock_id"] > 0) & (mat != vp.HAIR)), "Lock crossed a material boundary")
    check(not any(p[~vis].any() for p in planes.values()), "Map outside visible support")
    rows = read(folder / "parts.json")
    owners = planes["part_id"]
    lookup = {r["id"]: r for r in rows}
    check(
        len(lookup) == len(rows) and set(lookup) == set(np.unique(owners)) - {0}, "Duplicate or missing part"
    )
    hist = _areas(owners)
    for k, row in lookup.items():
        x, y = row["anchor"]
        l, t, r, b = row["box"]
        check(0 <= l <= x < r <= w and 0 <= t <= y < b <= h and owners[y, x] == k, "Invalid part anchor")
        check(row["grid"] == grid.locate(x, y) and hist[k] == row["pixels"], "Changed region record")
        value = original[y, x, :3]
        if value.dtype == np.uint16:
            value = (value.astype(np.uint32) + 128) // 257
        check(hex_value(value) == row["anchor_rgb"], "Part anchor differs from source")
        for swatch in row["swatches"]:
            u, v = swatch["xy"]
            check(
                0 <= u < w
                and 0 <= v < h
                and owners[v, u] == k
                and reading_paint.TONES[tone[v, u]] == swatch["role"],
                "Wrong colour owner or tone",
            )
            value = original[v, u, :3]
            if value.dtype == np.uint16:
                value = (value.astype(np.uint32) + 128) // 257
            check(hex_value(value) == swatch["hex"], "Swatch differs from source")
        sub = owners[t:b, l:r] == k
        check(
            sub.sum() == hist[k]
            and np.all(mat[t:b, l:r][sub] == vp.FAMILIES.index(row["family"]))
            and int(np.count_nonzero(planes["review"][t:b, l:r][sub])) == row["review_pixels"],
            "Part is not confined to its assigned family",
        )
    geom = read(folder / "structure.json")
    counts = _areas(planes["lock_id"])
    check(len(geom["tracks"]) >= len(counts) - 1, "Missing lock record")
    ownership = np.zeros(len(geom["tracks"]) + 1, dtype=np.uint16)
    for n, track in enumerate(geom["tracks"], 1):
        check(
            track["id"] == n and track["pixels"] == (int(counts[n]) if n < len(counts) else 0),
            "Changed lock count",
        )
        check(
            track["part_id"] in lookup and lookup[track["part_id"]]["family"] == "hair",
            "Hair ownership mismatch",
        )
        ownership[n] = track["part_id"]
    painted = planes["lock_id"] > 0
    check(np.array_equal(ownership[planes["lock_id"][painted]], owners[painted]), "Lock parts differ")
    for link in geom.get("occluded_hair", []):
        check(
            len(set(link["parts"])) == 2
            and link["state"] == "possible_continuation"
            and 0 < link["supported"] <= link["tested"],
            "Unsupported continuity hypothesis",
        )
        for k, (x, y) in zip(link["parts"], link["banks"], strict=True):
            check(
                0 <= x < w and 0 <= y < h and mat[y, x] == vp.HAIR and owners[y, x] == k,
                "Invalid continuity witness",
            )
    for contact in geom["contacts"]:
        for k, (x, y) in zip(contact["parts"], contact["banks"], strict=True):
            check(
                k in lookup and 0 <= x < w and 0 <= y < h and owners[y, x] == k, "Contact bank outside owner"
            )
        if contact["state"] == "unknown":
            check(contact["front"] is None and contact["back"] is None, "Unverified occlusion order")
        else:
            check(set(contact["parts"]) == {contact["front"], contact["back"]}, "Invalid contact pair")
    for item in geom["folds"] + geom["pleats"]:
        check(lookup[item["part_id"]]["family"] == "cloth", "Fold on a non-fabric region")
    counts = report["counts"]
    check(
        counts["visible"] == int(vis.sum())
        and counts["review"] == int(np.count_nonzero(planes["review"]))
        and counts["classified"] == int(np.count_nonzero(vis & (mat != vp.UNKNOWN)))
        and counts["parts"] == len(rows)
        and counts["tracks"] == len(geom["tracks"])
        and counts["folds"] == len(geom["folds"]),
        "Coverage statistics mismatch",
    )
    if report["layers"]:
        for code, name in enumerate(reading_paint.TONES[1:], 1):
            frame = colourspace.load(folder / "layers" / f"{name}.png", require_profile=True).rgba
            check(
                frame.shape == original.shape and frame.dtype == original.dtype,
                "Layer resolution or precision changed",
            )
            for y in range(0, h, 192):
                m = tone[y : y + 192] == code
                tile = frame[y : y + 192]
                check(
                    np.array_equal(tile[m], original[y : y + 192][m]) and not tile[~m].any(),
                    f"{name} contains unobserved or changed pixels",
                )
            del frame
    return {
        "source_sha256": report["source_sha256"],
        "size": report["size"],
        "verified_files": len(required),
        "verified_visible_layers": bool(report["layers"]),
        "counts": counts,
    }


def points(source, folder, coordinates):
    """Resolve native points against one verified, read-only pass. No model rerun."""
    folder = Path(folder)
    receipt = verify(source, folder)
    grid = Grid(*receipt["size"])
    locations = [grid.locate(x, y) for x, y in coordinates]
    report = read(folder / "inspection.json")
    rows = {r["id"]: r for r in read(folder / "parts.json")}
    geo = read(folder / "structure.json")
    samples = {}
    for name in PLANES + (("paint_evidence",) if "paint_analysis" in report else ()):
        with Image.open(folder / (name + ".png")) as image:
            samples[name] = [image.getpixel((x, y)) for x, y in coordinates]
    pixels = colourspace.load(source).rgba
    result = []
    for i, ((x, y), address) in enumerate(zip(coordinates, locations, strict=True)):
        fields = {k: v[i] for k, v in samples.items()}
        owner = fields["part_id"]
        local = []
        if owner:
            for r in geo["contacts"]:
                if owner not in r["parts"]:
                    continue
                l, t, u, b = r["box"]
                if l <= x < u and t <= y < b:
                    local.append({k: r[k] for k in ("parts", "front", "back", "cue", "state", "banks")})
        rgba = pixels[y, x].tolist() if pixels[y, x, 3] else None
        value = pixels[y, x, :3]
        if value.dtype == np.uint16:
            value = (value.astype(np.uint32) + 128) // 257
        result.append(
            {
                "xy": [x, y],
                "grid": address,
                "rgba": rgba,
                "hex": hex_value(value) if rgba else None,
                "part_id": owner,
                "part": rows.get(owner, {}).get("part"),
                "material": vp.FAMILIES[fields["material"]],
                "paint": reading_paint.TONES[fields["paint"]],
                "paint_reason": paint_native.REASONS[fields["paint_evidence"]]
                if "paint_evidence" in fields
                else None,
                "feature": report["feature_names"][fields["feature_id"]],
                "lock_id": fields["lock_id"],
                "motif_id": fields["motif_id"],
                "contact_windows": local,
                "review": [name for bit, name in vp.REASONS.items() if fields["review"] & bit],
            }
        )
    return {
        "source_sha256": receipt["source_sha256"],
        "inspection_sha256": digest(folder / "inspection.json"),
        "size": receipt["size"],
        "points": result,
        "authorizes_edit": False,
    }
