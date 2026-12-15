"""Second opinion on a frozen visible inventory. Separate paint and ownership questions."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from studio_grid import Grid

from . import (
    colourspace,
    inspection,
    mark_intent,
    paint_native,
    paint_stability,
    reading_context,
    structure_review,
)
from . import reading_paint as paint
from . import visible_parts as parts
from .observe import digest, read, save, write

VERSION = "reading-review-2"
MATERIAL_FLAGS = {
    1: "original_owner_warning",
    2: "different_owner_at_half_scale",
    4: "small_in_large_surface",
    8: "junction_of_materials",
    16: "possible_hair_in_trim",
    32: "lower_limb_palette_conflict",
    64: "trim_blends_into_garment",
    128: "narrow_owner_near_hair",
}
PAINT_FLAGS = {
    1: "unresolved_pigment",
    2: "different_paint_at_half_scale",
    4: "fragile_mark_or_step",
    8: "low_reference_support",
    16: "isolated_stroke",
    32: "same_colour_different_lighting",
    64: "highlight_repeats_base_colour",
    128: "pale_stroke_conflicts_with_hair_base",
}
FILES = (
    "owner_alert.png",
    "paint_alert.png",
    "contrast_alert.png",
    "priority.png",
    "decision.png",
    "intent_reason.png",
    "stroke_id.png",
    "structure_review.json",
    "strokes.json",
    "overview.png",
)


def plane(path):
    with Image.open(path) as image:
        return np.array(image)


class Reading:
    """Source-bound data reusable across multiple read-only instructions."""

    def __init__(self, source, folder):
        self.source, self.folder = Path(source), Path(folder)
        self.stamp = digest(self.folder / "inspection.json")
        self.report = read(self.folder / "inspection.json")
        receipt = inspection.verify(self.source, self.folder)
        if "paint_analysis" not in self.report:
            raise ValueError("Read the original with native paint evidence first")
        self.source_hash = receipt["source_sha256"]
        self.size = tuple(receipt["size"])
        self.grid = Grid(*self.size)
        self.width = float(self.report["paint_analysis"]["profile_width_px"])
        self.image = colourspace.load(self.source).rgba
        self.raw = (
            self.image if self.image.dtype == np.uint8 else np.uint8((self.image.astype("u4") + 128) // 257)
        )
        self.planes = {}
        self.check()

    def __getitem__(self, name):
        if name not in self.planes:
            if name not in inspection.PLANES + ("paint_evidence",):
                raise KeyError(name)
            self.planes[name] = plane(self.folder / (name + ".png"))
        return self.planes[name]

    def check(self):
        if digest(self.source) != self.source_hash or digest(self.folder / "inspection.json") != self.stamp:
            raise ValueError("Source or inventory changed")
        for filename in [
            *(name + ".png" for name in self.planes),
            "structure.json",
            "parts.json",
            "landmarks.json",
        ]:
            if digest(self.folder / filename) != self.report["files"][filename]:
                raise ValueError("Inventory evidence changed: " + filename)


def _project(a, shape):
    # OpenCV's fixed-point approximation can shift a half-way sample on odd widths.
    h, w = shape
    xs = paint_stability._project(np.arange(w, dtype="i8"), w, a.shape[1])
    ys = paint_stability._project(np.arange(h, dtype="i8"), h, a.shape[0])
    return a[np.ix_(ys, xs)]


def owner_alerts(family, review, other=None):
    """Measure competing material coverage; this cue cannot change an owner."""
    h, w = family.shape
    visible = family != parts.OUT
    flags = np.zeros(family.shape, "u1")
    flags[visible & ((review & (1 | 2 | 4 | 8 | 16 | 32)) != 0)] |= 1
    if other is not None:
        flags[visible & (family != _project(other, family.shape))] |= 2
    scale = min(1, 1200 / max(w, h))
    small = cv2.resize(
        family,
        (max(1, round(w * scale)), max(1, round(h * scale))),
        interpolation=cv2.INTER_NEAREST_EXACT,
    )
    radius = max(3, round(0.017 * max(small.shape)))

    def density(m):
        return cv2.boxFilter(m.astype("f"), -1, (radius * 2 + 1,) * 2, borderType=cv2.BORDER_CONSTANT)

    occupied = density(small != parts.OUT)
    denominator = np.maximum(occupied, 0.001)
    evidence = np.zeros(small.shape, "u1")
    neighbours = np.zeros_like(small)
    for klass in range(1, parts.UNKNOWN):
        here = small == klass
        share = density(here) / denominator
        neighbours += np.uint8(share > 0.125)
        evidence[here & (share < 0.32) & (occupied > 0.25)] |= 4
        if klass == parts.HAIR:
            evidence[(small == parts.TRIM) & (share >= 0.45) & (occupied > 0.3)] |= 16
    evidence[(neighbours >= 3) & (occupied > 0.35)] |= 8
    evidence = _project(evidence, family.shape)
    evidence[family != parts.TRIM] &= np.uint8(239)
    flags[visible] |= evidence[visible]
    return flags


def _appearance(view):
    """Audit the polarity of similar native colours on an independent, bounded grid.

    Neighbouring votes are used for disagreement *only*. They may lie across
    a fold, so they can never supply a replacement colour or change the ink.
    """
    h, w = view["paint"].shape
    scale = min(1, 1500 / max(w, h))
    shape = max(1, round(h * scale)), max(1, round(w * scale))
    tones = _project(view["paint"], shape)
    owner = _project(view["part_id"], shape)
    track = _project(view["lock_id"], shape)
    rgba = _project(view.raw, shape)
    solid = (owner > 0) & (rgba[:, :, 3] >= 230)
    flat = solid & ((tones == paint.BASE) | (tones == paint.SHADOW))
    supported = np.zeros(shape, "u1")
    similar = np.zeros_like(supported)
    opposite = np.zeros_like(supported)
    height, width = shape
    channels = cv2.split(rgba)[:3]
    offsets = set()
    for angle in np.arange(16) * np.pi / 8:
        for radius in (0.006, 0.012, 0.02, 0.028):
            dx, dy = np.rint(max(shape) * radius * np.array([np.cos(angle), np.sin(angle)])).astype(int)
            if (dx, dy) == (0, 0) or (dx, dy) in offsets or abs(dx) >= width or abs(dy) >= height:
                continue
            offsets.add((dx, dy))
            a = np.s_[max(0, -dy) : min(height, height - dy), max(0, -dx) : min(width, width - dx)]
            b = np.s_[max(0, dy) : min(height, height + dy), max(0, dx) : min(width, width + dx)]
            close = flat[b] & (owner[a] == owner[b]) & (track[a] == track[b])
            supported[a] += close
            for band in channels:
                close &= cv2.absdiff(band[a], band[b]) <= 14
            similar[a] += close
            opposite[a] += close & (tones[a] != tones[b])
    result = np.zeros(shape, "u1")
    result[flat & (opposite >= 3) & (opposite > similar * 0.52)] |= 32
    # A pale highlight with many matching base pixels could be a garment inset.
    result[solid & (tones == paint.HIGHLIGHT) & (supported >= 12) & (similar > supported * 0.33)] |= 64
    tags = _project(result, (h, w))
    for sampled, name in [(tones, "paint"), (owner, "part_id"), (track, "lock_id")]:
        tags[_project(sampled, (h, w)) != view[name]] = 0
    return tags


def paint_alerts(planes, width, other=None):
    tone = planes["paint"]
    tags = planes["paint_evidence"]
    visible = tone != paint.OUT
    flags = np.zeros(tone.shape, "u1")
    flags[visible & ((tone >= paint.TRANSITION) | ((planes["review"] & 64) != 0))] |= 1
    if other is not None:
        flags[visible & (tone != _project(other, tone.shape))] |= 2
    # Recover uncertainty on the edge of a stroke without moving its centre
    # or turning a possibly missed thin line into edit permission.
    radius = max(1, round(width * 0.65))
    kernel = parts.disk(radius)
    ink = cv2.dilate(np.uint8(tone == paint.LINE), kernel) > 0
    light = cv2.dilate(np.uint8(tone == paint.HIGHLIGHT), kernel) > 0
    flags[visible & ((ink & light) | (ink & (tone <= paint.SHADOW)))] |= 4
    flags[(tags == paint_native.LIMITED) | (tags == paint_native.OLD_SHADOW)] |= 8
    flags[tags == paint_native.ISOLATED] |= 16
    return flags


def analyse(view, half=None):
    owner = owner_alerts(view["material"], view["review"], None if half is None else half["material"])
    pigments = paint_alerts(view, view.width, None if half is None else half["paint"])
    pigments |= _appearance(view)
    context, contrast = reading_context.evidence(view, read(view.folder / "landmarks.json"), _project)
    owner |= context
    structure = read(view.folder / "structure.json")
    reasons, ids, strokes = mark_intent.analyse(
        view.raw, view, view.width, (owner & 16) != 0, contacts=structure["hair_contacts"]
    )
    pigments[(ids > 0) & (view["paint"] == paint.BASE)] |= 128
    # Junctions and isolated small details have many true positives as well
    # as false alarms. Keep weak evidence inspectable without treating every
    # legitimate ornament or antialiased edge as a top priority.
    material_risk = ((owner & 35) != 0) | ((owner & 12) == 8) | (((owner & 16) != 0) & ((pigments & 16) != 0))
    mark = (view["paint"] == paint.HIGHLIGHT) | (view["paint"] == paint.LINE)
    paint_risk = ((pigments & (1 | 8 | 16 | 32 | 64 | 128)) != 0) | (
        ((pigments & 2) != 0) & (~mark | ((pigments & 4) != 0))
    )
    paint_risk |= (contrast & 9) != 0
    paint_risk |= ((contrast & 2) != 0) & ((view["feature_id"] > 0) | (view["material"] == parts.TRIM))
    return {
        "owner_alert": owner,
        "paint_alert": pigments,
        "contrast_alert": contrast,
        "priority": np.uint8(material_risk) + np.uint8(paint_risk) * 2,
        "intent_reason": reasons,
        "decision": mark_intent.CHOICES[reasons],
        "stroke_id": ids,
        "strokes": strokes,
    }


def _reduced_reading(view, temp, models, cached, side):
    temp.mkdir()
    image = colourspace.reduced(view.image, side)
    Grid(*image.shape[1::-1])
    path = temp / "reduced.png"
    colourspace.save_srgb(path, image)
    folder = Path(cached) if cached else temp / "read"
    if not cached:
        inspection.run(path, folder, models)
    report = read(folder / "inspection.json")
    inspection.verify(path, folder)
    if (
        report["model_sha256"] != view.report["model_sha256"]
        or report.get("paint_analysis", {}).get("method") != view.report["paint_analysis"]["method"]
    ):
        raise ValueError("Reduced evidence needs matching weights and paint method")
    return folder, {
        "source_sha256": digest(path),
        "inventory_sha256": digest(folder / "inspection.json"),
        "size": report["size"],
        "analysis_size": report["analysis_size"],
    }


def _secondary(view, temp, models, cached, structure_cache):
    side = round(max(view.size) / 2)
    folder, meta = _reduced_reading(view, temp / "half", models, cached, side)
    other = {key: plane(folder / (key + ".png")) for key in ("paint", "material")}
    # For large artwork the analysis cap may make native and half views nearly
    # identical. Challenge geometry independently without changing the 1:2
    # paint comparison or giving mechanics a vote.
    work_side = max(view.report["analysis_size"])
    if max(meta["analysis_size"]) > work_side * 0.80 and round(0.60 * work_side) < side:
        folder, struct = _reduced_reading(
            view, temp / "structure", models, structure_cache, round(0.60 * work_side)
        )
    else:
        if structure_cache is not None:
            raise ValueError("No extra structural pass required for this size")
        struct = meta.copy()
    other["structure"] = structure_review.compare(
        view.folder, folder, np.asarray(view.size) / struct["size"], view.size[1]
    )
    meta["structure"] = struct
    return other, meta


def facts(view, result, x, y):
    address = view.grid.locate(x, y)

    def flags(code, table):
        return [s for bit, s in table.items() if code & bit]

    return {
        "xy": [int(x), int(y)],
        "grid": address,
        "material": parts.FAMILIES[view["material"][y, x]],
        "part_id": int(view["part_id"][y, x]),
        "lock_id": int(view["lock_id"][y, x]),
        "paint": paint.TONES[view["paint"][y, x]],
        "paint_reason": paint_native.REASONS[view["paint_evidence"][y, x]],
        "owner_alerts": flags(result["owner_alert"][y, x], MATERIAL_FLAGS),
        "paint_alerts": flags(result["paint_alert"][y, x], PAINT_FLAGS),
        "contrast_alerts": flags(result["contrast_alert"][y, x], reading_context.ALERTS),
        "priority": flags(result["priority"][y, x], {1: "material", 2: "paint"}),
        "decision": mark_intent.DECISIONS[result["decision"][y, x]],
        "cue": mark_intent.REASONS[result["intent_reason"][y, x]],
        "stroke_id": int(result["stroke_id"][y, x]),
    }


def _summary(view, result):
    visible = view["material"] != parts.OUT

    def counts(key, mapping):
        return {s: int(np.count_nonzero(result[key] & bit)) for bit, s in mapping.items()}

    count = np.bincount(result["decision"].ravel(), minlength=len(mark_intent.DECISIONS))
    return {
        "visible": int(visible.sum()),
        "owner_alerts": int(np.count_nonzero(result["owner_alert"])),
        "paint_alerts": int(np.count_nonzero(result["paint_alert"])),
        "priority_owner": int(np.count_nonzero(result["priority"] & 1)),
        "priority_paint": int(np.count_nonzero(result["priority"] & 2)),
        "owner_reasons": counts("owner_alert", MATERIAL_FLAGS),
        "paint_reasons": counts("paint_alert", PAINT_FLAGS),
        "contrast_reasons": counts("contrast_alert", reading_context.ALERTS),
        "decisions": dict(zip(mark_intent.DECISIONS, count.tolist(), strict=True)),
        "isolated_components": len(result["strokes"]),
        "suspect_components": sum(r["decision"] == "suspect" for r in result["strokes"]),
    }


def _preview(result, visible):
    index = np.zeros(visible.shape, "u1")
    index[visible] = 1
    index += result["priority"]
    index[result["decision"] == mark_intent.SUSPECT] = 5
    colours = np.uint8(
        [
            [247, 247, 243],
            [212, 222, 228],
            [51, 98, 165],
            [210, 117, 36],
            [126, 83, 151],
            [169, 22, 66],
        ]
    )
    return colours[index]


def run(source, atlas, output, models, *, points=(), cached=None, structure_cache=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new reading review directory")
    view = Reading(source, atlas)
    for x, y in points:
        view.grid.locate(x, y)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".audit-") as base:
        base = Path(base)
        half, secondary = _secondary(view, base, models, cached, structure_cache)
        result = analyse(view, half)
        temp = base / "evidence"
        temp.mkdir()
        write(temp / "structure_review.json", half["structure"])
        for key, values in result.items():
            if key == "strokes":
                write(temp / "strokes.json", values)
            else:
                save(temp / (key + ".png"), values)
        save(temp / "overview.png", _preview(result, view["material"] != parts.OUT))
        report = {
            "version": VERSION,
            "read_only": True,
            "authorizes_edit": False,
            "size": list(view.size),
            "source_sha256": view.source_hash,
            "inspection_sha256": view.stamp,
            "secondary": secondary,
            "structure_checks": half["structure"]["counts"],
            "owner_bits": MATERIAL_FLAGS,
            "paint_bits": PAINT_FLAGS,
            "contrast_bits": reading_context.ALERTS,
            "decisions": mark_intent.DECISIONS,
            "intent_reasons": mark_intent.REASONS,
            "counts": _summary(view, result),
            "points": [facts(view, result, x, y) for x, y in points],
            "limit": "Advisory evidence only. Neither intent nor an editable region is established.",
            "files": {name: digest(temp / name) for name in FILES},
        }
        write(temp / "review.json", report)
        view.check()
        if output.exists():
            raise FileExistsError("Destination appeared during reading review")
        temp.rename(output)
    return report


def load_review(view, folder):
    folder = Path(folder)
    report = read(folder / "review.json")
    if (
        report.get("version") != VERSION
        or report.get("authorizes_edit") is not False
        or report.get("read_only") is not True
        or report["source_sha256"] != view.source_hash
        or report["inspection_sha256"] != view.stamp
        or report["size"] != list(view.size)
        or set(report["files"]) != set(FILES)
    ):
        raise ValueError("Review does not match this source and inventory")
    for file in FILES:
        if digest(folder / file) != report["files"][file]:
            raise ValueError("Changed reading review: " + file)
    result = {
        key: plane(folder / (key + ".png"))
        for key in (
            "owner_alert",
            "paint_alert",
            "contrast_alert",
            "priority",
            "intent_reason",
            "decision",
            "stroke_id",
        )
    }
    result["strokes"] = read(folder / "strokes.json")
    reason = result["intent_reason"]
    if (
        any(a.shape != view.size[::-1] for k, a in result.items() if k != "strokes")
        or reason.max() >= len(mark_intent.REASONS)
        or not np.array_equal(mark_intent.CHOICES[reason], result["decision"])
        or not np.array_equal(
            result["stroke_id"] > 0,
            (view["paint_evidence"] == paint_native.ISOLATED) | ((result["paint_alert"] & 128) != 0),
        )
        or _summary(view, result) != report["counts"]
    ):
        raise ValueError("Invalid review contents")
    labels = result["stroke_id"]
    counts = np.bincount(labels.ravel())
    if len(counts) != len(result["strokes"]) + 1:
        raise ValueError("Missing stroke or orphan stroke ID")
    for number, item in enumerate(result["strokes"], 1):
        x, y = item["anchor"]
        view.grid.locate(x, y)
        if (
            item["id"] != number
            or item["pixels"] != int(counts[number])
            or labels[y, x] != number
            or item["decision"] != mark_intent.DECISIONS[result["decision"][y, x]]
            or item["reason"] != mark_intent.REASONS[reason[y, x]]
        ):
            raise ValueError("Stroke record disagrees with the pixel evidence")
    structural = read(folder / "structure_review.json")
    if structural["counts"] != report["structure_checks"]:
        raise ValueError("Inconsistent structure review")
    result["structure"] = structural
    return result
