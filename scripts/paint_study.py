"""Measure the artist's handling of light, shadow and line weight, per material."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from masks import TIER_NAMES
from studio_grid import PART_NAMES


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def separate_reflections(stack):
    """Keep a near-white red channel from producing saturated red screen paint.

    Use a neutral screen for the part explained by a luminance rise. Fold the
    chromatic remainder back into the underpaint. Solve the multiply layer
    again so estimated RGB is unchanged, including saturated channels.
    """
    base = stack.flat
    diffuse = base * stack.shadow
    paint = diffuse + (1 - diffuse) * stack.highlight
    middle = gray(base)
    intensity = np.maximum(gray(paint) - middle, 0) / np.maximum(1 - middle, 0.15)
    intensity = np.minimum(intensity, np.minimum(0.95, np.min(paint, axis=2)))
    stack.highlight[:] = intensity[..., None]
    diffuse = (paint - intensity[..., None]) / (1 - intensity[..., None])
    np.maximum(base, diffuse, out=base)
    stack.shadow = np.divide(diffuse, base, out=np.ones_like(base), where=base > 0)


def measure(stack, analysis, opaque, source_digest, labels, reviewed):
    diffuse = stack.flat * stack.shadow
    paint = diffuse + (1 - diffuse) * stack.highlight
    shade = gray(stack.flat - diffuse)
    glint = gray(paint - diffuse)
    # Study strokes and small variations away from occlusion edges. Use display
    # code values, not screen coefficients, which explode near paper white.
    radius = max(3, round(min(opaque.shape) * 0.006))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    value = cv2.GaussianBlur(gray(paint), (0, 0), 0.7)
    light_detail = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, kernel)
    dark_detail = cv2.morphologyEx(value, cv2.MORPH_BLACKHAT, kernel)
    ink = stack.lines[..., 3] > 0.2
    free = cv2.erode(np.uint8(opaque & ~ink), kernel) != 0
    groups = analysis.gmap
    # A human-confirmed region can disambiguate pale hair, coloured skin or braids
    # that are outside the older material classifier's limited hue ranges.
    palette = {"hair": ("hair", "braid", "bangs"), "skin": ("face", "arm", "leg", "neck")}
    overrides = {
        mat: reviewed & np.isin(labels, [i for i, p in enumerate(PART_NAMES) if p in names])
        for mat, names in palette.items()
    }
    overridden = overrides["skin"] | overrides["hair"]
    result = {}
    for material in sorted((set(analysis.materials.values()) | set(palette)) - {"background"}):
        mask = np.isin(groups, [g for g, m in analysis.materials.items() if m == material])
        mask = free & ((mask & ~overridden) | overrides.get(material, False))
        if mask.sum() < 128:
            continue
        shadow = mask & (shade > 0.05)
        result[material] = {
            "samples": int(mask.sum()),
            "shadow_fraction": round(float(shadow.sum() / mask.sum()), 5),
            "highlight_fraction": round(float((glint[mask] > 0.035).mean()), 5),
            "shadow_drop_rgb": (
                np.round(np.median((stack.flat[shadow] - diffuse[shadow]) * 255, axis=0), 2).tolist()
                if shadow.any()
                else None
            ),
            "glare_p90": round(float(np.percentile(light_detail[mask], 90) * 255), 3),
            "shade_p90": round(float(np.percentile(dark_detail[mask], 90) * 255), 3),
        }
    distance = cv2.distanceTransform(np.pad(ink.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    peaks = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8))) & ink & opaque
    widths = {}
    for index, name in TIER_NAMES.items():
        sample = distance[peaks & (analysis.tiers == index)]
        if sample.size >= 8:
            widths[name] = round(float(np.median(2 * sample - 1) * 1000 / min(opaque.shape)), 3)
    return {
        "schema": "paint-study-1",
        "source_sha256": source_digest,
        "materials": result,
        "ink_width_per_1000": widths,
    }


def _check_record(record, path):
    def valid(n):
        return type(n) in (float, int) and 0 <= n <= 255

    if (
        not isinstance(record, dict)
        or record.get("schema") != "paint-study-1"
        or not isinstance(record.get("source_sha256"), str)
        or not record["source_sha256"]
        or not isinstance(record.get("series", ""), str)
        or not isinstance(record.get("original_sha256", ""), str)
        or not isinstance(record.get("materials"), dict)
        or not isinstance(record.get("ink_width_per_1000", {}), dict)
        or not all(valid(v) for v in record.get("ink_width_per_1000", {}).values())
        or not all(
            isinstance(m, dict) and valid(m.get("glare_p90")) and valid(m.get("shade_p90"))
            for m in record["materials"].values()
        )
    ):
        raise ValueError(f"Expected a studio study.json: {path}")


def read_studies(paths):
    """Accept a single study or a collection of inline studies. Never follow paths from JSON."""
    studies = {}
    for path in paths:
        packet = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(packet, dict) and packet.get("schema") == "paint-library-1":
            records = packet.get("studies")
            if not isinstance(records, list) or not records:
                raise ValueError(f"No studies in {path}")
        else:
            records = [packet]
        for record in records:
            _check_record(record, path)
            studies.setdefault(record["source_sha256"], record)
    return list(studies.values())


def _votes(source, references, get):
    """Each series gets one median vote. Leave out all siblings of the target."""

    def family(record):
        return record.get("series") or record.get("original_sha256") or record["source_sha256"]

    target = source["source_sha256"]
    excluded = {family(r) for r in references if target in (r["source_sha256"], r.get("original_sha256"))}
    results = {}
    for r in references:
        key = family(r)
        if key in excluded:
            continue
        value = get(r)
        if value is not None:
            results.setdefault(key, []).append(value)
    return [float(np.median(values)) for values in results.values()]


def outline_ratio(source, references):
    """Use the source as an anchor, even when references use dramatic line weights."""
    native = source["ink_width_per_1000"].get("outline")
    widths = _votes(source, references, lambda r: r.get("ink_width_per_1000", {}).get("outline"))
    if not native or not widths:
        return 1.0, 0
    return float(np.clip(0.5 + 0.5 * np.median(widths) / native, 0.8, 1.2)), len(widths)


def detail_floor(source, references, material, action):
    """Bound the influence of unfamiliar styles and ignore unrepresented materials."""
    feature = action + "_p90"
    local = source["materials"].get(material, {}).get(feature, 1.0)
    samples = _votes(source, references, lambda r: r["materials"].get(material, {}).get(feature))
    if not np.isfinite(samples).all():
        raise ValueError("Invalid reference measurement")
    target = 0.25 * local + 0.75 * float(np.median(samples)) if samples else local
    return float(np.clip(target, 0.4, 4.0)), len(samples)
