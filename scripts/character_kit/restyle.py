"""Borrow the way the reference is painted, keeping the subject and its design."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from .guides import proportion_direction
from .observe import digest, read, rgba, save, write
from .package import verify
from .protection import validate_mode


def structure(master, max_size=2280, detail=0.55):
    """An achromatic contour guide with constant underlying fill.

    Dark strokes, silhouette edges and closed emblems remain. No source
    albedo, luminance gradients, painted shadows or highlight maps are copied.
    """
    if not 0 <= detail <= 1:
        raise ValueError("Detail must be between zero and one")
    a = master.copy()
    a.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    data = np.asarray(a)
    coverage = data[:, :, 3]
    solid = coverage > 80
    if not solid.any():
        raise ValueError("No visible subject")
    rgb = data[:, :, :3].copy()
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    light[~solid] = 255
    scale = max(0.45, max(a.size) / 1936)
    smooth = cv2.GaussianBlur(light, (0, 0), 0.7 * scale)
    ink = cv2.morphologyEx(
        smooth,
        cv2.MORPH_BLACKHAT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, round(4 * scale)) + 1,) * 2),
    )
    stroke = (ink > 16 - 9 * detail) & solid
    edge = cv2.Canny(cv2.GaussianBlur(light, (0, 0), 1.35 * scale), 17, 64 - 30 * detail, L2gradient=True) > 0
    line = skeletonize(stroke)
    # Collapse double edges around a strong drawn contour. Keep broad
    # boundary transitions only where there is a coherent visible division.
    near = cv2.dilate(np.uint8(line), np.ones((7, 7), np.uint8)) > 0
    edge &= ~near & solid
    interior = cv2.erode(np.uint8(solid), np.ones((5, 5), np.uint8)) > 0
    outline = solid & ~(cv2.erode(np.uint8(solid), np.ones((3, 3), np.uint8)) > 0)
    picks = (line | edge) & interior
    _n, cc, s, _ = cv2.connectedComponentsWithStats(np.uint8(picks))
    keep = s[:, 4] >= max(3, round((16 - 13 * detail) * scale))
    keep[0] = False
    strokes = keep[cc]
    darkness = np.where(outline | strokes, 1.0, 0.0).astype(np.float32)
    blurred = cv2.GaussianBlur(darkness, (0, 0), max(0.42, 0.53 * scale))
    result = np.uint8(np.rint(255 - 189 * np.minimum(1, blurred * (1.04 + detail * 0.36))))
    return result, {
        "width": a.width,
        "height": a.height,
        "channels": 1,
        "constant_fill": 255,
        "contour_pixels": int(outline.sum()),
        "interior_pixels": int(strokes.sum()),
        "detail": detail,
    }


def _reserve(package, info, extra):
    table = package / "original-layers"
    shape = tuple(info["analysis_size"])
    if not table.exists():
        if extra:
            raise ValueError("No original layer evidence to reserve")
        return np.zeros(shape[::-1], bool), []
    summary = read(table / "report.json")
    if (
        summary["source_sha256"] != info["source_sha256"]
        or digest(table / "owner.png") != summary["owner_sha256"]
    ):
        raise ValueError("Layer evidence belongs to another character")
    ids = {n["id"]: n["number"] for n in read(table / "parts.json")}
    reserve = set(extra)
    for node in read(table / "observations.json")["regions"]:
        if node.get("feature_class") in {
            "satellite",
            "eye",
            "jewel",
            "ears",
            "sheer",
            "pattern",
            "diamond",
            "band",
            "tail",
        }:
            reserve.add(node["id"])
    if reserve - set(ids):
        raise ValueError("Unknown reserved object")
    with Image.open(table / "owner.png") as im:
        zones = cv2.resize(np.array(im), shape, interpolation=cv2.INTER_NEAREST_EXACT)
    return np.isin(zones, [ids[n] for n in reserve]), sorted(reserve)


def make(package, original, style, output, detail=0.55, tone_strength=0.98, reserve=()):
    """Derive the actual references from a verified source-only fit."""
    package = Path(package)
    output = Path(output)
    info = verify(package)
    if read(package / "generation.json")["mode"] != "transfer":
        raise ValueError("A style reference is required")
    ref = read(package / "style/reading.json")
    if digest(original) != info["source_sha256"] or digest(style) != ref["source_sha256"]:
        raise ValueError("Please use the two original files")
    if not 0 <= tone_strength <= 1 or not 0 <= detail <= 1:
        raise ValueError("Use strengths in [0,1]")
    reserved, items = _reserve(package, info, reserve)
    colour, shadow = validate_mode("transfer", False, False)
    # Test the locked map by projecting the original, instead of reusing a
    # generated file even if a prior candidate has the right dimensions.
    from .native import native_fields, sample

    art = rgba(original)
    with np.load(package / "character/inverse_map.npz", allow_pickle=False) as z:
        grid = z["x"], z["y"]
        gx, gy = tuple(native_fields(grid, art.size))
    fitted = sample(art, (gx, gy))
    del gx, gy
    if not np.array_equal(fitted, np.asarray(rgba(package / "character/source-fit.png"))):
        raise ValueError("The projection and the original source do not agree")
    guide, summary = structure(Image.fromarray(fitted), detail=detail)
    output.mkdir(parents=True, exist_ok=False)
    # Only the character projection supplies the subject's colour families.
    # The colour reference still supplies local saturation and lighting.
    subject = Image.fromarray(fitted)
    from . import paint_reading, tone

    subject.thumbnail((1500, 2500), Image.Resampling.LANCZOS)
    with Image.open(package / "character/material_id.png") as im:
        aligned = cv2.remap(np.asarray(im), *grid, cv2.INTER_NEAREST)
    labels = cv2.resize(aligned, subject.size, interpolation=cv2.INTER_NEAREST)
    target, _, _ = paint_reading.prepared(package / "style", style, output / "reference")
    source, regions, roles = paint_reading.prepared(
        package / "character", original, output / "character-study", reserved
    )

    def project(a, method=cv2.INTER_NEAREST):
        return cv2.resize(cv2.remap(a, *grid, method), subject.size, interpolation=method)

    with Image.open(package / "character/depth.png") as dep:
        z = project(np.float32(dep) / 65535, cv2.INTER_LINEAR)
    exclude = project(np.uint8(reserved)) > 0
    save(output / "reserved.png", exclude)
    tuned, study = tone.calibrate(
        np.asarray(subject),
        labels,
        project(regions),
        project(roles),
        z,
        source,
        target,
        exclude,
        tone_strength,
    )
    write(output / "tonal-study.json", study)
    tuned_subject = Image.fromarray(tuned)
    plate = Image.new("RGB", subject.size, (250, 250, 252))
    plate.paste(tuned_subject, mask=tuned_subject.getchannel("A"))
    plate.thumbnail((1500, 2500), Image.Resampling.LANCZOS)
    plate.save(output / "character.png")
    refs = ["character.png"]
    for key in ["plate", "portrait"]:
        p = package / "style" / (key + ".png")
        if p.exists():
            filename = "style-" + key + ".png"
            with Image.open(p) as sample_image:
                sample_image.convert("RGB").save(output / filename)
            refs.append(filename)
    # The structural drawing stays available for comparison. Do not feed
    # an uncoloured costume to a generator in lieu of the colour original.
    save(output / "line-guide.png", guide)
    record = {
        "mode": "transfer",
        "profile": "rendering_only",
        "protect_colour": colour,
        "protect_shadow_style": shadow,
        "prior_generated_inputs": [],
        "character_sha256": info["source_sha256"],
        "style_sha256": ref["source_sha256"],
        "projection_sha256": digest(package / "character/source-fit.png"),
        "geometry_replay_difference": 0,
        "tone_strength": tone_strength,
        "tonal_study_sha256": digest(output / "tonal-study.json"),
        "colour_families": tone.identity(study["before"], study["after"]),
        "references": refs,
        "reference_hashes": {x: digest(output / x) for x in refs},
        "guide": summary,
        "subject_reference": refs[0],
        "style_references": refs[1:],
        "reserved_objects": items,
        "transparent_background": True,
        "style_study_sha256": digest(output / "reference/reading.json"),
        "geometry_guidance": "visual_proportions_only",
        "guidance_method": "prompt_only",
        "brief": brief(target, read(package / "character/geometry.json").get("guide_levels")),
        "reference_surfaces": target["regions"],
        "strokes": target["strokes"],
        "leg_lighting": target["leg_lighting"],
    }
    write(output / "generation.json", record)
    return record


def brief(target, levels=None):
    text = [
        proportion_direction(levels),
        "Keep the character's hairstyle, eye and garment hues and layer order. Do not import objects or pigments from the style subject.",
        "Refer to the other images in full colour for the painting method, local changes of lightness, saturation and contrast, grouping of locks, organization of folds and the weight of the pen. Keep a clear margin around the entire first figure.",
    ]
    for k, key in target["regions"].items():
        if k not in ("front_hair", "back_hair", "face", "white_cloth", "arm", "draped_cloth"):
            continue
        tones = key["roles"]
        levels = []
        for level in ("light", "modelled", "shade", "deep", "chroma_accent"):
            entry = tones.get(level)
            if entry and entry["n"] >= 12 and entry["fraction"] > 0.001:
                levels.append(f"{level} L* {entry['L'][1]:.1f}, S {entry['S'][1]:.1f}%")
        if levels:
            text.append(k.replace("_", " ").capitalize() + " — " + ", ".join(levels) + ".")
        ink = target["strokes"].get(k, {}).get("ink", {})
        if ink.get("use_as_pen_target"):
            text.append(
                f"Pen median at a 1936-pixel long side {ink['px_at_1936'][1]:.2f} px, median contrast {ink['contrast_L'][1]:.1f} L*."
            )
        edge = target["strokes"].get(k, {}).get("shadow", {})
        if edge.get("n", 0) > 30:
            text.append(
                f"Within-surface edge samples {edge['hard']:.0%} hard and {edge['soft']:.0%} soft, the rest intermediate."
            )
        accent = tones.get("chroma_accent", {})
        if "hair" in k and accent.get("n", 0) > 15 and accent["fraction"] > 0.001:
            delta = accent["local_delta_L_C_S"]
            text.append(
                f"Small broken hair accents raise saturation locally by about {delta[2]:.0f} points with {delta[0]:+.1f} L*. Keep the character hue and avoid pure white streaks."
            )
    text.append(
        "Compare each material separately. Do not copy a projected shadow onto a differently posed limb. Keep lit fabric distinct from deep reverse folds. Avoid extra ornament or line density."
    )
    return "\n".join(text)


def verify_brief(folder, package_request=None):
    """Check the full chain of style, source, fitted guide and generated inputs."""
    folder = Path(folder)
    rec = read(folder / "generation.json")
    if (
        rec.get("mode") != "transfer"
        or rec.get("profile") != "rendering_only"
        or rec.get("prior_generated_inputs") != []
    ):
        raise ValueError("Use the original rendering-only brief")
    if package_request is not None and any(
        rec[key] != package_request[key]
        for key in ("character_sha256", "style_sha256", "mode", "protect_colour", "protect_shadow_style")
    ):
        raise ValueError("Brief does not belong to the supplied character and style")
    if not rec["references"] or rec["references"][0] != "character.png":
        raise ValueError("Missing character reference")
    if set(rec["references"]) != set(rec["reference_hashes"]):
        raise ValueError("Reference list changed")
    for filename, sha in rec["reference_hashes"].items():
        p = folder / filename
        if Path(filename).name != filename or p.is_symlink() or digest(p) != sha:
            raise ValueError("Generation reference changed")
    if rec["style_study_sha256"] != digest(folder / "reference/reading.json") or rec[
        "tonal_study_sha256"
    ] != digest(folder / "tonal-study.json"):
        raise ValueError("Style measurements changed")
    if read(folder / "reference/reading.json")["source_sha256"] != rec["style_sha256"]:
        raise ValueError("Mismatched style")
    return rec
