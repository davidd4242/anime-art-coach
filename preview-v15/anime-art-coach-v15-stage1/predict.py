"""Local Stage 1: extract and seal the illustrated-figure readout, without painting or reading labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import PIL
from PIL import Image, ImageDraw

# The unassigned code is not the background. Confidence is evidence from agreeing views,
# not a calibrated probability. A class-0 island within the silhouette is an abstention.
CLASSES = {
    "background": [],
    "hair": ["hair", "braid", "bangs"],
    "face": ["face", "eye"],
    "arm": ["arm"],
    "leg": ["leg"],
    "neck": ["neck"],
    "cloth": ["top", "skirt", "pants", "dress", "sleeve", "bodice", "frill", "lace", "apron", "collar", "scarf"],
    "shoe": ["shoe", "boot"],
    "accessory": ["hat", "eyewear", "belt", "bag", "ornament", "ribbon", "tassel"],
    "unassigned": [],
}
TAXONOMY = list(CLASSES)
TO_CLASS = {part: k for k, parts in CLASSES.items() for part in parts}
PROTOCOL = {
    "schema": "aac.stage1.prediction/1",
    "coordinates": "native, zero-based top-left; boxes are [x0,y0,x1,y1), no rescaling at scoring",
    "part_classes": TAXONOMY, "mapping": CLASSES,
    "rule": "One strict semantic vote per native anchor from classes.png. Abstentions count as misses; wrong class = FN for truth and FP for prediction. Report foreground separately.",
    "eyes": "Maximum one-to-one matching of a visible pupil point to a non-closed predicted window containing it; report dimensions. Not a pupil-centre estimator.",
    "paint_codes": ["outside", "base", "shadow", "highlight", "ink"],
    "paint_rule": "Approximation only. Background outside visibility; ink alpha >.2 takes priority, then highlight luminance >.035, then shadow drop >.05, else base.",
    "uncertainty": "Within visible area, unassigned or parser vote score <.76. No score inferred for ungraded categories.",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(type(obj).__name__)
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False, default=convert)
        f.write("\n")


def predict(source, dest, weights, eye_files):
    import dye_family, eye_locator, figure_parts, fold_study, foreign_pigment, form_pose
    import hair_flow, hair_islands, hair_material, hair_surface, lock_flow, pigment_edge
    import stroke_context, studio_models
    from colorfix import load_source, to_lab
    from paint_study import gray, separate_reflections
    from redraw import analyze
    from scene import analysis_plate, canvas_mode, visible_rgb
    from studio import plate_for_models
    from studio_grid import Grid, PART_NAMES, atlas

    dest.mkdir()
    digest = sha(source)
    master, alpha = load_source(source)
    rgb = visible_rgb(master, alpha)
    grid = Grid(*rgb.shape[1::-1])
    mode = canvas_mode(rgb, alpha)
    preview = plate_for_models(rgb, alpha)
    plate = analysis_plate(rgb, alpha) if mode == "transparent" else rgb
    geo = analyze(plate, mode, alpha, None, 1.0, True)
    visible = geo.sil.copy() if mode == "paper" else np.ones(rgb.shape[:2], bool)
    opaque = np.ones_like(visible)
    if alpha is not None:
        visible &= alpha >= 32
        opaque = alpha >= 245
    stack = geo.decompose(plate)
    separate_reflections(stack)
    ink = stack.lines[..., 3]
    z = studio_models.depth(weights["depth"], preview, visible)

    # Match v14's illustration parser and geometry refinements. No reviewed mask,
    # colour target, optional guide, proposal renderer or delivered image is consulted.
    lab = to_lab(rgb)
    stains = foreign_pigment.evidence(rgb, lab, ink, z, visible & opaque, grid)
    proxy, _ = stroke_context.structure_plate(rgb, lab, visible & opaque)
    fields = foreign_pigment.analysis_fields(stains)
    ref = foreign_pigment.for_parsing(preview if proxy is None else plate_for_models(proxy, alpha), fields)
    boundary = foreign_pigment.for_locks(rgb if proxy is None else proxy, fields) if fields else proxy
    labels, confidence, _, _, pose, parsing = figure_parts.parse(ref, visible, ink, z, weights, grid)
    joined = hair_material.bridge(labels, ink, lab, z)
    joined |= hair_flow.recover(labels, lab, ink, opaque & visible)
    labels[joined] = PART_NAMES.index("hair")
    confidence[joined] = 0.76
    fringe = pigment_edge.find(rgb, labels, ink, opaque)
    hair_islands.reassign(lab, labels, confidence, opaque, ink)
    hair = (labels == PART_NAMES.index("hair")) & opaque
    roles = hair_material.analyse(rgb, lab, hair, family=dye_family.measure(rgb, hair))
    hair_material.regroup(stack, roles)

    ids, parts, chart = atlas(preview, labels, confidence, visible, z, grid)
    names = {p["id"]: p["part"] for p in parts}
    codes = np.zeros(len(parts) + 1, np.uint8)
    codes[0] = TAXONOMY.index("unassigned")
    for n, name in names.items():
        codes[n] = TAXONOMY.index(TO_CLASS[name])
    classified = codes[ids]
    classified[~visible] = TAXONOMY.index("background")
    uncertain = visible & ((ids == 0) | (confidence < 0.76))
    chart.save(dest / "parts.png")
    Image.fromarray(ids).save(dest / "parts_id.png")
    Image.fromarray(classified).save(dest / "classes.png")
    Image.fromarray(visible).save(dest / "visible.png")
    Image.fromarray(uncertain).save(dest / "uncertain.png")
    Image.fromarray(np.uint16(np.rint(z * 65535))).save(dest / "depth.png")
    Image.fromarray(np.uint8(np.rint(255 * confidence * visible))).save(dest / "vote_strength.png")

    eyes = eye_locator.locate(preview, eye_files)
    portrait = preview.copy()
    draw = ImageDraw.Draw(portrait)
    for eye in eyes:
        x, y, r, b = eye["box"]
        draw.rectangle((x, y, r - 1, b - 1), outline="#cb6220" if eye["closed_or_narrow"] else "#1fa684", width=2)
    portrait.save(dest / "eyes.png")
    form_pose.pose_preview(preview, pose).save(dest / "pose.png")
    pins = fold_study.anchors(pose["joints"], {})
    support = np.isin(ids, [k for k, v in names.items() if v == "sleeve"])
    folds = fold_study.folds(rgb, ids, names, z, ink, pins, grid, support)
    fold_study.preview(preview, folds, pins).save(dest / "folds.png")
    locks, tracks = lock_flow.trace_locks(rgb, ids, names, grid, profiles=True, boundary_rgb=boundary)
    pigment_edge.bind(fringe, locks, tracks, ids, rgb, ink)
    lock_flow.complete_sections(locks, tracks, ids, ink, z)
    lock_flow.crossing_guard(rgb, locks, tracks)
    relations, dividers = hair_surface.boundaries(locks, tracks, z, ink, grid)
    Image.fromarray(locks).save(dest / "locks_id.png")
    lock_flow.preview(preview, locks, tracks).save(dest / "locks.png")
    hair_surface.preview(preview, locks, relations).save(dest / "order.png")
    Image.fromarray(dividers).save(dest / "dividers.png")

    diffuse = stack.flat * stack.shadow
    shade = gray(stack.flat - diffuse)
    shine = gray((1 - diffuse) * stack.highlight)
    paint = np.select([~visible, ink > .2, shine > .035, shade > .05], [0, 4, 3, 2], default=1).astype(np.uint8)
    Image.fromarray(paint).save(dest / "paint_id.png")
    colors = np.uint8([[241,242,244], [255,223,163], [70,113,163], [255,255,255], [43,33,56]])
    Image.fromarray(colors[paint]).save(dest / "paint.png")
    metadata = {
        "input": source.name, "source_sha256": digest, "size": preview.size, "mode": mode,
        "visible_pixels": int(visible.sum()), "unassigned_visible_pixels": int((visible & (ids == 0)).sum()),
        "uncertain_pixels": int(uncertain.sum()), "parts": len(parts), "views": parsing["views"],
        "class_pixels": {k:int((classified == i).sum()) for i,k in enumerate(TAXONOMY)},
        "eye_windows": len(eyes), "joints": Counter(j["status"] for j in pose["joints"].values()),
        "fold_edges": Counter(p["kind"] for p in folds), "lock_segments": len(tracks),
        "contact_candidates": Counter(p["order"] for p in relations),
        "paint_pixels": {k:int((paint == i).sum()) for i,k in enumerate(PROTOCOL["paint_codes"])},
    }
    save(dest / "detection.json", {"summary": metadata, "parts": parts, "pose": pose, "eyes": eyes,
                                  "folds": folds, "pins": pins, "tracks": tracks, "contacts": relations})
    if sha(source) != digest:
        raise ValueError("Source changed while reading")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Local v14 code and verified ONNX model directory")
    parser.add_argument("--out", required=True, type=Path, help="New child directory beside this tool; never overwritten")
    parser.add_argument("inputs", nargs="+", type=Path, help="Authorized native source image(s), never labels or delivery exports")
    args = parser.parse_args()
    repo, out = args.repo.resolve(strict=True), args.out.resolve()
    if out.parent != Path(__file__).resolve().parent or out.is_relative_to(repo) or out.exists():
        parser.error("Use an unused run name next to this tool and outside the source repository")
    sources = [s.resolve(strict=True) for s in args.inputs]
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", s.stem) or s.suffix.lower() not in (".png",".jpg",".jpeg") for s in sources):
        parser.error("Use PNG or JPEG images with short ASCII filenames")
    if len({s.stem.casefold() for s in sources}) != len(sources) or len({sha(s) for s in sources}) != len(sources):
        parser.error("Duplicate image names or duplicate source bytes")
    rev = subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "--no-optional-locks", "-C", str(repo), "status", "--porcelain", "--", "scripts"])
    if dirty:
        parser.error("Record a clean source revision before sealing this baseline")
    sys.path.insert(0, str(repo / "scripts"))
    import eye_locator, illustration_models, studio_models
    models = repo / "models" / "studio"
    weights = {k:illustration_models.verified(models, k) for k in illustration_models.MODELS}
    weights["depth"] = studio_models.verified(models, "depth")
    eye_files = eye_locator.verified_files(models)
    digests = {k:v[2] for k,v in {**illustration_models.MODELS, "depth":studio_models.MODELS["depth"], **eye_locator.EYE_MODELS}.items()}
    cv2.setNumThreads(3)
    out.mkdir()
    summaries = {}
    for source in sources:
        print("Detecting", source.name, flush=True)
        summaries[source.stem] = predict(source, out / source.stem, weights, eye_files)
        print("Extracted", source.name, flush=True)
    files = {str(p.relative_to(out)):sha(p) for p in sorted(out.rglob("*")) if p.is_file()}
    record = {
        **PROTOCOL, "source_commit":rev, "predictor_sha256":sha(Path(__file__).resolve()),
        "weights_sha256":digests, "generated_utc":datetime.now(timezone.utc).isoformat(),
        "runtime":{"python":sys.version.split()[0], "numpy":np.__version__, "cv2":cv2.__version__, "Pillow":PIL.__version__, "onnxruntime":ort.__version__},
        "predictions":summaries, "files":files,
    }
    save(out / "manifest.json", record)
    print("Frozen manifest SHA-256:", sha(out / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()

