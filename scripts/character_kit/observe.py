"""Collect source measurements with the studio ONNX models. No repair pass is run."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import cv2
import eye_locator
import eye_study
import figure_parts
import illustration_models
import numpy as np
import studio_models
from PIL import Image, ImageOps
from studio_grid import PART_NAMES, Grid

MAX_SIDE = 1936
GROUPS = {
    "hair": ("hair", "braid", "bangs"),
    "skin": ("face", "arm", "leg", "neck"),
    "fabric": ("dress", "sleeve", "frill", "bodice", "collar", "top", "garment", "skirt", "ribbon"),
    "hardware": ("ornament", "belt", "tassel", "lace", "eyewear"),
    "foot": ("shoe", "boot"),
}
FEATURES = {
    "brow_l": (5, 6, 7),
    "brow_r": (8, 9, 10),
    "eye_l": tuple(range(11, 17)),
    "eye_r": tuple(range(17, 23)),
    "nose": (23,),
    "mouth": tuple(range(24, 28)),
}


def digest(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write(p, data):
    def scalar(v):
        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.generic):
            return v.item()
        raise TypeError(type(v))

    Path(p).write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, default=scalar, indent=2) + "\n",
        encoding="utf-8",
    )


def save(p, a):
    Image.fromarray(a).save(p, compress_level=3)


def rgba(p):
    with Image.open(p) as raw:
        return ImageOps.exif_transpose(raw).convert("RGBA")


def hex_value(rgb):
    return "#" + bytes(np.uint8(np.rint(np.clip(rgb, 0, 255)))).hex().upper()


def plate_of(pic, side=MAX_SIDE):
    pic = pic.copy()
    pic.thumbnail((side, side), Image.Resampling.LANCZOS)
    data = np.array(pic)
    alpha = data[:, :, 3]
    bg = "alpha"
    if alpha.min() == 255:
        # Only suppress a near-white field connected to the outside.
        v = (data[:, :, :3].min(axis=2) > 246) & (np.ptp(data[:, :, :3], axis=2) < 7)
        border = np.r_[v[0], v[-1], v[:, 0], v[:, -1]]
        if border.mean() > 0.72:
            _, cc = cv2.connectedComponents(np.uint8(v))
            ids = np.unique(np.r_[cc[0], cc[-1], cc[:, 0], cc[:, -1]])
            alpha = np.where(np.isin(cc, ids[ids != 0]), 0, 255).astype(np.uint8)
            data[:, :, 3] = alpha
            bg = "edge_connected_paper_estimate"
        else:
            bg = "opaque_scene"
    if np.sum(alpha > 32) < 200:
        raise ValueError("No measurable subject in the source")
    rgb = np.uint8(np.rint((data[:, :, :3].astype(np.float32) - 225) * (alpha[:, :, None] / 255.0) + 225))
    return data, rgb, bg


def models_at(root):
    return {
        **eye_locator.verified_files(root),
        "depth": studio_models.verified(root, "depth"),
        **{k: illustration_models.verified(root, k) for k in ("anime_parts", "anime_pose")},
    }


def _landmarks(rgb, box, session):
    # Same model input as eye_locator, retaining the entire heatmap set.
    x, y, w, h, _ = box
    width = max(w, h) * 1.375
    centre = np.array([x + w / 2, y + h / 2])
    tf = np.eye(2, 3, dtype=np.float32) * (256 / width)
    tf[:, 2] = 128 - centre * (256 / width)
    input_rgb = cv2.warpAffine(rgb, tf, (256, 256))
    values = (input_rgb.astype(np.float32) / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32(
        [0.229, 0.224, 0.225]
    )
    heat = session.run(None, {"rgb": values.transpose(2, 0, 1)[None]})[0][0]
    if len(heat) != 28:
        raise ValueError("Expected the verified 28-point illustration model")
    points = []
    for tile in heat:
        y, x = np.unravel_index(tile.argmax(), tile.shape)
        l, t = max(0, x - 1), max(0, y - 1)
        weights = np.maximum(tile[t : y + 2, l : x + 2], 0)
        rows, cols = np.indices(weights.shape)
        pt = np.array(
            [
                l + (weights * cols).sum() / max(weights.sum(), 1e-7),
                t + (weights * rows).sum() / max(weights.sum(), 1e-7),
            ]
        )
        points.append([*((pt / tile.shape[::-1] - 0.5) * width + centre), float(tile[y, x])])
    return np.array(points)


def _color(rgb, mask):
    return hex_value(np.median(rgb[mask], axis=0)) if mask.any() else None


def face_read(rgb, models):
    faces = eye_locator.faces(rgb, eye_locator._session(models["face"]))
    if not faces:
        return {"state": "no_reliable_face", "eyes": []}
    box = max(faces, key=lambda b: b[2] * b[3] * b[4])
    lm = _landmarks(rgb, box, eye_locator._session(models["eye_landmarks"]))
    lids = eye_locator.eye_windows(lm[11:23].reshape(2, 6, 3), box, rgb.shape[1::-1])
    for e in lids:
        x, y, u, v = e["box"]
        patch = rgb[y:v, x:u]
        if e["closed_or_narrow"]:
            e["study"] = {"status": "narrow_or_closed"}
            continue
        rec, zones = eye_study.analyze_eye(np.float32(patch) / 255)
        e["study"] = rec
        if rec["status"] == "iris":
            e["tones"] = {k: _color(patch, zones == j) for j, k in enumerate(eye_study.ZONE_NAMES) if j}
            e["spot_pixels"] = int((zones == 5).sum())
            e["blue_or_gold"] = _color(patch, (zones > 0) & (zones != 5) & (np.ptp(patch, 2) > 28))
    p = lm[:, :2]

    def measure(a, b):
        return float(np.linalg.norm(a - b))

    face_width = measure(p[0], p[4])
    eyes = np.array([p[11:17].mean(0), p[17:23].mean(0)])
    separation = max(1, measure(*eyes))
    eye_mid = eyes.mean(0)
    angle = np.arctan2(*(eyes[1] - eyes[0])[::-1])
    U = np.array([np.cos(angle), np.sin(angle)])
    V = np.array([-U[1], U[0]])
    face_width = max(face_width, 0.5 * box[2])
    chin = max(1, float((p[2] - eye_mid) @ V))

    def extent(a):
        return [round(float(np.ptp(a @ u)), 3) for u in (U, V)]

    geometry = {k: extent(p[list(idx)]) for k, idx in FEATURES.items()}
    shape = lambda key: np.mean([geometry[key + "_" + side] for side in "lr"], axis=0)
    eye_w, eye_h = shape("eye")
    ratios = {
        "eye_spacing": separation / face_width,
        "eye_width": eye_w / face_width,
        "eye_height": eye_h / face_width,
        "eye_aspect": eye_h / max(1, eye_w),
        "mouth_width": geometry["mouth"][0] / face_width,
        "nose_y": float((p[23] - eye_mid) @ V) / chin,
        "mouth_y": float((p[24:28].mean(0) - eye_mid) @ V) / chin,
        "brow_width": shape("brow")[0] / face_width,
        "brow_gap": float((eye_mid - p[5:11].mean(0)) @ V) / face_width,
    }
    return {
        "state": "measured" if len(lids) == 2 else "review_eyes",
        "face_count": len(faces),
        "box_xywh": list(box[:4]),
        "face_score": box[4],
        "points": lm.round(3),
        "eyes": lids,
        "angle": float(angle),
        "face_width": round(face_width, 3),
        "eye_mid": eye_mid.round(3),
        "eye_to_chin": round(chin, 3),
        "extent": geometry,
        "ratios": {k: round(float(v), 5) for k, v in ratios.items()},
    }


def materials(labels):
    return {
        name: np.isin(labels, [j for j, k in enumerate(PART_NAMES) if k in group])
        for name, group in GROUPS.items()
    }


def observe(path, models):
    return observe_master(path, models, rgba(path))


def observe_master(path, models, master):
    """Measure an already oriented analysis image bound to the file at path."""
    raw, rgb, bg = plate_of(master)
    h, w = raw.shape[:2]
    vis = raw[:, :, 3] >= 64
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ink = np.clip((cv2.GaussianBlur(gray, (0, 0), 1.8) - gray) / 51 - 0.12, 0, 1)
    depth = studio_models.depth(models["depth"], Image.fromarray(rgb), vis)
    labels, conf, sem, votes, pose, meaning = figure_parts.parse(
        Image.fromarray(rgb), vis, ink, depth, models, Grid(w, h)
    )
    face = face_read(rgb, models)
    body = cv2.boundingRect(np.uint8(raw[:, :, 3] >= 128))
    joints = pose.get("joints", {})
    ratios = {}
    projected = {}
    for side in ("left", "right"):
        for k, a, b in [
            ("upper_arm", "shoulder", "elbow"),
            ("forearm", "elbow", "wrist"),
            ("thigh", "hip", "knee"),
            ("shin", "knee", "ankle"),
            ("trunk", "shoulder", "hip"),
        ]:
            l = joints.get(f"{side}_{a}")
            r = joints.get(f"{side}_{b}")
            if l and r:
                length = np.linalg.norm(np.subtract(l["xy"], r["xy"]))
                key = side + "_" + k
                ratios[key] = round(float(length / max(1, body[3])), 5)
                projected[key] = l["status"] == r["status"] == "projected"
    if "face_width" in face:
        ratios["face_width"] = round(face["face_width"] / max(1, body[3]), 5)
    info = {
        "source_sha256": digest(path),
        "original_size": master.size,
        "analysis_size": [w, h],
        "body_xywh": body,
        "canvas": bg,
        "analysis_to_native": [master.width / w, master.height / h],
        "face": face,
        "joints": joints,
        "body_ratios": ratios,
        "both_endpoints_projected": projected,
        "views": meaning.get("views"),
        "label_names": {str(i): k for i, k in enumerate(PART_NAMES)},
    }
    maps = {"labels": labels, "depth": depth, "confidence": conf, "votes": votes, "ink": ink, "semantic": sem}
    return master, raw, maps, info
