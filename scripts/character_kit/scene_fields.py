"""Image-wide observations for reclassification. No edit or protection fields."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree

from . import layer_anatomy, pigment_cells
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp
from .reading_review import _project
from .scene_vision import ROLE


@dataclass(frozen=True)
class Observations:
    """The segmentation pass gets pixels, priors and appearance only."""

    rgba: np.ndarray
    owners: np.ndarray
    material: np.ndarray
    ink: np.ndarray
    depth: np.ndarray
    parser: np.ndarray
    tone: np.ndarray
    landmarks: dict
    pen: float
    profile: dict
    structure: np.ndarray
    attached: frozenset[int] = frozenset()
    pleats: frozenset[int] = frozenset()


def _predict(rgb, visible, models):
    """Reconsider skin, clothing and hair at two framings and their reflections."""
    if models is None:
        return {}, None
    import figure_parts
    import illustration_models
    import onnxruntime as ort

    path = illustration_models.verified(Path(models), "anime_parts")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.log_severity_level = 3
    engine = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    x, y, w, h = cv2.boundingRect(visible.astype("u1"))
    if min(w, h) < 24:
        return {}, None
    side = max(w, h)
    # Retain the initial subject framing. The second scale looks at the
    # centre of the figure to avoid losing hands and complex dress edges.
    square = (x + (w - side) // 2, y + (h - side) // 2, side, side)
    crop = (x, y + round(0.10 * h), w, max(1, round(0.66 * h)))
    image = np.where(visible[..., None], rgb, np.uint8(230))
    votes = {k: np.zeros(visible.shape, "f") for k in ("skin", "hair", "cloth", "detail")}
    counted = np.zeros(visible.shape, "f")
    for box in (square, crop):
        for pred in figure_parts._pair(engine, image, box):
            votes["skin"] += pred == 1
            votes["hair"] += pred == 3
            votes["cloth"] += pred >= 10
            votes["detail"] += pred == 11
            counted += pred > 0
    for value in votes.values():
        value /= np.maximum(2, counted)
        value[~visible] = 0
    return votes, illustration_models.MODELS["anime_parts"][2]


def _dist(positive):
    return cv2.distanceTransform(np.uint8(~positive), cv2.DIST_L2, 5)


def _palette(lab, ref, active):
    """A robust, per-drawing Lab palette. Tiny groups have no usable prior."""
    result = np.full(ref.shape, 100.0, "f")
    if ref.sum() < 32:
        return result
    points = lab[ref]
    bins, counts = np.unique(np.floor(points / [4, 3, 3]).astype("i2"), axis=0, return_counts=True)
    ids = np.argsort(-counts, kind="stable")[:128]
    ids = ids[counts[ids] >= max(3, 0.0008 * len(points))]
    if not len(ids):
        return result
    features = ((bins[ids].astype("f") + 0.5) * [4, 3, 3]) * [0.55, 1, 1]
    result[active] = cKDTree(features).query(lab[active] * [0.55, 1, 1])[0]
    return result


def _frame(visible, marks, scale):
    x, y, w, h = cv2.boundingRect(visible.astype("u1"))
    joints = {
        k: (np.array(r["xy"]) + 0.5) * scale - 0.5
        for k, r in marks.get("joints", {}).items()
        if r.get("grid") and r.get("state") not in ("uncertain", "missing")
    }
    face = marks.get("face", {}).get("box")
    if face:
        l, t, r, b = np.array(face) * np.tile(scale, 2)
        head = np.array([(l + r) / 2, (t + b) / 2])
        fw = max(3.0, r - l)
    else:
        head = (x + 0.5 * w, y + 0.15 * h)
        fw = 0.15 * h

    def centre(key, ratio):
        pair = [joints[s + "_" + key] for s in ("left", "right") if s + "_" + key in joints]
        return np.mean(pair, axis=0) if len(pair) == 2 else np.array([head[0], y + ratio * h])

    shoulder = centre("shoulder", 0.26)
    hip = centre("hip", 0.52)
    if hip[1] - shoulder[1] < h * 0.06:
        hip = shoulder + [0, 0.24 * h]
    spread = max(fw * 0.95, h * 0.095)
    if "left_shoulder" in joints and "right_shoulder" in joints:
        spread = np.clip(
            np.linalg.norm(joints["left_shoulder"] - joints["right_shoulder"]), 0.06 * h, 0.34 * h
        )
    return head, fw, shoulder, hip, spread, h


class Fields:
    """Align all observations by native pixel centres before aggregating cells."""

    def __init__(self, obs, models=None):
        self.original = obs
        self.assessments = {}
        h, w = obs.owners.shape
        self.size = (w, h)
        factor = min(1.0, 1640 / max(w, h))
        self.shape = (max(1, round(h * factor)), max(1, round(w * factor)))
        self.scale = np.array(self.shape[::-1]) / [w, h]
        self.pen = max(0.8, float(obs.pen * self.scale.mean()))
        self.profile = obs.profile
        self.ids = _project(obs.owners, self.shape)
        self.owner_size = np.bincount(self.ids.ravel())
        self.family = _project(obs.material, self.shape)
        self.structure = _project(obs.structure, self.shape)
        self.raw = _project(obs.rgba, self.shape)
        self.lab = cv2.cvtColor(self.raw[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
        self.depth = _project(obs.depth, self.shape).astype("f") / 65535.0
        self.tone = _project(obs.tone, self.shape)
        self.ink = ev.coverage(obs.ink, self.shape, minimum=0.18)
        self.visible = (self.ids != 0) & (self.raw[..., 3] >= 190)
        self.solid = self.visible & ~self.ink
        self.interior = self.solid & (self.tone != paint.HIGHLIGHT)
        self.cells = pigment_cells.pigment_cells(self.lab, self.visible, self.ink, self.pen)
        self.boxes = find_objects(self.ids)
        self.cell_boxes = find_objects(self.cells)
        self.head, self.face_width, self.shoulders, self.hips, self.shoulder_width, self.height = _frame(
            self.visible, obs.landmarks, self.scale
        )
        self.arm, self.leg, self.limbs, self.bones = layer_anatomy.supports(
            self.shape, self.scale, obs.landmarks.get("joints", {})
        )
        self.direct = np.array([False] + [r["direct"] for r in self.bones])[self.limbs]
        self.anime, self.parser_hash = _predict(self.raw[:, :, :3], self.visible, models)
        packed = _project(obs.parser, self.shape)
        self.other = np.where((packed & 255) >= 170, ev.ATR[packed >> 8], 0)
        self.confidence = (packed & 255).astype("f") / 255.0
        self.priors = tuple(self.profile["objects"])
        y, x = np.ogrid[: self.shape[0], : self.shape[1]]
        shaft = max(1, self.hips[1] - self.shoulders[1])
        axis = self.shoulders[0] + (self.hips[0] - self.shoulders[0]) * np.clip(
            (y - self.shoulders[1]) / shaft, 0, 1
        )
        self.chest = (
            (np.abs(x - axis) < self.shoulder_width * 0.71)
            & (y > self.head[1] + self.face_width * 0.26)
            & (y < self.shoulders[1] + shaft * 0.60)
        )
        self.below = (y > self.hips[1] - 0.04 * self.height) & self.visible
        self.cranium = ((x - self.head[0]) ** 2 + ((y - self.head[1]) * 0.95) ** 2) < (
            self.face_width * 1.25
        ) ** 2
        self.footward = (y > self.hips[1] + 0.18 * self.height) & self.visible
        self._learn_colour()

    def _learn_colour(self):
        family, lab = self.family, self.lab
        skin = self.interior & np.isin(family, [vp.ARM, vp.LEG, vp.FACE])
        active = self.solid
        origin = (lab[:, :, 0] > 50) & (lab[:, :, 1] > 1) & (lab[:, :, 2] > -4)
        anchor = skin & origin & ((family == vp.FACE) | (self.other == family) | (self.vote("skin") >= 0.58))
        if anchor.sum() < 40:
            anchor = skin & origin
        self.skin_gap = _palette(lab, anchor, active)
        self.hair_gap = _palette(
            lab,
            self.interior & (family == vp.HAIR) & ((self.other == vp.HAIR) | (self.vote("hair") >= 0.6)),
            active,
        )
        self.fabric_gap = _palette(
            lab, self.interior & (family == vp.CLOTH) & (self.other == vp.CLOTH), active
        )
        self.skin_tone = (self.skin_gap < 5.5) & (lab[..., 1] > 1.4) & (lab[..., 2] > -5) & (lab[..., 0] > 38)
        self.near_skin = _dist(skin & (family != vp.FACE))
        self.near_cloth = _dist((family == vp.CLOTH) & self.solid)
        self.near_hair = _dist((family == vp.HAIR) & self.solid)

    def vote(self, name):
        if name in self.anime:
            return self.anime[name]
        return np.zeros(self.shape, "f")

    def context(self, point, kinds=None, *, target=None, host=None):
        """Return the best spatially compatible item, never a whole class mask."""
        size = np.array(self.shape[::-1])
        x, y = (np.asarray(point) + 0.5) / size * [4, 6]
        best = 0.0
        for item in self.priors:
            if kinds and item["kind"] not in kinds:
                continue
            if target and ROLE[item["kind"]] != target:
                continue
            a, b = item["cell"]
            distance = np.hypot(
                max(0, abs(x - (ord(a) - 65 + 0.5)) - 0.5), max(0, abs(y - (int(b) - 0.5)) - 0.5)
            )
            strength = max(0, 1.0 - distance * 0.94)
            if host and item["host"] not in (host, "unknown"):
                strength *= 0.64
            best = max(best, strength)
        return float(best)
