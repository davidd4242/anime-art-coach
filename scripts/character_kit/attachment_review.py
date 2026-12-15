"""Is a small visible piece the same material as its neighbouring host, or an independent object?

``assess(lab, ink, piece, host, pen)`` combines three readings of one local crop:

* ``surface_crossing.compare``: colour continuity and barriers across the real piece-host interface.
* ``ornament_shape.describe``: closed outline, radial pattern and interior stroke structure of the piece.
* Two-sided interior statistics, taken only from pixels inside the anti-aliased rim and away from ink,
  on the piece and on a nearby band of the host:
  ``piece_in_host`` / ``host_in_piece`` are the shares of one palette within 6 dE of the other;
  ``own_colour`` is the share of piece colours more than 12 dE from every host colour; and
  ``texture`` / ``host_texture`` are the shares of neighbouring interior pairs more than 8 dE apart.
  Comparing whole palettes rather than means keeps a white or red piece apart from a slightly
  different white or red, and keeps a striped or checked cloth together.

Independent needs a strong cue from the piece itself: a closed drawn outline, a concentrated radial
pattern, a texture the host lacks, or a chromatic colour break. A colour break that is only a darker,
unlined version of the host counts as possible shading, not as an object. Same material needs enough
real contact, a matching palette, no ornament structure, and either continuous crossings or matching
texture. The two answers are exclusive; everything else returns both False. Old protection bits and
samples are not used.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .ornament_shape import describe
from .surface_crossing import compare

_MAX_COLOURS = 768
_MATCH, _FOREIGN, _EDGE = 6.0, 12.0, 8.0
_MIN_SAMPLES, _MIN_COVERAGE = 6, 0.25
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def _validate(lab, ink, piece, host, pen):
    lab_f = np.ascontiguousarray(lab, dtype=np.float32)
    if lab_f.ndim != 3 or lab_f.shape[2] != 3 or not np.isfinite(lab_f).all():
        raise ValueError("lab must be a finite (H, W, 3) array")
    masks = []
    for name, mask in (("ink", ink), ("piece", piece), ("host", host)):
        arr = np.asarray(mask)
        if arr.shape != lab_f.shape[:2] or arr.dtype != np.bool_:
            raise ValueError(f"{name} must be a bool mask of shape {lab_f.shape[:2]}")
        masks.append(np.ascontiguousarray(arr))
    if isinstance(pen, (bool, np.bool_)) or not math.isfinite(float(pen)) or float(pen) <= 0:
        raise ValueError("pen must be a positive finite number")
    ink_b, piece_b, host_b = masks
    return lab_f, ink_b, piece_b, host_b & ~piece_b, float(pen)


def _interior(mask, ink, pen):
    """Pixels beyond the anti-aliased rim and at least one pixel away from ink."""
    e = max(1, round(0.5 * pen))
    core = (
        cv2.erode(
            mask.astype(np.uint8),
            np.ones((2 * e + 1, 2 * e + 1), np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        > 0
    )
    return core & ~(cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)


def _texture(lab, mask):
    pairs = hits = 0
    for a, b, ma, mb in (
        (lab[:, 1:], lab[:, :-1], mask[:, 1:], mask[:, :-1]),
        (lab[1:], lab[:-1], mask[1:], mask[:-1]),
    ):
        both = ma & mb
        pairs += int(both.sum())
        hits += int((both & (np.linalg.norm(a - b, axis=-1) > _EDGE)).sum())
    return hits / pairs if pairs else 0.0


def _colours(lab, mask):
    pts = lab[mask]
    if len(pts) > _MAX_COLOURS:
        pts = pts[np.linspace(0, len(pts) - 1, _MAX_COLOURS).astype(np.intp)]
    return pts


def _nearest(src, ref):
    return np.sqrt(((src[:, None, :] - ref[None, :, :]) ** 2).sum(axis=-1)).min(axis=1)


def _palette(lab, inner_piece, inner_band):
    pc, hc = _colours(lab, inner_piece), _colours(lab, inner_band)
    if len(pc) < 8 or len(hc) < 8:
        return None
    dp, dh = _nearest(pc, hc), _nearest(hc, pc)
    own = dp > _FOREIGN
    piece_med = np.median(pc[own] if own.any() else pc, axis=0)
    host_med = np.median(hc, axis=0)
    return {
        "piece_in_host": float((dp <= _MATCH).mean()),
        "host_in_piece": float((dh <= _MATCH).mean()),
        "own_colour": float(own.mean()),
        "chroma_gap": float(np.hypot(*(piece_med[1:] - host_med[1:]))),
        "lightness_gap": float(piece_med[0] - host_med[0]),
    }


def _ring_ink(piece, ink, pen):
    contour = piece & ~(cv2.erode(piece.astype(np.uint8), _CROSS) > 0)
    if not contour.any():
        return 0.0
    r = max(1, round(pen))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return float((cv2.dilate(ink.astype(np.uint8), disk) > 0)[contour].mean())


def _result(same, independent, reason, crossing, shape, evidence):
    clean = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in evidence.items()}
    return {
        "same_material": bool(same),
        "independent": bool(independent),
        "reason": reason,
        "crossing": crossing,
        "shape": shape,
        "evidence": clean,
    }


def assess(lab, ink, piece, host, pen):
    lab, ink, piece, host, pen = _validate(lab, ink, piece, host, pen)
    crossing = compare(lab, ink, piece, host, pen)
    shape = describe(lab, ink, piece, pen)
    if not piece.any() or not host.any():
        return _result(False, False, "empty_mask", crossing, shape, {})
    gap = cv2.distanceTransform((~piece).astype(np.uint8), cv2.DIST_L2, 3)
    band = host & (gap <= max(4.0 * pen, 2.0 * math.sqrt(piece.sum() / math.pi)))
    inner_piece, inner_band = _interior(piece, ink, pen), _interior(band, ink, pen)
    palette = _palette(lab, inner_piece, inner_band)
    tex, host_tex = _texture(lab, inner_piece), _texture(lab, inner_band)
    evidence = {
        "ring_ink": _ring_ink(piece, ink, pen),
        "texture": tex,
        "host_texture": host_tex,
        **(palette or {}),
    }

    shading = (
        palette is not None
        and evidence["ring_ink"] < 0.3
        and palette["lightness_gap"] < -8
        and palette["chroma_gap"] < 20
    )
    strong = []
    if evidence["ring_ink"] >= 0.6 and shape["enclosed"] >= 0.45 and crossing["barrier"] >= 0.5:
        strong.append("closed_outline")
    if shape["radial"] >= 0.4 and shape["fold"] < 0.6:
        strong.append("radial_pattern")
    if shape["structure"] >= 0.4 and tex >= 0.06 and tex >= 2.0 * host_tex + 0.03:
        strong.append("foreign_texture")
    if (
        palette is not None
        and not shading
        and palette["own_colour"] >= 0.35
        and palette["chroma_gap"] >= 10
        and crossing["barrier"] >= 0.5
    ):
        strong.append("colour_break")
    if strong and crossing["coverage"] > 0:
        return _result(False, True, strong[0], crossing, shape, evidence)

    contact = crossing["samples"] >= _MIN_SAMPLES and crossing["coverage"] >= _MIN_COVERAGE
    plain = shape["radial"] < 0.3 and evidence["ring_ink"] < 0.3
    matching = palette is not None and palette["piece_in_host"] >= 0.8 and palette["host_in_piece"] >= 0.5
    continuous = crossing["continuity"] >= 0.6 and crossing["barrier"] <= 0.3
    textured = (
        palette is not None
        and palette["piece_in_host"] >= 0.85
        and palette["host_in_piece"] >= 0.6
        and tex >= 0.02
        and abs(tex - host_tex) <= max(0.04, 0.35 * max(tex, host_tex))
    )
    if contact and plain and matching and (continuous or textured):
        return _result(
            True,
            False,
            "continuous_material" if continuous else "texture_continuous",
            crossing,
            shape,
            evidence,
        )
    if not contact:
        reason = "insufficient_contact"
    elif shading:
        reason = "possible_shading"
    elif palette is None:
        reason = "insufficient_interior"
    else:
        reason = "insufficient_evidence"
    return _result(False, False, reason, crossing, shape, evidence)
