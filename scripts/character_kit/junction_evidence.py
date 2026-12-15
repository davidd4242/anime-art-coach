"""Ink-branch evidence for which of a contact's two parts is in front.

Single entry point ``ink_votes(owners, ink, row, span)``. It only composes the existing pieces:
``ink_branches.branches`` finds three-arm skeleton junctions in a local ink crop,
``junction_fit.fit_junction`` picks the through pair, and ``junction_banks.infer_banks`` reads which
listed part lies beyond the through contour. A crease may end under another object without creating
a third owner ID, so two owners plus three ink strokes are enough.

Coordinates: inside the crop everything stays in the crop's pixel-index frame (x = column,
y = row), which is the frame ``branches`` returns and ``infer_banks`` samples in; arms stay relative
to their centre. The single conversion is adding the crop origin to report ``point`` in the owner
map's frame.
"""

from __future__ import annotations

import numpy as np

from .ink_branches import branches
from .junction_banks import infer_banks
from .junction_fit import fit_junction

_MIN_CONFIDENCE = 0.75
_MIN_SIDE = 12
_MIN_INK = 18


def ink_votes(owners, ink, row, span, *, diagnostics=None):
    """Votes ``{"point", "front", "reason", "confidence", "samples"}`` near this contact's banks."""
    if not isinstance(owners, np.ndarray) or owners.ndim != 2 or owners.dtype != np.uint16:
        raise ValueError("owners must be a 2-D uint16 array")
    ink = np.asarray(ink)
    if ink.shape != owners.shape:
        raise ValueError("ink must have the same shape as owners")
    midpoint = np.mean(np.asarray(row["banks"], dtype=float), axis=0)
    if midpoint.shape != (2,) or not np.isfinite(midpoint).all():
        raise ValueError("row banks must be finite (x, y) points")
    span = float(span)
    radius = min(79, max(30, round(span * 26)))
    x, y = np.floor(midpoint).astype(int)
    h, w = owners.shape
    left, top = max(0, x - radius), max(0, y - radius)
    right, bottom = min(w, x + radius + 1), min(h, y + radius + 1)
    if right - left < _MIN_SIDE or bottom - top < _MIN_SIDE:
        return []
    local = owners[top:bottom, left:right]
    lines = np.ascontiguousarray(ink[top:bottom, left:right], dtype=bool)
    if int(lines.sum()) < _MIN_INK:
        return []
    origin = np.array([left, top], dtype=float)
    reach = min(radius * 0.70, 16 * span)
    votes = []
    for centre, arms in branches(lines, span):
        native = origin + np.asarray(centre, dtype=float)
        if np.linalg.norm(native - midpoint) > reach:
            continue
        fit = fit_junction(arms, span)
        if diagnostics is not None:
            diagnostics["fit"][fit["reason"]] += 1
        if fit["through"] is None or fit["confidence"] < _MIN_CONFIDENCE:
            continue
        seen = infer_banks(local, lines, centre, arms, fit, row["parts"], span)
        if diagnostics is not None:
            diagnostics["banks"][seen["reason"]] += 1
        if seen["front"] is None or seen["confidence"] < _MIN_CONFIDENCE:
            continue
        votes.append(
            {
                "point": native.tolist(),
                "front": int(seen["front"]),
                "reason": "ink_branch_continuity",
                "confidence": round(min(float(seen["confidence"]), float(fit["confidence"])), 4),
                "samples": [len(arm) for arm in arms],
            }
        )
    return votes
