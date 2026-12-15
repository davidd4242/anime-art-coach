"""Measure three actual ink paths around a visible junction.

Use the owner map and the ink skeleton as independent proposals. Measure
centres and widths on ink, so a segmentation boundary alone is insufficient.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

import cv2
import numpy as np

from . import reading_paint as paint
from .junction_evidence import ink_votes
from .junction_fit import fit_junction


def _junctions(owners, row, span):
    """Nearest tripoints at this contact only. Exclude paper, Xs and holes."""
    h, w = owners.shape
    a, b = row["parts"]
    x, y = np.mean(row["banks"], axis=0)
    reach = min(160, max(15 * span, 0.026 * h))
    l, t, r, bottom = row["box"]
    l, t = max(0, l - 2, int(x - reach)), max(0, t - 2, int(y - reach))
    r, bottom = min(w, r + 2, int(x + reach) + 1), min(h, bottom + 2, int(y + reach) + 1)
    area = owners[t:bottom, l:r]
    if min(area.shape) < 2:
        return
    corners = np.stack((area[1:, 1:], area[1:, :-1], area[:-1, 1:], area[:-1, :-1]))
    candidate = (corners == a).any(0) & (corners == b).any(0) & (corners != 0).all(0)
    candidate &= ((corners != a) & (corners != b)).any(0)
    yy, xx = np.nonzero(candidate)
    near = np.hypot(xx + l + 0.5 - x, yy + t + 0.5 - y)
    distinct = []
    for i in np.argsort(near, kind="stable"):
        if near[i] > reach or len(distinct) >= 3:
            break
        ids = set(map(int, corners[:, yy[i], xx[i]]))
        if len(ids) != 3:
            continue
        point = np.array([float(xx[i] + l + 0.5), float(yy[i] + t + 0.5)])
        if any(np.linalg.norm(point - q) < span * 6 for q in distinct):
            continue
        distinct.append(point)
        yield point, sorted(ids)


def _edge(area, pair):
    """Return subpixel transitions between precisely these two owner IDs."""
    a, b = pair
    points = []
    for axis in (0, 1):
        x, y = (area[:-1], area[1:]) if axis == 0 else (area[:, :-1], area[:, 1:])
        rows, cols = np.nonzero(((x == a) & (y == b)) | ((x == b) & (y == a)))
        points.append(np.column_stack((cols + axis * 0.5, rows + (1 - axis) * 0.5)))
    return np.vstack(points)


def _arm(area, ink, origin, pair, span):
    points = _edge(area, pair) - origin
    radii = np.linalg.norm(points, axis=1)
    if len(points) < 6:
        return None
    # A broken contour must not jump to a distant line of the same colour.
    path = []
    for radius in np.arange(max(2.0, 1.6 * span), 10.1 * span, max(1.0, span * 0.5)):
        samples = points[np.abs(radii - radius) <= 0.8]
        if not len(samples):
            continue
        point = np.median(samples, axis=0)
        if np.max(np.linalg.norm(samples - point, axis=1)) > max(2.0, 1.4 * span):
            return None
        if np.linalg.norm(point - (path[-1] if path else 0)) > max(3.5, 3 * span):
            break
        path.append(point)
    if len(path) < 6:
        return None
    path = np.array(path)
    # A centred secant is less sensitive to one-pixel steps than the
    # immediate normal of the owner map.
    pos = np.arange(len(path))
    tangent = path[np.minimum(len(path) - 1, pos + 2)] - path[np.maximum(0, pos - 2)]
    normals = tangent[:, ::-1] * [-1.0, 1.0]
    normals /= np.maximum(1e-6, np.linalg.norm(normals, axis=1, keepdims=True))
    width = int(np.ceil(2.5 * span + 1))
    offsets = np.arange(-width, width + 0.1, 0.5)
    scan = origin + path[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    coverage = cv2.remap(ink, scan.astype("f"), None, cv2.INTER_LINEAR)
    points = []
    for centre, normal, profile in zip(path, normals, coverage, strict=True):
        hits = np.flatnonzero(profile >= 0.5)
        if not len(hits):
            continue
        groups = np.split(hits, np.flatnonzero(np.diff(hits) > 1) + 1)
        pixels = min(groups, key=lambda g: min(abs(offsets[g])))
        left, right = offsets[pixels[0]], offsets[pixels[-1]]
        displacement = 0.5 * (left + right)
        if left <= -width or right >= width or abs(displacement) > span + 1:
            continue
        tip = centre + normal * displacement
        if points and np.linalg.norm(tip - np.asarray(points[-1][:2])) > max(3.0, 2.4 * span):
            break
        points.append([*tip, right - left + 0.5])
    if len(points) < 6 or np.linalg.norm(points[0][:2]) > 3.3 * span:
        return None
    return np.asarray(points)


def trace(owners, ink, row, pen_width, *, diagnostics=None):
    """Return a local, review-only contour hypothesis. Never infer hidden paint."""
    span = float(np.clip(pen_width, 1.0, 16.0))
    radius = int(np.ceil(13 * span + 3))
    proposals = []
    reasons = []
    for centre, keys in _junctions(owners, row, span):
        x, y = np.floor(centre).astype(int)
        h, w = owners.shape
        if not (radius <= x < w - radius and radius <= y < h - radius):
            reasons.append("clipped")
            continue
        sl = np.s_[y - radius : y + radius + 1, x - radius : x + radius + 1]
        pairs = list(combinations(keys, 2))
        mask = np.asarray(ink[sl], dtype="f")
        arms = [_arm(owners[sl], mask, centre - [x - radius, y - radius], pair, span) for pair in pairs]
        if any(arm is None for arm in arms):
            reasons.append("insufficient_strokes")
            continue
        fit = fit_junction(arms, span)
        if fit["through"] is None or fit["confidence"] < 0.75:
            reasons.append(fit["reason"])
            continue
        i, j = fit["through"]
        shared = next(iter(set(pairs[i]).intersection(pairs[j])))
        if shared not in row["parts"]:
            reasons.append("third_surface_in_front")
            continue
        proposals.append(
            {
                "front": shared,
                "point": centre.tolist(),
                "confidence": round(float(fit["confidence"]), 4),
                "reason": "through_contour",
                "samples": [len(arm) for arm in arms],
            }
        )
    # Independent extractions may disagree. Abstain instead of counting
    # the two measurements of the same physical stroke as two votes.
    proposals.extend(ink_votes(owners, ink, row, span, diagnostics=diagnostics))
    if not proposals:
        return {"front": None, "reason": reasons[0] if reasons else "no_local_tripoint"}
    if len({p["front"] for p in proposals}) > 1:
        return {"front": None, "reason": "competing_tripoints"}
    return max(proposals, key=lambda p: p["confidence"])


def audit(view, scene):
    """Measure existing contacts without adding votes or creating new queries."""
    ink = view["paint"] == paint.LINE
    counts = Counter()
    stages = {"fit": Counter(), "banks": Counter()}
    checks = []
    for row in scene.rows:
        if row.get("bank_review", {}).get("taper"):
            counts["pen_taper"] += 1
            continue
        fit = trace(scene.owners, ink, row, view.width, diagnostics=stages)
        counts[fit["reason"]] += 1
        if fit["front"] is None:
            continue
        state = (
            "unconfirmed" if row["front"] is None else "agrees" if row["front"] == fit["front"] else "differs"
        )
        checks.append({"id": row["id"], "grid": row["grid"], "against_scene": state, **fit})
    return {
        "contacts": len(scene.rows),
        "outcomes": dict(counts),
        "ink_observations": {key: dict(value) for key, value in stages.items()},
        "evidence": checks,
        "authorizes_edit": False,
    }
