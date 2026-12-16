"""Infer donor and receiver of a suspected colour bleed from two reference surfaces outside it.

``assess(lab, mask, valid, ink, pen)`` samples a ring 12-40 px around ``mask`` (outside it, valid,
off ink), splits the ring into two spatially coherent colour surfaces and tests the stain colour:

- it must lie between them on the receiver -> donor line in CIELAB (a mixture), not off the line
  (an unrelated spot) and not lighter than both (a highlight or reflection);
- the receiver is the surface that holds most of the stain's rim; the donor must also touch it;
- stain pixels nearest the donor must be at least as donor-like as the rest (continuity).

Reasons separate missing evidence (no_mask, insufficient_context, single_surface, ambiguous_direction)
from a real defect that is not a bleed (highlight, off_line_spot, outside_span, not_adjacent,
no_continuity, weak_evidence). Points are [x, y] pixel indices, deep inside each surface.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

MIN_SEPARATION = 12.0  # CIELAB distance between the two reference surfaces
MAX_RESIDUAL = 0.35  # off-line distance, as a share of the separation
SPAN = (0.15, 1.1)  # receiver 0 -> donor 1; a full-strength spill reaches 1
MIN_DONOR_SHARE = 0.1
DIRECTION_MARGIN = 0.1
MIN_CONTINUITY = 0.35
HIGHLIGHT_L = 4.0
PASS = 0.5


def _answer(reason, score=0.0, donor=None, receiver=None):
    return {
        "bleed": donor is not None,
        "score": round(float(score), 4),
        "donor_xy": donor,
        "receiver_xy": receiver,
        "reason": reason,
    }


def _validate(lab, mask, valid, ink, pen):
    lab = np.asarray(lab, dtype=np.float64)
    if lab.ndim != 3 or lab.shape[2] != 3:
        raise ValueError("lab must be H x W x 3")

    def plane(value, name):
        out = np.asarray(value)
        if out.shape != lab.shape[:2] or out.dtype != np.bool_:
            raise ValueError(f"{name} must be a boolean H x W map")
        return out

    valid, ink = plane(valid, "valid"), plane(ink, "ink")
    mask = None if mask is None else plane(mask, "mask")
    pen = float(pen)
    if not math.isfinite(pen) or pen <= 0:
        raise ValueError("pen must be a finite positive number")
    if not np.isfinite(lab[valid]).all():
        raise ValueError("lab must be finite where valid")
    return lab, mask, valid, ink, pen


def _surfaces(lab, band):
    """Two coherent colour surfaces in the ring, or None when it holds only one."""
    x = lab[band]
    xc = x - x.mean(0)
    w, e = np.linalg.eigh(np.einsum("ij,ik->jk", xc, xc) / len(x))
    if w[-1] < 1e-6:
        return None
    p = np.sum(xc * e[:, -1], axis=1)
    mid = 0.5 * (p.min() + p.max())
    centres = np.stack([x[p <= mid].mean(0), x[p > mid].mean(0)])
    for _ in range(12):
        label = np.argmin(((x[:, None] - centres[None]) ** 2).sum(2), 1)
        if label.min() == label.max():
            return None
        new = np.stack([x[label == k].mean(0) for k in (0, 1)])
        if np.allclose(new, centres):
            break
        centres = new
    out, minimum = [], max(20, 0.05 * len(x))
    for k in (0, 1):
        plane = np.zeros(band.shape, np.uint8)
        plane[band] = label == k
        n, cc, stats, _ = cv2.connectedComponentsWithStats(plane, connectivity=8)
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
        if not best or stats[best, cv2.CC_STAT_AREA] < minimum:
            return None
        comp = cc == best
        out.append((comp, np.median(lab[comp], 0)))
    return out if np.linalg.norm(out[0][1] - out[1][1]) >= MIN_SEPARATION else None


def _interior(comp):
    dist = cv2.distanceTransform(np.pad(comp, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return [int(x), int(y)]


def assess(lab, mask, valid, ink, pen):
    lab, mask, valid, ink, pen = _validate(lab, mask, valid, ink, pen)
    if mask is None or not mask.any():
        return _answer("no_mask")
    stain = mask & valid & ~ink
    gap, outer = max(2, round(pen) + 1), float(np.clip(8 * pen, 12, 40))
    d = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
    ink_d = cv2.dilate(np.uint8(ink), np.ones((3, 3), np.uint8)) > 0
    band = (d > gap) & (d <= outer) & valid & ~ink_d
    if stain.sum() < 4 or band.sum() < 40:
        return _answer("insufficient_context")
    surfaces = _surfaces(lab, band)
    if surfaces is None:
        return _answer("single_surface")
    r = max(1, round(pen)) + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    rim = (cv2.dilate(np.uint8(mask), disk) > 0) & ~mask & valid
    owner = np.zeros(mask.shape, np.int8)
    owner[surfaces[0][0]], owner[surfaces[1][0]] = 1, 2
    dist, (iy, ix) = ndimage.distance_transform_edt(owner == 0, return_indices=True)
    near = owner[iy, ix][rim & (dist <= outer)]
    if not near.size:
        return _answer("insufficient_context")
    shares = [float(np.mean(near == k)) for k in (1, 2)]
    if abs(shares[0] - shares[1]) < DIRECTION_MARGIN:
        return _answer("ambiguous_direction")
    k = 0 if shares[0] > shares[1] else 1
    (receiver, R), (donor, D), share = surfaces[k], surfaces[1 - k], shares[1 - k]
    v = D - R
    sep2 = float(v @ v)
    c = np.median(lab[stain], 0)
    if c[0] > max(R[0], D[0]) + HIGHLIGHT_L:
        return _answer("highlight")
    t = float((c - R) @ v / sep2)
    resid = float(np.linalg.norm(c - R - t * v))
    if resid > MAX_RESIDUAL * math.sqrt(sep2):
        return _answer("off_line_spot")
    if not SPAN[0] <= t <= SPAN[1]:
        return _answer("outside_span")
    if share < MIN_DONOR_SHARE:
        return _answer("not_adjacent")
    dd = ndimage.distance_transform_edt(~donor)[stain]
    tp = np.sum((lab[stain] - R) * v, axis=1) / sep2
    close = dd <= dd.min() + 2 * max(1.0, pen)
    cont = float(np.median(tp[close]))
    far = float(np.median(tp[~close])) if (~close).any() else cont
    if cont < MIN_CONTINUITY or cont < far - 0.1:
        return _answer("no_continuity")
    terms = (
        1 - resid / (MAX_RESIDUAL * math.sqrt(sep2)),
        min(1.0, share / 0.25),
        min(1.0, math.sqrt(sep2) / (2 * MIN_SEPARATION)),
        min(1.0, cont / 0.6),
    )
    score = math.prod(max(0.0, x) for x in terms) ** 0.25
    if score < PASS:
        return _answer("weak_evidence", score)
    return _answer("bleed", score, _interior(donor), _interior(receiver))
