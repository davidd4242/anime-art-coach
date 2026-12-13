"""Relocate a narrow colour fringe to the receiver side of an observed garment contour."""

from __future__ import annotations

import cv2
import numpy as np
from colorfix import to_lab
from studio_grid import PART_NAMES


def _nearest(mask):
    dist, index = cv2.distanceTransformWithLabels(
        np.uint8(~mask), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    coords = np.zeros((int(index.max()) + 1, 2), np.int32)
    coords[index[mask]] = np.column_stack(np.where(mask))
    return dist, index, coords


def find(rgb, labels, ink, opaque):
    """Both a pale hair bank and a coloured fabric bank are required.

    Reject diffuse reflections without an intervening dark lip. A chain of
    original ink pixels between the mark and the donor vetoes reassignment.
    """
    span = min(labels.shape)
    sleeve = labels == PART_NAMES.index("sleeve")
    hair = labels == PART_NAMES.index("hair")
    empty = np.zeros_like(hair)
    if not hair.any() or not sleeve.any():
        return empty
    lab = to_lab(rgb)
    light = lab[..., 0]
    chroma = cv2.magnitude(lab[..., 1], lab[..., 2])
    pale = hair & (chroma < 13) & (light > 78) & (ink < 0.075) & opaque
    dye = (cv2.erode(np.uint8(sleeve), np.ones((5, 5), np.uint8)) > 0) & (chroma > 38) & (light < 70)
    if not pale.any() or not dye.any():
        return empty
    d0, b0, loc0 = _nearest(pale)
    d1, b1, loc1 = _nearest(dye)
    radius = max(4, 0.006 * span)
    between = hair | sleeve | (labels == PART_NAMES.index("ornament")) | (labels == PART_NAMES.index("dress"))
    mask = between & (ink < 0.065) & (d1 < 1.5 * radius) & (d0 < radius) & (chroma > 8) & (d1 > 1.4) & opaque
    if not mask.any():
        return empty
    y, x = np.where(mask)
    ya, xa = loc0[b0[mask]].T
    yb, xb = loc1[b1[mask]].T
    neutral = lab[ya, xa]
    colour = lab[yb, xb]
    sample = lab[mask]
    delta = colour[:, 1:] - neutral[:, 1:]
    offset = sample[:, 1:] - neutral[:, 1:]
    mix = np.sum(offset * delta, 1) / np.maximum(1, np.sum(delta**2, 1))
    facing = (xa - x) * (xb - x) + (ya - y) * (yb - y)
    ok = (mix > 0.13) & (mix < 0.99) & (np.linalg.norm(offset - delta * mix[:, None], axis=1) < 12)
    ok &= (sample[:, 0] - colour[:, 0] > 8) & (neutral[:, 0] - colour[:, 0] > 21) & (facing < 0)
    # The dark lip must fall between the suspected bleed and the garment.
    darkest = sample[:, 0].copy()
    for t in np.linspace(0.0, 1.0, 12)[1:]:
        u = np.rint(x + (xb - x) * t).astype(int)
        v = np.rint(y + (yb - y) * t).astype(int)
        darkest = np.minimum(darkest, light[v, u])
    ok &= darkest < colour[:, 0] - 3
    region = np.zeros_like(mask)
    region[mask] = ok
    _, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(region))
    keep = (stats[:, 4] > max(20, span**2 * 0.000013)) & (np.max(stats[:, 2:4], 1) >= 0.019 * span)
    keep[0] = False
    region = keep[components]
    if not region.any():
        return empty
    region = (
        cv2.morphologyEx(
            np.uint8(region), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        > 0
    )
    region &= between & opaque
    y, x = np.where(region)
    ya, xa = loc0[b0[region]].T
    good = d0[region] < 0.007 * span
    for t in np.linspace(0.0, 1.0, 14):
        u = np.rint(x + (xa - x) * t).astype(int)
        v = np.rint(y + (ya - y) * t).astype(int)
        good &= (ink[v, u] < 0.08) & opaque[v, u] & (light[v, u] >= light[y, x] - 7)
    region[region] = good
    labels[region] = PART_NAMES.index("hair")
    return region


def bind(region, locks, records, ids, rgb, ink):
    """Complete a receiver only inside the validated fringe on this one surface."""
    if not region.any() or not locks.any():
        return
    pale = (locks > 0) & (np.min(rgb, axis=2) > 0.76) & (np.ptp(rgb, axis=2) < 0.12) & (ink < 0.08) & ~region
    if not pale.any():
        return
    distance, mapping, locations = _nearest(pale)
    y, x = np.where(region & (locks == 0) & (distance < min(locks.shape) * 0.008))
    v, u = locations[mapping[y, x]].T
    valid = (ids[y, x] > 0) & (ids[v, u] == ids[y, x])
    for t in np.linspace(0.0, 1.0, 12):
        qx = np.rint(x + (u - x) * t).astype(int)
        qy = np.rint(y + (v - y) * t).astype(int)
        valid &= (ids[qy, qx] == ids[v, u]) & (ink[qy, qx] < 0.08)
        valid &= (locks[qy, qx] == 0) | (locks[qy, qx] == locks[v, u])
    locks[y[valid], x[valid]] = locks[v[valid], u[valid]]
    counts = np.bincount(locks.ravel(), minlength=len(records) + 1)
    for row in records:
        row["pixels"] = int(counts[row["id"]])
