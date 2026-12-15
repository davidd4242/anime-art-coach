"""Conservative crossed light probes, independent of hue, opacity or edit locks.

A darker surface is not necessarily the receiver. A vote requires a *return*
from an edge shadow toward the local lit pigment on one side, a corresponding
paint-role change and a stable opposite side over several neighbouring rays.
"""

from __future__ import annotations

import numpy as np

from . import contact_scan
from . import reading_paint as paint


def _sample(ids, tones, lab, centre, direction, key, pen):
    h, w = ids.shape
    distances = np.arange(0.7, max(6, round(7 * pen)) + 1, 1.0)
    pts = np.rint(centre[:, None, :] + direction[:, None, :] * distances[None, :, None]).astype(int)
    x, y = pts[..., 0], pts[..., 1]
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    pos = (y.clip(0, h - 1), x.clip(0, w - 1))
    run = np.logical_and.accumulate(ok & (ids[pos] == key), axis=1)
    roles = tones[pos]
    light = lab[pos]
    valid = run & np.isin(roles, (paint.BASE, paint.SHADOW, paint.TRANSITION))
    inner = valid & (distances >= 0.8 * pen) & (distances < 3.0 * pen)
    outer = valid & (distances >= 4 * pen)

    def average(mask):
        return (light * mask[..., None]).sum(axis=1) / np.maximum(1, mask.sum(axis=1, keepdims=True))

    difference = average(outer) - average(inner)
    good = (inner.sum(1) >= 2) & (outer.sum(1) >= 2)
    # A printed black border or a new, saturated accent is not evidence.
    retained_hue = np.linalg.norm(difference[:, 1:], axis=1) < 10.0
    dim = (difference[:, 0] > 4.0) & (difference[:, 0] < 35.0)
    shadow = (inner & (roles == paint.SHADOW)).sum(1) >= 0.5 * inner.sum(1)
    lit = (outer & (roles == paint.BASE)).sum(1) >= 0.6 * outer.sum(1)
    return good, retained_hue & dim & shadow & lit, np.linalg.norm(difference, axis=1) < 6


def measure(ids, tones, lab, parts, edge, pen):
    if len(edge) < 8:
        return None
    # The native edge collector is ordered by id, not by position.
    sorted_edge = edge[np.argsort(edge[:, 1], kind="stable")]
    chosen = np.linspace(0, len(edge) - 1, min(48, len(edge))).astype(int)
    span = max(1.0, float(pen))
    normal = np.column_stack(contact_scan._local_normals(*sorted_edge.T, chosen, max(3.0, 2.0 * span)))
    p = sorted_edge[chosen]
    mid = 0.5 * (p[:, :2] + p[:, 2:])
    left, la, ls = _sample(ids, tones, lab, mid, -normal, parts[0], span)
    right, ra, rs = _sample(ids, tones, lab, mid, normal, parts[1], span)
    ok = left & right
    if ok.sum() < max(7, 0.48 * len(chosen)):
        return None
    a = float((la & rs)[ok].mean())
    b = float((ra & ls)[ok].mean())
    if max(a, b) < 0.54 or min(a, b) > 0.08:
        return None
    return {
        "front": int(parts[1] if a > b else parts[0]),
        "paired": int(ok.sum()),
        "receiver_share": round(max(a, b), 4),
        "opposition": round(min(a, b), 4),
    }
