"""Explain a user's two-point question without promoting indirect evidence."""

from __future__ import annotations

import itertools

import numpy as np

from . import fragment_groups
from . import reading_paint as paint


def describe(scene, start, end):
    """Observe the transect. It is not itself a depth measurement."""
    length = max(abs(b - a) for a, b in zip(start, end, strict=True))
    path = np.rint(np.linspace(start, end, length + 1)).astype(int)
    x, y = path.T
    labels = scene.owners[y, x]
    cuts = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    pieces = []
    for l, r in itertools.pairwise(cuts):
        key = int(labels[l])
        pieces.append(
            {
                "surface": key,
                "material": scene.nodes[key]["material"] if key else "outside",
                "samples": int(r - l),
                "xy": path[l].tolist(),
            }
        )
    first, last = int(labels[0]), int(labels[-1])
    outside = bool(np.any(scene.view.raw[y, x, 3] < 190))
    detail = {"traversed": pieces, "transparent_gap": outside, "authorizes_edit": False}
    if not first or not last:
        return dict(detail, assessment="unassigned_endpoint")
    if first == last:
        interior = (scene.view["paint"][y, x] == paint.LINE) & (labels == first)
        center = np.arange(len(labels))
        central = interior & (center > scene.view.width) & (center < length - scene.view.width)
        if outside or len(pieces) > 1:
            reason = "disconnected_on_transect"
        elif central.any():
            reason = "internal_stroke_review"
        else:
            reason = "one_visible_surface"
        return dict(detail, assessment=reason)
    groups = {i: scene.fragments.get(i, i) for i in scene.nodes}
    if outside:
        return dict(detail, assessment="interrupted_by_transparency")
    endpoints = {groups[first], groups[last]}
    if len(endpoints) == 1:
        return dict(detail, assessment="continuous_fragments_review")
    if any(groups.get(p["surface"]) not in endpoints for p in pieces):
        return dict(detail, assessment="intervening_surface")
    if len(pieces) == 2:
        return dict(detail, assessment="two_visible_surfaces")
    # Adjacent fragments may explain why the endpoint ids never touch.
    # Return local contact *identifiers* only. An order of another pair
    # must never become an answer or editing permission for this one.
    nearby = []
    mid = np.mean([start, end], axis=0)
    reach = max(4 * scene.view.width, 0.75 * np.linalg.norm(np.subtract(end, start)))
    traversed = {p["surface"] for p in pieces}
    for r in scene.rows:
        if set(r["parts"]) <= traversed and np.linalg.norm(np.mean(r["banks"], axis=0) - mid) <= reach:
            nearby.append(r)
    refs = fragment_groups.direct_members(groups, (first, last), nearby)
    return dict(detail, assessment="multiple_fragments", related_contacts=refs)
