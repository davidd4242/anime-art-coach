"""Context checks for visible light marks. They do not decide whether to edit a mark."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import visible_parts as parts


def eye_windows(eyes, region):
    """Keep pupil glints separate from a continuous bright sclera."""
    x, y, right, bottom = region
    lid = np.zeros((bottom - y, right - x), bool)
    outside = np.zeros_like(lid)
    for item in eyes:
        a, b, u, v = item["box"]
        if item.get("review") or a >= right or b >= bottom or u <= x or v <= y:
            continue
        piece = np.s_[max(0, b - y) : v - y, max(0, a - x) : u - x]
        lid[piece] = True
        if item.get("closed_or_narrow"):
            outside[piece] = True
        elif "radii" in item and item.get("iris"):
            cx, cy = item["iris"]
            rx, ry = item["radii"]
            gy, gx = np.ogrid[max(b, y) : min(v, bottom), max(a, x) : min(u, right)]
            distance = ((gx - cx) / max(1.0, rx)) ** 2 + ((gy - cy) / max(1.0, ry)) ** 2
            outside[piece] = distance > 1.05
    return lid, outside


def compact_glints(tags, under, eyes, candidate, glint):
    """Reject broad iris colour bands even when they contrast with a dark pupil."""
    for eye in eyes:
        if eye.get("review") or eye.get("closed_or_narrow") or "radii" not in eye:
            continue
        x, y, u, v = eye["box"]
        rx, ry = eye["radii"]
        sl = np.s_[y:v, x:u]
        patch = tags[sl]
        pending = patch == candidate
        if not pending.any():
            continue
        _, cc, stats, _ = cv2.connectedComponentsWithStats(pending.astype("u1"))
        chosen = (
            (stats[:, 4] <= max(2.0, 0.14 * np.pi * rx * ry))
            & (stats[:, 2] <= max(2.0, 0.95 * rx))
            & (stats[:, 3] <= max(2.0, 0.95 * ry))
        )
        chosen[0] = False
        patch[pending] = under[sl][pending]
        patch[chosen[cc]] = glint


def _axis(x, y):
    points = np.column_stack([x - x.mean(), y - y.mean()])
    cov = np.einsum("ni,nj->ij", points, points) / len(x)
    values, vectors = np.linalg.eigh(cov)
    long = vectors[:, -1]
    coords = np.einsum("ij,j->i", points, long)
    return long, float(np.ptp(coords)), np.sqrt((values[1] + 0.2) / (values[0] + 0.2))


def _clustered(candidates, span):
    """Corroborate a row or a fan of related light dabs.

    A fan needs two other strokes whose *extrapolated* axes approach
    the same end of this dab. Intersections within the visible strokes
    and a single line broken into collinear fragments do not suffice.
    """
    if len(candidates) < 3:
        return set()
    centres = np.array([row[1:3] for row in candidates])
    directions = np.array([row[3] for row in candidates])
    lengths = np.array([row[4] for row in candidates])
    colours = np.array([row[5] for row in candidates])
    index = cKDTree(centres)
    result = set()
    for code, x, y, axis, length, colour in candidates:
        neighbours = index.query_ball_point((x, y), r=min(76 * span, max(32 * span, length * 2.2)))
        if len(neighbours) < 3:
            continue
        relative = centres[neighbours] - [x, y]
        axes = directions[neighbours]
        sizes = lengths[neighbours]
        along = np.abs(np.einsum("ij,j->i", relative, axis))
        across = np.abs(np.einsum("ij,j->i", relative, axis[::-1] * [-1, 1]))
        align = np.abs(np.einsum("ij,j->i", axes, axis))
        close = np.linalg.norm(colours[neighbours] - colour, axis=1) < 55
        usable = close & (across >= 1.1 * span) & (sizes > length * 0.3) & (sizes < length * 3.2)
        parallel = usable & (across < 21 * span) & (along < max(6 * span, 0.55 * length)) & (align > 0.8)
        if np.count_nonzero(parallel) >= 2:
            result.add(code)
            continue
        divergent = usable & (align < 0.96) & (sizes > 0.45 * length) & (sizes < length * 2.2)
        if divergent.sum() < 2:
            continue
        tangent = axes[divergent]
        offset = relative[divergent]
        normal = tangent[:, ::-1] * [-1, 1]
        here = np.einsum("ij,ij->i", offset, normal) / np.einsum("ij,j->i", normal, axis)
        there = np.einsum("ij,ij->i", here[:, None] * axis - offset, tangent)
        near = (abs(here) > 0.38 * length) & (abs(here) < 2.25 * length)
        near &= (abs(there) > 0.38 * sizes[divergent]) & (abs(there) < 2.25 * sizes[divergent])
        meet = np.sort(here[near])
        if len(meet) >= 2 and (np.diff(meet) < 0.7 * length).any():
            result.add(code)
    return result


def resolve(tags, under, planes, span, master, *, highlight, subtle, metal, isolated):
    """Test a complete connected light mark, not its brightest individual pixel."""
    possible = (tags == highlight) | (tags == subtle) | (tags == metal)
    if not possible.any():
        return
    count, cc, stats, centres = cv2.connectedComponentsWithStats(np.uint8(possible))
    material = planes["material"]
    h, w = tags.shape
    tiny = stats[:, 4] < max(2, round(0.85 * span**2))
    tiny[0] = False
    discard = tiny[cc] & (tags != metal)
    # A compact metal glint may occupy a single native sample. Group its
    # halo with the core before measuring the shape of the entire mark.
    tags[discard] = under[discard]
    candidates = []
    streaks = set()
    margin = max(4, round(18 * span))
    for index in np.flatnonzero(
        (stats[:, 4] >= max(4, 2 * span)) & (np.maximum(stats[:, 2], stats[:, 3]) >= 3 * span)
    ):
        if not index:
            continue
        x, y, width, height, n = map(int, stats[index])
        m = cc[y : y + height, x : x + width] == index
        region = material[y : y + height, x : x + width][m]
        hair = np.mean(region == parts.HAIR) > 0.5
        if not hair and np.mean(region == parts.TRIM) < 0.6:
            continue
        if not hair:
            # A long coloured strand can be misread as a ribbon. Conflicting
            # evidence is a reason to abstain, never to relabel its owner.
            around = material[
                max(0, y - margin) : min(h, y + height + margin),
                max(0, x - margin) : min(w, x + width + margin),
            ]
            if np.mean(around == parts.HAIR) < 0.25:
                continue
        j, i = np.nonzero(m)
        axis, length, aspect = _axis(i, j)
        if aspect < 2.0:
            continue
        colour = np.median(master[j + y, i + x, :3], axis=0)
        candidates.append((int(index), *centres[index], axis, length, colour))
        # Long, line-shaped marks with no wider highlight body need review.
        if aspect >= 3.5 and length >= max(span * 7, 8) and n / (length + 1) < 3.1 * span:
            streaks.add(int(index))
    streaks -= _clustered(candidates, span)
    if streaks:
        lookup = np.zeros(count, bool)
        lookup[list(streaks)] = True
        tags[lookup[cc]] = isolated
