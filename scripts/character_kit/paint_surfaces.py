"""Classify the two sides of sustained cel steps without treating the step as ink."""

from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label


def _meetings(regions, parent, counts, minimum):
    """Find the first other plateau in a row or column, never skipping an owner."""
    clean = np.where(counts[regions] >= minimum, regions, 0)
    reach = max(3, round(0.006 * max(regions.shape)))
    results = []
    for turn in (False, True):
        view = clean.T if turn else clean
        owners = parent.T if turn else parent
        y, x = np.nonzero(view)
        code = view[y, x]
        choose = np.flatnonzero((code[1:] != code[:-1]) & (y[1:] == y[:-1]) & (np.diff(x) <= reach))
        if not len(choose):
            continue
        row = y[choose]
        a = x[choose]
        b = x[choose + 1]
        off = np.arange(1, int((b - a).max()) + 1)
        same = np.all(
            owners[row[:, None], np.minimum(b[:, None], a[:, None] + off)] == owners[row, a, None], axis=1
        )
        a, b, row = a[same], b[same], row[same]
        results.append(np.column_stack((a, row, b, row) if turn else (row, a, row, b)))
    return np.vstack(results) if results else np.empty((0, 4), int)


def _insets(lab, regions, counts, ends):
    """A lighter motif with an independent keyline must not shade its carrier.

    Require consistently brighter samples and an intermediate chromatic
    or dark rim along a substantial fraction of the closed perimeter.
    """
    y, x, v, u = ends
    high = lab[y, x, 0]
    low = lab[v, u, 0]
    dark = np.minimum(high, low)
    chroma = cv2.magnitude(lab[:, :, 1], lab[:, :, 2])
    saturated = np.maximum(chroma[y, x], chroma[v, u])
    trough = dark.copy()
    crest = saturated.copy()
    # Directions in _meetings are either horizontal or vertical.
    if not len(x):
        return np.zeros(len(counts), bool)
    for step in range(1, int(max((u - x).max(), (v - y).max()))):
        pos = (np.minimum(y + step, v), np.minimum(x + step, u))
        np.minimum(trough, lab[pos][:, 0], out=trough)
        np.maximum(crest, chroma[pos], out=crest)
    rim = (dark - trough > 7) | (crest - saturated > 8)
    a, b = regions[y, x], regions[v, u]
    lighter = np.where(high > low, a, b)
    positive = np.bincount(lighter[rim & (np.abs(high - low) > 2.5)], minlength=len(counts))
    tested = np.bincount(np.r_[a, b], minlength=len(counts))
    perimeter = np.zeros_like(counts)
    for view in (regions, regions.T):
        padded = np.pad(view, ((0, 0), (1, 1)))
        left, right = padded[:, :-1], padded[:, 1:]
        edge = left != right
        perimeter += np.bincount(np.r_[left[edge], right[edge]], minlength=len(counts))
    inside = (positive >= 12) & (positive >= 0.70 * tested) & (positive >= 0.46 * perimeter)
    inside[0] = False
    return inside


def _pairs(regions, lab, counts, ends):
    """Accept a shade relation only if the same sense of change repeats along a seam."""
    y, x, v, u = ends
    a, b = regions[y, x], regions[v, u]
    code = np.minimum(a, b).astype(np.int64) * len(counts) + np.maximum(a, b)
    ids, inv = np.unique(code, return_inverse=True)
    inv = inv.ravel()
    delta = (lab[y, x] - lab[v, u]) * np.where(a < b, 1.0, -1.0)[:, None]
    step = abs(delta[:, 0])
    tint = np.linalg.norm(delta[:, 1:], axis=1)
    usable = (step >= 2.7) & (step <= 36) & (tint <= np.minimum(22, 2.8 + 0.78 * step))
    up = np.bincount(inv, usable & (delta[:, 0] > 0), minlength=len(ids))
    down = np.bincount(inv, usable & (delta[:, 0] < 0), minlength=len(ids))
    samples = np.bincount(inv, minlength=len(ids))
    support = np.maximum(up, down)
    bright = np.where(up > down, ids // len(counts), ids % len(counts))
    dark = np.where(up > down, ids % len(counts), ids // len(counts))
    length = np.sqrt(np.minimum(counts[bright], counts[dark]))
    valid = (support >= np.maximum(6, length * 0.26)) & (support >= samples * 0.70)
    return bright[valid], dark[valid], support[valid]


def plateaus(lab, parent):
    """Separate closed inserts first, before estimating any sunlit colours."""
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    grad = cv2.morphologyEx(lab, cv2.MORPH_GRADIENT, kernel)
    strong = grad[:, :, 0] ** 2 + 0.45 * (grad[:, :, 1] ** 2 + grad[:, :, 2] ** 2)
    clean = cv2.morphologyEx(np.uint8((strong < 4.0) & (parent > 0)), cv2.MORPH_OPEN, kernel) > 0
    cc = label(np.where(clean, parent, 0), connectivity=1)
    counts = np.bincount(cc.ravel())
    minimum = max(14, int(cc.size * 0.000015))
    ends = _meetings(cc, parent, counts, minimum).T
    inserts = _insets(lab, cc, counts, ends)
    high, low, n = _pairs(cc, lab, counts, ends)
    return cc, counts, inserts, high, low, n


def evidence(lab, parent, lit, cut, matching, groups):
    """Assign coherent lighting roles from observed paired banks."""
    cc, counts, inserts, high, low, n = groups
    use = ~(inserts[high] | inserts[low])
    adjacency = np.bincount(low[inserts[high]], weights=n[inserts[high]], minlength=len(counts))
    high, low, n = high[use], low[use], n[use]
    rel = np.bincount(cc.ravel(), weights=(cut > 0).ravel())
    dim = np.bincount(cc.ravel(), weights=((cut > 0) & (lit - lab[:, :, 0] > 0.75 * cut)).ravel())
    ratio = dim / np.maximum(1, rel)
    received = np.bincount(low, weights=n, minlength=len(counts))
    given = np.bincount(high, weights=n, minlength=len(counts))
    supported = np.maximum(6, np.sqrt(counts) * 0.23)
    light = (given >= supported) & (ratio < 0.20)
    light |= (adjacency >= supported) & (received < supported) & (given >= supported)
    light |= inserts
    # A shadow can itself have a darker contact shadow. Keep both dark.
    matched = np.bincount(cc.ravel(), weights=(matching - lab[:, :, 0] > 6).ravel())
    shade = (received >= supported) & ((ratio > 0.18) | (matched > counts * 0.45)) & (rel > counts * 0.32)
    assigned = np.where(shade, -1, np.where(light, 1, 0)).astype("i1")
    assigned[0] = 0
    vote = assigned[cc]
    # Recover thin, gently sloping strips left between the smooth cores
    # and the true colour step. Do not propagate up to a dissimilar pixel.
    h, w = vote.shape
    for _ in range(3):
        claim = np.zeros_like(vote)
        best = np.full(vote.shape, 4.0, "f")
        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            dst = np.s_[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)]
            src = np.s_[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)]
            choose = (parent[dst] == parent[src]) & (cc[dst] == 0) & (vote[dst] == 0) & (vote[src] != 0)
            if not choose.any():
                continue
            delta = lab[dst][choose] - lab[src][choose]
            cost = delta[:, 0] ** 2 + 0.45 * (delta[:, 1] ** 2 + delta[:, 2] ** 2)
            use = cost < best[dst][choose]
            j, i = np.nonzero(choose)
            pos = (j[use], i[use])
            claim[dst][pos] = vote[src][pos]
            best[dst][pos] = cost[use]
        vote += claim
    return vote
