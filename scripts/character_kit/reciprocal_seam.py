"""Look for two opposing overpaints along the same inked seam.

A stain touching a seam can be fully opaque. A small halo then sees one
colour, with no reliable mixture to invert. Use repeated sections and a
neighbouring run with the two materials exchanged as independent evidence.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .pigment_scan import bounds, norm


def _sections(lab, valid, ink, pen):
    lum = lab[..., 0]
    width = max(3, round(3.5 * pen))
    reach = max(17, round(23 * pen))
    y, x = np.nonzero(ink & (lum < 24) & (lum <= cv2.erode(lum, np.ones((1, 3), "u1"))))
    use = (x >= reach) & (x < lum.shape[1] - reach)
    y, x = y[use], x[use]
    v1, v2 = lab[y, x - width], lab[y, x + width]
    keep = (norm(v1 - v2) < 12) & (np.minimum(v1[:, 0], v2[:, 0]) - lum[y, x] > 21)
    keep &= valid[y, x - width] & valid[y, x + width]
    y, x = y[keep], x[keep]
    steps = np.arange(width, reach + 1)
    for i in range(0, len(y), 2048):
        xx, yy = x[i : i + 2048], y[i : i + 2048]
        for sign in (1, -1):
            # sign points from the ink towards the source.
            near = lab[yy, xx + sign * width]
            ix = xx[:, None] - sign * steps
            other = xx[:, None] + sign * steps[: max(5, round(6 * pen))]
            host = lab[yy[:, None], ix]
            offset = norm(host - near[:, None])
            gap = np.argmax(offset > 28, axis=1)
            ids = np.arange(len(gap))
            pos = np.minimum(gap + 3, len(steps) - 3)
            dst = host[ids, pos]
            ok = (gap >= 2) & (gap + 5 < len(steps)) & (norm(dst[:, 1:] - near[:, 1:]) > 23)
            ok &= (norm(host[ids, pos + 2] - dst) < 9) & (norm(dst - near) > 35)
            ok &= (
                valid[yy[:, None], other].all(1)
                & (np.logical_and.accumulate(valid[yy[:, None], ix], axis=1)[ids, pos + 2])
            )
            ok &= np.mean(norm(lab[yy[:, None], other] - near[:, None]) < 14, axis=1) > 0.7
            ok &= np.min(np.where(steps[None, :] <= steps[pos, None], host[..., 0], 100), axis=1) > 12
            for j in np.flatnonzero(ok):
                yield (int(yy[j]), int(xx[j]), sign, int(steps[gap[j]]), near[j], dst[j])


def _groups(lab, valid, ink, pen):
    data = list(_sections(lab, valid, ink, pen))
    for side in (-1, 1):
        subset = [p for p in data if p[2] == side]
        if len(subset) < 8:
            continue
        pts = np.array([[p[0], p[1]] for p in subset])
        # Short gaps from an antialiased line are common. Do not group
        # across long missing stretches or across a third colour.
        features = np.column_stack(
            (
                pts[:, 0] / (28 * pen),
                pts[:, 1] / (6 * pen),
                np.stack([p[4] for p in subset]) / 16,
                np.stack([p[5] for p in subset]) / 18,
            )
        )
        # Bound graph size on images with many thousands of parallel ink runs.
        n = len(subset)
        _, indices = cKDTree(features).query(features, k=min(n, 16), distance_upper_bound=1.0)
        ii, jj = np.nonzero(indices < n)
        graph = csr_matrix((np.ones(len(ii), dtype="u1"), (ii, indices[ii, jj])), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        order = np.argsort(labels, kind="stable")
        for group in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
            if len(group) < 6:
                continue
            rows = [subset[i] for i in group]
            y, x, w = np.array([(p[0], p[1], p[3]) for p in rows]).T
            if (
                len(np.unique(y)) < max(6, round(4 * pen))
                or np.ptp(y) < max(5, 4 * pen)
                or np.ptp(x) > 1.25 * np.ptp(y)
            ):
                continue
            if np.ptp(w) < max(2, pen):
                continue
            yield rows, np.median([p[4] for p in rows], axis=0), np.median([p[5] for p in rows], axis=0)


def _opposed(one, two, pen):
    a, src, dst = one
    b, other, neighbour = two
    if a[0][2] == b[0][2] or norm(src - neighbour) > 14 or norm(dst - other) > 14:
        return False
    # The two value levels on a pleated hem can alternate on either
    # side of an outline. Require independent hues, or a neutral surface.
    for light, dark in ((src, dst), (other, neighbour)):
        c1, c2 = norm(light[1:]), norm(dark[1:])
        if min(c1, c2) > 12 and np.dot(light[1:], dark[1:]) > 0.80 * c1 * c2:
            return False
    distances = cKDTree([(p[0], p[1]) for p in a]).query([(p[0], p[1]) for p in b])[0]
    return np.min(distances) < max(18, 22 * pen)


def _proposal(rgba, frame, group, transposed):
    from .colour_localize import locate

    rows, source, receiver = group
    points = np.asarray([s[:4] for s in rows], int)
    y, x, sign, width = points.T
    if len(np.unique(y)) < max(10, round(7 * frame.pen)) or np.ptp(y) > 90 * frame.pen:
        return
    # Locate the actual keyline between the two fragments. An interrupted
    # seam can have an occluding foreground object and cannot be interpolated as paint.
    y0, y1 = int(y.min()), int(y.max() + 1)
    side = int(sign[0])
    edge = x - sign * width
    l = int(min(x.min(), edge.min())) - 5
    r = int(max(x.max(), edge.max())) + 6
    pad = round(18 * frame.pen)
    h, w = (frame.valid.T if transposed else frame.valid).shape
    if l < 0 or r > w or y0 < pad or y1 + pad > h:
        return
    box = [l, y0 - pad, r, y1 + pad]
    lab = frame.lab.transpose(1, 0, 2) if transposed else frame.lab
    valid = frame.valid.T if transposed else frame.valid

    def coordinate(x, y):
        return [int(y), int(x)] if transposed else [int(x), int(y)]

    if transposed:
        box = [box[i] for i in (1, 0, 3, 2)]

    # Choose stable material points separated from the keyline, not the largest nearby patch.
    def witness(want, xx):
        allowed = (xx >= 2) & (xx < w - 2)
        xx = xx.clip(2, w - 3)
        errors = []
        for i, j in ((0, 0), (0, 2), (0, -2), (2, 0), (-2, 0)):
            errors.append(np.where(valid[y + j, xx + i], norm(lab[y + j, xx + i] - want), 100))
        loss = np.max(errors, axis=0)
        pick = np.argmin(np.where(allowed, loss, 1e3))
        if not allowed[pick] or loss[pick] > 14:
            return
        return coordinate(xx[pick], y[pick])

    d = witness(source, x + sign * round(6 * frame.pen))
    h0 = witness(receiver, edge - sign * round(3 * frame.pen))
    if d is None or h0 is None:
        return
    for j in np.argsort(-width)[:6]:
        p = coordinate(x[j] - side * round(width[j] * 0.6), y[j])
        try:
            selection, _ = locate(rgba, "bleed", box, p, h0, d)
        except ValueError:
            continue
        hits = selection.T if transposed else selection
        observed = hits[y, x - sign * np.rint(width * 0.6).astype(int)]
        if observed.mean() < 0.75 or selection.sum() < 40:
            continue
        x0, t, ww, hh = cv2.boundingRect(selection.astype("u1"))
        clip = selection[t : t + hh, x0 : x0 + ww].copy()
        if np.any(clip & (frame.lab[t : t + hh, x0 : x0 + ww, 0] < 10)):
            continue
        return {
            "box": [x0, t, x0 + ww, t + hh],
            "mask": clip,
            "core": clip.copy(),
            "kind": "bleed",
            "confidence": None,
            "source": "reciprocal_seam",
            "probabilities": {},
            "evidence": {
                "sections": int(np.unique(y).size),
                "fraction": float(observed.mean()),
                "ownership": {"reason": "paired_overpaint", "strong": True},
            },
            "donor_xy": d,
            "receiver_xy": h0,
            "context": list(bounds(frame.valid.shape, box, 24)),
            "review_only": True,
        }


def detect(rgba, frame):
    """Require an opposed pair and disjoint permissions. A lone stripe is insufficient."""
    for swap in (False, True):
        lab = frame.lab.transpose(1, 0, 2) if swap else frame.lab
        valid = frame.valid.T if swap else frame.valid
        ink = frame.ink.T if swap else frame.ink
        groups = list(_groups(lab, valid, ink, frame.pen))
        used = set()
        for i, g in enumerate(groups):
            if i in used:
                continue
            for j in range(i + 1, len(groups)):
                if j in used or not _opposed(g, groups[j], frame.pen):
                    continue
                a = _proposal(rgba, frame, g, swap)
                b = _proposal(rgba, frame, groups[j], swap)
                if a is None or b is None:
                    continue
                from .pigment_model import overlap

                if overlap(a, b) > 0:
                    continue
                yield a
                yield b
                used.update((i, j))
                break
