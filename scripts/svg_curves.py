"""Cubic SVG geometry in crop coordinates. One unit equals one source pixel."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from skimage.measure import find_contours


def point(p):
    return f"{p[0]:.3f},{p[1]:.3f}"


def commands(curves):
    return "".join(f"C{point(a)} {point(b)} {point(end)}" for _, a, b, end in curves)


def _deviation(offset, slope, normals):
    """Bound the four controls of every unit span in a strip free of pixel centres.

    A grid crossing has one integer coordinate and one half-integer
    coordinate. Adjacent crossings define a straight or diagonal line.
    With a max-norm unit normal the nearest pixel centre is exactly 0.5
    from any such line in projection. Cubics stay in their control hull.
    """

    def distance(delta, n):
        return np.abs((delta * n).sum(axis=1))

    previous = np.roll(normals, 1, axis=0)
    return np.maximum.reduce(
        [
            distance(offset, normals),
            distance(offset, previous),
            distance(offset + slope / 3, normals),
            distance(offset - slope / 3, previous),
        ]
    )


def _knots(p, slope, samples, normals, anchors):
    """Refine a periodic Hermite fit at the worst sample in each failing span."""
    n = len(p)
    knots = np.rint(np.linspace(0, n, max(4, (n + 15) // 16), endpoint=False)).astype(int)
    knots = np.union1d(knots, anchors)
    index = np.arange(n)
    while len(knots) < n:
        ends = np.r_[knots, n]
        j = np.searchsorted(knots, index, side="right")
        start, stop = knots[j - 1], ends[j]
        h = (stop - start)[:, None]
        end = stop % n
        t = (index - start)[:, None] / h
        v = t * t * (3 - 2 * t)
        fitted = p[start] * (1 - v) + p[end] * v + h * t * (1 - t) * ((1 - t) * slope[start] - t * slope[end])
        # Evaluate positions and derivatives at each native crossing.
        # These give the exact controls after subdividing at integer times.
        velocity = (
            (6 * t * (1 - t) / h) * (p[end] - p[start])
            + (1 - t) * (1 - 3 * t) * slope[start]
            + t * (3 * t - 2) * slope[end]
        )
        error = np.maximum.reduce(
            [
                np.linalg.norm(fitted - samples, axis=1) / 0.42,
                np.linalg.norm(fitted - p, axis=1) / 0.19,
                _deviation(fitted - samples, velocity, normals) / 0.45,
            ]
        )
        bad = np.flatnonzero(np.maximum.reduceat(error, knots) > 1)
        if not len(bad):
            break
        insert = [a + np.argmax(error[a:b]) for a, b in zip(knots[bad], ends[bad + 1], strict=True)]
        knots = np.sort(np.r_[knots, insert])
    return knots


def fit_loop(samples):
    """Convert an ordered loop of grid crossings to tangent-continuous cubics."""
    n = len(samples)
    if n == 4:
        # One pixel (also a possible hole). A circle through its four edge
        # midpoints avoids a diamond and leaves the centre on the correct side.
        v = samples - samples.mean(0)
        normal = np.column_stack([-v[:, 1], v[:, 0]])
        slope = 4 * (np.sqrt(2) - 1) * np.sign(normal[0] @ v[1]) * normal
        p = samples
        knots = np.arange(4)
    else:
        delta = gaussian_filter1d(samples, 1.65, axis=0, mode="wrap") - samples

        # Look for a genuine tip on two scales. On slow bends, suppress
        # grid steps over a longer arc. Combining two Gaussian widths
        # cancels the leading curvature shrinkage of a single broad filter.
        def turn(radius):
            a = np.roll(samples, radius, axis=0) - samples
            b = np.roll(samples, -radius, axis=0) - samples
            length = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
            return (a * b).sum(1) / np.maximum(1e-8, length)

        cosine = turn(2)
        if n >= 14:
            broad = turn(5)
            blend = np.clip((-broad - 0.35) / 0.60, 0, 1)
            fine = gaussian_filter1d(samples, 3.1, axis=0, mode="wrap")
            coarse = gaussian_filter1d(samples, 6.2, axis=0, mode="wrap")
            delta += ((4 * fine - coarse) / 3 - samples - delta) * blend[:, None]
            cosine += blend * (np.minimum(cosine, broad) - cosine)
        cap = np.clip((0.4 - cosine) * 0.28, 0.095, 0.40)
        p = samples + delta * np.minimum(1, cap / np.maximum(1e-9, np.linalg.norm(delta, axis=1)))[:, None]
        slope = gaussian_filter1d(p, 0.85, order=1, axis=0, mode="wrap")
        direction = np.roll(samples, -1, axis=0) - samples
        normals = (
            np.column_stack([direction[:, 1], -direction[:, 0]]) / np.max(np.abs(direction), axis=1)[:, None]
        )
        # Bound the native knots first. A failing span must then contain
        # a strictly interior crossing, so each subdivision makes progress.
        factor = (0.43 / np.maximum(0.43, _deviation(p - samples, slope, normals)))[:, None]
        p = samples + (p - samples) * factor
        slope *= factor
        # A long ruler-straight edge should remain straight away from its
        # rounded ends. Pin the run before a corner tangent can bow it.
        anchors = _straight_runs(samples, direction, p, slope)
        knots = _knots(p, slope, samples, normals, anchors)
    # Convert Hermite derivatives at shared knots into Bezier handles.
    i = knots
    j = np.roll(i, -1)
    interval = np.diff(np.r_[i, n])[:, None] / 3
    return np.stack([p[i], p[i] + interval * slope[i], p[j] - interval * slope[j], p[j]], axis=1)


def _straight_runs(samples, direction, p, slope):
    """Retain long straight banks, distinguishing a corner from a stair step."""
    if len(p) < 12:
        return np.empty(0, dtype=int)
    before = np.roll(direction, 1, axis=0)
    after = np.roll(direction, -1, axis=0)
    turn = np.any(direction != before, axis=1)
    straight = ~np.logical_or.reduce([np.roll(turn, j) for j in range(-5, 6)])
    p[straight] = samples[straight]
    slope[straight] = direction[straight]
    anchors = straight & ~(np.roll(straight, 1) & np.roll(straight, -1))
    # A single half-step between two established perpendicular runs is
    # an intentional corner. Turn through a half-pixel quarter circle.
    corner = (
        np.roll(straight, 6)
        & np.roll(straight, -7)
        & np.all(np.abs(direction) == 0.5, axis=1)
        & np.all(before + after == 2 * direction, axis=1)
        & ((before * after).sum(axis=1) == 0)
    )
    i = np.flatnonzero(corner)
    if i.size:
        j = (i + 1) % len(p)
        for points, bank, sign in ((i, before[i], -1), (j, after[i], 1)):
            span = (points[:, None] + sign * np.arange(6)) % len(p)
            p[span] = samples[span]
            slope[span] = bank[:, None, :]
            slope[points] *= 2 * (np.sqrt(2) - 1)
            anchors[points] = True
    return np.flatnonzero(anchors)


def outline(mask):
    """Return a compound path. Use even-odd filling for nested holes."""
    paths = []
    # March between pixel centres, with a background ring even at a crop edge.
    for ring in find_contours(np.pad(np.asarray(mask, dtype=bool), 1), 0.5, fully_connected="high"):
        curve = fit_loop(ring[:-1, ::-1] - 0.5)
        paths.append("M" + point(curve[0, 0]) + commands(curve) + "Z")
    return "".join(paths)


def ribbon_edges(left, right, y):
    """Fit the two sides in one parameter, preserving positive width between rows."""
    left, right, y = (np.asarray(values, dtype=float) for values in (left, right, y))
    if len(y) < 2 or np.any(np.diff(y) <= 0) or np.any(right <= left):
        raise ValueError("A ribbon needs ordered sections with positive widths")
    samples = np.column_stack([left, right - left])
    knots = np.unique(np.rint(np.linspace(0, len(y) - 1, min(len(y), 5))).astype(int))
    while True:
        # Shape-preserving interpolation of width prevents rail crossings.
        fit = PchipInterpolator(y[knots], samples[knots], axis=0)
        errors = np.max(np.abs(np.cumsum(fit(y) - samples, axis=1)), axis=1)
        errors[knots] = 0
        bad = np.flatnonzero(np.maximum.reduceat(errors, knots) > 0.125)
        if not len(bad):
            break
        inserts = [i + np.argmax(errors[i:j]) for i, j in zip(knots[bad], knots[bad + 1], strict=True)]
        knots = np.sort(np.r_[knots, inserts])
    pos = np.cumsum(samples[knots], axis=1)
    slope = np.cumsum(fit(y[knots], 1), axis=1)
    h = np.diff(y[knots])[:, None] / 3
    # Matching y controls give every intermediate strip the same parameter.
    coords = np.stack([pos[:-1], pos[:-1] + h * slope[:-1], pos[1:] - h * slope[1:], pos[1:]], axis=1)
    vertical = y[knots[:-1], None] + h * np.arange(4)
    return np.stack([coords[:, :, 0], vertical], axis=2), np.stack([coords[:, :, 1], vertical], axis=2)


def _cap(p, before, q, after):
    """Round an exposed ribbon end, retaining a coincident, tapered tip."""
    if point(p) == point(q):
        return ""
    reach = min(1.5, np.linalg.norm(q - p) * 0.55)

    def handle(tip, inside):
        direction = tip - inside
        return tip + direction * (reach / max(np.linalg.norm(direction), 1.0e-8))

    return f"C{point(handle(p, before))} {point(handle(q, after))} {point(q)}"


def ribbon_path(left, right):
    """Close two equally oriented sides with tangent-aligned caps."""
    a, b = left[0, :2]
    u, v = right[0, :2]
    e, f = left[-1, -2:]
    s, t = right[-1, -2:]
    return (
        "M"
        + point(a)
        + commands(left)
        + _cap(f, e, t, s)
        + commands(right[::-1, ::-1])
        + _cap(u, v, a, b)
        + "Z"
    )


def coverage(original, brush, amount):
    """Antialias only the existing support, bounding visible pigment left at an edge.

    A detected streak may be almost white on dark hair. Applying raw geometric
    coverage alone a second time would resurrect a strong white halo. Limit the
    change from the planned correction to two 8-bit levels per channel.
    """
    alpha = brush[..., 3]
    amount = np.float32(amount)
    delta = np.max(np.abs(brush[..., :3] - original), axis=2) * (255 * amount)
    missing = 1.0 - alpha
    loss = missing / (1.0 + missing * delta * 0.5)
    return np.float32(amount * np.where(alpha > 0, 1.0 - loss, 0.0))
