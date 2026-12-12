"""Trace long, noisy silhouette strokes against a quiet interior. Never change coverage."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from svg_repair import color, document, point, render


@dataclass
class Trace:
    box: tuple
    path: np.ndarray
    ink: np.ndarray
    body: np.ndarray
    width: float
    part_id: int
    noise: float
    part_support: float = 1.0
    support_group: int = 0

    def mask(self):
        l, t, r, b = self.box
        band = np.zeros((b - t, r - l), np.uint8)
        cv2.polylines(band, [np.int32(self.path - [l, t])], False, 1, int(np.ceil(2.8 * self.width)))
        return band != 0


def brightness(samples):
    return np.sum(samples * [0.30, 0.59, 0.11], axis=1)


def continuation(start, end, trace, seed, brush, split, inside, depth, groups, reviewed):
    """Borrow a label only from direct neighbours on continuous paint, never across explicit guides."""
    a, b, other, strong = seed
    if not strong or min(abs(end - a), abs(start - b)) > 6 * brush or trace.part_id != other.part_id:
        return False
    if trace.part_support >= 0.78:
        return True
    if groups is None or trace.part_support < 0.45:
        return False
    # Include the calm interval in the evidence, never in the paint mask. A
    # small part of the seed is enough to check colour and depth continuity.
    extent = round(3 * brush)
    l, r = (start, min(b, a + extent)) if end <= a else (max(a, b - extent), end)
    idx = (np.arange(l, r) + split) % len(inside[0])
    sample = tuple(axis[idx] for axis in inside)
    if reviewed is not None and reviewed[sample].any():
        return False
    fill = groups[sample]
    z = depth[sample]
    if not fill[0] or not np.all(fill == fill[0]) or np.ptp(z) > 0.10 or np.max(np.abs(np.diff(z))) > 0.035:
        return False
    trace.support_group = int(fill[0])
    return True


def traces(rgb, alpha, ids, depth, groups=None, reviewed=None):
    """Require oscillations over many scan lines, not a single contrast edge."""
    if alpha is None:
        return []
    height, width = alpha.shape
    brush = max(1.8, min(height, width) * 0.0016)
    contours, _ = cv2.findContours(np.uint8(alpha >= 128), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    found = []
    for contour in contours:
        if len(contour) < 128:
            continue
        points = contour[:, 0, :].astype(float) + 0.5
        tangent = gaussian_filter1d(points, brush * 1.35, axis=0, mode="wrap", order=1)
        speed = np.linalg.norm(tangent, axis=1)
        inward = tangent[:, ::-1] * [1, -1] / np.maximum(speed[:, None], 0.1)
        if cv2.contourArea(contour, oriented=True) > 0:
            inward *= -1

        def at(offset, points=points, inward=inward):
            x, y = np.floor(points + inward * (offset * brush)).astype(int).T
            return y.clip(0, height - 1), x.clip(0, width - 1)

        outside, inside = at(-1), at(2)
        body = rgb[inside]
        outer, inner = rgb[at(0)], rgb[at(0.32)]
        ink = np.where((brightness(outer) < brightness(inner))[:, None], outer, inner)
        lit, line = 255 * brightness(body), 255 * brightness(ink)

        def chatter(signal):
            deviation = abs(signal - median_filter(signal, 9, mode="wrap"))
            return uniform_filter1d(deviation, 31, mode="wrap")

        noise = chatter(line)
        valid = (
            (speed > 0.92)
            & (alpha[inside] >= 245)
            & (alpha[outside] < 32)
            & (chatter(lit) < 4)
            & (noise > 7)
            & (uniform_filter1d(lit - line, 31, mode="wrap") > 24)
        )
        # Rotate at an invalid sample so a run crossing the contour seam stays intact.
        split = int(np.argmin(valid))
        runs = np.flatnonzero(np.diff(np.r_[0, np.roll(valid, -split), 0])).reshape(-1, 2)
        smooth = gaussian_filter1d(points, brush * 0.55, axis=0, mode="wrap")
        candidates = []
        for start, end in runs:
            idx = np.arange(start + split, end + split) % len(points)
            if len(idx) < max(24, 10 * brush) or np.mean(noise[idx]) < 12:
                continue
            # A single brush must neither switch parts nor cross a depth step.
            sample = tuple(axis[idx] for axis in inside)
            labels = ids[sample]
            votes = np.bincount(labels)
            votes[0] = 0
            dominant = int(votes.argmax())
            fraction = float(np.mean(labels == dominant))
            if not dominant or (fraction < 0.78 and groups is None) or np.ptp(depth[sample]) > 0.10:
                continue
            curve = smooth[idx]
            if np.linalg.norm(curve[-1] - curve[0]) < 0.90 * len(idx):
                continue
            margin = int(np.ceil(1.5 * brush))
            l, t, w, h = cv2.boundingRect(np.float32(curve))
            box = (
                max(0, l - margin),
                max(0, t - margin),
                min(width, l + w + margin),
                min(height, t + h + margin),
            )
            trace = Trace(
                box,
                curve,
                ink[idx],
                body[idx],
                brush,
                dominant,
                round(float(np.mean(noise[idx])), 2),
                fraction,
            )
            strong = fraction >= 0.78 and len(idx) >= max(56, 20 * brush) and trace.noise >= 19
            candidates.append((start, end, trace, strong))
        # Continue a stroke on the same part across short calm intervals. Keep
        # the intervals themselves intact and require direct support from a seed.
        for start, end, trace, strong in candidates:
            if strong or any(
                continuation(start, end, trace, seed, brush, split, inside, depth, groups, reviewed)
                for seed in candidates
            ):
                found.append(trace)
    return sorted(found, key=lambda item: item.box)


def spline(path, width):
    """Fit cubic Hermite segments with shared tangents to the sampled contour."""
    nodes = np.linspace(0, len(path) - 1, max(3, round(len(path) / (2 * width)))).astype(int)
    pts = path[nodes]
    tangent = np.gradient(pts, axis=0) / 3
    chunks = ["M" + point(pts[0])]
    for i, p in enumerate(pts[1:]):
        chunks.append(f"C{point(pts[i] + tangent[i])} {point(p - tangent[i + 1])} {point(p)}")
    return " ".join(chunks)


def stroke(trace, patch, origin, ratio=1.0):
    path = trace.path - origin
    d = spline(path, trace.width)
    p, q = path[0], path[-1]
    axis = q - p
    along = np.sum((path - p) * axis, axis=1) / np.sum(axis**2)
    defs = [f'<path id="curve" d="{d}"/>']
    strokes = []
    # Carry spatial variation in the colour of the pigment and its two banks.
    # The widest wash replaces damaged flecks, the narrow core restores line weight.
    for k, (scale, ink_share) in enumerate(((2.75, 0.0), (1.85, 0.32), (1.14, 0.70), (0.64, 0.93))):
        if k > 0:
            scale *= ratio
        samples = trace.body * (1 - ink_share) + trace.ink * ink_share
        grad = [
            (
                f'<linearGradient id="g{k}" gradientUnits="userSpaceOnUse" '
                f'x1="{p[0]:.2f}" y1="{p[1]:.2f}" x2="{q[0]:.2f}" y2="{q[1]:.2f}">'
            )
        ]
        for offset in np.linspace(0, 1, max(3, round(len(path) / 22))):
            nearest = np.argsort(abs(along - offset))[:31]
            pigment = np.median(samples[nearest], axis=0)
            grad.append(f'<stop offset="{offset:.4f}" stop-color="{color(pigment)}"/>')
        defs.append("".join(grad) + "</linearGradient>")
        strokes.append(
            f'<use xlink:href="#curve" stroke="url(#g{k})" stroke-width="{scale * trace.width:.3f}"/>'
        )
    svg = document(
        patch.target.shape,
        "<defs>\n" + "\n".join(defs) + "\n</defs>\n"
        '<g xmlns:xlink="http://www.w3.org/1999/xlink" fill="none" stroke-linecap="round">\n'
        + "\n".join(strokes)
        + "\n</g>",
    )
    paint = render(svg)
    yy, xx = np.indices(patch.target.shape)
    position = ((xx + 0.5 - p[0]) * axis[0] + (yy + 0.5 - p[1]) * axis[1]) / np.linalg.norm(axis)
    feather = np.clip(np.minimum(position, np.linalg.norm(axis) - position) / (3 * trace.width), 0, 1)
    return (
        svg,
        paint[..., :3],
        np.float32(feather) * paint[..., 3],
        {
            "part_id": trace.part_id,
            "brush": "contour",
            "edge_variation_codes": trace.noise,
            "part_support": round(trace.part_support, 3),
            "continued_on_fill": trace.support_group or None,
        },
    )
