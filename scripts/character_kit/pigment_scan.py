"""Native colour islands, side-aware local fitting and independent visibility tests.

No filenames, clean images, target coordinates or saved decisions enter the detector.
All coordinates are [x,y] in the original pixel grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import chroma_islands, edge_spills

CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def norm(a):
    return np.sqrt(np.sum(a * a, axis=-1))


def grow(mask, r=1):
    return (
        cv2.dilate(
            mask.astype("u1"),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)),
        )
        > 0
    )


def distance(mask):
    return cv2.distanceTransform(mask.astype("u1"), cv2.DIST_L2, 5)


def bounds(shape, box, pad):
    h, w = shape
    x, y, r, b = box
    return (
        max(0, int(x - pad)),
        max(0, int(y - pad)),
        min(w, int(r + pad)),
        min(h, int(b + pad)),
    )


@dataclass
class Frame:
    lab: np.ndarray
    valid: np.ndarray
    ink: np.ndarray
    edge: np.ndarray
    pen: float

    @classmethod
    def read(cls, rgba, *, native_side=None):
        if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.size:
            raise ValueError("Expected 8-bit RGBA")
        values = cv2.cvtColor(rgba[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
        h, w = values.shape[:2]
        valid = rgba[:, :, 3] >= 235
        values[~valid] = 0
        # Local dark troughs, not just a threshold on absolute luminance.
        lum = values[:, :, 0]
        pen = float(np.clip((native_side or max(w, h)) / 1050, 1.0, 4.2))
        d = max(2, round(1.45 * pen))
        closing = cv2.morphologyEx(
            lum,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1)),
        )
        # A narrower shadow-coloured spill may also form a dark trough.
        # A keyline must have a dark core or luminance contrast stronger
        # than its chroma jump. Keep the ink hypothesis separate from alpha.
        fall = closing - lum
        chroma = cv2.morphologyEx(
            values[:, :, 1:],
            cv2.MORPH_GRADIENT,
            cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)),
        )
        ink = valid & (fall > 11) & ((lum < 28) | (fall > norm(chroma) * 0.75))
        edge = np.zeros((h, w), "f")
        for axis in (0, 1):
            jump = norm(np.diff(values, axis=axis))
            for start in (0, 1):
                side = edge[start : start + h - 1] if axis == 0 else edge[:, start : start + w - 1]
                np.maximum(side, jump, out=side)
        return cls(values, valid, ink, edge, pen)

    def window(self, box):
        x, y, r, b = box
        sl = np.s_[y:b, x:r]
        return Frame(self.lab[sl], self.valid[sl], self.ink[sl], self.edge[sl], self.pen)


def _components(frame):
    """Find plateaux isolated by a chroma step at more than one contrast scale."""
    clean = frame.valid & ~frame.ink
    for limit in (1.6, 2.8, 4.6, 7.5, 11.5):
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(clean & (frame.edge < limit)), connectivity=4
        )
        area = stats[:, 4]
        w, h = stats[:, 2], stats[:, 3]
        possible = (area >= 7) & (area <= max(3200, frame.pen**2 * 460)) & (np.minimum(w, h) >= 2)
        possible &= (area > 0.22 * w * h) & (np.maximum(w, h) < 130)
        possible[0] = False
        for i in np.flatnonzero(possible):
            x, y, w0, h0, _ = map(int, stats[i])
            m = labels[y : y + h0, x : x + w0] == i
            yield x, y, m, "plateau"


def _tiles(frame):
    h, w = frame.valid.shape
    for y in range(0, h, 448):
        for x in range(0, w, 448):
            l, t, r, b = bounds((h, w), (x, y, x + 448, y + 448), 32)
            sub = frame.window((l, t, r, b))
            if not sub.valid.any():
                continue
            for code, detector in (
                ("chromatic", chroma_islands),
                ("spill", edge_spills),
            ):
                for item in detector.find(sub.lab, sub.valid, sub.ink, frame.pen):
                    u, v, m = l + item["x"], t + item["y"], item["mask"]
                    a, c = m.shape
                    if x <= u + c / 2 < x + 448 and y <= v + a / 2 < y + 448 and max(m.shape) < 130:
                        yield int(u), int(v), m, code


def seeds(frame, *, include_tiles=True):
    """Return bounded local masks; the three sources are only proposals."""
    seen = set()
    for method in (_components, _tiles) if include_tiles else (_components,):
        for x, y, m, code in method(frame):
            h, w = m.shape
            if min(w, h) < 2 or m.sum() < 6:
                continue
            key = (x, y, w, h)
            if key in seen:
                continue
            seen.add(key)
            box = bounds(frame.valid.shape, (x, y, x + w, y + h), max(15, round(11 * frame.pen)))
            l, t, r, b = box
            if min(x - l, y - t, r - x - w, b - y - h) < 3:
                continue
            seed = np.zeros((b - t, r - l), bool)
            seed[y - t : y - t + h, x - l : x - l + w] = m
            yield box, seed, code


def dominant(points):
    """A trimmed medoid suppresses the other side of a seam and its outline."""
    if len(points) < 3:
        raise ValueError("Too few colour samples")
    candidates = points[:: max(1, len(points) // 12)][:16]
    sample = points[:: max(1, len(points) // 128)]
    d2 = np.sum((sample[:, None, :] - candidates[None, :, :]) ** 2, axis=2)
    weights = (1 / (1 + d2 / 16)).sum(0)
    centre = candidates[int(weights.argmax())]
    near = norm(points - centre) < 5.5
    return np.median(points[near], axis=0)


def surface(frame, mask, *, reference=None):
    """Fit a sloped surface using only uncontaminated outside samples."""
    d = distance(~mask)
    near = (d > 1.2) & (d <= 7) & ~frame.ink & frame.valid
    ring = near & (frame.edge < 4.5)
    if ring.sum() < max(8, 0.18 * near.sum()):
        ring = near & (frame.edge < 10)
    if ring.sum() < 6:
        return None
    lab = frame.lab
    centre = dominant(lab[ring]) if reference is None else np.asarray(reference)
    deviation = norm(lab - centre)
    use = ring & (deviation < 7)
    if use.sum() < 6:
        return None
    y, x = np.indices(d.shape, dtype="f")
    basis = np.stack((np.ones_like(x), x - x[mask].mean(), y - y[mask].mean()), axis=2)
    design = basis[use].astype(float)
    sample = lab[use]
    w = 1 / (1 + (deviation[use] / 3) ** 2)
    for _ in range(2):
        mat = np.einsum("im,in,i->mn", design, design, w)
        mat[1, 1] += 8.0 * w.sum()
        mat[2, 2] += 8.0 * w.sum()
        coef = np.linalg.solve(mat, np.einsum("ij,ik,i->jk", design, sample, w))
        err = norm(sample - np.einsum("ij,jk->ik", design, coef))
        w = 1 / (1 + (err / 2.5) ** 2)
    field = np.einsum("ijk,km->ijm", basis, coef.astype("f"))
    return field, d, use, float(np.median(err))


def _adjacent_component(candidate, source):
    _, labels = cv2.connectedComponents(candidate.astype("u1"), connectivity=4)
    hits = np.bincount(labels[source])
    if len(hits) < 2:
        return None
    return labels == (1 + int(hits[1:].argmax()))


def refine(frame, seed):
    """Grow from an interior colour toward its observed partial-coverage pixels."""
    # Cheap reject before fitting: a receding seed is rarely wider than this halo.
    outside = grow(seed, 4) & ~grow(seed, 1) & frame.valid & ~frame.ink
    if outside.sum() < 8:
        return None
    centre = np.median(frame.lab[seed], axis=0)
    delta = norm(frame.lab[outside] - centre)
    if np.median(delta) < 3.1:
        return None
    fit = surface(frame, seed)
    if fit is None:
        return None
    field, d, _use, noise = fit
    error = frame.lab - field
    shift = np.median(error[seed], axis=0)
    amplitude = float(np.linalg.norm(shift))
    if amplitude < 3.4 or norm(shift[1:]) < 2.4:
        return None
    ratio = np.sum(error * shift, axis=2) / (amplitude * amplitude)
    trans = norm(error - ratio[..., None] * shift)
    flood = (
        (d <= max(4.5, frame.pen * 3))
        & frame.valid
        & (~frame.ink | ((frame.edge < 6) & (frame.lab[..., 0] > 25)))
    )
    flood &= (ratio > max(0.065, min(0.31, (1.5 + noise * 0.35) / amplitude))) & (ratio < 1.5)
    flood &= trans < min(7.5, 2.5 + noise + 0.11 * amplitude)
    # A thin return to the clean base separates a spill from the actual
    # neighbouring dye. Do not let faint antialiasing bridge both faces.
    middle = _adjacent_component(flood & (ratio > 0.48) & (ratio < 1.30), seed)
    if middle is not None and (middle & seed).sum() > 0.54 * seed.sum():
        # Include tails only while opacity falls towards the host.
        fringe = flood & (ratio <= 0.48)
        mask = middle
        for _ in range(3):
            extension = fringe & (cv2.dilate(mask.astype("u1"), CROSS) > 0)
            if not np.any(extension & ~mask):
                break
            mask |= extension
    else:
        mask = _adjacent_component(flood, seed)
    if mask is None or mask.sum() < 12 or (mask & seed).sum() < 0.62 * seed.sum():
        return None
    # Reject long open strokes that were cut by the measurement frame.
    if (mask & (d >= max(4.5, frame.pen * 3) - 0.3)).sum() > 0.34 * seed.sum():
        return None
    return mask
