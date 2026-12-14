"""Read recurring pigment, short reflective strokes and local shade independently.

A pattern can veto a correction. An absence of pattern never authorises one.
All analysis is confined to the input painting and uses original coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

DOT = 1
ACCENT = 2
SHADED_LIGHT = 4


@dataclass
class Mark:
    label: int
    point: np.ndarray
    colour: np.ndarray
    width: float
    axis: np.ndarray | None
    area: int


def _series(marks, width, valid, *, triplets=None):
    """Require peers on both sides. Two pieces of a single line never suffice."""
    result = set()
    if len(marks) < 3:
        return result
    tree = cKDTree(np.asarray([m.point for m in marks]))
    for i, m in enumerate(marks):
        local = []
        distance = min(0.065 * width, max(16, 13 * m.width))
        for j in tree.query(m.point, k=min(16, len(marks)), distance_upper_bound=distance)[1]:
            if j == i or j >= len(marks):
                continue
            p = marks[j]
            if p.area < 0.38 * m.area or p.area > 2.65 * m.area:
                continue
            if np.linalg.norm(p.colour[1:] - m.colour[1:]) > 6 or abs(p.colour[0] - m.colour[0]) > 12:
                continue
            d = p.point - m.point
            length = np.linalg.norm(d)
            if length < max(2, 1.3 * m.width):
                continue
            if m.axis is not None and (abs(p.axis @ m.axis) < 0.86 or abs(d @ m.axis) > 0.7 * length):
                continue
            # Each series belongs to the same connected material. Gaps in
            # transparency, different small objects and unrelated flats end it.
            x, y = np.rint(np.linspace(m.point, p.point, max(3, int(np.ceil(length)) + 1))).astype(int).T
            if not valid[y, x].all():
                continue
            for peer, offset, span in local:
                if abs(span - length) < 0.38 * max(span, length) and offset @ d < -0.80 * span * length:
                    result.update((p.label, m.label, peer.label))
                    if triplets is not None:
                        triplets.append((p, m, peer))
            local.append((p, d, length))
    return result


def patterns(z, good, material, short):
    """Detect small repeated dots separately from long parallel colour inlays."""
    if not good.any():
        return np.zeros_like(good, np.uint8)
    radius = max(3, round(short * 0.007))
    size = (radius * 2 + 1,) * 2

    def sum_box(values):
        return cv2.boxFilter(values, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)

    count = sum_box(np.float32(good))
    centre = sum_box(z * good[..., None]) / np.maximum(1, count[..., None])
    # A high-chroma mark biases an ordinary box mean enough to create
    # a second, opposite-coloured island in its surroundings. Re-estimate
    # the ground with one robust pass, without crossing material boundaries.
    distance = np.sum((z - centre) ** 2, axis=2)
    weights = np.float32(good) / (1.0 + distance / 36.0)
    robust = sum_box(z * weights[..., None]) / np.maximum(1.0e-6, sum_box(weights)[..., None])
    delta = z - robust
    colour = np.hypot(delta[..., 1], delta[..., 2])
    signal = good & (count > 0.55 * size[0] ** 2) & ((colour > 6) | (delta[..., 0] > 7))
    _, labels, stats, points = cv2.connectedComponentsWithStats(np.uint8(signal))
    interior = cv2.erode(
        np.uint8(good), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    dots = []
    accents = []
    for k in range(1, len(stats)):
        x, y, w, h, area = map(int, stats[k])
        if area < 3 or max(w, h) > max(20, 0.102 * short):
            continue
        sl = np.s_[y : y + h, x : x + w]
        mask = labels[sl] == k
        yy, xx = np.where(mask)
        spread, vectors = np.linalg.eigh(np.cov([xx, yy]))
        elongation = np.sqrt((spread[1] + 0.15) / (spread[0] + 0.15))
        tint = np.median(z[sl][mask], axis=0)
        if elongation < 2.1 and max(w, h) <= max(5, 0.013 * short) and area > 0.40 * w * h:
            # Aliased samples on a material boundary can be just as
            # periodic as a printed dot. A dot needs ground on every side.
            if not interior[sl][mask].all():
                continue
            ring = np.s_[y - 1 : y + h + 1, x - 1 : x + w + 1]
            neighbours = labels[ring] == k
            surround = cv2.dilate(np.uint8(neighbours), np.ones((3, 3), np.uint8)).astype(bool) & ~neighbours
            rim = z[ring][surround] - tint
            if np.percentile(np.linalg.norm(rim, axis=1), 20) < 4.5:
                continue
            dots.append(Mark(k, points[k], tint, np.sqrt(area), None, area))
        elif (
            elongation >= 3.5
            and max(w, h) >= max(8, 0.009 * short)
            and np.median(colour[sl][mask]) > 7
            # A muted accent on white still has a direction relative
            # to its own ground. Require a coherent chroma displacement.
            and np.linalg.norm(np.median(delta[sl][mask, 1:], axis=0)) > 6
        ):
            accents.append(Mark(k, points[k], tint, area / max(w, h), vectors[:, 1], area))
    lut = np.zeros(len(stats), np.uint8)
    for family, flag in ((dots, DOT), (accents, ACCENT)):
        for label in _series(family, short, material):
            lut[label] = flag
    return lut[labels]


def _inlays(lab, surface, radius, short):
    """Find overlaid marks even when a bright streak intersects a print.

    Compare the chromatic residual of each mark with its peers. Absolute
    colour can differ on the two sides of a highlight. Require the entire
    median window to be inside the same opaque part.
    """
    width = 2 * radius + 1
    valid = cv2.erode(
        np.uint8(surface),
        np.ones((width, width), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    blank = np.zeros(surface.shape, np.uint8)
    if not valid.any():
        return blank
    bias = np.float32([0, 128, 128])
    codes = np.uint8(np.clip(np.rint(lab + bias), 0, 255))
    ground = cv2.medianBlur(codes, width).astype("f") - bias
    delta = lab - ground
    signal = valid & (np.linalg.norm(delta[..., 1:], axis=2) > 5) & (delta[..., 0] < 1.1)
    n, labels, stats, centres = cv2.connectedComponentsWithStats(np.uint8(signal))
    dots = []
    flags = np.zeros(n, np.uint8)
    for k in range(1, n):
        x, y, w, h, count = map(int, stats[k])
        span = max(w, h)
        if count < 4 or span > 9 * radius:
            continue
        sl = np.s_[y : y + h, x : x + w]
        inside = labels[sl] == k
        yy, xx = np.nonzero(inside)
        eig = np.linalg.eigvalsh(np.cov([xx, yy]))
        elongation = np.sqrt((eig[1] + 0.15) / (eig[0] + 0.15))
        tint = np.median(delta[sl][inside], axis=0)
        if elongation < 2.35 and span <= 1.8 * radius and count > 0.37 * w * h:
            dots.append(Mark(k, centres[k], tint, np.sqrt(count), None, count))
        elif elongation >= 3.5 and span > 3 * radius and count >= 0.5 * radius * span:
            # A short coloured inlay gains chroma. A long white line
            # losing chroma must remain eligible for the original repair.
            rise = np.linalg.norm(lab[sl][inside, 1:], axis=1) - np.linalg.norm(
                ground[sl][inside, 1:], axis=1
            )
            if np.median(rise) > 7 and np.percentile(rise, 15) > 4 and np.linalg.norm(tint[1:]) > 8:
                flags[k] = ACCENT
    triplets = []
    for k in _series(dots, short, surface, triplets=triplets):
        flags[k] = DOT
    result = flags[labels]
    # A highlight can hide part of one dot. Recover its footprint from
    # the most complete peer, instead of dilating the entire print and
    # leaving fragments of the very line that should be removed.
    for left, mid, right in triplets:
        peer = max((left, mid, right), key=lambda p: p.area)
        for dot, predicted in (
            (left, 2 * mid.point - right.point),
            (mid, (left.point + right.point) * 0.5),
            (right, 2 * mid.point - left.point),
        ):
            if dot.area >= 0.85 * peer.area or np.linalg.norm(dot.point - predicted) > 0.6 * peer.width:
                continue
            dx, dy = np.rint(predicted - peer.point).astype(int)
            u, v, w, h, _ = stats[peer.label]
            y, x = np.nonzero(labels[v : v + h, u : u + w] == peer.label)
            y, x = y + v + dy, x + u + dx
            ok = (y >= 0) & (y < result.shape[0]) & (x >= 0) & (x < result.shape[1])
            result[y[ok], x[ok]] |= DOT
    pad = max(1, round(0.2 * radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
    return cv2.dilate(result, kernel) * np.uint8(surface)


def protect_inlays(lab, ids, readable, jobs, strokes, veto):
    """Veto local overlap only, leaving the rest of each line editable."""
    short = min(ids.shape)
    radius = max(3, round(0.0024 * short))
    pad = 8 * radius
    count = 0
    for action, (x, y, right, bottom), item, _ in jobs:
        if action != "hair_line":
            continue
        left, top = max(0, x - pad), max(0, y - pad)
        box = np.s_[top : bottom + pad, left : right + pad]
        surface = (ids[box] == item.part_id) & readable[box]
        marks = _inlays(lab[box], surface, radius, short)
        hit = marks[y - top : bottom - top, x - left : right - left]
        overlap = item.mask() & (hit != 0)
        if not overlap.any():
            continue
        region = np.s_[y:bottom, x:right]
        count += int((overlap & ~veto[region]).sum())
        strokes[region][overlap] |= hit[overlap]
        veto[region] |= overlap
    return count


def structure_plate(rgb, lab, visible):
    """Hide small prints from coarse body/lock inference, never from the art.

    Require a solid perimeter with a compact palette. A motif crossing
    a silhouette or a heterogeneous seam has no safe proxy. This pass is
    independent of the final per-material pattern guard.
    """
    short = min(visible.shape)
    stamps = patterns(lab, visible, visible, short)
    if not stamps.any():
        return None, 0
    h, w = visible.shape
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(stamps > 0))
    margin = max(6, round(0.004 * short))
    plate = None
    used = 0
    for k in range(1, n):
        x, y, bw, bh, _ = map(int, stats[k])
        if min(x, y, w - x - bw, h - y - bh) < margin:
            continue
        sl = np.s_[y - margin : y + bh + margin, x - margin : x + bw + margin]
        d = cv2.distanceTransform(np.uint8(cc[sl] != k), cv2.DIST_L2, 5)
        if not visible[sl][d <= margin].all():
            continue
        outside = (d > 2) & (d <= margin) & (stamps[sl] == 0)
        if outside.sum() < 24:
            continue
        ground = lab[sl][outside]
        ref = np.median(ground, axis=0)
        if np.percentile(np.linalg.norm(ground - ref, axis=1), 90) > 7.5:
            continue
        # Interpolate only the tiny footprint and its antialias edge.
        # Same-colour flat pixels, transparency and adjacent motifs stay put.
        take = (d <= 2) & ((cc[sl] == 0) | (cc[sl] == k)) & (np.linalg.norm(lab[sl] - ref, axis=2) > 3)
        if not take.any():
            continue
        if plate is None:
            plate = rgb.copy()
        plate[sl][take] = np.median(rgb[sl][outside], axis=0)
        used += int(take.sum())
    return plate, used


def raised_light(z, good, shade, light, scale):
    """Recover a bright mark embedded in shade using *both* shaded banks.

    Compare inside one pigment only. The local peak need not reach the value of
    the unshaded flat, and a flat white strand is not itself evidence of gloss.
    """
    level = z[..., 0]
    reach = max(2, round(0.0035 * scale))
    size = 2 * reach + 1
    low = cv2.erode(np.where(good, level, 101.0), np.ones((size, size), np.uint8))
    interior = cv2.erode(
        np.uint8(good), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    ys, xs = np.where((interior > 0) & (level - low > 3.0) & (level > 38))
    out = np.zeros_like(good)
    if not len(ys):
        return out
    h, w = level.shape
    hits = np.zeros(len(ys), bool)
    for d in sorted({max(1, reach // 2), reach}):
        diag = max(1, round(0.707 * d))
        for dx, dy in ((0, d), (d, 0), (diag, diag), (-diag, diag)):
            y, x = ys[~hits], xs[~hits]
            if not len(y):
                break
            a, b = y - dy, x - dx
            c, e = y + dy, x + dx
            inside = (a >= 0) & (b >= 0) & (c < h) & (e < w)
            a, b, c, e = (a.clip(0, h - 1), b.clip(0, w - 1), c.clip(0, h - 1), e.clip(0, w - 1))
            ok = inside & good[a, b] & good[c, e] & (shade[a, b] > 0.53) & (shade[c, e] > 0.53)
            ok &= (light[a, b] < 0.32) & (light[c, e] < 0.32)
            left, right = z[a, b], z[c, e]
            rise = level[y, x] - np.maximum(left[:, 0], right[:, 0])
            ok &= (rise > 3.2) & (np.sum((left - right) ** 2, 1) < 36)
            # A different stripe through both banks is not a neutral glint.
            residual = np.linalg.norm(z[y, x, 1:] - 0.5 * (left[:, 1:] + right[:, 1:]), axis=1)
            ok &= residual < np.minimum(12, 2.5 + 0.72 * rise)
            # Sample the interval as well as its endpoints to stop at an ink seam.
            for step in range(1, max(abs(dx), dy)):
                ix = round(step * dx / max(abs(dx), dy))
                iy = round(step * dy / max(abs(dx), dy))
                k = np.flatnonzero(ok)
                if not len(k):
                    break
                ok[k] &= good[y[k] - iy, x[k] - ix] & good[y[k] + iy, x[k] + ix]
            hits[~hits] = ok
    out[ys[hits], xs[hits]] = True
    # Bound this inference to small details, never a broad area of flat colour.
    _n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(out))
    use = (stats[:, 4] >= max(2, round(0.000001 * scale**2))) & (stats[:, 4] <= max(12, 0.00015 * scale**2))
    use &= np.maximum(stats[:, 2], stats[:, 3]) <= max(6, 0.05 * scale)
    use[0] = False
    return use[cc]
