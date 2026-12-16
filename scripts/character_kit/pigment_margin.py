"""Separate an observed stain contour from the more conservative write core."""

from __future__ import annotations

import cv2
import numpy as np

from . import pigment_scan as ps


def _neighbours(values):
    """Paired directions at a clipped edge must never wrap to the opposite side."""
    padded = np.pad(values, 1, mode="edge")
    h, w = values.shape
    for sx, sy in ((0, 1), (1, 0), (1, 1), (1, -1)):
        yield (
            padded[1 - sy : 1 - sy + h, 1 - sx : 1 - sx + w],
            padded[1 + sy : 1 + sy + h, 1 + sx : 1 + sx + w],
        )


def _refine_features(frame, mask):
    estimate = ps.surface(frame, mask)
    if estimate is None:
        return None
    field, d, use, noise = estimate
    inner = ps.distance(mask)
    core = inner >= min(2.0, inner.max())
    shift = frame.lab - field
    axis = np.median(shift[core], axis=0)
    scale = float(ps.norm(axis))
    if scale < 3:
        return None
    magnitude = ps.norm(shift)
    orient = np.sum(shift * axis, axis=2) / scale
    transverse = ps.norm(shift - orient[:, :, None] * axis / scale)
    zone = frame.valid & (d <= min(max(2.35, frame.pen * 1.8), 4.5))
    gradient = frame.edge
    residual = ps.norm(shift - axis)
    mean_in = cv2.blur(mask.astype("f"), (3, 3))
    near = (d > 0) & (d < 3) & frame.valid
    inside = mask & (inner <= 1.4)
    tiles = [
        inner,
        d,
        mean_in,
        cv2.blur(mask.astype("f"), (5, 5)),
        magnitude,
        magnitude / scale,
        orient / scale,
        orient,
        orient / np.maximum(0.15, magnitude),
        transverse,
        transverse / np.maximum(0.7, magnitude),
        gradient,
        gradient / scale,
        frame.ink.astype("f"),
        residual / scale,
        np.abs(shift[:, :, 0]),
        ps.norm(shift[:, :, 1:]),
        np.abs(shift[:, :, 0]) / np.maximum(0.35, magnitude),
    ]
    # Inspect local progression towards and away from the interior. This
    # rejects intrusions that merely have the right colour but are on the
    # far side of the physical stroke.
    for width in (3, 5):
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (width, width))
        for data in (orient / scale, transverse, gradient / scale):
            tiles.extend(
                (
                    cv2.erode(data, kernel),
                    cv2.dilate(data, kernel),
                    cv2.blur(data, (width, width)),
                )
            )
        tiles.append(cv2.blur(np.float32(use), (width, width)))
    # A neighbouring line with a similar shade can look like the stain
    # border. Distinguish darkening and lightening relative to the palette.
    constants = [
        scale,
        noise,
        float(ps.norm(axis[1:])),
        abs(float(axis[0])) / scale,
        float(np.median(magnitude[near])) / scale if near.any() else 0.0,
        float(np.median(gradient[inside])) / scale if inside.any() else 0.0,
    ]
    # Pixels on the far bank may share the direction of the spill but
    # continue *away* from the host towards a larger, undiluted colour.
    amt = orient / scale
    clean = (magnitude < max(2, 0.17 * scale)) & ~mask & frame.valid
    excess = (amt > 1.19) & (transverse < 0.38 * orient) & frame.valid
    tiles.extend((np.minimum(15, ps.distance(~excess)), np.minimum(12, ps.distance(~clean))))
    for span in (3, 7):
        tiles.extend(
            (
                cv2.blur(excess.astype("f"), (span, span)),
                cv2.blur(clean.astype("f"), (span, span)),
            )
        )
    for a, b in _neighbours(amt):
        tiles.extend((np.minimum(a, b), np.maximum(a, b), np.abs(a + b - 2 * amt)))
    # Surrounding pixels in order of projected opacity distinguish a
    # narrow return to clean pigment from a nearby, unrelated fold.
    for f in (orient / scale, transverse / scale, frame.lab[..., 0] - field[..., 0]):
        for n in (3, 5):
            mx = cv2.dilate(f, np.ones((n, n), "u1"))
            mn = cv2.erode(f, np.ones((n, n), "u1"))
            tiles.extend((mx - f, f - mn, cv2.blur(f * f, (n, n)) - cv2.blur(f, (n, n)) ** 2))
    values = np.column_stack([a[zone] for a in tiles] + [np.full(int(zone.sum()), c, "f") for c in constants])
    return values, zone


def region(frame, mask, *, close_bank=False):
    """Estimate the visible extent and the safe-to-write subset separately."""
    from .pigment_model import inside

    info = _refine_features(frame, mask)
    if info is None:
        return mask, np.zeros_like(mask), 0.0
    vectors, zone = info
    support = np.zeros(mask.shape, "f")
    support[zone] = inside(vectors)
    # If the donor abuts the seed, permitting low-confidence tails can
    # join the spill to the donor. Keep only a well separated peak.
    threshold = 0.96 if close_bank else 0.32
    probable = ps._adjacent_component((support >= threshold) & frame.valid, mask)
    if probable is None:
        return mask, np.zeros_like(mask), 0.0
    # Freeze the write footprint before extending the inspection. Lower
    # thresholds apply only to pixels completely inside the first contour.
    interior = (ps.distance(probable) >= 2) & (support > 0.94)
    core = probable & ((support >= 0.995) | interior)
    # Follow a tip clipped by the current window, no more than two
    # adjacent shells. A low-confidence bridge must not reach a donor.
    extent = zone
    limit = 1.4 * probable.sum()
    for _ in range(2):
        if probable.sum() <= mask.sum():
            break
        continuation = probable & (cv2.dilate(np.uint8(~extent), ps.CROSS) > 0) & (support > 0.9)
        if not continuation.any():
            break
        more = _refine_features(frame, probable)
        if more is None:
            break
        vec, area = more
        other = np.zeros_like(support)
        other[area] = inside(vec)
        retain = 0.992 if close_bank else 0.80
        grown = ps._adjacent_component(probable | ((other > retain) & ~extent & frame.valid), probable)
        if grown is None or grown.sum() >= limit or np.array_equal(grown, probable):
            break
        support[grown & ~probable] = other[grown & ~probable]
        extent = extent | area
        probable = grown
    return probable, core, float(support[probable].mean())


def include_tips(frame, mask):
    """Resolve short tips of a stain that looked like a ridge in the first pass.

    This only changes the inspection boundary, never the proposed write core.
    The whole connected ink fragment must fit the same pigment vector.
    """
    if not (frame.ink & mask).any():
        return mask
    fit = ps.surface(frame, mask)
    if fit is None:
        return mask
    residual = frame.lab - fit[0]
    axis = np.median(residual[mask], axis=0)
    length = ps.norm(axis)
    if length < 8 or axis[0] >= 0:
        return mask
    amount = np.sum(residual * axis, axis=-1) / (length * length)
    normal = ps.norm(residual - amount[..., None] * axis)
    fits = (amount > 0.3) & (amount < 1.36) & (normal < max(2.2, 0.16 * length))
    _, inks = cv2.connectedComponents(frame.ink.astype("u1"))
    updated = mask.copy()
    for i in np.unique(inks[mask]):
        if not i:
            continue
        line = inks == i
        remaining = int((line & ~mask).sum())
        if not 0 < remaining <= max(2, round(2 * frame.pen)):
            continue
        if remaining > 0.4 * line.sum() or not fits[line].all():
            continue
        updated |= line
    return updated
