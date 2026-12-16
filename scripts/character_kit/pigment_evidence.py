"""Measurements from the visible colour planes around a potential stain.

Use normalized geometry and perceptual residuals, not absolute positions or
a list of supposedly bad colours. A model can decline a proposal even if the
colour is unusual. Only the selected pixels are ever offered to the renderer.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pigment_scan import distance, norm, surface

# Stable offsets shared with the intent check and offline trainer.
LIGHT_SHIFT = 5
CHROMA_SHIFT = 7
LEVEL = 10
HOST_CHROMA = 11
CANDIDATE_CHROMA = 12
HOST_SECTORS = 13
FAR_LIGHT = 44
DONOR_SUPPORT = 53
COLOUR_FIT = 55
DONOR_DISTANCE = 57
FIRST_LIGHT = 75
LIGHT_FRACTION = 78
TRANSVERSE_LIGHT = 80


def _fraction(values):
    return float(np.mean(values)) if len(values) else 0.0


def _spread(values):
    return float(np.median(norm(values - np.median(values, axis=0)))) if len(values) > 1 else 0.0


def _depths(difference, mask, levels):
    L = difference[..., 0]
    chroma = norm(difference[..., 1:])
    weights = []
    for condition in (
        L >= 9,
        L <= -9,
        chroma > 12,
        (L >= 8) & (L <= 50) & (chroma < np.minimum(17, 5 + 0.63 * L)),
    ):
        for zone in levels:
            area = zone & ~mask
            weights.append(_fraction(condition[area]))
    return weights


def _side(frame, mask, field, d, delta):
    """Witness points on real material interiors. Neither may be inside the stain."""
    direction = delta / max(0.01, float(norm(delta)))
    residual = frame.lab - field
    along = np.sum(residual * direction, axis=2)
    cross = norm(residual - along[..., None] * direction)
    free = frame.valid & ~frame.ink & ~mask & (d <= 16)
    stable = free & (frame.edge < 5.2)
    same = stable & (norm(residual) < 6.0)
    scale = float(norm(delta))
    # The candidate must lie *between* two measured colours. Lightness alone
    # does not form a reliable donor (highlights and cast shadows).
    far = (
        stable
        & (along > max(14.0, 1.10 * scale))
        & (along < 5.1 * scale)
        & (cross < np.minimum(18.0, 0.32 * along + 1.8))
    )
    far &= norm(residual[..., 1:]) > 9
    if not far.any() or not same.any():
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], None, None
    interior = distance(far)
    receive = distance(same)
    cy, cx = np.nonzero(mask)
    y, x = np.indices(mask.shape)
    centre = np.hypot(x - cx.mean(), y - cy.mean())
    fit = np.clip(1.0 - cross / np.maximum(9.0, along), 0.0, 1.0)
    quality = 3.0 * fit + np.minimum(3, interior) - 0.18 * d - 0.035 * centre
    j, i = np.unravel_index(np.where(far, quality, -np.inf).argmax(), mask.shape)
    vy, vx = np.unravel_index(
        np.where(
            same, np.minimum(3, receive) - 0.080 * centre - 0.12 * d - 0.14 * norm(residual), -np.inf
        ).argmax(),
        mask.shape,
    )
    plane = far & (norm(frame.lab - frame.lab[j, i]) < 10)
    choice = [int(i), int(j)]
    reference = [int(vx), int(vy)]
    vals = [
        float(plane.sum()),
        float(plane[d <= 7].sum()),
        float(fit[j, i]),
        float(interior[j, i]),
        float(d[plane].min()),
        float(along[j, i]) / scale,
        float(centre[j, i]),
    ]
    return vals, choice, reference


def _arcs(frame, mask, field, core, near):
    """Read dark-to-light profiles radiating out from a measured stain.

    A shadow stain needs evidence for a brighter plane next to *this*
    material. A bright background through an inked edge is not evidence.
    Measure the angular span and orientation of the light return relative
    to the local brush axis, not the position or orientation on the canvas.
    """
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    cx, cy = xs.mean(), ys.mean()
    # Use an interior point even when a crescent's centroid is outside.
    iy, ix = np.nonzero(core)
    peak = np.argmin((ix - cx) ** 2 + (iy - cy) ** 2)
    angle = np.arange(32) * np.pi / 16
    radius = np.arange(1, 23 + int(np.ceil(np.hypot(np.ptp(xs), np.ptp(ys)) * 0.6)))
    x = ix[peak] + np.rint(np.cos(angle)[:, None] * radius).astype(int)
    y = iy[peak] + np.rint(np.sin(angle)[:, None] * radius).astype(int)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x = x.clip(0, w - 1)
    y = y.clip(0, h - 1)
    body = mask[y, x]
    edge = np.maximum(0, np.argmax(~body, axis=1))
    diff = radius[None, :] - 1 - edge[:, None]
    usable = inside & frame.valid[y, x] & ~frame.ink[y, x]
    open_path = np.logical_and.accumulate(usable | body, axis=1)
    read = open_path & ~body & (diff >= 0)
    base = np.median(field[core], axis=0)
    delta = frame.lab[y, x] - base
    ab = norm(delta[..., 1:])
    lum = delta[..., 0]
    lit = read & (lum >= 7) & (lum <= 53) & (ab <= np.minimum(20, 6 + 0.65 * lum))
    shade = read & (abs(lum) < 5) & (ab < 7)
    before = np.logical_or.accumulate(shade, axis=1)
    lit &= before
    # A valid face persists, unlike a single antialiased pixel.
    stable = lit[:, :-2] & lit[:, 1:-1] & lit[:, 2:]
    reach = np.min(np.where(stable, diff[:, :-2], 50), axis=1)
    near_light = reach <= 13
    strong = reach <= 8
    x0, y0 = xs - cx, ys - cy
    principal = 0.5 * np.arctan2(2 * np.sum(x0 * y0), np.sum(x0 * x0 - y0 * y0))
    agreement = np.sin(angle - principal) ** 2
    weight = np.exp(-0.09 * reach) * near_light
    count = max(1, near_light.sum())
    avg = norm(np.array((np.sum(np.cos(angle) * weight), np.sum(np.sin(angle) * weight)))) / max(
        0.1, weight.sum()
    )
    sky = read & (ab < 12) & (lum > 49) & (frame.lab[y, x, 0] > 95)
    vector = [
        float(min(20, reach.min())),
        float(np.sort(reach)[3]),
        float(np.sort(reach)[6]),
        float(near_light.mean()),
        float(strong.mean()),
        float(np.sum(agreement * near_light) / count),
        float((agreement * weight).max()),
        float(avg),
        float((near_light & np.roll(near_light, 1) & np.roll(near_light, -1)).mean()),
        float((near_light & np.roll(near_light, 16)).mean()),
        float(np.any(sky, axis=1).mean()),
    ]
    for interval in ((0, 3), (4, 8), (9, 14)):
        region = read & (diff >= interval[0]) & (diff <= interval[1])
        vector.extend(
            [
                _fraction(spot[region])
                for spot in (shade, lit, lum < -7, lum > 40, ab > 17, (lum < -4) & (ab < 10))
            ]
        )
    # Lit planes aligned to a coherent edge tend to change on one
    # side of the mask, even if another dark fold obstructs some rays.
    min_dist = np.argmin(reach)
    opp = (min_dist + 16) % 32
    vector.append(float(np.sum(shade[opp] & read[opp] & (diff[opp] <= 9))))
    vector.append(float(np.sum(near) / max(1, len(xs))))
    return vector


def describe(frame, mask):
    if np.count_nonzero(mask) < 3:
        return None
    measured = surface(frame, mask)
    if measured is None:
        return None
    field, d, near, noise = measured
    valid = frame.valid & ~frame.ink
    coat = frame.lab - field
    inner = distance(mask)
    core = mask & (inner >= min(2.25, inner.max()))
    delta = np.median(coat[core], axis=0)
    gap = float(norm(delta))
    if gap < 3 or norm(delta[1:]) < 2.2:
        return None
    length = norm(coat)
    outer = (d <= 2) & ~mask
    middle = (d <= 5) & (d > 2)
    rim = outer & valid
    if rim.sum() < 4:
        return None
    angle = np.sum(coat * delta, axis=2) / (gap * np.maximum(0.1, length))
    noise_core = norm(coat - delta)
    ys, xs = np.nonzero(mask)
    size = len(ys)
    inset = mask & (inner <= 1.5)
    # Quantities normalized to brush scale and measured noise.
    major = np.linalg.eigvalsh(np.cov(np.stack((ys, xs))) + np.eye(2) * 0.1)
    aspect = float(np.sqrt(major[1] / major[0]))
    area = float(size / ((np.ptp(ys) + 1) * (np.ptp(xs) + 1)))
    ring = valid & ~mask & (d <= 9)
    ny, nx = np.nonzero(near)
    sectors = np.floor((np.arctan2(ny - ys.mean(), nx - xs.mean()) + np.pi) * 4 / np.pi).astype(int) % 8
    width = float(inner.max())
    step = norm(delta[1:])
    values = [
        float(size),
        width,
        aspect,
        area,
        float(size / (1 + inset.sum()) ** 2),
        float(delta[0]),
        abs(float(delta[0])) / gap,
        float(step),
        gap,
        noise,
        float(np.median(frame.lab[mask, 0])),
        float(np.median(norm(field[mask, 1:]))),
        float(np.median(norm(frame.lab[mask, 1:]))),
        len(np.unique(sectors)),
        _spread(frame.lab[core]),
        _spread(coat[mask]),
        _spread(coat[core]),
        _spread(coat[rim]),
        float(np.median(noise_core[core])) / gap,
        float(np.median(frame.edge[core])),
        float(np.median(frame.edge[inset])),
        float(np.median(frame.edge[rim])),
        float(np.std(frame.edge[mask])),
        float(np.std(coat[mask, 0])),
        _fraction(frame.ink[outer]),
        _fraction(~frame.valid[outer]),
        _fraction(frame.ink[middle]),
        _fraction(near[ring]),
        _fraction(angle[mask] > 0.92),
        _fraction(angle[rim] > 0.92),
        _fraction((angle[ring] > 0.85) & (noise_core[ring] < max(3.0, 0.35 * gap))),
    ]
    for area_m in (rim, middle & valid, core, inset):
        v = length[area_m]
        values.extend(
            [
                float(np.median(v)) / gap if len(v) else 0.0,
                _fraction(v < max(3.0, gap * 0.25)),
                _fraction(v > gap * 1.4),
            ]
        )
    values.extend(
        _depths(
            coat,
            mask,
            [(d <= 6) & valid, (d > 6) & (d <= 13) & valid & (frame.edge < 5)],
        )
    )
    # Typical shading changes luminance and chroma together. Ratios below
    # the learned shadow range are evidence of pigment drift, not a veto.
    values.extend(
        [
            float(abs(delta[0]) / max(0.25, float(step))),
            float((frame.edge[core] < 2).mean()),
        ]
    )
    adjacent, donor, receiver = _side(frame, mask, field, d, delta)
    values += adjacent
    # An isolated stain normally returns to the host before another block
    # begins. A crease can have a near-identical patch *next to* it, but
    # the chroma residual then continues or turns the corner with the ink.
    linear = np.sum(coat * delta, axis=-1) / (gap * gap)
    mismatch = norm(coat - linear[..., None] * delta)
    for border in (inset, outer & valid):
        vals = linear[border]
        values.extend(np.percentile(vals, [10, 50, 90]).tolist() if len(vals) else [0.0, 0.0, 0.0])
        values.append(_fraction((mismatch[border] < max(2, 0.15 * gap)) & (vals > 0.03) & (vals < 0.8)))
    back = (length < max(2.4, gap * 0.18)) & valid & ~mask
    reach = distance(~back)
    values.extend(
        (
            _fraction(reach[inset] < 1.45),
            _fraction(reach[inset] <= 2.2),
            _fraction(reach[inset] <= 3.2),
            _fraction(reach[inset] > 6),
        )
    )
    # A fully closed contour that accumulates no pigment outside its rim
    # is less likely to be the end of another, similarly coloured stroke.
    values.extend(
        (
            _fraction((linear[rim] > 1.2) & (mismatch[rim] < 0.27 * gap)),
            _fraction(noise_core[rim] < max(2, 0.14 * gap)),
            float(np.median(mismatch[core])) / gap,
        )
    )
    values.extend(_arcs(frame, mask, field, core, near))
    return np.asarray(values, dtype=np.float32), donor, receiver


def tight(mask, box):
    x, y, w, h = cv2.boundingRect(mask.astype("u1"))
    a, b = map(int, box[:2])
    return (x + a, y + b, x + a + w, y + b + h), mask[y : y + h, x : x + w].copy()


def features(frame, *, include_tiles=True):
    from .pigment_scan import refine, seeds

    seen = set()
    for box, m, source in seeds(frame, include_tiles=include_tiles):
        part = frame.window(box)
        candidate = refine(part, m)
        if candidate is None:
            continue
        bounds, cut = tight(candidate, box)
        identity = (*bounds, cut.tobytes())
        if identity in seen:
            continue
        seen.add(identity)
        info = describe(part, candidate)
        if info is None:
            continue
        x, y = box[:2]
        row, donor, receiver = info
        if donor is not None:
            donor = [donor[0] + x, donor[1] + y]
            receiver = [receiver[0] + x, receiver[1] + y]
        yield {
            "values": row,
            "box": bounds,
            "mask": cut,
            "source": source,
            "donor_xy": donor,
            "receiver_xy": receiver,
        }
