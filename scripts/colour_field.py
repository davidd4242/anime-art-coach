"""Small local corrections with source-aligned vector colour regions."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import flow_brush
import flow_spline
import numpy as np
from colorfix import from_lab
from svg_curves import coverage, outline
from svg_repair import Skip, document, render

ACTIONS = (
    "shadow_tint",
    "shadow_gap",
    "hair_patch",
    "hair_split",
    "hair_underlay",
    "hair_line",
    "foreign_pigment",
    "taper_dye",
    "pale_stain",
    "inner_lock",
    "cross_residue",
)


def ease(x):
    t = np.clip(x, 0, 1)
    return t * t * (3 - 2 * t)


@dataclass
class Field:
    part_id: int
    action: str
    box: tuple
    address: str
    rgb: np.ndarray
    selected: np.ndarray
    info: dict

    def mask(self):
        return self.selected

    def job(self):
        return self.action, self.box, self, self.address


def patches(
    fields,
    action,
    part,
    name,
    grid,
    offset,
    origin,
    tone,
    strength,
    info,
    *,
    radius=4,
    minimum=7,
    direct=False,
):
    """Group nearby suspect pixels but never fill the space between them."""
    original = np.uint8(np.rint(255 * origin))
    dest = tone if direct else from_lab(tone)
    edited = np.uint8(np.rint(np.clip(255 * (origin + (dest - origin) * strength[..., None]), 0.0, 255.0)))
    mask = (strength > 0) & np.any(edited != original, axis=2)
    if not mask.any():
        return
    if action in ("shadow_tint", "shadow_gap"):
        # Do not chase weak islands detached from the main chromatic error.
        change = np.max(np.abs(edited.astype(np.int16) - original), axis=2)
        strong = mask & (change >= 10)
        if strong.any():
            distance = cv2.distanceTransform(np.uint8(~strong), cv2.DIST_L2, 5)
            mask &= (distance <= 2.65) | (change >= 9)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(np.uint8(mask), kernel))
    for i in range(1, n):
        x, y, w, h, _ = map(int, stats[i])
        sl = np.s_[y : y + h, x : x + w]
        take = mask[sl] & (cc[sl] == i)
        yy, xx = np.where(take)
        if len(xx) < minimum:
            continue
        a, b, r, d = cv2.boundingRect(np.uint8(take))
        l, t = int(offset[0] + x + a), int(offset[1] + y + b)
        k = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
        cell = grid.locate(int(x + xx[k] + offset[0]), int(y + yy[k] + offset[1]))
        hit = take[b : b + d, a : a + r].copy()
        colours = edited[sl][b : b + d, a : a + r].copy()
        fields.append(
            Field(int(part), action, (l, t, l + r, t + d), cell, colours, hit, {"material": name, **info})
        )


def _row(key, x, rgb, defs):
    """Keep the sampled colours at pixel centres. Drop collinear stops only."""
    if np.all(rgb == rgb[0]):
        return "#" + rgb[0].tobytes().hex()
    dx = np.diff(x)
    steps = np.diff(rgb.astype(np.int32), axis=0)
    change = np.any(steps[:-1] * dx[1:, None] != steps[1:] * dx[:-1, None], axis=1)
    take = np.r_[True, change, True]
    offsets = (x[take] - x[0]) / (x[-1] - x[0])
    stops = "".join(
        f'<stop offset="{t:.8f}" stop-color="#{v.tobytes().hex()}"/>'
        for t, v in zip(offsets, rgb[take], strict=True)
    )
    defs.append(
        f'<linearGradient id="p{key}" gradientUnits="userSpaceOnUse" x1="{x[0] + 0.5}" y1="0" '
        f'x2="{x[-1] + 0.5}" y2="0">{stops}</linearGradient>'
    )
    return f"url(#p{key})"


def _island(mask, colours, origin, number, path=None):
    """Shade a cubic silhouette with two continuous axes of interpolation.

    Each row is a linear gradient. Between its predecessor's pixel centre
    and its own centre it fades in over that row. The stops survive at 1:1
    and the transition is continuous when the vector file is enlarged.
    """
    if path is None:
        path = outline(mask)
    l, t = origin
    values = colours[mask]
    if np.all(values == values[0]):
        tint = values[0].tobytes().hex()
        return f'<path transform="translate({l} {t})" fill="#{tint}" fill-rule="evenodd" d="{path}"/>'
    defs = [
        f'<clipPath id="outline{number}"><path d="{path}" clip-rule="evenodd"/></clipPath>',
        (
            f'<linearGradient id="fade{number}" x1="0" x2="0" y1="0" y2="1">'
            '<stop offset=".16666667" stop-color="white" stop-opacity="0"/>'
            '<stop offset=".5" stop-color="white"/></linearGradient>'
            f'<mask id="ramp{number}" maskUnits="objectBoundingBox" maskContentUnits="objectBoundingBox" '
            'x="0" y="0" width="1" height="1">'
            f'<rect width="1" height="1" fill="url(#fade{number})"/></mask>'
        ),
    ]
    transpose = mask.shape[0] > mask.shape[1]
    if transpose:
        mask = mask.T
        colours = colours.transpose(1, 0, 2)
    transform = ' transform="matrix(0 1 1 0 0 0)"' if transpose else ""
    rows = []
    for i in np.flatnonzero(mask.any(axis=1)):
        x = np.flatnonzero(mask[i])
        paint = _row(f"{number}-{i}", x, colours[i, x], defs)
        # The first row in a run has no underlying neighbour to blend into.
        fade = f' mask="url(#ramp{number})"' if i and mask[i - 1].any() else ""
        rows.append(f'<rect fill="{paint}" y="{i - 1}" width="{mask.shape[1]}" height="3"{fade}/>')
    return (
        "<defs>" + "".join(defs) + f'</defs><g transform="translate({l} {t})">'
        f'<g clip-path="url(#outline{number})"><g{transform}>' + "".join(rows) + "</g></g></g>"
    )


def _field(mask, colours, origin, *, geometry=None):
    """Fit each connected island independently, even inside a shared crop."""
    l, t = origin
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    islands = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        sl = np.s_[y : y + h, x : x + w]
        part = labels[sl] == i
        placed = (l + x, t + y)
        if geometry is not None and int(stats[i, 4]) >= 24:
            # Extrapolate only the carrier, underneath the fixed permission
            # mask. Bounds-check it against every other island in this crop.
            pad = 7
            target = np.pad(part, pad)
            anchor = np.array([x - pad, y - pad])
            axis = geometry["axis"]
            choices = []
            fitted = flow_brush.fit_mask(
                target, None if axis is None else axis - anchor, shared=geometry["inset"], choices=choices
            )
            if fitted is not None:
                path, alpha = fitted
                neighbors = np.pad(mask, pad)[y : y + h + 2 * pad, x : x + w + 2 * pad] & ~target
                if not np.any((alpha > 0) & neighbors) or np.count_nonzero((alpha > 0) & neighbors) <= max(
                    6, 0.02 * part.sum()
                ):
                    _, index = cv2.distanceTransformWithLabels(
                        np.uint8(~target), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
                    )
                    palette = np.zeros((int(index.max()) + 1, 3), np.uint8)
                    palette[index[target]] = colours[sl][part]
                    support = cv2.dilate(np.uint8(alpha > 0), np.ones((3, 3), np.uint8)) > 0
                    coat = palette[index]
                    if np.any((alpha > 0) & neighbors):
                        # Where two supporting envelopes approach, each one
                        # carries the exact registered samples of the other.
                        local = np.pad(colours, ((pad, pad), (pad, pad), (0, 0)))[
                            y : y + h + 2 * pad, x : x + w + 2 * pad
                        ]
                        coat[neighbors] = local[neighbors]
                    islands.append(_island(support, coat, (l + x - pad, t + y - pad), i, path))
                    geometry["pixels"] += int(part.sum())
                    geometry["islands"] += 1
                    geometry["choices"].extend(choices)
                    continue
        islands.append(_island(part, colours[sl], placed, i))
    return "".join(islands)


def _underpaint(mask, colours, origin):
    """Carry an already blended stain one pixel under the final, fixed matte.

    An isolated stain has a verified ring of its own material. Only the
    carrier colour extends here. Use nearest interior paint, never the
    surrounding, possibly contaminated source. Keep separate islands and
    interior holes at their measured contours.
    """
    padded = np.pad(mask, 1)
    if (
        cv2.connectedComponents(np.uint8(padded))[0] != 2
        or cv2.connectedComponents(np.uint8(~padded), connectivity=4)[0] != 2
    ):
        return _field(mask, colours, origin), 0
    support = cv2.dilate(np.uint8(padded), np.ones((3, 3), np.uint8)) > 0
    _, index = cv2.distanceTransformWithLabels(
        np.uint8(~padded), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    palette = np.zeros((int(index.max()) + 1, 3), np.uint8)
    palette[index[padded]] = colours[mask]
    return _field(support, palette[index], (origin[0] - 1, origin[1] - 1)), 1


def _longitudinal(patch, selection, chosen, local):
    """Solve the clean longitudinal pigment and its opacity separately.

    Preserve local shading by projecting the requested colour change onto
    the fitted stroke. The colour of an antialiased line is not a paint stop.
    """
    l, t, r, b = local
    axis = flow_brush.axis_in_crop(selection.info, (selection.box[0] - l, selection.box[1] - t))
    if axis is None or np.count_nonzero(chosen) < 80:
        return None
    choices = []
    band = flow_brush.onrails(chosen, flow_brush.guide_axis(axis), shared=True, choices=choices)
    if band is None:
        return None
    path, _ = band
    active = chosen[t:b, l:r]
    rows = np.flatnonzero(active.any(1))
    if len(rows) < 12:
        return None
    tones = []
    weights = []
    for y in rows:
        dye = selection.rgb[y, active[y]]
        clear = dye[:, 1] >= np.percentile(dye[:, 1], 28)
        tones.append(np.median(dye[clear], axis=0))
        weights.append(np.sqrt(len(dye)))
    count = min(11, max(2, round(len(rows) / 18)))
    # Estimate colour in arc length along the whole lock, including
    # the portions beyond the current correction.
    offsets = np.asarray(axis, float)
    if np.any(np.diff(offsets[:, 1]) <= 0):
        return None
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(offsets, axis=0), axis=1))]

    def position(y):
        delta = np.minimum(y - offsets[0, 1], 0) + np.maximum(y - offsets[-1, 1], 0)
        return np.interp(y, offsets[:, 1], length) + delta

    fit = flow_spline.smooth(position(rows + t + 0.5), tones, count, weights=weights, regularize=0.07)
    samples = np.linspace(rows[0], rows[-1], count * 4 + 1)
    palette = np.uint8(np.rint(fit(position(samples + t + 0.5)).clip(0, 255)))
    if selection.action == "taper_dye":
        # Use the observed light side as the pigment on the narrow end.
        # Its fractional coverage is already encoded in the desired RGB.
        paper = from_lab(np.float32(selection.info["base_lab"]).reshape(1, 1, 3))[0, 0] * 255
        mix = ease((np.linspace(0.0, 1.0, len(palette)) - 0.46) / 0.24)
        palette = np.uint8(np.rint(paper + (palette - paper) * mix[:, None]))
    stops = "".join(
        f'<stop offset="{i / (len(samples) - 1):.6f}" stop-color="#{col.tobytes().hex()}"/>'
        for i, col in enumerate(palette)
    )
    body = (
        f'<defs><linearGradient id="strand" gradientUnits="userSpaceOnUse" '
        f'x1="0" x2="0" y1="{t + rows[0] + 0.5}" y2="{t + rows[-1] + 0.5}">{stops}</linearGradient></defs>'
        f'<path d="{path}" fill="url(#strand)" fill-rule="evenodd"/>'
    )
    svg = document(chosen.shape, body)
    image = render(svg)
    source = patch.rgb[chosen]
    goal = selection.rgb[active].astype(np.float32) / 255.0
    brush = image[chosen, :3]
    direction = brush - source
    wanted = goal - source
    power = (direction * direction).sum(1)
    w = np.clip((direction * wanted).sum(1) / np.maximum(power, 1.0e-8), 0, 1)
    # Do not introduce a warmer tint while cleaning a pale area. A narrow
    # white break enclosed in red has independent evidence to regain dye.
    warm = direction[:, 0] - direction[:, 1]
    expected = wanted[:, 0] - wanted[:, 1]
    more = warm > 0
    w[more] = np.minimum(w[more], np.maximum(0, expected[more] + 1.0 / 255.0) / warm[more])
    error = 255 * np.linalg.norm(wanted - w[:, None] * direction, axis=1)
    if np.mean(error) > max(7.0, 0.30 * np.mean(255 * np.linalg.norm(wanted, axis=1))):
        return None
    amount = np.zeros(chosen.shape, np.float32)
    amount[chosen] = w
    weight = coverage(patch.rgb, image, amount)
    return (
        svg,
        image[..., :3],
        weight,
        dict(
            selection.info,
            part_id=selection.part_id,
            flow_fitted=True,
            flow_pixels=int(chosen.sum()),
            profile_stops=len(samples),
            curve_choices=choices,
            profile_mean_residual=round(float(error.mean()), 3),
        ),
    )


def _shadow(patch, selection, chosen, local):
    l, t, r, b = local
    axis = flow_brush.axis_in_crop(selection.info, (selection.box[0] - l, selection.box[1] - t))
    if axis is None:
        return None
    bank = (patch.parts == selection.part_id) & (patch.ink < 0.18)
    choices = []
    fit = flow_brush.follow_shadow(chosen, axis, bank, patch.depth, choices=choices)
    if fit is None:
        return None
    path, alpha = fit
    _, nearest = cv2.distanceTransformWithLabels(
        np.uint8(~chosen), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    table = np.zeros((int(nearest.max()) + 1, 3), np.uint8)
    active = chosen[t:b, l:r]
    table[nearest[chosen]] = selection.rgb[active]
    # Only the portion underneath the matte needs extrapolation. Preserve
    # the estimated pigment at every selected pixel centre.
    coat = table[nearest]
    exterior = cv2.GaussianBlur(coat, (0, 0), 1.65)
    coat[~chosen] = exterior[~chosen]
    support = cv2.dilate(np.uint8(alpha > 0), np.ones((3, 3), np.uint8)) > 0
    svg = document(chosen.shape, _island(support, coat, (0, 0), 1, path))
    image = render(svg)
    error = int(np.max(np.abs(np.rint(image[chosen, :3] * 255) - selection.rgb[active])))
    if error > 3 or not (image[..., 3][chosen] > 0).all():
        return None
    return (
        svg,
        image[..., :3],
        coverage(patch.rgb, image, chosen),
        dict(
            selection.info,
            part_id=selection.part_id,
            flow_fitted=True,
            flow_pixels=int(chosen.sum()),
            joined_shadow=True,
            curve_choices=choices,
            vector_colour_error=error,
        ),
    )


def paint(patch, selection, local):
    x, y, r, b = local
    chosen = np.zeros_like(patch.target, dtype=bool)
    sl = np.s_[y:b, x:r]
    use = chosen[sl]
    use[:] = selection.mask() & patch.target[sl] & patch.allowed[sl] & (patch.parts[sl] == selection.part_id)
    if not use.any():
        raise Skip("island protected or already addressed")
    if selection.action in ("shadow_tint", "shadow_gap"):
        connected = _shadow(patch, selection, chosen, local)
        if connected is not None:
            return connected
    if selection.action in ("taper_dye", "inner_lock", "cross_residue"):
        painted = _longitudinal(patch, selection, chosen, local)
        if painted is not None:
            return painted
    geometry = {
        "axis": flow_brush.axis_in_crop(selection.info, selection.box[:2]),
        "pixels": 0,
        "islands": 0,
        "choices": [],
        "inset": selection.action in ("taper_dye", "inner_lock"),
    }
    if selection.action == "foreign_pigment" and np.array_equal(use, selection.mask()):
        body, bleed = _underpaint(use, selection.rgb, (x, y))
    else:
        guided = geometry if "flow_axis" in selection.info and selection.action != "foreign_pigment" else None
        body, bleed = _field(use, selection.rgb, (x, y), geometry=guided), 0
    svg = document(chosen.shape, body)
    brush = render(svg)
    # Resvg stores premultiplied colour while clipping. The unpremultiplied
    # edge channels can round slightly differently from the source stops.
    actual = np.rint(brush[y:b, x:r, :3][use] * 255)
    error = int(np.max(np.abs(actual - selection.rgb[use])))
    if (error > 3 or not (brush[..., 3][chosen] > 0).all()) and geometry["islands"]:
        svg = document(chosen.shape, _field(use, selection.rgb, (x, y)))
        brush = render(svg)
        error = int(np.max(np.abs(np.rint(brush[y:b, x:r, :3][use] * 255) - selection.rgb[use])))
        geometry.update(pixels=0, islands=0, choices=[])
    if error > 3 or not (brush[..., 3][chosen] > 0).all():
        raise Skip("curve lost pigment or coverage on a narrow feature")
    return (
        svg,
        brush[..., :3],
        coverage(patch.rgb, brush, chosen),
        dict(
            selection.info,
            part_id=selection.part_id,
            vector_colour_error=error,
            bleed_px=bleed,
            flow_fitted=bool(geometry["islands"]),
            flow_pixels=geometry["pixels"],
            curve_choices=geometry["choices"],
        ),
    )
