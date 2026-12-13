"""Small local corrections with source-aligned vector colour regions."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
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


def _island(mask, colours, origin, number):
    """Shade a cubic silhouette with two continuous axes of interpolation.

    Each row is a linear gradient. Between its predecessor's pixel centre
    and its own centre it fades in over that row. The stops survive at 1:1
    and the transition is continuous when the vector file is enlarged.
    """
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


def _field(mask, colours, origin):
    """Fit each connected island independently, even inside a shared crop."""
    l, t = origin
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    islands = []
    for i in range(1, count):
        x, y, w, h = (int(v) for v in stats[i, :4])
        sl = np.s_[y : y + h, x : x + w]
        islands.append(_island(labels[sl] == i, colours[sl], (l + x, t + y), i))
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


def paint(patch, selection, local):
    x, y, r, b = local
    chosen = np.zeros_like(patch.target, dtype=bool)
    sl = np.s_[y:b, x:r]
    use = chosen[sl]
    use[:] = selection.mask() & patch.target[sl] & patch.allowed[sl] & (patch.parts[sl] == selection.part_id)
    if not use.any():
        raise Skip("island protected or already addressed")
    if selection.action == "foreign_pigment" and np.array_equal(use, selection.mask()):
        body, bleed = _underpaint(use, selection.rgb, (x, y))
    else:
        body, bleed = _field(use, selection.rgb, (x, y)), 0
    svg = document(chosen.shape, body)
    brush = render(svg)
    # Resvg stores premultiplied colour while clipping. The unpremultiplied
    # edge channels can round slightly differently from the source stops.
    actual = np.rint(brush[y:b, x:r, :3][use] * 255)
    error = int(np.max(np.abs(actual - selection.rgb[use])))
    if error > 3 or not (brush[..., 3][chosen] > 0).all():
        raise Skip("curve lost pigment or coverage on a narrow feature")
    return (
        svg,
        brush[..., :3],
        coverage(patch.rgb, brush, chosen),
        dict(selection.info, part_id=selection.part_id, vector_colour_error=error, bleed_px=bleed),
    )
