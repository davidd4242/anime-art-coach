"""Small local corrections with source-aligned vector colour regions."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from colorfix import from_lab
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


def _paths(mask, colours, origin):
    """Merge equal-colour spans into SVG paths, with pixel-aligned hard boundaries."""
    l, t = origin
    groups = {}
    for y, line in enumerate(mask):
        pixels = colours[y]
        changes = np.any(np.diff(pixels, axis=0) != 0, axis=1)
        starts = np.flatnonzero(line & np.r_[True, changes | ~line[:-1]])
        ends = 1 + np.flatnonzero(line & np.r_[changes | ~line[1:], True])
        for x, r in zip(starts, ends, strict=True):
            key = pixels[x].tobytes().hex()
            groups.setdefault(key, []).append(f"M{int(l + x)} {y + t}h{r - x}v1h{x - r}Z")
    return "".join(f'<path fill="#{key}" d="{"".join(data)}"/>' for key, data in groups.items())


def paint(patch, selection, local):
    x, y, r, b = local
    chosen = patch.target & patch.allowed & (patch.parts == selection.part_id)
    if not chosen.any():
        raise Skip("island protected or already addressed")
    use = chosen[y:b, x:r]
    source = _paths(use, selection.rgb, (x, y))
    svg = document(patch.target.shape, '<g shape-rendering="crispEdges">' + source + "</g>")
    brush = render(svg)
    if not np.array_equal(np.uint8(np.rint(brush[y:b, x:r, :3][use] * 255)), selection.rgb[use]):
        raise RuntimeError("SVG field and target colours differ")
    return (
        svg,
        brush[..., :3],
        chosen.astype(np.float32) * brush[..., 3],
        dict(selection.info, part_id=selection.part_id),
    )
