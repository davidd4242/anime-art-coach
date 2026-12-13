"""Recover a clipped pale-to-colour ramp on a geometrically continuous hair ribbon.

The caller resolves the order and orientation of touching tracks first.
No colour is transferred between surfaces of uncertain order.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import flow_spline
import numpy as np
from colorfix import from_lab
from hair_surface import panels
from scipy.ndimage import gaussian_filter1d
from svg_curves import coverage, ribbon_edges, ribbon_path
from svg_repair import Skip, color, document, render


def _ease(values):
    t = np.clip(values, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _median(values):
    return np.median(values, axis=0)


def _sample_panel(rows, lab):
    l, r, y = rows.T
    x = np.rint(l[:, None] + (r - l - 1)[:, None] * np.linspace(0.095, 0.905, 45)).astype(int)
    return lab[y[:, None], x]


def _cut(rows, values):
    """A short highlight on uniformly dyed hair must not count as a clipped ramp."""
    width = rows[:, 1] - rows[:, 0]
    scale = int(np.median(width))
    if len(rows) < max(33, 2.2 * scale):
        return None
    intensity = values[..., 0]
    chroma = np.hypot(values[..., 1], values[..., 2])
    white = (intensity > 88) & (chroma < 13)
    coloured = (intensity > 41) & (chroma > 23)
    step = max(2, round(0.067 * scale))
    jump = white[:-step] & (chroma[step:] - chroma[:-step] > 14)
    jump &= (intensity[:-step] - intensity[step:] > 7) & coloured[step:]
    group = []
    for k in np.flatnonzero(jump.any(1)):
        w = int(width[k])
        if k < 1.35 * w or len(rows) - k < 0.68 * w:
            continue
        near = slice(k - round(0.24 * w), k + 1)
        before = slice(max(0, k - round(1.79 * w)), k - round(0.69 * w))
        after = slice(k + round(0.11 * w), k + round(0.67 * w))
        lit = float(white[before].mean())
        if (
            lit < 0.25
            or coloured[after].mean() < 0.73
            or white[near].mean() > 0.36
            or lit - white[near].mean() < 0.17
            or white[after].mean() > 0.07
        ):
            continue
        # A donor is useful only if the downstream colour has a coherent hue.
        hues = values[after][coloured[after]][:, 1:]
        direction = hues / np.linalg.norm(hues, axis=1, keepdims=True)
        if np.linalg.norm(np.mean(direction, axis=0)) < 0.92:
            continue
        group.append(k)
    if not group:
        return None
    # The discontinuity must persist over multiple sections. Ignore isolated
    # specular flecks and the real highlight farther down the coloured tail.
    clusters = np.split(group, 1 + np.flatnonzero(np.diff(group) > 0.50 * scale))
    candidates = []
    for g in clusters:
        k = int(g[-1])
        # On a narrow lock, only the last few slices have fully left the
        # pale side. Measure the extent of the whole break behind those tips.
        support = np.flatnonzero(jump[max(0, k - round(1.1 * width[k])) : k + 1].any(1))
        if len(g) >= 2 and len(support) >= max(3, 0.11 * width[k]) and np.ptp(support) > 0.32 * width[k]:
            candidates.append(g)
    if not candidates:
        return None
    cluster = max(candidates, key=len)
    return int(cluster[-1]), len(cluster)


@dataclass
class Ramp:
    part_id: int
    box: tuple
    address: str
    opacity: np.ndarray
    rows: np.ndarray
    tones: np.ndarray
    data: dict

    def mask(self):
        return self.opacity > 0

    def job(self):
        return "gradient", self.box, self, self.address

    def svg(self, shape, origin, *, choices=None):
        """Overlapping vector strips avoid hairline gaps in separately rendered cells."""
        left, right, y = self.rows.T
        y = y - origin[1] + 0.5
        left = left - origin[0]
        right = right - origin[0]
        inner, outer = flow_spline.ribbon(left, right, y, choices=choices) or ribbon_edges(left, right, y)
        rows = np.unique(np.linspace(0, len(y) - 1, min(len(y), 25)).round().astype(int))
        width = self.tones.shape[1]
        palette = np.uint8(np.rint(255 * self.tones[rows]))
        # Each internal strip reaches past the same outer edge. Clip the
        # group once to the measured rails, so dozens of translucent edges
        # cannot accumulate into a jagged opaque staircase. Permission to
        # paint still comes exclusively from the per-pixel opacity mask.
        defs = [f'<clipPath id="ribbon"><path d="{ribbon_path(inner, outer)}"/></clipPath>']
        strokes = []
        bleed = np.array([1.5, 0.0])
        # The shared clipping curve owns the outer edge. Do not encode
        # it again for every colour strip outside the visible ribbon.
        backing = np.stack([np.full(4, np.max(outer[:, :, 0]) + bleed[0]), np.linspace(y[0], y[-1], 4)], 1)[
            None, ...
        ]
        for i in range(width):
            if i and np.array_equal(palette[:, i], palette[:, i - 1]):
                continue
            rail = inner + (outer - inner) * (i / width) if i else inner - bleed
            path = ribbon_path(rail, backing)
            stops = "".join(
                f'<stop offset="{(y[v] - y[0]) / (y[-1] - y[0]):.6f}" stop-color="#{r:02x}{g:02x}{b:02x}"/>'
                for v, (r, g, b) in zip(rows, palette[:, i])
            )
            defs.append(
                f'<linearGradient id="p{i}" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="{y[0]}" y2="{y[-1]}">{stops}</linearGradient>'
            )
            strokes.append(f'<path d="{path}" fill="url(#p{i})"/>')
        return document(
            shape,
            "<defs>" + "".join(defs) + '</defs><g clip-path="url(#ribbon)">' + "".join(strokes) + "</g>",
        )


def _matches_ramp(pale, dyed, centre):
    """A pale-to-dye interpolation should bracket the affected midtones."""
    direction = dyed[1:] - pale[1:]
    extent = np.linalg.norm(direction)
    if extent < 1:
        return False
    # A darker, more saturated strip beyond the sampled dye is often a
    # shadow beneath a crossing. Sampling a pale neighbour on a coarse
    # grid would brighten that strip and erase its existing depth.
    beyond = (centre[1:] - dyed[1:]) @ (direction / extent)
    return not (beyond > max(4, 0.15 * extent) and centre[0] < dyed[0] - 3)


def _ramp(rows, values, seg, links, index, part, ids, lab, ink, permit, grid, locks):
    end, support = index
    width = rows[end, 1] - rows[end, 0]
    window = slice(max(0, end - round(2.75 * width)), min(len(rows), end + round(0.85 * width) + 1))
    segment = rows[window]
    assert len(segment) > 1
    sign = np.sign(segment[-1, 2] - segment[0, 2])
    ref = values[window]
    center = rows[end, 2]
    height = (segment[:, 2] - center) * sign / width
    light = height < -1.5
    red = height > 0.36
    if light.sum() < 4 or red.sum() < 4:
        return None
    chroma = np.hypot(ref[..., 1], ref[..., 2])
    under = ref[light][(chroma[light] < 12) & (ref[light, ..., 0] > 89)]
    base = ref[red][chroma[red] > 22]
    if len(under) < 0.21 * ref[light].shape[0] * ref.shape[1] or len(base) < 24:
        return None
    # Determine the bright side, opposite face and the colour mass separately.
    pale = _median(under)
    mids = np.percentile(base[:, 0], [43, 86])
    dyed = _median(base[(base[:, 0] >= mids[0]) & (base[:, 0] <= mids[1])])
    left_colour = _median(ref[light, :10].reshape(-1, 3))
    right_colour = _median(ref[light, -10:].reshape(-1, 3))
    reverse = left_colour[0] > right_colour[0]
    lit_side = right_colour if reverse else left_colour
    far_side = ref[red, :9] if reverse else ref[red, -9:]
    shade = _median(far_side.reshape(-1, 3))
    # Require an observed flow link on the *affected* span, not on some
    # unrelated section of a large connected hair component.
    contacts = seg[window]
    connected = []
    for a, b in links:
        shared = np.any(contacts == a, axis=1) & np.any(contacts == b, axis=1)
        if np.sum(shared & (height >= -1.8) & (height < 0.08)) >= max(4, 0.22 * width):
            connected.append((a, b))
    if not connected:
        return None
    family = set(max(connected, key=lambda e: int(np.sum(np.isin(contacts, e)))))
    for _ in range(len(connected)):
        for pair in connected:
            if family.intersection(pair):
                family.update(pair)
    # The fade can run into an additional track near the coloured end.
    # Admit it only if a measured continuous edge links it to this family.
    adjacent = [
        pair
        for pair in links
        if np.sum(np.any(contacts == pair[0], axis=1) & np.any(contacts == pair[1], axis=1))
        >= max(4, 0.12 * width)
    ]
    for pair in adjacent:
        if pair not in connected and family.intersection(pair):
            connected.append(pair)
            family.update(pair)
    local = (height > -0.88) & (height < 0.02)
    if np.mean(np.isin(contacts[local, 4:-4], list(family))) < 0.7:
        return None
    l, r, y = segment.T
    radius = max(0.9, 0.035 * width)
    lhs = gaussian_filter1d(l.astype(float), radius)
    rhs = gaussian_filter1d(r.astype(float), radius)
    lo, hi = int(l.min()), int(r.max())
    # Parametrise the gradient by distance travelled along the ribbon.
    arc = np.r_[0.0, np.cumsum(np.hypot(1.0, np.diff((lhs + rhs) * 0.5)))]
    arc = (arc - arc[np.argmin(abs(height))]) / np.median(np.diff(arc)) / width
    t = _ease((arc + 2.01) / 2.27)
    size = int(np.clip(round(width * 0.86), 20, 96))
    u = (np.arange(size) + 0.5) / size
    if reverse:
        u = 1 - u
    tones = pale[None, None, :] + (dyed - pale)[None, None, :] * t[:, None, None]
    front = (1.0 - _ease((u - 0.04) / 0.56))[None, :] * (1.0 - t[:, None]) ** 0.83
    back = _ease((u - 0.63) / 0.22)[None, :] * (0.19 + 0.81 * _ease((arc[:, None] + 1.21) / 0.98))
    tones = tones + front[..., None] * np.clip(lit_side - pale, -16.0, 16.0)
    tones += back[..., None] * np.clip(shade - dyed, -10, 10)
    tones = from_lab(tones)
    q = (np.arange(lo, hi)[None, :] + 0.5 - lhs[:, None]) / (rhs - lhs)[:, None]
    if reverse:
        q = 1.0 - q
    sl = np.s_[int(y.min()) : int(y.max()) + 1, lo:hi]
    weight = _ease((q - 0.02) / 0.145) * _ease((0.965 - q) / 0.155)
    fade = _ease((arc - arc[0]) / 0.78) * _ease((0.62 - arc) / 0.46)
    weight *= fade[:, None]
    # Partial coverage near the shadow plane preserves the existing edge.
    weight *= 1.0 - 0.29 * _ease((q - 0.65) / 0.21)
    shape = np.column_stack([lhs, rhs, y])
    if sign < 0:
        weight = weight[::-1]
        shape = shape[::-1]
        tones = tones[::-1]
    # Only grow into an unnumbered sliver by a bounded contiguous walk.
    # A third lock, a real outline or a depth break is an absolute stop.
    valid = permit[sl] & (ink[sl] < 0.08) & (ids[sl] == part)
    known = valid & np.isin(locks[sl], list(family))
    reached = known.copy()
    gap = valid & (locks[sl] == 0)
    reach = max(2, round(0.22 * width))
    for _ in range(reach):
        grown = reached | ((cv2.dilate(np.uint8(reached), np.ones((3, 3), np.uint8)) != 0) & gap)
        if np.array_equal(grown, reached):
            break
        reached = grown
    weight *= reached
    weight[weight < 0.005] = 0
    if np.sum(weight > 0.3) < width**2 * 0.18:
        return None
    row, col = np.where(weight > 0)
    k = int(np.argmin((row - row.mean()) ** 2 + (col - col.mean()) ** 2))
    anchor = grid.locate(int(lo + col[k]), int(y.min() + row[k]))
    core = lab[sl][weight > 0.5]
    if not len(core):
        return None
    centre = _median(core)
    if not _matches_ramp(pale, dyed, centre):
        return None
    return Ramp(
        int(part),
        (lo, int(y.min()), hi, int(y.max() + 1)),
        anchor,
        np.float32(weight),
        shape,
        tones,
        {
            "material": "hair",
            "surface_tracks": sorted(map(int, family)),
            "max_gap_steps": reach,
            "unlabelled_support": int(np.sum((weight > 0) & gap)),
            "flow_links": [list(map(int, pair)) for pair in connected if set(pair) <= family],
            "pale_rgb": color(from_lab(pale[None, None])[0, 0]),
            "colour_rgb": color(from_lab(dyed[None, None])[0, 0]),
            "tip_y": int(center),
            "break_sections": support,
            "source_lab": np.round(centre.astype(float), 2).tolist(),
            "reference_lab": np.round(dyed.astype(float), 2).tolist(),
            "purpose": "smooth the internal boundary of a continuous two-tone lock",
        },
    )


def find(ids, names, locks, relations, lab, ink, depth, opaque, permit, grid):
    result = []
    for part, rows, seg, links in panels(ids, names, locks, relations, ink, depth, opaque):
        values = _sample_panel(rows, lab)
        for d in (1, -1):
            index = _cut(rows[::d], values[::d])
            if index:
                brush = _ramp(
                    rows[::d], values[::d], seg[::d], links, index, part, ids, lab, ink, permit, grid, locks
                )
                if brush:
                    result.append(brush)
                    break
    return result


def paint(patch, selection, origin, local_box):
    x, y, r, b = local_box
    mask = np.zeros_like(patch.ink)
    mask[y:b, x:r] = selection.opacity
    mask *= (patch.parts == selection.part_id) & patch.allowed & patch.target & (patch.ink < 0.08)
    if np.sum(mask > 0.10) < 10:
        raise Skip("unconfirmed hair ramp")
    choices = []
    svg = selection.svg(mask.shape, origin, choices=choices)
    vector = render(svg)
    return (
        svg,
        vector[..., :3],
        coverage(patch.rgb, vector, mask),
        dict(selection.data, part_id=selection.part_id, curve_choices=choices),
    )
