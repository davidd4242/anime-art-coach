"""One pixel-centre mapping for a native point, viewer circle or registered crop."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import colourspace, frame_match
from .observe import digest
from .reading_review import _project


def prepare(
    view,
    *,
    shot=None,
    marked=False,
    window=None,
    circle=None,
    ellipse=None,
    viewport=None,
    screen_size=None,
    point=None,
    grid=None,
):
    """All hints intersect. A mismatched hint cannot expand the candidate area."""
    if not shot and (marked or window):
        raise ValueError("A marked view or screenshot window needs --shot")
    if (circle and ellipse) or (marked and (circle or ellipse)):
        raise ValueError("Supply exactly one circle, ellipse or hand-marked view")
    if (viewport or screen_size) and (not (viewport and screen_size and (ellipse or circle)) or shot):
        raise ValueError("Use --viewport and --screen-size together with one viewer circle")
    w, h = view.size
    box = [0, 0, w, h]
    geometry = None
    state = "matched"
    loop = None
    display = [w, h]
    offset = [0, 0]
    if shot:
        path = Path(shot)
        stamp = digest(path)
        image = colourspace.load(path).rgba
        if image.dtype != np.uint8:
            image = np.uint8((image.astype("u4") + 128) // 257)
        state, geometry, loop = frame_match.locate(view.raw, image, marked=marked, window=window)
        if digest(path) != stamp:
            raise ValueError("Screenshot changed during registration")
        geometry.update(source_sha256=stamp, marked=bool(marked), state=state)
        if state != "matched":
            return state, geometry, None
        box = geometry["matches"][0]["box"]
        x, y, u, v = geometry["window"]
        display = [u - x, v - y]
        offset = [x, y]
    elif viewport:
        box = list(viewport)
        display = list(screen_size)
        if not (
            len(box) == 4
            and len(display) == 2
            and all(type(i) is int for i in box + display)
            and 0 <= box[0] < box[2] <= w
            and 0 <= box[1] < box[3] <= h
            and min(display) > 0
        ):
            raise ValueError("Invalid viewport")
    l, t, r, b = box
    scope = np.zeros((h, w), bool)
    if loop is not None:
        scope[t:b, l:r] = _project(loop["mask"], (b - t, r - l))
    elif circle or ellipse:
        cx, cy, rx, ry = ellipse or (*circle, circle[-1])
        cx -= offset[0]
        cy -= offset[1]
        dx, dy = display
        if not (
            all(math.isfinite(v) for v in [cx, cy, rx, ry])
            and 0 <= cx < dx
            and 0 <= cy < dy
            and 0 < rx <= dx
            and 0 < ry <= dy
        ):
            raise ValueError("Invalid circle coordinates for this view")
        # View coordinates are pixel indices. The bounds of the source
        # viewport are half open and remain a hard clipping boundary.
        xs = ((np.arange(r - l) + 0.5) * dx / (r - l) - 0.5 - cx) / rx
        ys = ((np.arange(b - t) + 0.5) * dy / (b - t) - 0.5 - cy) / ry
        for i in range(0, b - t, 160):
            scope[t + i : t + min(i + 160, b - t), l:r] = ys[i : i + 160, None] ** 2 + xs**2 <= 1
    else:
        scope[t:b, l:r] = True
    if grid:
        x, y, u, v = view.grid.box(grid)
        scope[:y] = False
        scope[v:] = False
        scope[:, :x] = False
        scope[:, u:] = False
    if point is not None:
        if len(point) != 2 or not all(type(i) is int for i in point):
            raise ValueError("Supply a single native point")
        x, y = point
        view.grid.locate(x, y)
        if not scope[y, x]:
            return "conflicting_hints", geometry, None
    if not scope.any():
        return "conflicting_hints", geometry, None
    return state, geometry, scope
