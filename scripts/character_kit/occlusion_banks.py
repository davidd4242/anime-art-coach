"""Read each physical seam on the unscaled image, without copying a global order.

The class parser works on a reduced grid. A downsampled edge can jump over
a ribbon or miss a cuff. Use the smaller grid only for semantic context.
All witnesses here carry two adjacent indices in the original image.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from . import (
    contact_scan,
    junction_trace,
    occlusion_cues,
    occlusion_pigment,
    occlusion_shadow,
)
from . import reading_paint as paint


@dataclass(frozen=True)
class Window:
    pair: tuple[int, int]
    edges: np.ndarray  # N x 4, ax ay bx by, sorted by the two ids
    row: dict | None

    @property
    def centres(self):
        return (self.edges[:, :2] + self.edges[:, 2:]) * 0.5


def collect(owners, alpha):
    """Index real opaque four-neighbour pairs once, also for fragment checks."""
    keys, ax, ay, bx, by = contact_scan._collect_edges(owners)
    if not keys.size:
        return {}
    mask = (alpha[ay, ax] >= 230) & (alpha[by, bx] >= 230)
    keys = keys[mask]
    if not keys.size:
        return {}
    edges = np.column_stack((ax[mask], ay[mask], bx[mask], by[mask]))
    cuts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    return {divmod(int(keys[start]), 65536): edges[start:end] for start, end in itertools.pairwise(cuts)}


def _runs(edges, width, minimum):
    # Narrow contacts are not discarded just because a tile splits their
    # centre. Split into connected runs first, then take local windows.
    for ii in contact_scan._split_components(*edges.T, width):
        if len(ii) >= minimum:
            yield ii


def windows(pair, edges, rows, width, pen, radius):
    """Bound each decision to one component and to a radius around its banks.

    Each saved witness belongs to at most one run, even on a braided edge.
    Extra anchors cover only previously unrepresented parts of long seams.
    """
    minimum = max(5, round(1.8 * pen))
    if len(edges) < minimum:
        return
    mid = (edges[:, :2] + edges[:, 2:]) * 0.5
    anchors = {}
    for r in rows:
        p = np.mean(r["banks"], axis=0)
        distance = np.hypot(*(mid - p).T)
        idx = int(distance.argmin())
        if distance[idx] <= max(1, 0.75 * pen):
            anchors.setdefault(idx, []).append(r)
    for ii in _runs(edges, width, minimum):
        xy = mid[ii]
        available = np.ones(len(ii), bool)
        for j in ii:
            if j not in anchors:
                continue
            dist = np.hypot(*(xy - mid[j]).T)
            available[dist <= radius] = False
            part = ii[dist <= radius]
            for sub in _runs(edges[part], width, minimum):
                if (part[sub] == j).any():
                    for row in anchors[j]:
                        yield Window(pair, edges[part[sub]], row)
                    break
        # Select the observed edge nearest each cluster centre. Recheck
        # connectivity locally so a U-turn does not blend separate strands.
        while int(available.sum()) >= minimum:
            centre = xy[available].mean(axis=0)
            k = int(np.argmin(np.where(available, np.hypot(*(xy - centre).T), np.inf)))
            distances = np.hypot(*(xy - xy[k]).T)
            near = distances <= radius
            part = ii[near]
            available[near] = False
            for sub in _runs(edges[part], width, minimum):
                if (part[sub] == ii[k]).any():
                    yield Window(pair, edges[part[sub]], None)
                    break


def _ink_ending(ids, ink, row, pen):
    """Use the same junction at two scales. Count it as one optical source."""
    if ink.sum() < 18:
        return None
    first = junction_trace.trace(ids, ink, row, max(1.0, pen))
    if first["front"] is None:
        return None
    other = junction_trace.trace(ids, ink, row, max(1.5, 1.5 * pen))
    if (
        other["front"] != first["front"]
        or np.linalg.norm(np.subtract(first["point"], other["point"])) > 2 * pen
    ):
        return None
    return {
        "front": int(first["front"]),
        "scales": 2,
        "confidence": min(first["confidence"], other["confidence"]),
        "support": int(min(first["samples"])),
        "reason": first["reason"],
    }


def _combine(*signals):
    for veto in (
        "competing_scales",
        "competing_evidence",
        "x_crossing",
        "tapered_stroke",
        "broken_termination",
        "third_object_front",
        "symmetric_y",
    ):
        if any(v and v.get("reason") == veto for v in signals):
            return {"front": None, "confidence": 0.0, "support": 0, "scales": 0, "reason": veto}
    valid = [v for v in signals if v and v.get("front") is not None and v.get("scales", 0) >= 2]
    if not valid:
        return None
    if len({v["front"] for v in valid}) > 1:
        return {"front": None, "confidence": 0.0, "support": 0, "scales": 0, "reason": "optical_disagreement"}
    return max(valid, key=lambda v: v["confidence"])


def obstructed(ids, parts, banks, pen):
    """Check the actual anchor, not every fork at either end of the arc."""
    x, y = np.mean(banks, axis=0)
    reach = max(2.0, 1.75 * pen)
    l, t = max(0, int(x - reach)), max(0, int(y - reach))
    win = ids[t : int(y + reach) + 1, l : int(x + reach) + 1]
    yy, xx = np.ogrid[: win.shape[0], : win.shape[1]]
    inside = (xx + l - x) ** 2 + (yy + t - y) ** 2 <= reach**2
    other = inside & (win != parts[0]) & (win != parts[1])
    return bool(other.sum() >= max(2, 0.1 * inside.sum()))


def inspect(view, owners, window):
    """A full resolution colour/depth measurement and a separate optical cue."""
    pts = window.edges
    a, b = window.pair
    span = float(view.width)
    pad = max(16, int(np.ceil(15 * span)))
    xy = pts.reshape(-1, 2)
    l, t = np.maximum(0, xy.min(axis=0) - pad)
    r, bot = np.minimum(owners.shape[::-1], xy.max(axis=0) + pad + 1)
    sl = np.s_[t:bot, l:r]
    data = view.raw[sl]
    ids = np.where(data[..., 3] >= 230, owners[sl], np.uint16(0))
    lab = cv2.cvtColor(data[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    depth = view["inverse_depth"][sl].astype("f") / 65535
    ink = (view["paint"][sl] == paint.LINE) & (ids > 0)
    origin = np.array([l, t, l, t], dtype=np.int32)
    record = contact_scan._measure_component(ids, lab, depth, ink, a, b, *(pts - origin).T, span)
    local = pts - origin
    tint = occlusion_pigment.measure(ids, lab, ink, window.pair, local, span)
    shade = occlusion_shadow.measure(ids, view["paint"][sl], lab, window.pair, local, span)
    local_cue = occlusion_cues.measure(ids, lab, ink, record["parts"], record["banks"], span)
    record["termination"] = local_cue["reason"]
    cue = _combine(tint, local_cue, _ink_ending(ids, ink, record, span))
    # A fork elsewhere only invalidates the T cue. It cannot refute a
    # measured cuff or a surviving contour at another, unobstructed bank.
    record["obstruction"] = record["termination"] in ("x_crossing", "third_object_front") and obstructed(
        ids, window.pair, record["banks"], span
    )
    record["cast"] = shade
    record["banks"] = (np.asarray(record["banks"]) + origin[:2]).tolist()
    record["box"] = (np.asarray(record["box"]) + origin).tolist()
    return record, cue
