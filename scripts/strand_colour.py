"""Trace trustworthy donors along one *visible* hair segment in source coordinates."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def along_segment(row, xy, locks, clean, lab, depth, distance, edge=False):
    """Search both ways along the traced curve, carrying the transverse offset.

    Stop at the first break. Checking just the far endpoint could jump an
    occluder, an unlabelled sliver, or the edge of a coloured stripe.
    """
    axis = np.asarray(row["axis"], float)
    main = int(np.ptp(axis[:, 1]) >= np.ptp(axis[:, 0]))
    other = 1 - main
    if not np.all(np.diff(axis[:, main]) > 0):
        return []
    position = axis[:, main]
    center = gaussian_filter1d(axis[:, other], 0.94, mode="nearest")
    along = xy[:, main]
    start = np.interp(along, position, center)
    h, w = locks.shape
    # A depth edge is smoothed across several native pixels. When the
    # defect is an edge fringe, start the longitudinal test on a parallel,
    # interior rail. Check *every* intervening sample against the same lock.
    if edge:
        cross = xy[:, other]
        dest = np.rint(
            cross + np.clip(start - cross, -0.22 * row["median_width"], 0.22 * row["median_width"])
        ).astype(int)
        moved = cross.copy()
        active = np.ones(len(xy), bool)
        for d in range(1, int(np.max(np.abs(dest - cross), initial=0)) + 1):
            trial = cross + np.sign(dest - cross) * d
            px, py = (trial, along) if main else (along, trial)
            active &= d <= abs(dest - cross)
            active &= locks[py.clip(0, h - 1), px.clip(0, w - 1)] == row["id"]
            moved[active] = trial[active]
        xy = xy.copy()
        xy[:, other] = moved
    z0 = depth[xy[:, 1], xy[:, 0]]
    out = []
    for sign in (-1, 1):
        live = np.ones(len(xy), bool)
        values = []
        previous = z0
        for step in range(1, distance + 1):
            p = along + step * sign
            # At a garment contact the sampled pixel is on the outer rail.
            # Ease the trace toward the centre without leaving this label.
            fraction = 1.0 - 0.58 * step / distance if edge else 1.0
            cross = np.rint(np.interp(p, position, center) + fraction * (xy[:, other] - start)).astype(int)
            x, y = (cross, p) if main else (p, cross)
            live &= (x >= 0) & (x < w) & (y >= 0) & (y < h) & (p >= position[0]) & (p <= position[-1])
            x = x.clip(0, w - 1)
            y = y.clip(0, h - 1)
            live &= (locks[y, x] == row["id"]) & (abs(depth[y, x] - previous) < 0.045)
            if not edge:
                live &= abs(depth[y, x] - z0) < 0.10
            previous = depth[y, x]
            if not live.any():
                break
            if step < max(3, distance // 6) or step % max(1, distance // 18):
                continue
            ok = live & clean[y, x]
            if ok.any():
                values.append(np.column_stack([x[ok], y[ok]]))
        if values:
            coords = np.unique(np.vstack(values), axis=0)
            out.append((sign, coords, lab[coords[:, 1], coords[:, 0]]))
    return out


def sample(row, xy, locks, clean, lab, depth, short, purpose):
    """Choose an observed colour. Do not import a tint from a neighbouring lock."""
    width = row["median_width"]
    radius = max(8, round(min(0.04 * short, max(width * 1.35, 0.015 * short))))
    # At most 160 traces per patch, regardless of resolution.
    xy = xy[:: max(1, int(np.ceil(len(xy) / 160)))]
    pairs = along_segment(row, xy, locks, clean, lab, depth, radius, purpose in ("spill", "contact"))
    if not pairs:
        return None
    refs = []
    position = []
    center = np.median(lab[xy[:, 1], xy[:, 0]], axis=0)
    for sign, locations, values in pairs:
        chroma = np.hypot(values[:, 1], values[:, 2])
        if purpose == "spill":
            ok = (chroma < np.minimum(20, np.hypot(center[1], center[2]) * 0.83)) & (values[:, 0] > 65)
        elif purpose == "contact":
            ok = (chroma < 16) & (values[:, 0] > center[0] + 1.8) & (values[:, 0] < center[0] + 14.0)
        elif purpose == "spot":
            ok = (values[:, 0] < center[0] - 5) & (values[:, 0] > center[0] - 35) & (chroma < 24)
        else:
            ok = (np.linalg.norm(values - center, axis=1) < 26) & (
                np.abs(chroma - np.hypot(center[1], center[2])) < 21
            )
        if ok.sum() < 4:
            continue
        value = values[ok]
        reference = np.median(value, axis=0)
        index = np.argmin(np.linalg.norm(value - reference, axis=1))
        refs.append(reference)
        position.append(
            {
                "direction": sign,
                "xy": locations[ok][index].tolist(),
                "samples": int(ok.sum()),
                "median_lab": np.round(reference.astype(float), 2).tolist(),
            }
        )
    if not refs:
        return None
    if len(refs) == 2 and np.linalg.norm(refs[0] - refs[1]) > (26 if purpose == "transition" else 23):
        return None
    tangent = np.subtract(row["axis"][-1], row["axis"][0]).astype(float)
    tangent /= max(1, np.linalg.norm(tangent))
    return np.mean(refs, axis=0), {
        "lock": row["id"],
        "donors": position,
        "direction_xy": np.round(tangent, 3).tolist(),
    }
