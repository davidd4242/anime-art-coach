"""Resolve neighbouring hair tracks into surface relations before looking for colour faults.

A shared region name is insufficient. The tests here use subject coverage,
stroke direction, outlines and relative depth. They intentionally do not
inspect the colour of the proposed stain.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import ImageDraw

COLOURS = {
    "continuous": "#117b70",
    "occluded": "#bb3f3b",
    "crossing": "#9a4890",
    "divider": "#4f6993",
    "uncertain": "#8d867a",
}


def _tangents(row, x, y):
    path = np.float64(row["axis"])
    primary = 0 if row["scan_axis"] == "x" else 1
    points = path[:, primary]
    v = np.gradient(path, axis=0)
    v /= np.maximum(0.001, np.linalg.norm(v, axis=1, keepdims=True))
    return np.stack([np.interp((x, y)[primary], points, d) for d in v.T], axis=1)


def _contacts(locks):
    h, w = locks.shape
    samples = []
    for dy, dx in ((0, 1), (1, 0)):
        a = locks[: h - dy, : w - dx]
        b = locks[dy:, dx:]
        y, x = np.where((a != b) & (a > 0) & (b > 0))
        i, j = a[y, x].astype(int), b[y, x].astype(int)
        orientation = np.sign(j - i)
        samples.append(
            np.column_stack((np.minimum(i, j), np.maximum(i, j), x, y, dx * orientation, dy * orientation))
        )
    edges = np.vstack(samples)
    if not len(edges):
        return
    edges = edges[np.argsort(65536 * edges[:, 0] + edges[:, 1])]
    split = 1 + np.flatnonzero(np.any(np.diff(edges[:, :2], axis=0) != 0, axis=1))
    yield from np.split(edges, split)


def _depth(locks, z, x, y, dx, dy, k, reach):
    # Walk inward in this track only. Never measure depth on the background.
    h, w = locks.shape
    sample = z[y, x].copy()
    support = np.ones(x.shape, bool)
    for step in range(1, reach + 1):
        px, py = (x + step * dx).clip(0, w - 1), (y + step * dy).clip(0, h - 1)
        support &= locks[py, px] == k
        sample[support] = z[py[support], px[support]]
    return sample, support


def boundaries(locks, tracks, depth, ink, grid):
    """Classify contacts, preserving unknown order unless both banks support it."""
    rows = {r["id"]: r for r in tracks}
    results = []
    guard = np.zeros(locks.shape, np.uint8)
    reach = max(2, round(min(locks.shape) * 0.0024))
    for edges in _contacts(locks):
        i, j = map(int, edges[0, :2])
        a, b = rows[i], rows[j]
        x, y, dx, dy = edges[:, 2:].T
        # x,y is the smaller image coordinate, not necessarily the smaller ID.
        ax, ay = x + (dx < 0), y + (dy < 0)
        bx, by = x + (dx > 0), y + (dy > 0)
        za, va = _depth(locks, depth, ax, ay, -dx, -dy, i, reach)
        zb, vb = _depth(locks, depth, bx, by, dx, dy, j, reach)
        good = va & vb
        difference = (za - zb)[good]
        delta = float(np.median(difference)) if len(difference) else 0.0
        jump = float(np.median(abs(difference))) if len(difference) else 1.0
        consistent = float(np.mean(np.sign(delta) * difference > 0.027)) if len(difference) else 0.0
        line = np.maximum(ink[ay, ax], ink[by, bx])
        outlined = float(np.mean(line > 0.09))
        agreement = abs(np.sum(_tangents(a, x, y) * _tangents(b, x, y), axis=1))
        tangent = float(np.median(agreement))
        front = back = None
        # At a coarse scale a short transverse ink stroke can cover a
        # sizeable fraction of the contact. Check its extent along the
        # seam. Do not promote a broken line spread along the whole seam.
        local_ink = False
        if reach <= 3 and 0.18 <= outlined < 0.30 and jump < 0.012 and tangent > 0.98 and good.mean() >= 0.70:
            along = x if np.ptp(x) > np.ptp(y) else y
            span = np.ptp(along)
            local_ink = bool(
                span >= 16 * reach
                and np.ptp(along[line > 0.09]) < 0.25 * span
                and (line > 0.23).mean() < 0.16
            )
        if len(difference) >= max(4, 0.22 * len(edges)) and abs(delta) > 0.052 and consistent >= 0.78:
            status = "occluded"
            front, back = (i, j) if delta > 0 else (j, i)
        elif a["part_id"] != b["part_id"] or a.get("interlaced") or b.get("interlaced") or tangent < 0.72:
            status = "crossing"
        elif outlined > 0.30:
            status = "divider"
        elif (
            len(edges) >= max(9, 3 * reach)
            and good.mean() >= 0.37
            and tangent >= 0.91
            and np.percentile(agreement, 20) > 0.77
            and jump < 0.022
            and (outlined < 0.18 or local_ink)
        ):
            status = "continuous"
        else:
            status = "uncertain"
        if status != "continuous":
            guard[ay, ax] = 1
            guard[by, bx] = 1
        elif local_ink:
            marked = line > 0.09
            guard[ay[marked], ax[marked]] = 1
            guard[by[marked], bx[marked]] = 1
        mean = np.array([x.mean(), y.mean()])
        k = np.argmin((x - mean[0]) ** 2 + (y - mean[1]) ** 2)
        results.append(
            {
                "tracks": [i, j],
                "order": status,
                "front": front,
                "back": back,
                "samples": len(edges),
                "valid_depth_samples": int(good.sum()),
                "median_depth_gap": round(jump, 5) if len(difference) else None,
                "tangent_agreement": round(tangent, 4),
                "ink_fraction": round(outlined, 4),
                "local_ink_guard": local_ink and status == "continuous",
                "grid": grid.locate(int(x[k]), int(y[k])),
                "box": [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1],
            }
        )
    return results, cv2.dilate(guard, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)) > 0


def preview(plate, locks, relations):
    key = {tuple(p["tracks"]): p["order"] for p in relations}
    out = plate.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    r = max(1, min(locks.shape) // 950)
    for contact in _contacts(locks):
        typ = key[tuple(contact[0, :2])]
        for x, y in contact[:, 2:4]:
            draw.ellipse((int(x - r), int(y - r), int(x + r), int(y + r)), fill=COLOURS[typ])
    return out


def _runs(mask, ids):
    """Follow one connected slice. Stop at a split, merge, hole or sudden width change."""
    active = []
    minimum = max(7, round(min(ids.shape) * 0.009))
    maximum = max(minimum, round(min(ids.shape) * 0.125))
    for y, scan in enumerate(mask):
        spans = np.flatnonzero(np.diff(np.pad(scan.astype(np.int8), 1))).reshape(-1, 2)
        next_rows = []
        used = set()
        for start, stop in spans:
            width = stop - start
            if width < minimum or width > maximum:
                continue
            k = int(ids[y, (start + stop) // 2])
            available = []
            for i, (part, history) in enumerate(active):
                left, right, _ = history[-1]
                overlap = min(stop, right) - max(start, left)
                if overlap < 0.72 * max(width, right - left) or k != part:
                    continue
                if sum(min(right, b) - max(left, a) > max(1, 0.05 * width) for a, b in spans) != 1:
                    continue
                available.append(i)
            if len(available) == 1 and available[0] not in used:
                i = available[0]
                path = active[i][1]
                used.add(i)
            else:
                path = []
            path.append((int(start), int(stop), y))
            next_rows.append((k, path))
        for i, t in enumerate(active):
            if i not in used and len(t[1]) >= minimum * 2:
                yield t
        active = next_rows
    for t in active:
        if len(t[1]) >= minimum * 2:
            yield t


def panels(ids, names, locks, relations, ink, depth, opaque):
    """Form long, narrow, co-flowing hair surfaces with separate geometry-only tests."""
    hair = np.isin(ids, [k for k, v in names.items() if v == "hair"]) & opaque
    links = {tuple(r["tracks"]): r["order"] for r in relations}
    for part, rows in _runs(hair, ids):
        left, right, ys = np.asarray(rows).T
        scale = float(np.median(right - left))
        if len(rows) < 2.15 * scale:
            continue
        t = np.linspace(0.09, 0.91, 25)
        xs = np.rint(left[:, None] + (right - left - 1)[:, None] * t).astype(int)
        region = (ys[:, None], xs)
        z = depth[region]
        pen = ink[region]
        band = locks[region]
        # A dark stroke crossing most of the width, lost coverage, rapid
        # separation of the banks or a change of part splits this surface.
        bad = (
            (np.ptp(z[:, 3:-3], axis=1) > 0.062)
            | (np.mean(pen[:, 4:-4] > 0.14, axis=1) > 0.23)
            | (np.mean(ids[region] == part, axis=1) < 0.97)
            | (np.mean(band > 0, axis=1) < 0.47)
        )
        step = np.r_[False, np.abs(np.diff(np.median(z, axis=1))) > 0.023]
        ok = ~(bad | step)
        for a, b in np.flatnonzero(np.diff(np.pad(np.int8(ok), 1))).reshape(-1, 2):
            if b - a < max(18, 2.10 * scale):
                continue
            seg = band[a:b]
            numbers = np.unique(seg)
            contacts = [
                (i, j)
                for (i, j), kind in links.items()
                if i in numbers and j in numbers and kind == "continuous"
            ]
            if not contacts:
                continue
            yield part, np.asarray(rows[a:b]), seg, contacts
