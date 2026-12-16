"""Detect a neighbouring pigment that has crossed a long, inked seam.

A complete overpaint can have the same colour on both sides of the line.
It has no isolated colour island. Trace the ink instead and require that the
two surfaces disagree farther away, in the same direction on many sections.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .pigment_scan import bounds, distance, norm


def _crossings(lab, valid, pen):
    """Cross-sections normal to a mostly vertical seam. Both polarities."""
    l = lab[..., 0]
    reach = round(21 * pen)
    stroke = max(3, round(2.8 * pen))
    h, w = l.shape
    if w <= 2 * reach + 2 or h < 30:
        return
    y, x = np.nonzero(valid & (l < 33) & (l <= cv2.erode(l, np.ones((1, 3), "u1"))))
    keep = (x > reach) & (x < w - reach - 1)
    y, x = y[keep], x[keep]
    left, right = lab[y, x - stroke], lab[y, x + stroke]
    peak = lab[y, x, 0]
    ok = (
        (np.minimum(left[:, 0], right[:, 0]) - peak > 16)
        & (norm(left - right) < 8.5)
        & (norm(left[:, 1:]) >= 16)
    )
    ok &= valid[y, x - stroke] & valid[y, x + stroke]
    y, x, paint = y[ok], x[ok], 0.5 * (left[ok] + right[ok])
    for side in (1, -1):
        # Positive side is the donor. The material changes first on the
        # receiver side; reject doubled line work, pipes and narrow inlays.
        steps = np.arange(stroke, reach)
        for start in range(0, len(y), 4096):
            v = slice(start, start + 4096)
            Y, X, colour = y[v], x[v], paint[v]
            a = lab[Y[:, None], X[:, None] + side * steps]
            b = lab[Y[:, None], X[:, None] - side * steps]
            near = norm(a - colour[:, None, :]) < 10
            away = norm(b - colour[:, None, :]) > 22
            w0 = np.argmax(away, axis=1)
            ix = np.arange(len(w0))
            pos = np.minimum(len(steps) - 3, w0 + 2)
            dst = b[ix, pos]
            gap = norm(dst - colour)
            good = (np.mean(near[:, : reach // 2], axis=1) > 0.84) & (w0 > 0) & (w0 <= len(steps) - 5)
            good &= (norm(dst[:, 1:] - colour[:, 1:]) > 16) & (gap > 29)
            good &= (norm(b[ix, pos + 2] - dst) < 9) & (np.min(b[:, :, 0], axis=1) > 2)
            good &= valid[Y, X - side * steps[pos]]
            good &= (
                np.minimum(b[ix, w0, 0], b[ix, np.maximum(0, w0 - 1), 0])
                >= np.minimum(dst[:, 0], colour[:, 0]) - 7
            )
            for j in np.flatnonzero(good):
                yield (int(X[j]), int(Y[j]), side, int(steps[w0[j]]), colour[j], dst[j])


def _runs(points, shape, pen):
    for side in (1, -1):
        rows = [p for p in points if p[2] == side]
        if not rows:
            continue
        xy = np.asarray([p[:2] for p in rows])
        strokes = np.zeros(shape, "u1")
        strokes[xy[:, 1], xy[:, 0]] = 1
        strokes = cv2.dilate(strokes, np.ones((max(5, round(5 * pen)), max(4, round(4 * pen))), "u1"))
        _, labels = cv2.connectedComponents(strokes)
        ids = labels[xy[:, 1], xy[:, 0]]
        for idx in np.flatnonzero(np.bincount(ids) >= max(21, round(19 * pen))):
            seg = [rows[i] for i in np.flatnonzero(ids == idx)]
            colours = np.asarray([p[4] for p in seg])
            opposite = np.asarray([p[5] for p in seg])
            base = np.median(colours, axis=0)
            receiver = np.median(opposite, axis=0)
            same = (norm(colours - base) < 9) & (norm(opposite - receiver) < 10)
            seg = [p for j, p in enumerate(seg) if same[j]]
            if len(seg) < max(18, round(16 * pen)):
                continue
            x, y, width = np.asarray([[p[0], p[1], p[3]] for p in seg]).T
            length = np.ptp(y)
            if length < max(27, 22 * pen) or len(np.unique(y)) < 0.41 * length:
                continue
            if np.ptp(x) > length * 1.2:
                continue
            if np.ptp(np.percentile(width, [5, 95])) < max(3.5, 3.3 * pen):
                continue
            yield seg, base, receiver


def _follow(lab, valid, seg, pen):
    """Continue a partially observed ink ridge past interruptions in the stain."""
    h, w = valid.shape
    y, x = np.array([(a[1], a[0]) for a in seg]).T
    center = np.median(y)
    slope, intercept = np.polyfit(y - center, x, 1)
    if abs(slope) > 1.25 or np.percentile(np.abs(x - intercept - slope * (y - center)), 90) > 2 * pen:
        return
    stops = []
    for step in (-1, 1):
        path = []
        predicted = intercept
        velocity = slope
        missing = 0
        for i in range(int(max(np.ptp(y) * 4.5, 90 * pen))):
            j = round(center) + step * i
            r = round(1.9 * pen)
            m = round(predicted)
            if j < 0 or j >= h or m - r < 0 or m + r >= w:
                break
            u = np.arange(m - r, m + r + 1)
            loss = lab[j, u, 0] + (4.0 / pen) * (u - predicted) ** 2
            k = int(u[np.argmin(loss)])
            if not valid[j, k] or lab[j, k, 0] > 34:
                missing += 1
                if missing > 2:
                    break
            else:
                missing = 0
                path.append((j, k))
                if len(path) > 6:
                    dx = k - path[-7][1]
                    dy = j - path[-7][0]
                    velocity = 0.66 * velocity + 0.34 * np.clip(dx / dy, -1.3, 1.3)
                predicted = 0.4 * predicted + 0.6 * k
            predicted += step * velocity
        stops += path
    if not stops:
        return
    # Keep the observed spine rather than extrapolating a chord through
    # the bend. Interpolate only the short missing stretches.
    v, u = np.unique(stops, axis=0).T
    if np.ptp(v) < 0.8 * np.ptp(y):
        return
    rows = np.arange(v.min(), v.max() + 1)
    return rows, np.rint(np.interp(rows, v, u)).astype(int)


def _strip(lab, valid, seg, src, dst, pen):
    # A change of value along the same hue commonly belongs to a pleat.
    # A real crossing needs distinct pigments, not merely a colour distance.
    hue = np.dot(src[1:], dst[1:]) / max(0.1, norm(src[1:]) * norm(dst[1:]))
    if hue > 0.62 or norm(src[1:] - dst[1:]) < 20:
        return
    extension = _follow(lab, valid, seg, pen)
    if extension is None:
        return
    y, x = extension
    sign = seg[0][2]
    radius = max(12, round(27 * pen))
    d = np.arange(1, radius + 1)
    j = y[:, None]
    i = x[:, None] - sign * d
    live = (i >= 0) & (i < valid.shape[1])
    i = i.clip(0, valid.shape[1] - 1)
    values = lab[j, i]
    delta = src[1:] - dst[1:]
    projection = np.sum((values[..., 1:] - dst[1:]) * delta, axis=-1) / np.sum(delta * delta)
    side = norm(values[..., 1:] - dst[1:] - projection[..., None] * delta)
    # Accept an antialiasing fringe but never cross the traced spine.
    ok = live & valid[j, i] & (projection > 0.075) & (side < 10)
    ok &= (values[..., 0] > 0.46 * src[0]) & (projection < 1.35)
    strong = ok & (projection > 0.63) & (d[None, :] < radius * 0.78)
    if strong.sum() < 40:
        return
    # Include adjacent curled ends of the same run and isolated threads
    # where the visible fill breaks briefly around a remaining dark line.
    bridge = cv2.dilate(strong.astype("u1"), np.ones((round(24 * pen), round(5 * pen)), "u1"))
    _, cc = cv2.connectedComponents(bridge)
    marked = (y >= min(p[1] for p in seg)) & (y <= max(p[1] for p in seg))
    hits = cc[strong & marked[:, None]]
    if hits.size < 24:
        return
    chain = cc == np.argmax(np.bincount(hits))
    host = live & (norm(values[..., 1:] - dst[1:]) < 10) & (values[..., 0] > dst[0] * 0.52)
    host_rows = (host.sum(1) >= 3).astype("u1")
    # A belt, clasp or cuff along this seam can extend the very same
    # donor colour. Stop at the new material instead of following it.
    adjacent = cv2.dilate(host_rows[:, None], np.ones((9, 1), "u1")) > 0
    paint = ok & chain & adjacent
    fringe = ok & (cv2.dilate(paint.astype("u1"), np.ones((15, 5), "u1")) > 0) & adjacent
    paint |= fringe
    n, parts, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ok & adjacent))
    # Keep a thin branch if it is part of an observed stroke. Never take
    # scattered one-pixel echoes on a shiny trim as independent defects.
    keep = np.unique(parts[paint])
    selected = np.zeros(n, bool)
    selected[keep] = stats[keep, 4] >= 5
    selected[0] = False
    paint = selected[parts]
    if paint[:, -1].any() or paint.sum() < 0.33 * radius * len(seg):
        return
    py, px = np.nonzero(paint)
    xx, yy = i[py, px], y[py]
    a, b, r, s = int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)
    mask = np.zeros((s - b, r - a), bool)
    mask[yy - b, xx - a] = True
    # Reference points are always chosen on the actual host and donor,
    # beyond the spill. They are diagnostic, never a licence to repaint.
    k = min(seg, key=lambda p: abs(p[1] - np.mean(y[marked])))
    u, v, _, width = k[:4]
    donor = [int(u + sign * round(4.5 * pen)), int(v)]
    receiver = [int(u - sign * (width + 3)), int(v)]
    for pt, reference in ((donor, src), (receiver, dst)):
        xx, yy = pt
        if (
            not 0 <= xx < lab.shape[1]
            or not valid[yy, xx]
            or (a <= xx < r and b <= yy < s and mask[yy - b, xx - a])
        ):
            return
        if norm(lab[yy, xx] - reference) > 10:
            return
    return [a, b, r, s], mask, donor, receiver


def detect(frame):
    for transposed in (False, True):
        valid = frame.valid.T if transposed else frame.valid
        lab = frame.lab.transpose(1, 0, 2) if transposed else frame.lab
        points = list(_crossings(lab, valid, frame.pen))
        for seg, src, dst in _runs(points, valid.shape, frame.pen):
            piece = _strip(lab, valid, seg, src, dst, frame.pen)
            if piece is None:
                continue
            box, m, donor, receiver = piece
            if transposed:
                box = [box[i] for i in (1, 0, 3, 2)]
                m = m.T.copy()
                donor.reverse()
                receiver.reverse()
            if any(frame.ink[j, i] for i, j in (donor, receiver)):
                continue
            evidence = {
                "ink_sections": len(seg),
                "donor_lab": src.tolist(),
                "receiver_lab": dst.tolist(),
            }
            yield {
                "box": box,
                "mask": m,
                "core": m.copy(),
                "kind": "bleed",
                "confidence": None,
                "source": "ink_crossing",
                "probabilities": {},
                "evidence": evidence,
                "donor_xy": donor,
                "receiver_xy": receiver,
                "context": list(bounds(frame.valid.shape, box, max(24, round(max(m.shape) * 0.35)))),
                "review_only": True,
            }


def restore(frame, mask, donor, receiver):
    """One-sided continuation. In local coordinates the donor is on the right."""
    if donor is None or receiver is None or not mask.any():
        return
    dx, dy = np.subtract(donor, receiver)
    swap = abs(dy) > abs(dx)
    reverse = (dy if swap else dx) < 0

    def orient(a):
        if swap:
            a = a.swapaxes(0, 1)
        if reverse:
            a = a[:, ::-1]
        return a

    lab = orient(frame.lab)
    selected = orient(mask)
    safe = orient(frame.valid & ~frame.ink & ~mask)
    src = frame.lab[donor[1], donor[0]]
    dst = frame.lab[receiver[1], receiver[0]]
    if norm(src[1:] - dst[1:]) < 14:
        return
    usable = safe & (norm(lab[..., 1:] - dst[1:]) < 12) & (lab[..., 0] > 0.50 * dst[0])
    if usable.sum() < 12:
        return
    # Interpolate within a connected piece of robe. An ink line that
    # continues through the damage is a no-flux boundary. Two-tone folds
    # remain two-tone even when the ink is only one pixel wide.
    from scipy import ndimage

    maxreach = round(22 * frame.pen)
    nearby = distance(~selected) <= maxreach
    low = min(src[0], dst[0])
    edge = (orient(frame.ink) | (lab[..., 0] < 0.52 * low)) & ~selected
    field = usable & nearby & ~edge
    if not field.any():
        return
    continuous = (field | selected) & ~edge
    labels, _ = ndimage.label(continuous)
    out = lab.copy()
    for component in np.unique(labels[selected]):
        if not component:
            continue
        target = selected & (labels == component)
        anchors = field & (labels == component)
        if anchors.sum() < 8:
            continue
        py, px = np.nonzero(target)
        cy, cx = np.nonzero(anchors)
        points = np.stack((cy, cx), axis=1)
        tree = cKDTree(points)
        d, idx = tree.query(np.stack((py, px), axis=1), k=min(28, len(cx)))
        samples = lab[cy[idx], cx[idx]]
        same = norm(samples[..., 1:] - dst[1:]) < 8.5
        weight = (1.0 + 3.0 * same) / (1.5 + d) ** 2
        values = np.sum(samples * weight[..., None], axis=1) / np.sum(weight, axis=1)[:, None]
        out[py, px] = values
    # Reapply fractional ink coverage from the original, not from a
    # blurred copy. The ink core is never touched.
    lum = lab[..., 0]
    rim = (cv2.dilate(edge.astype("u1"), np.ones((3, 3), "u1")) > 0) & selected & (norm(out - lab) > 1)
    alpha = np.clip((lum - 0.12 * src[0]) / (0.88 * src[0]), 0.0, 1.0)
    alpha = np.minimum(
        alpha,
        np.clip(
            1.0 - 0.60 * cv2.GaussianBlur((lum < 0.62 * low).astype("f"), (3, 3), 0.62),
            0.76,
            1,
        ),
    )
    out[rim] *= alpha[rim, None]
    out[rim, 0] += (1 - alpha[rim]) * 0.12 * src[0]
    if reverse:
        out = out[:, ::-1]
    if swap:
        out = out.swapaxes(0, 1)
    return out
