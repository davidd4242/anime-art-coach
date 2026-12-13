"""Trace complete, unbroken sections of white and dyed hair across parser seams."""

from __future__ import annotations

import cv2
import numpy as np
from colour_field import ease, patches
from figure_parts import PART
from flow_spline import smooth
from scipy.spatial import cKDTree


def recover(labels, lab, ink, opaque):
    """Find hair-like slivers which a broad parsing pass assigned to accessories."""
    short = min(opaque.shape)
    hair = (labels == PART["hair"]) & opaque
    material = (labels == PART["ornament"]) & opaque
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(material))
    joined = np.zeros_like(hair)
    L, A, B = lab.transpose(2, 0, 1)
    warm = (L > 31) & (A > 23) & (B > -6) & (B < 26)
    pale = (L > 65) & (A < 20) & (np.abs(B) < 18)
    count = max(3, round(0.005 * short))
    for k in range(1, n):
        x, y, w, h, a = map(int, stats[k])
        if min(h, w) < 4 or h < 0.065 * short or h < 1.7 * w or a / h > 0.05 * short or a / h < short * 0.002:
            continue
        sl = np.s_[y : y + h, x : x + w]
        m = cc[sl] == k
        if (
            (pale[sl][m] | warm[sl][m]).mean() < 0.84
            or warm[sl][m].mean() < 0.22
            or pale[sl][m].mean() < 0.08
        ):
            continue
        if (ink[sl][m] > 0.2).mean() > 0.23:
            continue
        lo = x + np.argmax(m, axis=1)
        hi = x + w - 1 - np.argmax(m[:, ::-1], axis=1)
        col = np.arange(1, count + 1)
        left = (lo[:, None] - col).clip(0, labels.shape[1] - 1)
        right = (hi[:, None] + col).clip(0, labels.shape[1] - 1)
        yy = np.arange(y, y + h)[:, None]
        if np.mean(hair[yy, left].mean(1) * hair[yy, right].mean(1)) < 0.72:
            continue
        if min(np.mean(pale[yy, left]), np.mean(pale[yy, right])) < 0.43:
            continue
        centre = (hi + lo) * 0.5
        mid = np.polyval(np.polyfit(np.arange(h), centre, 2), np.arange(h))
        if np.percentile(abs(mid - centre), 90) > 0.48 * np.median(hi - lo + 1):
            continue
        # A tapered insert continues in the surrounding hair beyond the
        # model rectangle. An enclosed brooch or print normally does not.
        below = np.s_[
            y + h : min(y + h + count * 2, labels.shape[0]), max(0, lo[-1] - count) : hi[-1] + count + 1
        ]
        if (hair[below] & warm[below]).sum() < count:
            continue
        joined[sl] |= m
    # Fill only tiny classification gaps surrounded by the same colour mass.
    others = (np.isin(labels, [PART["ornament"], PART["dress"], 0])) & opaque & warm
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(others))
    for k in range(1, n):
        x, y, w, h, a = map(int, stats[k])
        if (
            h < max(5, short * 0.004)
            or a < 6
            or a > max(48, short**2 * 0.00042)
            or max(w, h) > short * 0.045
            or min(x, y) < 2
        ):
            continue
        sl = np.s_[y - 2 : y + h + 2, x - 2 : x + w + 2]
        m = cc[sl] == k
        border = (cv2.dilate(np.uint8(m), np.ones((5, 5), np.uint8)) > 0) & ~m
        if (
            hair[sl][border].mean() > 0.91
            and warm[sl][border].mean() > 0.84
            and np.mean(ink[sl][m] > 0.1) < 0.05
        ):
            joined[sl] |= m
    return joined


def _cloth_contact(parts, opaque, cloth, size):
    """Measure support below a taper, bridging only undecided opaque labels."""
    if not parts.size:
        return 0.0
    fabric = np.isin(parts, cloth) & opaque
    direct = fabric[:size]
    undecided = (parts == 0) & opaque
    # A narrow, white cuff can lose its semantic votes on resizing. Look
    # down at most one more window, in the same column. A different part
    # or even one transparent sample stops the search. Nothing in this
    # window becomes writable, including the unassigned pixels.
    if (
        direct.mean() >= 0.18
        or undecided[:size].mean() < 0.25
        or len(parts) < 2 * size
        or fabric[size:].mean() < 0.25
    ):
        return float(direct.mean())
    reach = fabric.copy()
    for row in range(len(parts) - 2, -1, -1):
        reach[row] |= undecided[row] & reach[row + 1]
    return float(reach[:size].mean())


def _ribbons(lab, ids, names, opaque, limit):
    """A narrow connected warm surface between two sustained pale banks."""
    l, a, b = lab.transpose(2, 0, 1)
    short = min(ids.shape)
    hair = opaque & np.isin(ids, [k for k, v in names.items() if v == "hair"])
    dye = hair & (a > 30) & (b > 1) & (l > 43)
    radius = max(2, round(0.0021 * short))
    join = cv2.morphologyEx(np.uint8(dye), cv2.MORPH_CLOSE, np.ones((radius + 1, 2 * radius + 1), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(hair & (join > 0)))
    white = hair & (l > 67) & (a < 19) & (np.abs(b) < 18)
    cloth = [k for k, v in names.items() if v in ("sleeve", "dress", "skirt", "frill")]
    for k in range(1, n):
        x, y, w, h, total = map(int, stats[k])
        if y < limit or h < max(20, 0.047 * short) or h > 0.44 * short or total < 0.00011 * short**2:
            continue
        sl = np.s_[y : y + h, x : x + w]
        m = cc[sl] == k
        left = x + np.argmax(m, axis=1)
        right = x + w - np.argmax(m[:, ::-1], axis=1)
        span = right - left
        med = float(np.median(span))
        if (
            med < max(3, short * 0.0028)
            or med > 0.026 * short
            or h < 4 * med
            or np.mean(m.sum(1) / span) < 0.89
        ):
            continue
        p = int(np.bincount(ids[sl][m]).argmax())
        if np.mean(ids[sl][m] == p) < 0.96:
            continue
        rows = np.arange(y, y + h)
        offsets = np.arange(2, max(3, round(0.005 * short)) + 3)
        low = white[rows[:, None], (left[:, None] - offsets).clip(0, ids.shape[1] - 1)].mean(1)
        high = white[rows[:, None], (right[:, None] + offsets - 1).clip(0, ids.shape[1] - 1)].mean(1)
        support = float(np.mean((low > 0.5) & (high > 0.5)))
        if min(low.mean(), high.mean()) < 0.52 or support < 0.47:
            continue
        size = max(3, round(0.009 * short))
        continuation = np.s_[y + h - 1 : y + h + 2 * size - 1, max(0, left[-1] - size) : right[-1] + size]
        contact = _cloth_contact(ids[continuation], opaque[continuation], cloth, size)
        yield p, np.column_stack([left, right, rows]), support, contact


def _profiles(lab, ids, part, lines, opaque):
    """Exclude the banks, ink troughs and split whites from pigment sampling."""
    left, right, y = lines.T
    short = min(ids.shape)
    reach = max(4, round(0.014 * short))
    t = np.arange(len(y))
    if y[0] < reach or y[-1] + reach >= len(ids):
        return None
    step = max(6, 0.018 * short)
    model = smooth(t, lines[:, :2], max(2, round(len(t) / step)))
    edges = model(t)
    if np.percentile(np.abs(edges - lines[:, :2]), 90) > 0.32 * np.median(right - left):
        return None
    extent = np.arange(-reach, len(t) + reach)
    geometry = edges[np.clip(extent, 0, len(t) - 1)]
    for first in (True, False):
        use = t[: 2 * reach] if first else t[-2 * reach :]
        index = use[0] if first else use[-1]
        slope = np.polyfit(use, edges[use].mean(1), 1)[0]
        missing = extent < index if first else extent > index
        geometry[missing] += (extent[missing, None] - index) * np.clip(slope, -1, 1)
    extra = max(6, round(0.027 * short))
    x0 = max(0, int(left.min()) - extra)
    x1 = min(ids.shape[1], int(right.max()) + extra)
    sl = np.s_[y[0] - reach : y[-1] + reach + 1, x0:x1]
    z = lab[sl]
    l, a, b = z.transpose(2, 0, 1)
    x = np.arange(x0, x1)[None, :] + 0.5
    width = np.maximum(geometry[:, 1] - geometry[:, 0], 1.0)[:, None]
    across = np.abs(x - geometry.mean(1)[:, None]) - width * 0.5
    part_mask = (ids[sl] == part) & opaque[sl]
    pigment = (a > 29) & (b > 0) & (l > 45) & (across < -0.13 * width) & part_mask
    core = pigment[reach:-reach]
    source = z[reach:-reach]
    valid = core.any(1) & (right - left >= 3)
    if valid.sum() < 12:
        return None
    samples = np.array([np.median(row[m], 0) for row, m in zip(source[valid], core[valid], strict=True)])
    fit = smooth(t[valid], samples, max(2, len(t) // max(10, round(0.023 * short))), regularize=0.08)
    profile = fit(extent.clip(t[valid].min(), t[valid].max()))[:, None, :]
    return sl, extent[:, None], width, across, profile, model


def _taper(z, profile, inside, envelope, y, n, halfwidth, base, across):
    """Repair a white break only after finding red on both banks of the same strip."""
    l, a, b = z.transpose(2, 0, 1)
    red = inside & (a > 31) & (b > -4) & (l > 49)
    between = (np.cumsum(red, 1) > 0) & (np.cumsum(red[:, ::-1], 1)[:, ::-1] > 0) & inside
    split = (
        between & (a < profile[:, :, 1] - 9) & (l > profile[:, :, 0] + 5) & (halfwidth > 2) & (y < n * 0.46)
    )
    ys = np.nonzero(split)[0]
    if len(ys) < max(7, 0.00004 * n * n) or np.ptp(ys) < 0.018 * n:
        return None
    peak = max(2.0, float(np.median(y[ys, 0])))
    if peak < 0.055 * n:
        return None
    # Multiple short dabs across the width belong to a highlight group.
    components, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(split))
    if components > 3 and max(stats[1:, 3]) < 0.025 * n:
        return None
    lift = ease((1.05 * peak - y) / (1.14 * peak))
    mark = cv2.dilate(np.uint8(split), np.ones((7, 5), np.uint8)) > 0
    amount = ease((l - profile[:, :, 0] + 1) / 5) * mark * between * ease((a + 4) / 4)
    amount *= ease((1.8 * peak - y) / (0.5 * peak))
    colour = z + (profile - z) * amount[..., None]
    fade = 0.82 * lift * envelope * ease((a - 3) / 8) * ease((l - 21) / 19) * ease((b + 10) / 6)
    colour += (base - colour) * fade[..., None]
    # Evaluate the narrow end in continuous strand coordinates. At a
    # one-pixel bank, avoid a line of isolated saturated centres.
    area = ease((0.60 - across) / 2.4)
    taper = ease((0.92 * peak - y) / (0.64 * peak))
    target = base + (profile - base) * ((1 - 0.77 * lift) * area)[..., None]
    blend = envelope * taper * ease((a - 5) / 7) * ease((l - 28) / 16)
    colour += (target - colour) * blend[..., None]
    return colour, len(ys)


def _inset(z, profile, base, along, envelope, pale):
    """Fade an interrupted flat dye toward nearby pale hair without losing the dark occlusion."""
    l, a, b = z.transpose(2, 0, 1)
    shade = np.maximum(0, 66.0 - profile[:, :, 0])
    white = base.copy()
    white[0] -= 5
    white[1:] = [5.5, -3.0]
    lit = white[0] - 0.74 * shade
    mix = 1.0 if pale else 0.19 + 0.75 * ease((along - 0.13) / 0.68)
    fraction = ease((a - 7) / 16) * ease((b + 6) / 7.0) * envelope
    value = np.clip((l - 16) / np.maximum(profile[:, :, 0] - 16, 10), 0, 1)
    colour = z.copy()
    colour[:, :, 0] += (lit - profile[:, :, 0]) * mix * fraction * value
    colour[:, :, 1:] += (white[1:] - z[:, :, 1:]) * (fraction * mix * (0.6 + 0.4 * value))[..., None]
    colour += (profile - z) * (0.42 * (1 - mix) * fraction * ease((l - 24) / 28))[..., None]
    return z + (colour - z) * ease((1.05 - along) * 18)[..., None]


def ribbon_fixes(fields, rgb, lab, ids, names, opaque, ink, allowed, grid, limit, pale=False):
    """Follow native red banks through local changes of the lock index."""
    short = min(ids.shape)
    for part, lines, support, contact in _ribbons(lab, ids, names, opaque, limit):
        result = _profiles(lab, ids, part, lines, opaque)
        if result is None:
            continue
        sl, y, width, across, profile, model = result
        n = len(lines)
        z = lab[sl]
        l, a, b = z.transpose(2, 0, 1)
        owner = (ids[sl] == part) & opaque[sl]
        sample = (
            owner
            & (l > 80)
            & (a < 10)
            & (np.abs(b) < 13)
            & (across > 4)
            & (across < np.percentile(width, 80) * 0.95)
            & (ink[sl] < 0.14)
        )
        if sample.sum() < max(24, 0.5 * n):
            continue
        base = np.clip(np.median(z[sample], 0), [90, 1, -6], [98.5, 6, 1.4])
        reach = max(4, round(0.014 * short))
        tolerance = reach / 7.0
        carrier = (a > 23) & (b > -4) & (l > 31) & owner & (across < tolerance)
        distance = cv2.distanceTransform(np.uint8(~carrier), cv2.DIST_L2, 5)
        envelope = ease((2 * tolerance - distance) / tolerance) * ease((2 * tolerance - across) / tolerance)
        envelope *= ease((reach * 0.98 + np.minimum(y, n - y)) / (reach * 0.65)) * owner
        count = 0
        if n > 0.15 * short:
            # Reserve neighbouring cool hair for its own chroma fit. Do not
            # let the near-red fringe claim part of a detached pink filament.
            envelope *= ease((2.2 - across) / 1.3)
            taper = _taper(
                z, profile, owner & (across < -0.08 * width), envelope, y, n, width * 0.5, base, across
            )
            if taper is None:
                continue
            target, count = taper
            action = "taper_dye"
        else:
            # A short blocked-in tongue can be ambiguous. Require a real
            # clothing occluder and evidence of both a plateau and colour loss.
            if contact < 0.18 or support < 0.67:
                continue
            middle = profile[reach:-reach, 0, 1]
            if np.percentile(middle, 80) - np.percentile(middle, 20) < 9:
                continue
            if np.median(middle[: n // 2]) - np.median(middle[-max(3, n // 5) :]) < 7:
                continue
            target = _inset(z, profile, base, y / n, envelope, pale)
            action = "inner_lock"
        use = (np.max(abs(target - z), axis=2) > 0.25) & owner & allowed[sl] & (l > 28)
        origin = (sl[1].start, sl[0].start)
        times = np.unique(model.t)
        spine = np.column_stack([model(times).mean(axis=1), times + lines[0, 2]])
        meta = {
            "purpose": "longitudinal hair pigment",
            "length_px": int(n),
            "pale_flanks": round(support, 4),
            "occlusion": round(contact, 4),
            "white_break_pixels": count,
            "base_lab": base.astype(float).round(3).tolist(),
            "mode": "pale" if pale and action == "inner_lock" else "gradient",
            "flow_axis": spine.round(3).tolist(),
        }
        patches(
            fields,
            action,
            part,
            "hair",
            grid,
            origin,
            rgb[sl],
            np.float32(target),
            np.float32(use),
            meta,
            radius=max(3, round(short * 0.0028)),
        )


def _references(lab, locks, tracks, eligible):
    """Measure colour on the same side of a curved lock at nearby arc positions."""
    result = {}
    for row in tracks:
        k = row["id"]
        if row.get("interlaced") or len(row["axis"]) < 3:
            continue
        axis = np.array(row["axis"], dtype=float)
        margin = round(max(2 * row["median_width"], 0.05 * min(locks.shape)))
        x, y = (axis.min(0).astype(int) - margin).clip(0)
        r, b = axis.max(0).astype(int) + margin
        sl = np.s_[y:b, x:r]
        region = locks[sl] == k
        valid = eligible[sl] & region
        if valid.sum() < max(30, 0.38 * region.sum()):
            continue
        yy, xx = np.where(valid)
        points = np.column_stack([x + xx, y + yy])
        main = int(row["scan_axis"] == "y")
        axis = axis[np.argsort(axis[:, main])]
        if np.ptp(axis[:, main]) <= 0:
            continue
        centre = smooth(axis[:, main], axis[:, 1 - main], min(6, len(axis) // 4), regularize=0.01)

        def coordinates(xy, curve=centre, u=main):
            t = xy[:, u]
            offset = xy[:, 1 - u] - curve(np.clip(t, curve.t[0], curve.t[-1]))
            return np.column_stack([t * 0.55, offset])

        measured = lab[yy + y, xx + x]
        mid = np.median(measured, axis=0)
        if mid[0] < 76 or mid[1] > 12:
            continue
        bank = []
        for value in range(65, 102):
            near = measured[np.abs(measured[:, 0] - value) < 4]
            bank.append(np.median(near, axis=0) if len(near) > 7 else mid)
        result[k] = (coordinates, cKDTree(coordinates(points)), measured, mid, np.array(bank), row)
    return result


def _stain_regions(cc, stats, light, locks, references, limit):
    """Split a joined colour mask only when both locks have independent donors."""
    short = min(locks.shape)
    minimum = max(14, 0.000006 * short**2)
    for i in range(1, len(stats)):
        x, y, w, h, count = map(int, stats[i])
        if count < minimum or y < limit or max(w, h) > 0.075 * short:
            continue
        view = np.s_[y : y + h, x : x + w]
        mask = (cc[view] == i) & light[view]
        owners = locks[view]
        numbers = owners[mask]
        if not len(numbers):
            continue
        keys, amounts = np.unique(numbers, return_counts=True)
        k = int(keys[np.argmax(amounts)])
        if amounts.max() >= 0.55 * len(numbers):
            if k in references:
                yield k, (x, y, w, h), mask
            continue
        # A close pair can share a pixel after reduction. Verify each
        # connected fragment from scratch, never borrowing the other
        # lock's colour, shape, unlabelled pixels or permission to write.
        members = [
            int(j)
            for j, area in zip(keys, amounts, strict=True)
            if j in references and area >= max(minimum, 0.25 * len(numbers))
        ]
        if len(members) < 2:
            continue
        for k in members:
            n, labels, pieces, _ = cv2.connectedComponentsWithStats(np.uint8(mask & (owners == k)))
            for j in range(1, n):
                u, v, a, b, area = map(int, pieces[j])
                if area >= minimum:
                    yield k, (x + u, y + v, a, b), labels[v : v + b, u : u + a] == j


def pale_fixes(fields, rgb, lab, ids, names, opaque, ink, allowed, grid, limit, locks, tracks):
    """Remove pink remnants from pale locks, retaining cool, value-dependent shadows."""
    l, a, b = lab.transpose(2, 0, 1)
    hair = opaque & np.isin(ids, [i for i, n in names.items() if n == "hair"])
    if not hair.any():
        return
    tone = a + 1.1 * b
    short = min(ids.shape)
    border = cv2.distanceTransform(np.uint8(hair), cv2.DIST_L2, 5)
    light = hair & (a > 6) & (a < 25) & (tone > 6.5) & (l > 72) & (np.abs(b) < 9) & (border >= 2)
    # Two samples at reduced resolution can already straddle separate
    # locks. Never close the gap between them just to grow a candidate.
    seeds = np.uint8(light)
    if short * 0.0015 >= 2:
        seeds = cv2.morphologyEx(seeds, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, cc, stats, _ = cv2.connectedComponentsWithStats(seeds)
    donor = (tone < 5.6) & (a < 14) & (l > 68) & hair & (np.abs(b) < 17) & (ink < 0.09) & allowed
    references = _references(lab, locks, tracks, donor)
    for k, (x, y, w, h), mask in _stain_regions(cc, stats, light, locks, references, limit):
        view = np.s_[y : y + h, x : x + w]
        if np.percentile(tone[view][mask], 90) < 8.6:
            continue
        if (ink[view][mask] > 0.08).mean() > 0.14 or np.median(border[view][mask]) < max(2, 0.0015 * short):
            continue
        radius = max(2, round(short * 0.0024))
        u, v = max(0, x - radius), max(0, y - radius)
        sl = np.s_[v : y + h + radius, u : x + w + radius]
        island = np.zeros_like(light[sl])
        island[y - v : y - v + h, x - u : x - u + w] = mask & (locks[view] == k)
        if island.sum() < 12:
            continue
        coordinates, tree, values, mid, bank, row = references[k]
        shift = float(np.median(tone[sl][island]) - mid[1] - 1.1 * mid[2])
        if shift < 3.25:
            continue
        distance = cv2.distanceTransform(np.uint8(~island), cv2.DIST_L2, 5)
        owner = (locks[sl] == k) & (ids[sl] == row["part_id"]) & hair[sl] & allowed[sl]
        film = (
            owner & (ink[sl] < 0.13) & (l[sl] > 68) & (a[sl] < 35) & (border[sl] >= 1.5) & (distance < radius)
        )
        if film.sum() < 8:
            continue
        fy, fx = np.where(film)
        d, index = tree.query(coordinates(np.column_stack([fx + u, fy + v])), k=14)
        if np.median(d[:, 0]) > min(row["median_width"] * 2, 0.02 * short):
            continue
        # A partial recolouring of a thin inked edge can produce a dotted
        # line. Require a real body, or opposed pale banks across the lock.
        core_radius = float(cv2.distanceTransform(np.uint8(island), cv2.DIST_L2, cv2.DIST_MASK_PRECISE).max())
        step = max(3, round(short * 0.003))
        across = np.arange(1, step + 1)
        if row["scan_axis"] == "y":
            dy, dx = 0, across
        else:
            dy, dx = across, 0
        sides = []
        hostile = np.zeros(len(fx), bool)
        for sign in (-1, 1):
            ty = (fy[:, None] + v + sign * dy).clip(0, ids.shape[0] - 1)
            tx = (fx[:, None] + u + sign * dx).clip(0, ids.shape[1] - 1)
            same = locks[ty, tx] == k
            sides.append(np.any(same & donor[ty, tx] & (l[ty, tx] > 93), axis=1))
            hostile |= np.any(((ink[ty, tx] > 0.21) | (a[ty, tx] > 32))[:, : max(1, step // 2)], axis=1)
        bilateral = sides[0] & sides[1]
        centre = island[film]
        if not centre.any():
            continue
        flank = float(np.mean(bilateral[centre]))
        risk = float(np.mean(hostile[centre]))
        # A diagonally resolved 3-pixel core is only sqrt(2) pixels from
        # its edge. Require a clear colour break and pale banks on
        # this track before accepting one as a body at a small scale.
        thin = core_radius < 1.5 and (flank < 0.25 or shift < 7)
        if (core_radius < max(1.4, short * 0.00084) or thin) and (
            flank < 0.82 or np.median(l[sl][island]) < 89
        ):
            continue
        if risk > 0.43 or (risk > 0.16 and core_radius < short * 0.00165):
            continue
        if core_radius < 1.4 and min(w, h) < short * 0.004:
            continue
        weights = 1.0 / (1 + d * d)
        weights /= weights.sum(axis=1, keepdims=True)
        ref = np.sum(values[index] * weights[:, :, None], axis=1)
        source = lab[sl][film]
        # Recover hue independently of the amount of shadow already present.
        level = bank[(np.rint(source[:, 0]).astype(int) - 65).clip(0, 36)]
        lift = ease((source[:, 0] - 78) / 14) * 0.85 + 0.14
        # A thin hot stain can be much darker than the white visible
        # on both banks. Retaining that value would leave a grey ghost.
        solid_white = bilateral & ~hostile & (mid[0] > 90) & (ref[:, 0] > 91)
        lift[solid_white] = 1.0
        lift_limit = np.where(solid_white, 23.0, 13.0)
        ref[:, 0] = source[:, 0] + np.clip(ref[:, 0] - source[:, 0], -3, lift_limit) * lift
        ref[:, 1:] = level[:, 1:] * (1 - lift[:, None]) + ref[:, 1:] * lift[:, None]
        tint = source[:, 1] + 1.1 * source[:, 2]
        excess = tint - ref[:, 1] - 1.1 * ref[:, 2]
        alpha = (
            ease((excess - 0.4) / 3.2)
            * ease((tint - 3.5) / 2.6)
            * ease((35 - source[:, 1]) / 6)
            * ease((source[:, 0] - 70) / 8)
        )
        alpha *= ease((radius - distance[film]) / max(1, 0.75 * radius)) * ease(
            (border[sl][film] - 1.3) / 2.1
        )
        target = lab[sl].copy()
        target[film] = ref
        amount = np.zeros(island.shape, np.float32)
        amount[film] = alpha
        amount[amount < 0.04] = 0
        meta = {
            "purpose": "warm residue on pale lock",
            "lock": k,
            "opposed_white": round(flank, 3),
            "near_ink_or_dye": round(risk, 3),
            "core_radius": round(core_radius, 3),
            "tone_excess": round(shift, 3),
            "reference_lab": mid.astype(float).round(3).tolist(),
            "flow_axis": row["axis"],
            "donor_count": len(values),
        }
        patches(
            fields,
            "pale_stain",
            row["part_id"],
            "hair",
            grid,
            (u, v),
            rgb[sl],
            target,
            amount,
            meta,
            minimum=max(8, round(0.000003 * short**2)),
        )
        allowed[sl] &= ~(amount > 0)


def _parallel_tints(fields, lab, ids, opaque):
    """Flag matching fine, low-contrast accents on a continuous head of hair."""
    marks = []
    short = min(ids.shape)
    for field in fields:
        if field.info["core_radius"] > max(1.5, 0.0015 * short) or field.info["tone_excess"] > 9:
            continue
        y, x = np.where(field.mask())
        points = np.column_stack([x + field.box[0], y + field.box[1]])
        if len(points) < 4:
            continue
        variance, axes = np.linalg.eigh(np.cov(points.T))
        if variance[-1] < 12 * variance[0]:
            continue
        colour = np.median(lab[points[:, 1], points[:, 0]], axis=0)
        marks.append((field, points.mean(0), axes[:, -1], colour))
    if len(marks) < 2:
        return
    # Adjacent narrow marks can be two parts of the same taper, or a
    # repeated light. They support a veto only, never a colour transfer.
    tree = cKDTree([m[1] for m in marks])
    for i, j in sorted(tree.query_pairs(max(4, 0.009 * short))):
        a, p, axis, colour = marks[i]
        b, q, tangent, other = marks[j]
        if a.part_id != b.part_id or abs(axis @ tangent) < 0.95 or np.linalg.norm(colour - other) > 4.5:
            continue
        x, y = np.rint(np.linspace(p, q, 2 + int(np.linalg.norm(q - p)))).astype(int).T
        if (opaque[y, x] & (ids[y, x] == a.part_id)).all():
            a.info["tint_peer"] = b.box
            b.info["tint_peer"] = a.box


def plan(fields, rgb, lab, ids, names, opaque, ink, available, grid, pose, locks, tracks, pale):
    # A ribbon ornament, dyed bangs and fine glints near the eyes have
    # different evidence. Only judge the visible long hair below the shoulders.
    shoulders = [
        j["xy"][1]
        for k, j in pose["joints"].items()
        if k.endswith("_shoulder") and j.get("status") == "projected"
    ]
    if not shoulders:
        return
    limit = min(shoulders)
    start = len(fields)
    free = available.copy()
    ribbon_fixes(fields, rgb, lab, ids, names, opaque, ink, free, grid, limit, pale)
    for f in fields[start:]:
        x, y, r, b = f.box
        free[y:b, x:r] &= ~f.mask()
    start = len(fields)
    pale_fixes(fields, rgb, lab, ids, names, opaque, ink, free, grid, limit, locks, tracks)
    _parallel_tints(fields[start:], lab, ids, opaque)
