"""Test small foreign pigments against their receiving surface and clean fork tips."""

from __future__ import annotations

import cv2
import dye_family
import hair_material
import numpy as np
from colorfix import to_lab
from colour_field import ease, patches
from studio_grid import PART_NAMES


def _pad(row, margin):
    x, y, w, h, _ = map(int, row)
    l, t = max(0, x - margin), max(0, y - margin)
    return (l, t), np.s_[t : y + h + margin, l : x + w + margin]


def _receiver(lab, hair, cloth, opaque):
    """Find an isolated saturated tab straddling a pale hair/garment boundary."""
    light, a, b = lab.transpose(2, 0, 1)
    width = min(hair.shape)
    pure = (light > 36) & (a + 0.65 * b > 14) & (a > 14) & opaque
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(pure))
    unmix = np.zeros_like(hair)
    for i in range(1, n):
        _, _, w, h, size = map(int, stats[i])
        if (
            not 0.000024 * width**2 < size < 0.0013 * width**2
            or max(w, h) > 0.043 * width
            or min(w, h) < 0.004 * width
        ):
            continue
        d = max(8, round(width * 0.0105))
        _, sl = _pad(stats[i], d)
        mask = cc[sl] == i
        if (mask & hair[sl]).sum() < size * 0.24 or (mask & cloth[sl]).sum() < size * 0.07:
            continue
        distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
        region = (distance < d) & ~mask & hair[sl]
        if region.sum() < size * 0.6:
            continue
        stain = lab[sl][mask]
        refs = lab[sl][region]
        if (
            np.median(stain[:, 1]) < 30
            or np.median(refs[:, 1]) > 13
            or np.median(refs[:, 0]) < 70
            or np.mean(pure[sl][region]) > 0.08
        ):
            continue
        unmix[sl] |= mask
    return unmix


def reassign(lab, labels, confidence, opaque, ink):
    hair = labels == PART_NAMES.index("hair")
    cloth = np.isin(labels, [PART_NAMES.index(k) for k in ("dress", "frill", "sleeve")])
    mask = _receiver(lab, hair, cloth, opaque)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    fixes = []
    if n == 1:
        return fixes
    # Only tiny orphan labels that could never be a retained atlas part
    # can interrupt an otherwise proven receiver. Keep larger ornaments.
    _, pieces, stats_trim, _ = cv2.connectedComponentsWithStats(
        np.uint8(labels == PART_NAMES.index("ornament"))
    )
    orphan = stats_trim[:, 4] < max(12, labels.size // 12000)
    orphan[0] = False
    for i in range(1, n):
        offset, sl = _pad(stats[i], max(9, round(min(labels.shape) * 0.012)))
        seed = cc[sl] == i
        side = max(3, round(min(labels.shape) * 0.0023) | 1)
        active = (
            cv2.morphologyEx(np.uint8(seed), cv2.MORPH_CLOSE, np.ones((side + 2, side + 2), np.uint8)) > 0
        )
        side2 = 2 * side + 1
        wide = (
            cv2.dilate(
                cv2.erode(np.uint8(active), np.ones((side, side), np.uint8)),
                np.ones((side2, side2), np.uint8),
            )
            > 0
        )
        z = lab[sl]
        light, a, b = z.transpose(2, 0, 1)
        core = wide & (active | ((a + 0.47 * b) > 10.5)) & opaque[sl] & (light > 28)
        if not core.any():
            continue
        shell = cv2.dilate(np.uint8(core), np.ones((side, side), np.uint8)) > 0
        shell &= wide & (light >= 60) & (b > -16) & opaque[sl]
        region = core | shell
        # Only the unlabelled seam and the two affected surfaces may be joined.
        support = (hair[sl] | cloth[sl] | (labels[sl] == 0)) & opaque[sl]
        for key in np.unique(pieces[sl][core]):
            if orphan[key] and np.count_nonzero(core & (pieces[sl] == key)) > 0.6 * stats_trim[key, 4]:
                support |= (pieces[sl] == key) & core & opaque[sl]
        region &= support
        if not (region & core).any():
            continue
        donors = (
            (hair[sl] | cloth[sl])
            & (light > 60)
            & (light < 95)
            & (a + 0.6 * b < 12.5)
            & (ink[sl] < 0.16)
            & ~region
        )
        if donors.sum() < max(16, 0.45 * seed.sum()) or (region & hair[sl]).sum() < 10:
            continue
        tone = interpolate(z, region, donors, min(220, side * side * 9))
        amount = ease((a + 0.5 * b - 6) / 6) * np.float32(shell)
        amount[core] = 1.0
        amount *= region
        # Restore the existing narrow edge at its measured height. Keep the
        # luminance of the silhouette and the alpha antialiasing unchanged.
        y = np.arange(len(light))[:, None]
        edge = np.min(np.where(core & region, y, len(light)), axis=0)
        use = np.flatnonzero(edge < len(light))
        top = cv2.GaussianBlur(
            np.float32(np.interp(np.arange(len(edge)), use, edge[use]))[None], (5, 1), 1.0
        )[0]
        distance = y - top
        outline = (distance < 2.0) & (distance > -1.4) & core
        nearby = shell | (cv2.dilate(np.uint8(shell), np.ones((9, 9), np.uint8)) > 0)
        original_line = nearby & ~core & (light < 66) & (ink[sl] > 0.14) & (b < -4) & (a < 25)
        if original_line.any():
            shade = np.median(z[original_line], axis=0)
            dim = np.clip(0.58 - distance * 0.82, 0, 0.95)
            tone[outline] += (shade - tone[outline]) * dim[outline][:, None]
        else:
            tone[outline, 0] = np.minimum(tone[outline, 0], light[outline])
        inset = cv2.erode(np.uint8(opaque[sl]), np.ones((3, 3), np.uint8)) != 0
        amount[~inset & (a > 23) & (y > np.median(edge[use]) + side * 2)] = 0
        take = amount > 0.01
        labels[sl][take] = PART_NAMES.index("hair")
        confidence[sl][take] = np.maximum(0.75, confidence[sl][take])
        fixes.append((sl, offset, tone, amount))
    return fixes


def interpolate(colour, mask, donors, steps):
    """Propagate from adjacent donors into each blemish, then solve the local Dirichlet problem.

    Never initialise from a Euclidean nearest neighbour across a gap or an excluded
    contour. Regions that cannot reach a donor retain their source values.
    """
    field = colour.astype(np.float32, copy=True)
    visible = donors & ~mask

    def total(values):
        return cv2.boxFilter(values, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)

    pending = mask.copy()
    while pending.any():
        count = total(np.float32(visible))
        frontier = pending & (count > 0)
        if not frontier.any():
            break
        adjacent = total(field * visible[..., None])
        field[frontier] = adjacent[frontier] / count[frontier, None]
        visible |= frontier
        pending &= ~frontier
    active = mask & visible
    if not active.any():
        return field
    valid = np.float32(visible)
    neighbors = total(valid)[active, None]
    for _ in range(steps):
        subtotal = total(field * valid[..., None])
        field[active] = subtotal[active] / neighbors
    return field


def apply_receivers(fields, fixes, ids, names, rgb, grid, allowed):
    for sl, offset, tone, amount in fixes:
        for k in np.unique(ids[sl][amount > 0]):
            if names.get(k) != "hair":
                continue
            strength = amount * (ids[sl] == k) * allowed[sl]
            patches(
                fields,
                "hair_underlay",
                k,
                "hair",
                grid,
                offset,
                rgb[sl],
                tone,
                strength,
                {"purpose": "isolated colour covering pale hair under a hem"},
            )


def forks(fields, rgb, lab, ids, names, opacity, allowed, grid):
    """Find bleached flecks terminating exactly at the apex of an alpha cleft."""
    short = min(ids.shape)
    maxgap = max(2, round(0.00165 * short))
    length = max(6, round(0.0075 * short))
    hair = np.isin(ids, [k for k, n in names.items() if n == "hair"])
    if not hair.any():
        return
    for reverse in (False, True):
        step = -1 if reverse else 1
        alpha = opacity[::step]
        visible = (alpha > 130) & hair[::step]
        for y in range(length, alpha.shape[0] - length):
            starts = np.where(~visible[y] & visible[y - 1] & (alpha[y] < 130))[0]
            if not starts.size:
                continue
            for x in starts:
                if x <= length or x >= alpha.shape[1] - length or not visible[y, x - 1]:
                    continue
                following = np.flatnonzero(visible[y, x + 1 : x + maxgap + 1])
                if not len(following):
                    continue
                end = x + 1 + int(following[0])
                if not visible[y - 1, x - 1 : end + 1].all():
                    continue
                k = ids[::step][y, x - 1]
                if ids[::step][y, end] != k or not k:
                    continue
                # Require a persistent notch and estimate its tangent.
                centers = []
                for j in range(min(length, 10)):
                    gaps = np.flatnonzero(alpha[y + j, x - length : x + length + 1] < 130) + x - length
                    if not len(gaps):
                        break
                    left = gaps[np.argmin(abs(gaps - (centers[-1] if centers else x)))]
                    run = np.flatnonzero(alpha[y + j, left : left + length + 1] >= 130)
                    if not len(run):
                        break
                    centers.append(left + (run[0] - 1) / 2)
                if len(centers) < 5:
                    continue
                slope = float(np.polyfit(np.arange(len(centers)), centers, 1)[0])
                if abs(slope) > 1.55:
                    continue
                points = []
                for j in range(length):
                    yy = y - j
                    row = yy if not reverse else alpha.shape[0] - 1 - yy
                    middle = round(centers[0] - slope * j)
                    if middle < 6 or middle + 6 >= grid.width:
                        break
                    candidates = []
                    for u in range(middle - 2, middle + 3):
                        if ids[row, u] != k or not allowed[row, u] or alpha[yy, u] < 150:
                            continue
                        z = lab[row]
                        left = np.arange(u - 1, u - 4, -1)
                        right = np.arange(u + 1, u + 4)
                        # Never choose an invisible minimum, or reach across
                        # a gap to find the darker bank of a different strand.
                        left = left[
                            np.logical_and.accumulate((ids[row, left] == k) & (alpha[yy, left] >= 130))
                        ]
                        right = right[
                            np.logical_and.accumulate((ids[row, right] == k) & (alpha[yy, right] >= 130))
                        ]
                        if min(len(left), len(right)) < 2:
                            continue
                        i = left[np.argmin(z[left, 0])]
                        q = right[np.argmin(z[right, 0])]
                        # A glare running along a strand should be bright on the
                        # shoulders too. This rule looks for a short enclosed pinhole.
                        peak = z[u, 0] - max(z[i, 0], z[q, 0])
                        if peak < 7 or max(z[i, 0], z[q, 0]) > 71:
                            continue
                        far = z[[i, q]]
                        if np.min(far[:, 1]) < 13 or np.max(abs(far[:, 0] - z[u, 0])) > 80:
                            continue
                        candidates.append((row, u, (z[i] + z[q]) * 0.5))
                    if j > 2 and not candidates:
                        break
                    points.extend(candidates)
                if len(points) < 3 or len(points) > length * 3:
                    continue
                ys, xs = np.array([p[:2] for p in points]).T
                if np.ptp(xs) > length + 2 or np.ptp(ys) >= length - 1:
                    continue
                l, t = int(xs.min()), int(ys.min())
                r, b = int(xs.max()) + 1, int(ys.max()) + 1
                local = lab[t:b, l:r].copy()
                weight = np.zeros_like(local[:, :, 0])
                base = np.median(np.array([z for _, _, z in points]), 0)
                # Ordinary lighting at a fork can create a luminance peak.
                # Reject it unless the actual local pigment changes too.
                aberration = float(np.median(np.linalg.norm(lab[ys, xs, 1:] - base[1:], axis=1)))
                if base[0] < 25 or aberration < 7:
                    continue
                for v, u, ref in points:
                    local[v - t, u - l] = 0.84 * base + 0.16 * ref
                    weight[v - t, u - l] = 0.94
                patches(
                    fields,
                    "hair_split",
                    k,
                    "hair",
                    grid,
                    (l, t),
                    rgb[t:b, l:r],
                    local,
                    weight,
                    {
                        "purpose": "isolated bright fleck at a hair split",
                        "median_ab_gap": round(aberration, 3),
                    },
                    minimum=1,
                )


def _thin_peaks(peak, floor, interior, body, unit, family):
    """Detect weak light lines only when supported by two broad banks of one pigment."""
    ok = interior & (body > 0.90) & (peak > family.high - 30) & (floor > family.low - 20)
    k = max(2, round(unit * 0.0019))
    y, x = np.where(ok)
    l = np.maximum(0, x - k)
    u = np.minimum(floor.shape[1] - 1, x + k)
    good = (floor[y, x] - np.maximum(floor[y, l], floor[y, u]) > 8) & (abs(floor[y, l] - floor[y, u]) < 16)
    good &= (peak[y, l] - floor[y, l] > family.contrast * 0.92) & (
        peak[y, u] - floor[y, u] > family.contrast * 0.92
    )
    for step in range(-k, k + 1):
        good &= interior[y, np.clip(x + step, 0, floor.shape[1] - 1)]
    raw = np.zeros_like(interior)
    raw[y[good], x[good]] = True
    n, cc, s, _ = cv2.connectedComponentsWithStats(
        cv2.morphologyEx(np.uint8(raw), cv2.MORPH_CLOSE, np.ones((5, 3), np.uint8))
    )
    hit = np.zeros_like(raw)
    for i in range(1, n):
        x, y, w, h, a = map(int, s[i])
        if h < max(7, 0.008 * unit) or h > unit * 0.11 or a < 10 or w > 1.2 * h:
            continue
        sl = np.s_[y : y + h, x : x + w]
        yy, xx = np.where(cc[sl] == i)
        eig = np.linalg.eigvalsh(np.cov([xx, yy]))
        if eig[1] > 25 * eig[0] and a / h < 0.0025 * unit:
            hit[sl] |= cc[sl] == i
    return hit


def dye_lines(fields, rgb, ids, names, alpha, allowed, grid, roles, *, family=None):
    """Examine the colour mass around a streak before deciding if it is a highlight."""
    unit = min(ids.shape)
    k = max(2, round(unit * 0.018))

    def area(m):
        return cv2.boxFilter(np.float32(m), -1, (2 * k + 1,) * 2, normalize=False)

    hair = np.isin(ids, [i for i, t in names.items() if t == "hair"]) & (alpha > 190)
    family = family or dye_family.measure(rgb, hair)
    if not family:
        return
    colour = rgb * (255.0 / family.exposure)
    high, low, mid = family.axes(colour)
    saturated = family.mass(colour) & hair
    span = family.high - family.low
    if not saturated.any():
        return
    density = area(saturated) / np.maximum(50, area(hair))
    fixed = (roles == hair_material.PALE) | (roles == hair_material.GROUP)
    guard = cv2.dilate(np.uint8(fixed), np.ones((3, 3), np.uint8)) > 0
    light = (density > 0.54) & hair & (high > family.high - 11) & ~guard
    light &= (low > family.low + 0.22 * span) & (high - low < 0.91 * span)
    light &= family.near(high, low, mid)
    inside = cv2.erode(np.uint8(hair), np.ones((3, 3), np.uint8)) > 0
    n, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(light & inside))
    hit = _thin_peaks(high, low, inside & ~guard, density, unit, family) & ~guard
    for i in range(1, n):
        x, y, w, h, size = map(int, stats[i])
        if h < max(5, 0.0042 * unit) or h > unit * 0.11 or size < max(5, 0.000002 * unit**2):
            continue
        sl = np.s_[y : y + h, x : x + w]
        m = components[sl] == i
        yy, xx = np.where(m)
        eig = np.linalg.eigvalsh(np.cov([yy, xx]))
        if (
            eig[1] < eig[0] * 8
            or size / h > unit * 0.006
            or np.percentile(low[sl][m], 90) < family.low + 0.29 * span
        ):
            continue
        # The local flanks and a wider neighbourhood must share a dominant pigment.
        # This keeps real light banks and the white fields between dyed bangs.
        _, around = _pad(stats[i], round(0.038 * unit))
        if saturated[around][hair[around]].mean() < 0.77 or np.percentile(density[sl][m], 72) < 0.82:
            continue
        if np.percentile(low[sl][m], 97) < family.low + 0.53 * span and (
            np.ptp(yy) > unit * 0.05 or np.ptp(xx) > 0.7 * np.ptp(yy)
        ):
            continue
        # A short line at a crossing needs more pigment support than a sustained filament.
        if h < 0.023 * unit and np.mean(saturated[around][hair[around]]) < 0.90:
            continue
        hit[sl] |= m
    radius = max(1, round(unit * 0.00135))
    kernel = np.ones((3 * radius + 2, 2 * radius + 1), np.uint8)
    count, regions, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(np.uint8(hit), kernel))
    for i in range(1, count):
        offset, sl = _pad(stats[i], max(10, round(unit * 0.017)))
        area_mask = regions[sl] == i
        z = colour[sl]
        peak, trough, middle = family.axes(z)
        part_ids = ids[sl]
        for part in np.unique(part_ids[area_mask & hit[sl]]):
            if names.get(part) != "hair":
                continue
            visible = (part_ids == part) & (alpha[sl] > 220)
            valid = visible & saturated[sl] & (peak - trough > 0.75 * span) & ~light[sl]
            valid &= (trough < family.low + 0.29 * span) & (trough > family.low - 0.35 * span)
            stable = valid & (peak > family.high - 13)
            # A proximity window may include several separate hair fragments.
            # Recalculate dye support on the actual local connected surface.
            _, island = cv2.connectedComponents(np.uint8(visible))
            linked = np.unique(island[area_mask & hit[sl] & visible])
            if not len(linked):
                continue
            visible &= np.isin(island, linked)
            stable &= visible
            if stable.sum() < 15 or np.mean(saturated[sl][visible]) < 0.55:
                continue
            film = area_mask & visible & ~guard[sl] & (peak > family.high - 49)
            film &= (trough >= family.low - 0.39 * span) & family.near(peak, trough, middle)
            # No transfer across a transparent fork. A dark outline is a
            # boundary, not a colour sample.
            donors = visible & (peak > family.high - 13) & (trough > family.low - 0.30 * span)
            donors &= (peak - trough > 0.35 * span) & family.near(peak, trough, middle) & ~film & ~light[sl]
            if donors.sum() < 10:
                continue
            replacement = interpolate(z, film, donors, 108)
            solved = np.any(replacement != z, axis=2)
            floor = np.percentile(z[stable], 35, axis=0) - 4.0
            replacement = np.maximum(replacement, floor)
            # Interpolate in the original colour space, never in a recoloured image.
            lift = trough - replacement[..., family.order[1]]
            opacity = ease((lift - 0.3) / 5.0)
            # A sharp white dab leaves a one-pixel dark fringe on both banks.
            # Recover these pixels only if the local pigment can support the colour.
            hot = hit[sl] & film
            flank = 2 * max(1, round(unit * 0.00094)) + 1
            penumbra = cv2.dilate(np.uint8(hot), np.ones((flank, flank), np.uint8)) > 0
            narrow = (
                penumbra
                & (peak > family.high - 17)
                & (lift > -34)
                & (peak - trough > 0.69 * span)
                & area_mask
            )
            opacity[narrow] = 1.0
            opacity[~solved] = 0.0
            taper = cv2.distanceTransform(np.uint8(area_mask), cv2.DIST_L2, 5) / max(2.0, radius * 1.3)
            opacity *= ease(taper) * film * allowed[sl]
            opacity[~inside[sl]] *= ease((trough[~inside[sl]] - family.low - 0.32 * span) / 30)
            opacity[opacity <= 0.04] = 0
            meta = {
                "purpose": "isolated line surrounded by a single dye family",
                "carrier_rgb": np.rint(np.median(z[stable], axis=0) * family.exposure).astype(int).tolist(),
                "dye_channels": list(family.order),
                "dye_support": round(float(np.mean(density[sl][area_mask & hit[sl]])), 3),
                "surface_support": round(float(np.mean(saturated[sl][visible])), 3),
            }
            patches(
                fields,
                "hair_line",
                part,
                "hair",
                grid,
                offset,
                rgb[sl],
                np.float32(replacement * (family.exposure / 255)),
                opacity,
                meta,
                direct=True,
            )


# Kept for code using the original single-colour entry point.
red_lines = dye_lines


def pale(fields, rgb, lab, ids, parts, names, locks, tracks, links, edges, ink, opaque, allowed, pose, grid):
    """Identify a short warm pigment island on an otherwise pale surface."""
    if not tracks:
        return
    by_id = {row["id"]: row for row in tracks}
    heights = [
        v["xy"][1]
        for k, v in pose["joints"].items()
        if k.endswith("_shoulder") and v.get("status") == "projected"
    ]
    if not heights:
        return
    lower = min(heights)
    cross = np.isin(locks, [row["id"] for row in tracks if row.get("interlaced")])

    luma, A, B = lab.transpose(2, 0, 1)
    segment = locks
    short = min(luma.shape)
    tone = A + 0.72 * B
    pale_ids = np.isin(ids, [i for i, t in names.items() if t == "hair"])
    valid = opaque & pale_ids
    # A tiny flat fill can be classified as ink when the line extractor
    # downsamples it. Only substantial warm interiors have a second chance.
    clearance = cv2.distanceTransform(np.uint8(valid), cv2.DIST_L2, 5)
    possible = (luma > 68) & (B > -0.95) & (A < 51) & (clearance > max(1.5, 0.0014 * short))
    surface = (ink < 0.09) | possible
    warm = (tone > 11.6) & (A > 10) & (luma > 42) & surface & valid
    _n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(warm))
    face = [p["box"] for p in parts if p["part"] == "face"]
    for i in np.argsort(-stats[:, 4]):
        x, y, w, h, a = map(int, stats[i])
        if (
            not i
            or a < max(18, short**2 * 0.000009)
            or max(w, h) > short * 0.09
            or min(w, h) < 0.0025 * short
        ):
            continue
        if y < lower - 0.14 * short or any(y < btm and l < x + w and x < r for l, t, r, btm in face):
            continue
        ext = max(12, round(short * 0.021))
        x0 = max(0, x - ext)
        y0 = max(0, y - ext)
        sl = np.s_[y0 : y + h + ext, x0 : x + w + ext]
        core = cc[sl] == i
        label = int(np.bincount(segment[sl][core]).argmax())
        if not label or label not in by_id:
            continue
        row = by_id[label]
        if row.get("interlaced"):
            continue
        support = cv2.distanceTransform(np.uint8(core), cv2.DIST_L2, 5)
        if support.max() < max(1.8, 0.001 * short):
            continue
        p = row["part_id"]
        if names[p] != "hair":
            continue
        friends = {label}
        for link in links:
            if link["order"] == "continuous" and label in link["tracks"]:
                friends.update(link["tracks"])
        own = np.isin(segment[sl], list(friends)) & (ids[sl] == p)
        ok = (ids[sl] == p) & surface[sl] & opaque[sl]
        light, a1, b1 = lab[sl].transpose(2, 0, 1)
        neutral = (a1 < 14) & (light > 65) & (abs(b1) < 16) & (tone[sl] < 11.6) & ok
        d = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
        band = (d < 0.85 * ext) & (d > 1) & ok
        if band.sum() < 15 or np.mean(neutral[band]) < 0.63:
            continue
        center = np.median(lab[sl][core], 0)
        color = to_lab(np.float32(row["axis_rgb"])[None, None, :] / 255)[0, 0]
        shared = len(friends) > 1
        tip = color[1] < 16 and np.median(tone[sl][core]) > (color[1] + 0.72 * color[2] + 6)
        skew = shared and color[1] < 37 and center[2] < 0 and h > 2.5 * w and center[1] > 21
        if not (tip or skew):
            continue
        if (tone[sl][core] > 53).mean() > 0.41:
            continue
        # At low resolution a crossing at one end may touch the same
        # connected colour island. Retain that end, and use only a large
        # coherent interior on the proven continuous tracks.
        clipped = False
        disputed = edges[sl] | cross[sl] | ~own
        if (
            skew
            and short * 0.0015 < 2
            and cross[sl][core].any()
            and np.mean(neutral[band]) > 0.83
            and (disputed & core).sum() <= 0.25 * a
        ):
            inner = core & ~disputed
            _, fragments, sizes, _ = cv2.connectedComponentsWithStats(np.uint8(inner))
            k = int(np.argmax(sizes[1:, 4])) + 1
            if sizes[k, 4] < 0.95 * inner.sum():
                continue
            core = fragments == k
            d = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
            clipped = True
        if (core & own).sum() < a * 0.54 or not ok[core].all() or cross[sl][core].any():
            continue
        if (core & (segment[sl] != 0) & ~own).sum() > max(4, a * 0.055):
            continue
        ink_fraction = np.mean(ink[sl][core] >= 0.09)
        if ink_fraction > 0.10 and (
            a / (short**2) < 0.000060
            or not tip
            or np.mean(neutral[band]) < 0.8
            or center[0] < 70
            or center[2] < 0
        ):
            continue
        source = neutral & own & (d > 1.2) & (ink[sl] < 0.09)
        if source.sum() < max(18, a * 0.25):
            continue
        reference = np.median(lab[sl][source], 0)
        offset = np.linalg.norm(center[1:] - reference[1:])
        if offset < 6 or (reference[0] - center[0] > 31 and not skew):
            continue
        # avoid the outline & gaps, allowing a whole contamination with some unnamed pixels
        border = cv2.distanceTransform(np.pad(np.uint8(opaque[sl]), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        inside = ease((border - 0.95) / max(1.0, 0.00094 * short))
        inset = cv2.distanceTransform(np.uint8(ok), cv2.DIST_L2, 5)
        if ink_fraction > 0.10:
            inset = clearance[sl]
        if np.median(inset[core]) < max(1.65, 0.0021 * short):
            continue
        if np.percentile(tone[sl][core], 85) > 59 or np.mean(border[core] <= max(1.0, 0.0014 * short)) > 0.3:
            continue
        if (edges[sl] & core).sum() > 0.09 * a:
            continue
        if skew:
            # Taper the mask before the material edge.
            inside *= ease(
                (cv2.distanceTransform(np.uint8((ids[sl] == p) & ~cross[sl]), cv2.DIST_L2, 5) - 0.6)
                / max(2.5, 0.0034 * short)
            )
        safe = ok & ~cross[sl] & ~edges[sl] & (own | (segment[sl] == 0))
        if clipped:
            safe &= own
        if safe[core].mean() < 0.89:
            continue
        receptive = (d <= 4) & safe
        donors = source & ~receptive
        if donors.sum() < 18:
            continue
        val = interpolate(lab[sl], receptive, donors, 130)
        if np.min(val[receptive, 0]) < 25:
            continue
        difference = light - val[:, :, 0]
        strength = ease((tone[sl] - (val[:, :, 1] + 0.72 * val[:, :, 2]) - 1.3) / 5) * receptive * inside
        strength *= ease((3.5 - d) / 2.2)
        if skew:
            val[:, :, 0] += difference * 0.62
            strength *= 0.7
        else:
            val[:, :, 0] += difference * 0.11
        strength *= ease((a1 - 5) / 4)
        if not skew:
            # Faint traces at a cloth edge diminish only into the stained material.
            strength *= ease((inset - 1) / max(1.25, 0.00165 * short))
            if center[0] > reference[0]:
                strength *= 0.6
        strength *= ease((cv2.distanceTransform(np.uint8(safe), cv2.DIST_L2, 5) - 0.45) / 2.5)
        strength *= allowed[sl]
        strength[strength < 0.04] = 0
        patches(
            fields,
            "hair_patch",
            p,
            "hair",
            grid,
            (x0, y0),
            rgb[sl],
            val,
            strength,
            {
                "purpose": "foreign warm island",
                "trimmed_crossing": clipped,
                "lock": label,
                "support_tracks": sorted(map(int, friends)),
                "reference_lab": reference.astype(float).round(3).tolist(),
                "ink_fraction": round(float(ink_fraction), 3),
            },
        )


def tips(fields, rgb, lab, ids, names, locks, tracks, edges, opaque, allowed, grid, roles, *, family=None):
    """Find the same fault continuing onto the paler end of a previously dyed lock."""
    light = lab[..., 0]
    unit = min(ids.shape)
    carrier = set()
    reserved = np.zeros_like(opaque)
    for f in fields:
        if f.action != "hair_line":
            continue
        x, y, r, b = f.box
        sl = np.s_[y:b, x:r]
        reserved[sl] |= f.mask()
        keys, counts = np.unique(locks[sl][f.mask()], return_counts=True)
        carrier.update(
            int(k) for k, n in zip(keys, counts) if k and n > max(0.12 * f.mask().sum(), 0.00002 * unit**2)
        )
    if not carrier:
        return
    hair = opaque & np.isin(ids, [p for p, t in names.items() if t == "hair"])
    family = family or dye_family.measure(rgb, hair)
    if family is None:
        return
    hi, lo, other = family.axes(rgb)
    saturation = (hi - lo) * (255 / family.exposure)
    span = family.high - family.low
    same = family.near(hi * 255, lo * 255, other * 255)
    keyed = {row["id"]: row for row in tracks if row["id"] in carrier and not row.get("interlaced")}
    mask = (
        (light > 97 * family.exposure**0.75 - 16)
        & (np.ptp(rgb, axis=2) < span * 0.40 * family.exposure / 255)
        & same
        & opaque
        & ~np.isin(roles, [hair_material.PALE, hair_material.GROUP])
    )
    mask &= np.isin(ids, [p for p, t in names.items() if t == "hair"])
    count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    for i in range(1, count):
        x, y, w, h, size = map(int, stats[i])
        if size < max(6, 0.000002 * unit**2) or not 0.004 * unit < max(w, h) < 0.075 * unit:
            continue
        offset, sl = _pad(stats[i], max(10, round(unit * 0.014)))
        core = cc[sl] == i
        if reserved[sl][core].any() or edges[sl][core].any():
            continue
        k = int(np.bincount(locks[sl][core]).argmax())
        row = keyed.get(k)
        if not row or len(row["axis"]) < 3:
            continue
        part = row["part_id"]
        owned = (locks[sl] == k) & (ids[sl] == part) & opaque[sl]
        if np.mean(owned[core]) < 0.90:
            continue
        support = float(np.mean((saturation[sl][owned] > 0.52 * span) & same[sl][owned]))
        if support < 0.85:
            continue
        yy, xx = np.where(core)
        var, vec = np.linalg.eigh(np.cov([xx, yy]))
        if var[1] < 24 * var[0]:
            continue
        path = np.array(row["axis"])
        j = np.linalg.norm(path - np.array([x + w / 2, y + h / 2]), axis=1).argmin()
        axis = np.gradient(path, axis=0)[j]
        agreement = float(abs(axis @ vec[:, -1]) / max(1e-5, np.linalg.norm(axis)))
        if agreement < 0.937:
            continue
        value = hi[sl] * (255 / family.exposure)
        field = (
            owned
            & ~edges[sl]
            & ~reserved[sl]
            & ~np.isin(roles[sl], [hair_material.PALE, hair_material.GROUP])
        )
        seed = cv2.dilate(np.uint8(core), np.ones((7, 7), np.uint8)) > 0
        film = seed & field & (value > family.high - 14) & same[sl]
        banks = field & ~seed & (saturation[sl] > 0.50 * span) & (value > family.high - 16) & same[sl]
        if banks.sum() < max(12, size):
            continue
        colour = interpolate(rgb[sl], film, banks, 72)
        coverage = ease((lo[sl] - colour[..., family.order[1]]) / 0.03)
        distance = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, 5)
        coverage *= film * allowed[sl] * ease((3.4 - distance) / 2.1)
        patches(
            fields,
            "hair_line",
            part,
            "hair",
            grid,
            offset,
            rgb[sl],
            colour,
            coverage,
            {
                "purpose": "isolated streak on the turning face of a dyed tip",
                "lock": k,
                "dye_channels": list(family.order),
                "dye_support": round(support, 3),
                "tangent_agreement": round(agreement, 3),
                "carrier_rgb": np.rint(255 * np.median(rgb[sl][banks], 0)).astype(int).tolist(),
            },
            direct=True,
        )


def fork_colour(
    fields, rgb, lab, ids, names, locks, tracks, links, dividers, ink, opaque, allowed, roles, grid
):
    """A compact warm island may touch two pale surfaces. Sample each side independently."""
    light, red, blue = lab.transpose(2, 0, 1)
    unit = min(light.shape)
    warm = red + 0.72 * blue
    hair = opaque & np.isin(ids, [k for k, v in names.items() if v == "hair"])
    seed = (warm > 11.4) & (red > 11) & (light > 73) & (red < 37) & (blue < 10) & hair
    rows = {p["id"]: p for p in tracks if not p.get("interlaced")}
    div = {tuple(t["tracks"]): t for t in links if t["order"] == "divider"}
    count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(seed))
    for i in range(1, count):
        _x, _y, w, h, size = map(int, stats[i])
        if size < max(16, unit**2 * 0.000011) or max(w, h) > unit * 0.05 or min(w, h) < 3 or h < w * 1.25:
            continue
        offset, sl = _pad(stats[i], max(8, round(unit * 0.012)))
        mask = cc[sl] == i
        if np.mean(roles[sl][mask] == hair_material.PALE) < 0.94 or not dividers[sl][mask].any():
            continue
        temp = locks[sl]
        sides = np.unique(temp[mask])
        if len(sides) != 2 or tuple(sides) not in div or not all(int(k) in rows for k in sides):
            continue
        a, b = map(int, sides)
        part = rows[a]["part_id"]
        if rows[b]["part_id"] != part or names.get(part) != "hair":
            continue
        pair = div[a, b]
        if (
            pair["tangent_agreement"] < 0.91
            or pair["median_depth_gap"] is None
            or pair["median_depth_gap"] > 0.04
        ):
            continue
        dist = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
        white = (light[sl] > 91) & (red[sl] < 9) & hair[sl] & (ink[sl] < 0.09)
        banks = (dist > 0) & (dist < max(5, unit * 0.004)) & hair[sl]
        if not banks.any() or white[banks].mean() < 0.83:
            continue
        # Only borrow values within the same lock. Never cross the opaque divider.
        tone = lab[sl].copy()
        alpha = np.zeros_like(dist)
        for k in (a, b):
            own = (temp == k) & (ids[sl] == part) & hair[sl]
            source = own & white & banks
            if source.sum() < max(12, 0.22 * size):
                break
            film = own & (dist < 3.5) & (light[sl] > 74) & (roles[sl] == hair_material.PALE)
            ref = np.median(lab[sl][source], 0)
            blend = ease((red[sl] - ref[1] - 0.8) / 2.5) * ease((light[sl] - 74.0) / 7.0)
            blend *= ease((3.3 - dist) / 1.8)
            tone[film] = ref
            alpha[film] = blend[film]
        else:
            patches(
                fields,
                "hair_patch",
                part,
                "hair",
                grid,
                offset,
                rgb[sl],
                tone,
                alpha * allowed[sl],
                {
                    "purpose": "local warm fleck at a pale hair fork",
                    "support_tracks": [a, b],
                    "lock": a,
                    "bilateral": True,
                },
            )
