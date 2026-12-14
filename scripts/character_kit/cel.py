"""Edge-aware colour simplification in linear light and palette-constrained rendering."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import colourspace as cs
from .observe import hex_value
from .surfaces import ID


def bilateral(linear, valid, ids, alpha, radius, sigma):
    """Joint bilateral. Lab/position set weights and linear RGB supplies colour."""
    h, w = valid.shape
    lab = cs.lab(linear)
    dst = linear.copy()
    delta = np.zeros_like(linear)
    mass = np.ones((h, w), np.float32)
    for y in range(-radius, radius + 1):
        for x in range(-radius, radius + 1):
            d = x * x + y * y
            if d == 0 or d > radius * radius:
                continue
            a = np.s_[max(-y, 0) : h - max(y, 0), max(-x, 0) : w - max(x, 0)]
            b = np.s_[max(y, 0) : h - max(-y, 0), max(x, 0) : w - max(-x, 0)]
            good = valid[a] & valid[b] & (ids[a] == ids[b])
            diff = lab[a] - lab[b]
            err = np.einsum("...i,...i->...", diff, diff)
            f = np.exp(-err / (2 * sigma * sigma) - d / (2 * (radius * 0.6) ** 2))
            f *= alpha[b] * good
            delta[a] += f[:, :, None] * (linear[b] - linear[a])
            mass[a] += f
    dst += delta / mass[:, :, None]
    return np.clip(dst, 0.0, 1.0)


def guided(linear, valid, ids, alpha, radius, sigma):
    """Masked local linear regression using linear-light luminance as the guide."""
    out = linear.copy()
    lum = np.einsum("...i,i->...", linear, cs.RGB_XYZ[1].astype("f"))
    size = (2 * radius + 1,) * 2
    for k in np.unique(ids[valid]):
        region = (ids == k) & valid
        x, y, w, h = cv2.boundingRect(np.uint8(region))
        sl = np.s_[y : y + h, x : x + w]
        weights = region[sl] * alpha[sl]

        def sums(v):
            return cv2.boxFilter(v, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)

        normal = np.maximum(sums(weights), 1e-6)

        def mean(v, weights=weights, normal=normal):
            return sums(weights * v) / normal

        I = lum[sl]
        mu = mean(I)
        var = np.maximum(0, mean(I * I) - mu * mu)
        for j in range(3):
            p = linear[sl][:, :, j]
            avg = mean(p)
            slope = (mean(I * p) - mu * avg) / (var + (sigma / 150) ** 2)
            result = mean(slope) * I + mean(avg - slope * mu)
            out[sl][:, :, j] = np.where(region[sl], result, p)
    return np.clip(out, 0.0, 1.0)


def smooth(raw, ids, locked, method="bilateral", radius=3, sigma=5.5):
    if method not in ("none", "bilateral", "guided", "both") or not 1 <= radius <= 10 or not 0 < sigma <= 40:
        raise ValueError("Invalid filter, radius or Lab range scale")
    if ids.shape != raw.shape[:2] or locked.shape != ids.shape:
        raise ValueError("Smoothing masks must match the picture")
    if method == "none":
        return raw.copy()
    out = raw.copy()
    h, w = ids.shape
    # Process fixed-height slabs with the full receptive field on either
    # side. The transparent RGB values have no vote, even at tile edges.
    limit = np.iinfo(raw.dtype).max
    r = min(min(h, w) - 1, radius)
    if r < 1:
        return out
    for y in range(0, h, 336):
        last = min(y + 336, h)
        top = max(0, y - r * 3 - 4)
        sl = np.s_[top : min(h, last + r * 3 + 4)]
        src = raw[sl]
        lin = cs.decode(src[:, :, :3])
        alpha = cs.unit(src[:, :, 3])
        valid = (alpha > 0.22) & ~locked[sl]
        if not valid.any():
            continue
        L = cs.lab(lin)[:, :, 0]
        L[alpha <= 0.22] = 0
        # Keep the trough of an ink stroke, not the little variations
        # of its neighbouring fill. Avoid dark-line bleed at antialias ramps.
        dark = cv2.morphologyEx(L, cv2.MORPH_BLACKHAT, np.ones((5, 5), np.uint8)) > 7
        valid &= ~dark
        src_work = lin
        if method in ("bilateral", "both"):
            src_work = bilateral(src_work, valid, ids[sl], alpha, r, sigma)
        if method in ("guided", "both"):
            src_work = guided(src_work, valid, ids[sl], alpha, r, sigma)
        core = np.s_[y - top : last - top]
        allow = valid[core]
        corrected = cs.encode(src_work[core][allow])
        out[y:last, :, :3][allow] = np.rint(corrected * limit).astype(raw.dtype)
    return out


def representative(raw, max_points=90000):
    """Uniform coverage plus a minority sample of rare colour bins."""
    a = raw.reshape(-1, 4)
    peak = np.iinfo(raw.dtype).max
    pos = np.flatnonzero(a[:, 3] >= peak * 0.72)
    if not len(pos):
        pos = np.flatnonzero(a[:, 3])
    if not len(pos):
        raise ValueError("Empty foreground")
    rgb = a[pos[:: max(1, int(np.ceil(len(pos) / (max_points * 3))))], :3]
    u = np.uint32((cs.unit(rgb) * 31).round())
    bin_key = (u[:, 0] << 10) | (u[:, 1] << 5) | u[:, 2]
    _, first = np.unique(bin_key, return_index=True)
    step = max(1, int(np.ceil(len(rgb) / max_points)))
    # Retain some weight for a few small but meaningful colours such as
    # jewellery and eye glints. Deterministic, no process-wide RNG changes.
    pt = np.concatenate([rgb[::step], rgb[first], rgb[first]])
    return cs.lab(cs.decode(pt)).astype("f")


def _seeds(samples, count, anchors):
    # One stable, bounded subset of mandatory local colours leaves room for
    # line and shadow tones even in a very small palette.
    locked = []
    if len(anchors):
        slots = min(len(anchors), count // 2)
        remain = np.array(anchors, dtype="f")
        for _ in range(slots):
            if not locked:
                j = 0
            else:
                d = cKDTree(locked).query(remain)[0]
                if d.max() < 1:
                    break
                j = int(np.argmax(d))
            locked.append(remain[j])
            remain = np.delete(remain, j, axis=0)
    centers = list(locked)
    if not centers:
        centers.append(np.median(samples, 0))
    rng = np.random.default_rng(197204)
    mindist = cKDTree(centers).query(samples)[0] ** 2
    while len(centers) < count:
        mass = float(mindist.sum())
        if mass < 0.01:
            break
        k = int(rng.choice(len(samples), p=mindist / mass))
        centers.append(samples[k])
        delta = samples - samples[k]
        mindist = np.minimum(mindist, np.einsum("ij,ij->i", delta, delta))
    return np.float32(centers), len(locked)


def fit(samples, count, hex_anchors=()):
    """Constrained Lloyd K-means in perceptual coordinates, fitted once per batch."""
    if not 2 <= count <= 256:
        raise ValueError("Use two to 256 colours")
    if samples.ndim != 2 or samples.shape[1] != 3 or not len(samples) or not np.isfinite(samples).all():
        raise ValueError("No finite colour samples")
    anchor = np.asarray([list(bytes.fromhex(v.lstrip("#"))) for v in hex_anchors], np.uint8).reshape(-1, 3)
    anchors = cs.lab(cs.decode(anchor))
    centers, fixed = _seeds(samples, count, anchors)
    for _ in range(35):
        groups = cKDTree(centers).query(samples)[1]
        n = np.bincount(groups, minlength=len(centers))
        update = centers.copy()
        good = n > 0
        good[:fixed] = False
        for c in range(3):
            sums = np.bincount(groups, weights=samples[:, c], minlength=len(centers))
            update[good, c] = sums[good] / n[good]
        err = np.max(np.abs(update - centers))
        centers = update
        if err < 0.015:
            break
    rgb = cs.encode(cs.gamut(centers)[0])
    return np.unique(np.uint8(np.rint(rgb * 255)), axis=0)


def _skin_planes(ids, valid, values, palette, labels):
    """Share a base swatch only where skin has compatible lighting."""
    groups = []
    for key in ("leg_left", "leg_right", "leg", "arm"):
        at = np.flatnonzero((ids == ID[key]) & valid)
        if len(at) < 120:
            continue
        rgb = values.reshape(-1, 3)[at]
        peak = np.percentile(rgb[:, 0], 79)
        anchor = np.median(rgb[rgb[:, 0] >= peak - 3], axis=0)
        for base, sub in groups:
            if np.linalg.norm(anchor - base) < 6:
                sub.append(at)
                break
        else:
            groups.append((anchor, [at]))
    for _, group in groups:
        coords = np.concatenate(group)
        points = values.reshape(-1, 3)[coords]
        light = points[:, 0]
        dark = np.percentile(light, 79) - light
        # Group a smooth lighting plane without transferring another
        # limb's shadow boundary. Small unsupported accents stay intact.
        centers = []
        for low, high in ((-6, 6.3), (6.3, 16.5), (16.5, 28), (28, 37)):
            on = (dark > low) & (dark <= high)
            if on.sum() < 60:
                continue
            center = np.median(points[on], axis=0)
            if all(np.linalg.norm(center - q) >= 9 for q in centers):
                centers.append(center)
        if centers:
            subset = cKDTree(palette).query(centers)[1]
            dist, index = cKDTree(palette[subset]).query(points)
            ok = (dist < 11) & (dark >= -6) & (dark < 37)
            labels.ravel()[coords[ok]] = subset[index[ok]]


def _flat_regions(clean, locked, ids, index, palette):
    """Eliminate palette chatter inside a continuous coloured surface."""
    valid = (clean[:, :, 3] >= 0.83 * np.iinfo(clean.dtype).max) & ~locked
    kernel = np.ones((3, 3), np.uint8)
    smooth = valid & (cv2.erode(ids, kernel) == cv2.dilate(ids, kernel))
    values = cs.lab(cs.decode(clean[:, :, :3]))
    values[~valid] = 0
    span = np.zeros_like(ids, dtype="f")
    for channel in np.moveaxis(values, -1, 0):
        span += np.square(cv2.dilate(channel, kernel) - cv2.erode(channel, kernel))
    smooth &= span < 6.2**2
    size = max(48, int(0.00006 * index.size))
    _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(smooth), connectivity=4)
    # Use a small local subset of the shared palette, anchored on the
    # actual colour distribution of each contiguous flat region.
    for j in np.flatnonzero(stats[1:, 4] > size) + 1:
        x, y, w, h, count = stats[j]
        sel = np.s_[y : y + h, x : x + w]
        m = cc[sel] == j
        support = np.bincount(index[sel][m], minlength=len(palette))
        selected_pixels = values[sel][m]
        selected_labels = index[sel][m]
        centers = []
        mass = []
        chosen = []
        for idx in np.argsort(-support, kind="stable"):
            if support[idx] < max(9, 0.026 * count):
                break
            center = np.mean(selected_pixels[selected_labels == idx], axis=0)
            if chosen:
                # Two adjacent palette cells can both describe a continuous
                # light plane. Update its centre using all their samples, so
                # a rare skin swatch cannot form an island inside pale hair.
                d = np.minimum(
                    np.linalg.norm(palette[chosen] - palette[idx], axis=1) / 9,
                    np.linalg.norm(np.array(centers) - center, axis=1) / 7.1,
                )
                at = int(d.argmin())
                if d[at] < 1:
                    mass[at] += support[idx]
                    centers[at] += (center - centers[at]) * (support[idx] / mass[at])
                    continue
            centers.append(center)
            chosen.append(int(idx))
            mass.append(support[idx])
        if not chosen:
            continue
        lut = np.unique(cKDTree(palette).query(centers)[1])
        dist, nn = cKDTree(palette[lut]).query(values[sel][m])
        nearby = dist < 12
        labels = index[sel][m]
        labels[nearby] = lut[nn[nearby]]
        index[sel][m] = labels
    # Majority filtering only on low-gradient interiors of one material.
    unit = max(2, min(7, round(max(ids.shape) / 540)))
    for r in (unit, 2 * unit, unit):
        win = (2 * r + 1,) * 2
        core = smooth & (cv2.erode(ids, np.ones(win, np.uint8)) == cv2.dilate(ids, np.ones(win, np.uint8)))
        winner = np.zeros_like(index)
        score = np.zeros_like(index, dtype=np.uint16)
        for idx in np.unique(index[valid]):
            s = cv2.boxFilter(
                np.uint8((index == idx) & valid),
                cv2.CV_16U,
                win,
                normalize=False,
                borderType=cv2.BORDER_CONSTANT,
            )
            ok = s > score
            score[ok] = s[ok]
            winner[ok] = idx
        y, x = np.where(core & (score > 0.54 * win[0] * win[1]) & (winner != index))
        use = np.linalg.norm(palette[winner[y, x]] - values[y, x], axis=1) < 10
        index[y[use], x[use]] = winner[y[use], x[use]]
    _skin_planes(ids, valid, values, palette, index)


def _check_boundaries(clean, labels, nearest, palette, locked):
    """Reconsider only pixels reassigned by plane smoothing.

    Compare the nearest original swatch with the plane label at each
    position. Neighbours supply contrast evidence, never a replacement
    colour. Alternating parities keep adjacent decisions independent.
    """
    solid = clean[:, :, 3] >= 0.85 * np.iinfo(clean.dtype).max
    h, w = solid.shape
    yy, xx = np.nonzero(solid & ~locked & (labels != nearest))
    changed = 0
    for parity in (0, 1):
        positions = np.flatnonzero((xx + yy) % 2 == parity)
        for start in range(0, len(positions), 120000):
            ix = positions[start : start + 120000]
            y, x = yy[ix], xx[ix]
            prev = palette[labels[y, x]]
            new = palette[nearest[y, x]]
            reference = cs.lab(cs.decode(clean[y, x, :3]))
            safe = np.ones(len(y), bool)
            improvement = np.zeros(len(y), np.float32)
            for dy, dx in ((0, -1), (0, 1), (1, 0), (-1, 0)):
                j, i = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
                valid = solid[j, i] & ((j != y) | (i != x))
                neighbour = palette[labels[j, i]]
                gap = np.linalg.norm(reference - cs.lab(cs.decode(clean[j, i, :3])), axis=1)
                old = np.linalg.norm(prev - neighbour, axis=1)
                alt = np.linalg.norm(new - neighbour, axis=1)
                strong = valid & (gap >= 6.5)
                smooth = valid & (gap < 3.5)
                # Veto buying a line on one side at the cost of a new
                # seam on the other, or flattening a genuine stroke.
                safe &= ~(smooth & (alt > old + 1) & (alt > 5.5))
                safe &= ~(strong & (old > alt + 1) & (alt < 0.5 * gap))
                improvement += np.where(strong, np.minimum(alt, gap) - np.minimum(old, gap), 0)
                improvement += np.where(smooth, np.maximum(0, old - 5) - np.maximum(0, alt - 5), 0)
            take = safe & (improvement > 2.5)
            labels[y[take], x[take]] = nearest[y[take], x[take]]
            changed += int(take.sum())
    return changed


def quantize(clean, palette, locked, *, resample=1.0, regularize=True, ids=None, adaptive=False):
    if not 0.9 <= resample <= 1:
        raise ValueError("Nearest scale must lie in [0.9,1]")
    if len(palette) < 1 or len(palette) > 256:
        raise ValueError("Invalid palette")
    h, w = clean.shape[:2]
    alpha = clean[:, :, 3]
    visible = alpha > 0
    lab = cs.lab(cs.decode(palette))
    tree = cKDTree(lab)
    index = np.zeros((h, w), np.uint8)
    coords = np.flatnonzero(visible)
    valid = (alpha >= np.iinfo(alpha.dtype).max * 0.8) & ~locked
    # Only alternate between the closest two actual palette labels. Strong
    # ink edges and protected details do not take part in the spatial vote.
    refine = regularize and len(lab) > 1
    other = np.zeros_like(index)
    penalty = np.zeros((h, w), np.float32)
    for j in range(0, len(coords), 150000):
        ix = coords[j : j + 150000]
        points = cs.lab(cs.decode(clean.reshape(-1, 4)[ix, :3]))
        d, label = tree.query(points, k=2 if refine else 1)
        if refine:
            index.ravel()[ix] = label[:, 0]
            other.ravel()[ix] = label[:, 1]
            penalty.ravel()[ix] = d[:, 1] ** 2 - d[:, 0] ** 2
        else:
            index.ravel()[ix] = label
    changed = 0
    if refine:
        nearest = index.copy() if adaptive else None
        # Remove isolated high-frequency choices while leaving deliberate
        # small accents in place. Exclude an alternative across a strong edge.
        can_move = valid & (penalty < 20)
        sy, sx = np.where(can_move)
        mask = (sy > 0) & (sx > 0) & (sy < h - 1) & (sx < w - 1)
        sy, sx = sy[mask], sx[mask]
        src = index[sy, sx]
        dst = other[sy, sx]
        small = np.linalg.norm(lab[src] - lab[dst], axis=1) < 12
        for k in (0, 1):
            same = np.zeros(len(sy), np.int16)
            alternate = same.copy()
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)):
                n = index[sy + dy, sx + dx]
                eligible = visible[sy + dy, sx + dx]
                if ids is not None:
                    eligible &= ids[sy + dy, sx + dx] == ids[sy, sx]
                same += eligible & (n == src)
                alternate += eligible & (n == dst)
            move = (
                small
                & (((sx + sy) % 2) == k)
                & (alternate >= 5)
                & ((alternate - same) * 3.5 > penalty[sy, sx])
            )
            index[sy[move], sx[move]] = dst[move]
        if ids is not None:
            # Honour real seams in the source. Weak shifts across the
            # white / coloured split are not a seam on translucent cloth.
            lanes = ids.copy()
            lanes[np.isin(ids, [ID["coloured_cloth"], ID["draped_cloth"]])] = ID["white_cloth"]
            _flat_regions(clean, locked, lanes, index, lab)
        if adaptive:
            changed = _check_boundaries(clean, index, nearest, lab, locked)
    if resample != 1:
        size = (max(1, round(w * resample)), max(1, round(h * resample)))
        tmp = cv2.resize(index, size, interpolation=cv2.INTER_NEAREST_EXACT)
        trial = cv2.resize(tmp, (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        core = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if ids is not None:
            small_ids = cv2.resize(ids, size, interpolation=cv2.INTER_NEAREST_EXACT)
            core &= cv2.resize(small_ids, (w, h), interpolation=cv2.INTER_NEAREST_EXACT) == ids
        # Leave the curve antialiasing and the ink endpoints undisturbed.
        change = core & (np.linalg.norm(lab[trial] - lab[index], axis=2) < 9)
        index[change] = trial[change]
    out = clean.copy()
    scale = np.iinfo(clean.dtype).max // 255
    out[visible, :3] = palette[index[visible]].astype(clean.dtype) * scale
    if not np.array_equal(out[:, :, 3], alpha):
        raise RuntimeError("Changed alpha")
    hist = np.bincount(index[visible], minlength=len(palette))
    return (
        out,
        index,
        {
            "used": int(np.sum(hist > 0)),
            "palette": [hex_value(v) for v in palette],
            "counts": hist.tolist(),
            "alpha_changes": 0,
            "nearest_scale": resample,
            "boundary_reassignments": changed,
            "solid_pixels": int(valid.sum()),
            "palette_scope": "Nonzero-alpha straight RGB, alpha retained at native precision",
        },
    )


def restore_edges(flat, filtered, locked, ids):
    """Recover narrow antialias ramps without smoothing the flat paint planes.

    Use light-linear interpolation only where the source actually had an
    edge. Eyes, thin strokes and the explicit protection mask are copied.
    """
    if flat.shape != filtered.shape or ids.shape != flat.shape[:2] or locked.shape != ids.shape:
        raise ValueError("Misaligned cel rendering")
    result = flat.copy()
    limit = np.iinfo(flat.dtype).max
    h = flat.shape[0]
    kernel = np.ones((3, 3), np.uint8)
    for start in range(0, h, 320):
        lo = max(0, start - 6)
        hi = min(h, start + 326)
        block = filtered[lo:hi]
        visible = block[:, :, 3] > 0
        solid = block[:, :, 3] >= limit * 0.9
        material = ids[lo:hi]
        linear = cs.decode(block[:, :, :3])
        light = cs.lab(linear)[:, :, 0].copy()
        light[~visible] = 0
        rise = cv2.dilate(light, kernel) - cv2.erode(light, kernel)
        edge = np.clip((rise - 2.2) / 11.0, 0, 1)
        # If quantization creates a new boundary through a smooth cheek,
        # preserve only that low-detail facial plane with the eye aperture.
        face = (material == ID["face"]) & solid
        if face.any():
            near = cv2.GaussianBlur(np.float32(face), (0, 0), 1.2)
            edge = np.maximum(edge, np.clip(1.55 * near, 0, 1))
        edge = np.maximum(edge, cv2.GaussianBlur(locked[lo:hi].astype("f"), (0, 0), 0.85))
        edge = np.maximum(edge, cv2.GaussianBlur(edge, (0, 0), 0.55) * 0.84)
        edge[locked[lo:hi] | ~solid] = 1
        core = np.s_[start - lo : min(h, start + 320) - lo]
        amount = edge[core]
        put = result[start : start + len(amount), :, :3]
        original = block[core][:, :, :3]
        copy = amount >= 0.999
        put[copy] = original[copy]
        ramp = (amount > 0.01) & ~copy
        if ramp.any():
            paint = cs.linear_mix(put[ramp], original[ramp], amount[ramp])
            put[ramp] = np.rint(paint * limit).astype(flat.dtype)
    if not np.array_equal(filtered[locked], result[locked]) or not np.array_equal(
        filtered[:, :, 3], result[:, :, 3]
    ):
        raise RuntimeError("Detail or alpha changed")
    return result


def _transition_weights(original, detail, visible, solid, radius, broad):
    """Look for jumps absent from the source, including polygon cut lines."""
    lab = cs.lab(cs.decode(original))
    flat = cs.lab(cs.decode(detail))
    seams = np.zeros_like(solid)
    borders = np.zeros_like(solid)
    strokes = np.zeros_like(solid)
    for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        valid = solid[a] & solid[b]
        gap = np.linalg.norm(lab[a] - lab[b], axis=2)
        rendered = np.linalg.norm(flat[a] - flat[b], axis=2)
        extra = rendered - gap
        artificial = valid & (gap < 3.3) & (extra > 4.2)
        cut = valid & (visible[a] != visible[b]) & (gap < 3.3) & (extra > 1.1)
        # A narrow chromatic mark may have no luminance edge at all.
        lost = valid & (gap >= 5.5) & (rendered < 0.6 * gap)
        for part in (a, b):
            seams[part] |= artificial
            # A large palette jump across a smooth value ramp needs
            # more room than a one-code transition near a cel contour.
            borders[part] |= cut | (artificial & (extra > 12))
            strokes[part] |= lost

    def taper(mask, width):
        if not mask.any():
            return np.zeros_like(mask, np.float32)
        distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
        t = np.clip(1 - distance / width, 0, 1)
        return t * t * (3 - 2 * t)

    ramp = np.maximum(taper(seams, radius), taper(borders, broad))
    return np.maximum(ramp, taper(strokes, 2)), seams | borders, strokes


def reconcile_detail(detail, filtered, calibrated, locked, visible):
    """Recover only unsupported transitions, sampling the same source coordinate.

    Exact visible-layer pixels are already present. Fade outwards on the
    *unlocked* side. No blur kernel mixes a foreground object and a layer
    behind it, and the strict palette asset is never modified.
    """
    h, w = detail.shape[:2]
    if (
        filtered.shape != detail.shape
        or calibrated.shape != detail.shape
        or (locked.shape != (h, w) or visible.shape != (h, w))
    ):
        raise ValueError("Misaligned transition inputs")
    radius = int(np.clip(round(max(h, w) / 480), 2, 6))
    broad = radius * 4
    peak = np.iinfo(detail.dtype).max
    out = detail.copy()
    seams = strokes = changed = 0
    for start in range(0, h, 320):
        last = min(h, start + 320)
        lo = max(0, start - broad - 2)
        section = np.s_[lo : min(h, last + broad + 2)]
        core = np.s_[start - lo : last - lo]
        block = detail[section]
        solid = block[:, :, 3] >= 0.9 * peak
        if not solid.any():
            continue
        r, edge, weak = _transition_weights(
            calibrated[section, :, :3], block[:, :, :3], visible[section], solid, radius, broad
        )
        usable = solid[core] & ~locked[start:last] & ~visible[start:last]
        seams += int((edge[core] & usable).sum())
        strokes += int((weak[core] & usable).sum())
        m = usable & (r[core] > 0)
        if not m.any():
            continue
        old = block[core][m, :3]
        target = filtered[start:last][m, :3]
        recover = weak[core][m]
        target[recover] = calibrated[start:last][m, :3][recover]
        result = np.rint(cs.linear_mix(old, target, r[core][m]) * peak).astype(detail.dtype)
        changed += int(np.any(old != result, axis=1).sum())
        out[start:last, :, :3][m] = result
    return out, {
        "seam_pixels": seams,
        "stroke_pixels": strokes,
        "changed_pixels": changed,
        "radius": radius,
        "layer_radius": broad,
    }
