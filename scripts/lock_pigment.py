"""Look for faint pigment *after* solving hair direction and occlusion.

A connected part may contain several differently shaded locks. Samples here
have a common track, a continuous light/depth zone and opposed directions.
Coordinates of every final donor are kept for independent replay checks.
"""

from __future__ import annotations

import cv2
import numpy as np
from colour_field import ease, patches
from hair_material import DYE
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree
from studio_grid import slices


def _slope(track, x, y):
    """Return a local unit tangent in XY, including horizontal tracks."""
    axis = np.asarray(track["axis"], float)
    main = int(track.get("scan_axis", "y") == "y")
    axis = axis[np.argsort(axis[:, main])]
    pos, ix = np.unique(axis[:, main], return_index=True)
    if len(pos) < 2:
        return None
    q = (x, y)[main]
    reach = max(2, 0.35 * track["median_width"])
    side = axis[ix, 1 - main]
    left = np.clip(q - reach, pos[0], pos[-1])
    right = np.clip(q + reach, pos[0], pos[-1])
    v = (np.interp(right, pos, side) - np.interp(left, pos, side)) / np.maximum(1, right - left)
    axes = np.column_stack([np.ones_like(v), v])
    if main:
        axes = axes[:, ::-1]
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


def _zones(mask, lab, depth):
    # A rapid value or depth step blocks sampling across a cast shadow,
    # even when the colours look similar on its two banks.
    fence = np.zeros_like(mask)
    for axis in (0, 1):
        a, b = (np.s_[:-1, :], np.s_[1:, :]) if not axis else (np.s_[:, :-1], np.s_[:, 1:])
        edge = (
            mask[a]
            & mask[b]
            & ((abs(lab[a][..., 0] - lab[b][..., 0]) > 9.5) | (abs(depth[a] - depth[b]) > 0.028))
        )
        fence[a] |= edge
        fence[b] |= edge
    _n, zones, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask & ~fence), connectivity=4)
    valid = stats[:, 4] >= 35
    valid[0] = False
    return np.where(valid[zones], np.cumsum(valid)[zones], 0).astype(np.int32), int(valid.sum())


def _responses(zones, lab, tangent, reach):
    """Two-sided longitudinal support suppresses long parallel colour accents."""
    y, x = np.where(zones > 0)
    here = lab[y, x]
    ids = zones[y, x]
    best = np.zeros(len(x), np.float32)
    good = np.ones(len(x), bool)
    for step in range(1, reach + 1):
        dx, dy = np.rint(tangent * step).astype(int).T
        xp, xm = x + dx, x - dx
        yp, ym = y + dy, y - dy
        good &= (np.minimum(xp, xm) >= 0) & (np.maximum(xp, xm) < zones.shape[1])
        good &= (np.minimum(yp, ym) >= 0) & (np.maximum(yp, ym) < zones.shape[0])
        p, m = (
            (yp.clip(0, len(zones) - 1), xp.clip(0, zones.shape[1] - 1)),
            (ym.clip(0, len(zones) - 1), xm.clip(0, zones.shape[1] - 1)),
        )
        good &= (zones[p] == ids) & (zones[m] == ids)
        if step not in (max(3, round(0.62 * reach)), reach):
            continue
        left, right = lab[p], lab[m]
        chord = left - right
        residual = here - 0.5 * (left + right)
        # Permit a changing background along a lock, but not two
        # incompatible banks or an ordinary change of value.
        gap = np.linalg.norm(residual[:, 1:], axis=1)
        use = good & (abs(chord[:, 0]) < 10) & (np.linalg.norm(chord[:, 1:], axis=1) < 8)
        use &= abs(residual[:, 0]) < np.maximum(5, 1.15 * gap)
        score = gap - 0.22 * np.linalg.norm(chord[:, 1:], axis=1)
        best[use] = np.maximum(best[use], score[use])
    response = np.zeros_like(zones, np.float32)
    response[y, x] = best
    return response


def _plane(mask, axis, scale):
    """Fit a local gradient in strand coordinates, excluding the suspect island."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    yy, xx = np.indices((h, w))
    offset = np.stack([xx - xs.mean(), yy - ys.mean()], axis=2)
    along = offset @ axis
    across = offset @ np.array([-axis[1], axis[0]])
    distance = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
    inner = max(3.6, 0.0021 * scale)
    outer = inner + max(3, 0.0027 * scale)
    design = np.stack([np.ones_like(along), along, across], axis=2)
    return along, across, distance, inner, outer, design


def _visible_donors(surface, mask, outside):
    """A component can bend around a divider. Reject samples behind it."""
    yy, xx = np.nonzero(mask)
    centre = np.argmin((yy - yy.mean()) ** 2 + (xx - xx.mean()) ** 2)
    y, x = np.nonzero(outside)
    seen = np.zeros_like(surface)
    if not len(y):
        return seen
    dx, dy = x - xx[centre], y - yy[centre]
    steps = 2 * max(abs(dx).max(), abs(dy).max()) + 1
    t = np.linspace(0, 1, steps)[:, None]
    valid = surface[yy[centre] + np.rint(t * dy).astype(int), xx[centre] + np.rint(t * dx).astype(int)].all(0)
    seen[y[valid], x[valid]] = True
    return seen


def _fit(z, mask, surface, axis, scale, *, refine=True, narrow=False):
    along, across, d, near, far, xy = _plane(mask, axis, scale)
    # Keep centerline donors close to the target lane. At narrow tips
    # opposed evidence along the flow is more informative than box width.
    outside = _visible_donors(surface, mask, surface & (d > 1.8) & (d <= far))
    if narrow:
        # A neighbouring strand of the same colour can bias both rings.
        # Retry along the observed lock, with the original holdout ring
        # and all visibility, sample-count and error tests still in force.
        outside &= abs(across) <= max(2.5, 0.5 * np.ptp(across[mask]))
    # A projected step from the surrounding tonal band is not a valid donor.
    if not outside.any():
        return None
    value = np.median(z[outside, 0])
    outside &= abs(z[..., 0] - value) < 9
    train = outside & (d <= near)
    test = outside & (d > near)
    if min(train.sum(), test.sum()) < 14:
        return None
    bound = max(2.5, np.ptp(across[mask]) * 0.5 + 1.5)

    def estimate(use):
        weight = 1 / np.sqrt(1 + (across[use] / bound) ** 2)
        coef, _, rank, _ = np.linalg.lstsq(xy[use] * weight[:, None], z[use] * weight[:, None], rcond=None)
        return np.float32(xy @ coef) if rank == 3 else None

    target = estimate(train)
    if target is None:
        return None
    error = np.linalg.norm(z - target, axis=2)
    fit = train & (error < 3.2)
    if fit.sum() < max(14, 0.72 * train.sum()):
        return None
    target = estimate(fit)
    if target is None:
        return None
    diff = z - target
    error = np.linalg.norm(diff, axis=2)
    band = test & (error < 3.6)
    outliers = np.percentile(error[test], 70)
    if band.sum() < 0.6 * test.sum() or outliers > 4:
        return None
    checks = []
    for sample in (fit, band):
        for sign in (-1, 1):
            checks.append(
                int(
                    (
                        sample
                        & (sign * along > np.percentile(sign * along[mask], 85))
                        & (abs(across) < bound)
                    ).sum()
                )
            )
    if min(checks) < 3:
        return None
    med = np.median(diff[mask], 0)
    gap = np.linalg.norm(med[1:])
    inner_error = np.percentile(error[fit], 90)
    strength = gap / max(0.85, outliers, inner_error)
    if not (5.5 <= gap <= 22 and strength > 2.2):
        return None
    normal = med / max(np.linalg.norm(med), 1)
    amplitude = diff @ normal
    residual = np.linalg.norm(diff - amplitude[..., None] * normal, axis=2)
    if np.mean(amplitude[mask] > 0.43 * gap) < 0.76 or np.median(residual[mask]) > 2.7:
        return None
    # Sparse supporting samples behind an occlusion cannot justify painting.
    # Nor can a soft, brighter fleck plausibly belonging to a light family.
    auto = gap >= 6.5 and strength >= 3.15 and outliers < 3.1 and -0.95 * gap <= med[0] < 1.5
    auto = auto and band.sum() >= 0.72 * test.sum() and min(checks) >= 4
    weight = ease((amplitude - 1.45) / 2.55) * ease((3.1 + 0.10 * amplitude - residual) / 1.9)
    weight *= surface & (d < 1.9)
    weight[mask & (amplitude > 3) & (residual < 3.5)] = 1

    # Resolve a partially covered mark once, measuring its colour axis
    # separately from a darker streak underneath. The enlarged support
    # requires a fresh pair of rings on the original lock.
    chroma = med[1:] / gap
    shift = diff[..., 1:] @ chroma
    side = diff[..., 1:] - shift[..., None] * chroma
    fraction = np.clip(shift / gap, 0.0, 1.0)
    valley = diff[..., 0] - med[0] * fraction
    coherent = (
        (shift > 0.42 * gap)
        & (shift < 1.5 * gap)
        & (np.linalg.norm(side, axis=2) < 0.31 * gap)
        & (abs(valley) < 0.54 * gap)
    )
    if refine:
        extended = surface & (d <= max(2.0, 0.00165 * scale)) & coherent
        _, clusters = cv2.connectedComponents(np.uint8(mask | extended))
        joined = clusters == clusters[mask][0]
        if np.all(joined[mask]) and mask.sum() < joined.sum() <= 1.55 * mask.sum():
            second = _fit(z, joined, surface, axis, scale, refine=False, narrow=narrow)
            if (
                second is not None
                and (auto or second[-1]["review_only"])
                and np.linalg.norm(np.asarray(second[-1]["reference_lab"]) - np.median(target[mask], 0)) < 2.5
            ):
                return second
    # Retain a bounded, darker residual orthogonal to the foreign hue.
    # This only affects pixels inside the verified compact component.
    preserve = ease((-valley - 1.0) / 1.8) * coherent * mask
    target[..., 0] += preserve * np.maximum(valley, -6)
    target[..., 1:] += preserve[..., None] * side
    weight[mask & coherent] = 1.0
    meta = {
        "refit": not refine,
        "narrow_donors": narrow,
        "purpose": "local chroma excursion between opposed samples on one dyed lock",
        "detector": "lock_wash",
        "review_only": not bool(auto),
        "chroma_gap": round(float(gap), 3),
        "delta_L": round(float(med[0]), 3),
        "contrast_to_noise": round(float(strength), 3),
        "reference_lab": np.median(target[mask], 0).astype(float).round(3).tolist(),
        "surface_residual_p91": round(float(np.percentile(error[fit], 91)), 3),
        "ring_samples": int(fit.sum()),
        "outer_samples": int(test.sum()),
        "outer_error": round(float(outliers), 3),
        "outer_coverage": round(float(band.sum() / test.sum()), 4),
        "opposed_samples": checks,
    }
    return target, weight, fit, test, meta


def inspect(
    rgb, lab, ids, locks, tracks, relations, dividers, roles, ink, opaque, depth, grid, strokes, seeds=()
):
    """Return proposed fields, a single-owner map, and actual sample locations."""
    scale = min(ids.shape)
    reach = max(5, round(0.0066 * scale))
    # A weak foreign tint can fall outside the global dye classifier.
    # Admit residual chroma on the same lock, never a pale base or glint.
    unknown = (roles == 0) & (locks != 0)
    possible = np.zeros_like(opaque)
    possible[unknown] = np.linalg.norm(lab[unknown, 1:], axis=1) > 15
    dye = ((roles == DYE) | possible) & opaque & ~dividers & (ink < 0.12)
    if strokes is not None:
        dye &= strokes == 0
    # Global proposals supply possible locations only. No colours or
    # sampling weights from their cross-surface fits enter this pass.
    seeds_map = np.zeros_like(opaque)
    for item in seeds:
        sl = slices(item.box)
        if item.info.get("detector") == "two_rings":
            seeds_map[sl] |= item.mask() & dye[sl]
        else:
            dye[sl] &= ~item.mask()
    zones = np.zeros_like(ids, np.uint16)
    fields = []
    records = []
    count = 0
    adjacency = {}
    for link in relations:
        for k in link["tracks"]:
            adjacency.setdefault(k, []).append(link)
    windows = find_objects(locks)
    for track in tracks:
        k = int(track["id"])
        if track["part"] != "hair" or k > len(windows) or windows[k - 1] is None:
            continue
        box = windows[k - 1]
        u, v = box[1].start, box[0].start
        area = (locks[box] == k) & (ids[box] == track["part_id"]) & dye[box]
        if area.sum() < max(45, reach * 3):
            continue
        z = lab[box]
        labels, n = _zones(area, z, depth[box])
        if not n:
            continue
        if count + n > 65535:
            raise ValueError("Too many dye zones for the source map")
        y, x = np.where(labels)
        tangent = _slope(track, x + u, y + v)
        if tangent is None:
            continue
        zones[box][y, x] = count + labels[y, x]
        base = count
        count += n
        score = _responses(labels, z, tangent, reach)
        # Only inside a single label. No morphological joining across a
        # boundary or a crossing is permitted, even at a diagonal contact.
        known = seeds_map[box] & (labels > 0)
        collar = cv2.dilate(np.uint8(known), np.ones((5, 5), np.uint8)) > 0
        warm = ((score > 4.1) & ~collar) | known
        if not warm.any():
            continue
        # A small spot can be split when one long chord reaches a crease.
        # Short chords can complete an existing response, never start one.
        if reach >= 9 and not track.get("interlaced") and (warm & ~known).any():
            near = _responses(labels, z, tangent, max(3, round(0.36 * reach)))
            extra = (near > 4.1) & ~collar & ~warm
            if extra.any():
                core = warm & ~known
                active = cv2.dilate(np.uint8(core), np.ones((7, 7), np.uint8)) > 0
                _, linked = cv2.connectedComponents(np.uint8(core | (extra & active)))
                warm |= extra & np.isin(linked, np.unique(linked[core]))
        _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(warm))
        for i in range(1, len(stats)):
            l, t, w, h, size = map(int, stats[i])
            if size < 7 or max(w, h) > max(8, scale * 0.011) or size < 0.38 * w * h:
                continue
            if max(w, h) > 2.5 * min(w, h):
                continue
            x0, y0 = max(0, l - reach), max(0, t - reach)
            sl = np.s_[y0 : t + h + reach, x0 : l + w + reach]
            on = cc[sl] == i
            zone_id = np.unique(labels[sl][on])
            if len(zone_id) != 1 or not zone_id[0]:
                continue
            yy, xx = np.nonzero(on)
            eig = np.linalg.eigvalsh(np.cov([xx, yy]))
            if eig[1] > 6.25 * eig[0]:
                continue
            axis = _slope(track, np.array([u + l + w / 2]), np.array([v + t + h / 2]))[0]
            origin = (int(u + x0), int(v + y0))
            owner = labels[sl] == zone_id[0]
            found = _fit(z[sl], on, owner, axis, scale)
            if found is None and not track.get("interlaced"):
                found = _fit(z[sl], on, owner, axis, scale, narrow=True)
            if found is None:
                continue
            target, weight, train, check, meta = found
            if np.linalg.norm(meta["reference_lab"][1:]) < 21:
                continue
            light = np.percentile(z[area, 0], [25, 75])
            along_slope = float(
                np.dot(
                    np.linalg.lstsq(
                        np.column_stack([xx, yy, np.ones(len(xx))]), target[yy, xx, 0], rcond=None
                    )[0][:2],
                    axis,
                )
            )
            tone = meta["reference_lab"][0]
            band = (
                "gradient"
                if abs(along_slope) * reach > 2
                else ("light" if tone > light[1] else "shadow" if tone < light[0] else "midtone")
            )
            meta.update(
                tone_band=band,
                lock=k,
                dye_zone=base + int(zone_id[0]),
                tangent=axis.round(5).tolist(),
                interlaced=bool(track.get("interlaced")),
            )
            if meta["interlaced"]:
                meta["review_only"] = True
            offset = np.array(origin)
            proof = {
                "fit_xy": (np.argwhere(train)[:, ::-1] + offset).tolist(),
                "test_xy": (np.argwhere(check)[:, ::-1] + offset).tolist(),
                "boundaries": [
                    {
                        "tracks": list(a["tracks"]),
                        "order": a["order"],
                        "front": a.get("front"),
                        "back": a.get("back"),
                    }
                    for a in adjacency.get(k, [])
                    if a["order"] != "continuous"
                ],
            }
            start = len(fields)
            patches(
                fields, "foreign_pigment", 0, "unassigned", grid, origin, rgb[box][sl], target, weight, meta
            )
            for item in fields[start:]:
                item.info["sample_id"] = len(records) + 1
                records.append(
                    {"sample_id": len(records) + 1, "box": item.box, "grid": item.address, **proof, **meta}
                )
    # Repeated compact paint dabs may be intentional even when they fail
    # the separate regular-motif classifier. A matching peer vetoes paint.
    if len(fields) > 1:
        xy = np.array([np.array(f.box).reshape(2, 2).mean(0) for f in fields])
        for i, j in sorted(cKDTree(xy).query_pairs(max(16, scale * 0.03))):
            a, b = fields[i], fields[j]
            if a.info["lock"] != b.info["lock"]:
                continue
            if not 0.40 < a.mask().sum() / b.mask().sum() < 2.5:
                continue

            def signature(mark):
                raw = lab[slices(mark.box)][mark.mask()]
                return np.median(raw, 0) - np.asarray(mark.info["reference_lab"])

            if np.linalg.norm(signature(a) - signature(b)) < 4.5:
                for item in (a, b):
                    item.info["review_only"] = True
                    item.info["repeated"] = True
                    records[item.info["sample_id"] - 1].update(review_only=True, repeated=True)
    return fields, zones, records


def guard(fields, zones, locks=None, dividers=None):
    """Protect the visible rim, including its continuation on a same-track divider."""
    blocked = np.zeros_like(zones, bool)
    for field in fields:
        if not field.info["review_only"]:
            continue
        x, y, r, b = field.box
        left, top = max(0, x - 2), max(0, y - 2)
        sl = np.s_[top : b + 2, left : r + 2]
        core = np.zeros_like(zones[sl], np.uint8)
        core[y - top : b - top, x - left : r - left] = field.mask()
        rim = cv2.dilate(core, np.ones((3, 3), np.uint8)) > 0
        owned = zones[sl] == field.info["dye_zone"]
        if dividers is not None and locks is not None:
            # A buffered seam can cut the measured dab short. The adjacent
            # streak brush may otherwise cross that exact seam. Protect one
            # more sample there without ever licensing it as a donor.
            edge = dividers[sl] & (locks[sl] == field.info["lock"])
            reach = cv2.dilate(np.uint8(rim & (owned | edge)), np.ones((3, 3), np.uint8)) > 0
            blocked[sl] |= reach & edge
        blocked[sl] |= rim & owned
    return blocked
