"""Isolated foreign pigments inside smooth, unbroken material, including at the ends of a wash."""

from __future__ import annotations

from dataclasses import replace

import cv2
import hair_material
import numpy as np
from colour_field import Field, ease, patches
from PIL import Image
from scipy.spatial import cKDTree
from studio_grid import slices


def backdrop(z, ring, xy):
    # Fit a local affine wash from an annulus. Require spatial support on all sides.
    if ring.sum() < 24:
        return
    y, x = np.where(ring)
    if np.ptp(x) < 5 or np.ptp(y) < 5:
        return
    X = np.column_stack([x, y, np.ones(len(x))])
    coeff = np.linalg.lstsq(X, z[ring], rcond=None)[0]
    residual = np.linalg.norm(z[ring] - X @ coeff, axis=1)
    # A thin ink or shade line can graze the sampling ring. Estimate the
    # uninterrupted plane from the remaining pixels and require angular support.
    if np.median(residual) > 1.65:
        return
    keep = residual < 3.5
    if keep.mean() < 0.76:
        return
    directions = np.arctan2(y - y.mean(), x - x.mean())
    sectors = np.floor((directions + np.pi) * 4 / np.pi).astype(int) % 8
    if np.unique(sectors[keep]).size < 7:
        return
    coeff = np.linalg.lstsq(X[keep], z[ring][keep], rcond=None)[0]
    residual = np.linalg.norm(z[ring][keep] - X[keep] @ coeff, axis=1)
    if np.percentile(residual, 91) > 2.6:
        return
    return np.float32(xy @ coeff), round(float(np.percentile(residual, 91)), 3)


def evidence(rgb, lab, ink, depth, opaque, grid) -> list[Field]:
    """An auxiliary segmentation input, never the source of measured colours."""
    fields = []
    scale = min(opaque.shape)
    if not opaque.any():
        return fields
    width = max(5, round(scale * 0.008))
    # A hidden RGB value outside the silhouette has no pigment. Counting
    # it can connect a small stain to the entire edge, splitting a lock
    # before the ownership check. Keep the original ring and depth vetoes.
    kernel = (2 * width + 1,) * 2
    weight = np.float32(opaque)
    count = cv2.boxFilter(weight, -1, kernel, normalize=False)
    pigment = cv2.boxFilter(lab[..., 1:] * weight[..., None], -1, kernel, normalize=False)
    offset = lab[..., 1:] - pigment / np.maximum(1, count[..., None])
    del pigment, weight, count
    delta = cv2.magnitude(offset[..., 0], offset[..., 1])
    chroma = cv2.magnitude(lab[..., 1], lab[..., 2])
    core = opaque & (delta > 11.5) & ((chroma > 9) | (delta > 26)) & (lab[..., 0] > 29)
    count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(core))
    # Repeated patterns on clothing and ornaments are not isolated. Look for
    # matching, similarly-sized chromatic components beyond the sample ring.
    cluster = [
        j for j in range(1, count) if 6 <= stats[j, 4] <= 2.1 * width**2 and max(stats[j, 2:4]) <= width * 2
    ]
    if not cluster:
        return fields
    centers = np.float32([stats[j, :2] + stats[j, 2:4] * 0.5 for j in cluster])
    tree = cKDTree(centers)
    for index, i in enumerate(cluster):
        x, y, w, h, n = map(int, stats[i])
        if n < 7 or max(w, h) > width * 1.35 or n < 0.49 * w * h or max(w, h) > 2.6 * min(w, h):
            continue
        if min(x, y, opaque.shape[1] - x - w, opaque.shape[0] - y - h) < width:
            continue
        sl = np.s_[y - width : y + h + width, x - width : x + w + width]
        island = cc[sl] == i
        z = lab[sl]
        own = opaque[sl]
        dist = cv2.distanceTransform(np.uint8(~island), cv2.DIST_L2, 5)
        ring = (dist >= 2.6) & (dist <= max(5, width * 0.38))
        if not own[dist <= max(5, width * 0.62)].all() or np.any(ink[sl][ring] > 0.13):
            continue
        ink_fraction = float((ink[sl][island] > 0.8).mean())
        if ink_fraction > 0.5 and (
            min(w, h) < 3 or n < 0.58 * w * h or np.any(ink[sl][(dist >= 1.9) & (dist <= 3.5)] > 0.25)
        ):
            continue

        # A stripe or repeated decoration must not be erased as a stain.
        y0, x0 = np.indices(own.shape)
        xy = np.stack([x0, y0, np.ones_like(x0)], 2)
        dvals = depth[sl][ring]
        if np.ptp(dvals) > 0.035:
            curve = np.linalg.lstsq(xy[ring], dvals, rcond=None)[0]
            if np.percentile(abs(xy[ring] @ curve - dvals), 90) > 0.012:
                continue
        fit = backdrop(z, ring, xy)
        if fit is None:
            continue
        target, error = fit
        residual = z - target
        med = np.median(residual[island], 0)
        gap = np.linalg.norm(med[1:])
        a = np.median(z[island, 1:], 0)
        b = np.median(z[ring, 1:], 0)
        if gap < 14.5:
            continue
        if (
            med[0] > 0
            and np.linalg.norm(a) < np.linalg.norm(b)
            and (np.linalg.norm(a) < 14 or a @ b > 0.86 * np.linalg.norm(a) * np.linalg.norm(b))
        ):
            continue
        axis = med / max(1.0, np.linalg.norm(med))
        proj = residual @ axis
        variance = np.linalg.norm(residual - proj[:, :, None] * axis, axis=2)
        core_ok = proj > max(6.0, 0.29 * np.linalg.norm(med))
        if np.mean(core_ok[island]) < 0.8 or np.median(variance[island]) > max(3, gap * 0.13):
            continue
        bridge = (
            (dist > 2.1)
            & (dist <= width)
            & (proj > max(12, 0.26 * np.linalg.norm(med)))
            & (variance < 3.0 + proj * 0.4)
            & own
        )
        if np.sum(bridge & (dist <= max(4.0, 0.5 * width))) >= max(3, n * 0.08):
            continue
        # A jewelled centre or repeated print can have a quiet inner ring.
        # Check for an enclosing coloured rim outside the affine sample too.
        centre = np.median(np.column_stack(np.where(island)), 0)
        arc = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        radius = np.arange(0.42 * width, width + max(w, h) * 0.5, 0.85)
        yy = np.rint(centre[0] + np.sin(arc)[:, None] * radius).astype(int).clip(0, own.shape[0] - 1)
        xx = np.rint(centre[1] + np.cos(arc)[:, None] * radius).astype(int).clip(0, own.shape[1] - 1)
        sides = own[yy, xx] & (dist[yy, xx] > max(w, h) * 0.24)
        coloured = np.linalg.norm(z[yy, xx, 1:] - b, axis=2) > max(12.0, 0.40 * gap)
        outline = sides & (coloured | (ink[sl][yy, xx] > 0.24))
        rings = outline.any(1).mean()
        recurrence = bridge[yy, xx].any(1).mean()
        far = np.arange(max(w, h) * 0.8 + 1, width * 2.35)
        py = np.rint(y + h * 0.5 + np.sin(arc)[:, None] * far).astype(int).clip(0, opaque.shape[0] - 1)
        px = np.rint(x + w * 0.5 + np.cos(arc)[:, None] * far).astype(int).clip(0, opaque.shape[1] - 1)
        rim = opaque[py, px] & (np.linalg.norm(lab[py, px, 1:] - b, axis=2) > max(12.0, 0.5 * gap))
        rings = max(rings, rim.any(1).mean())
        if rings > 0.70 or recurrence > 0.46:
            continue
        peers = tree.query_ball_point(centers[index], width * 5.0)
        repeated = False
        for other in peers:
            if other == index:
                continue
            k2 = cluster[other]
            u, v, w2, h2, n2 = map(int, stats[k2])
            if not 0.48 <= n2 / n <= 2.1:
                continue
            span = np.s_[v : v + h2, u : u + w2]
            similar = cc[span] == k2
            if (
                similar.sum() > n2 * 0.7
                and np.linalg.norm(np.median(lab[span][similar], 0) - np.median(z[island], 0)) < 9.0
            ):
                repeated = True
                break
        if repeated:
            continue
        # Limit the antialias fringe to pixels whose colour heads toward
        # this same contaminant, never a second outline in the ring.
        blend = (
            ease((proj - max(2.65, error * 1.7)) / 2.1)
            * ease((3.3 + proj * 0.14 - variance) / 2.0)
            * own
            * (dist < 1.9)
        )
        blend[island] = 1.0
        patches(
            fields,
            "foreign_pigment",
            0,
            "unassigned",
            grid,
            (x - width, y - width),
            rgb[sl],
            target,
            blend,
            {
                "purpose": "saturated pigment enclosed by one continuous wash",
                "reference_lab": np.median(z[ring], 0).astype(float).round(3).tolist(),
                "chroma_gap": round(float(gap), 3),
                "surface_residual_p91": error,
                "ring_samples": int(ring.sum()),
                "rim_fraction": round(float(rings), 3),
            },
        )
    return fields


def for_locks(rgb, fields):
    """Keep the original canvas, including hidden RGB and antialiased edges.

    A model plate is composited on grey. Using it for lock analysis whenever
    one isolated chip is present would perturb unrelated silhouette tracks.
    """
    if not fields:
        return None
    corrected = rgb.copy()
    for candidate in fields:
        mask = candidate.mask()
        corrected[slices(candidate.box)][mask] = candidate.rgb[mask].astype(np.float32) / 255.0
    return corrected


def for_parsing(plate, fields):
    # This plate may affect semantic votes and joints, never colour sampling,
    # depth, the input hash, the source for an SVG or the saved original.
    if not fields:
        return plate
    image = np.array(plate)
    for candidate in fields:
        mask = candidate.mask()
        image[slices(candidate.box)][mask] = candidate.rgb[mask]
    return Image.fromarray(image)


def assign(fields, ids, names, allowed, roles, *, report=None, separators=None):
    """Confirm ownership after parsing. An anonymous proposal grants no write access."""
    result = []
    for index, c in enumerate(fields, 1):
        sl = slices(c.box)
        hit = c.mask()
        parts = np.unique(ids[sl][hit])
        x, y, r, b = c.box
        width = max(3, round(min(ids.shape) * 0.003))
        halo = slices((max(0, x - width), max(0, y - width), r + width, b + width))
        part = int(parts[0]) if len(parts) == 1 else 0
        boundary = int(np.count_nonzero(separators[sl] & hit)) if separators is not None else 0
        if len(parts) != 1 or names.get(part) not in ("hair", "leg", "arm", "sleeve"):
            reason = "material_not_confirmed"
        elif boundary:
            reason = "protected_boundary"
        elif not allowed[sl][hit].all():
            reason = "overlap_or_protection"
        elif np.mean(ids[halo] == part) < 0.95:
            reason = "insufficient_surround"
        elif (roles[halo] == hair_material.GROUP).any():
            reason = "near_grouped_glint"
        else:
            reason = "passed_for_review"
            result.append(
                replace(c, part_id=part, info=dict(c.info, material=names[part], preflight_id=index))
            )
        if report is not None:
            report.append(
                {
                    "id": index,
                    "box": c.box,
                    "grid": c.address,
                    "area": int(hit.sum()),
                    "parts": parts.astype(int).tolist(),
                    "boundary_pixels": boundary,
                    "reason": reason,
                    "chroma_gap": c.info["chroma_gap"],
                    "surface_residual_p91": c.info["surface_residual_p91"],
                }
            )
    return result
