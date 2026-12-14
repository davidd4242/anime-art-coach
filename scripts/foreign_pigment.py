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
    # A low threshold can merge a saturated mark with its antialias
    # halo or a neighbouring edge. Preserve the first pass intact; find
    # weaker islands separately and require an independent annulus.
    used = np.zeros_like(opaque)
    _islands(fields, core, rgb, lab, ink, depth, opaque, grid, width, used, weak=False)
    weak = opaque & (delta > 5.0) & (lab[..., 0] > 29)
    _islands(fields, weak, rgb, lab, ink, depth, opaque, grid, width, used, weak=True)
    return fields


def _confirmation(z, target, dist, own, ink, island, width, med, error):
    """Check the extrapolated wash at unseen pixels around the whole mark."""
    outer = max(5.0, width * 0.38)
    ring = (dist > outer) & (dist <= outer + max(3, 0.25 * width))
    # An incomplete or multicoloured support cannot establish a base.
    if ring.sum() < 24 or not own[ring].all():
        return None
    delta = np.linalg.norm(z - target, axis=2)
    yy, xx = np.nonzero(ring)
    cy, cx = np.mean(np.argwhere(island), axis=0)
    directions = (np.floor((np.arctan2(yy - cy, xx - cx) + np.pi) * 4 / np.pi).astype(int)) % 8
    valid = (delta[ring] < 3.5) & (ink[ring] < 0.13)
    counts = np.bincount(directions, minlength=8)
    good = np.bincount(directions[valid], minlength=8)
    support = good / np.maximum(1, counts)
    gap = float(np.linalg.norm(med[1:]))
    disagreement = float(np.percentile(delta[ring], 75))
    if gap < 5.5 or support.mean() < 0.64 or (support > 0.4).sum() < 6:
        return None
    strength = gap / max(0.8, error, disagreement)
    # A plausible light, a weakly supported plane or discontinuity in
    # the far ring is review-only. No donor outside the inner fit is used.
    automatic = (
        gap >= 7.0
        and strength >= 4.0
        and med[0] < 1.5
        and abs(med[0]) <= 1.4 * gap
        and support.mean() >= 0.83
        and support.min() >= 0.33
        and disagreement <= 2.5
    )
    return {
        "outer_samples": len(xx),
        "outer_coverage": round(float(support.mean()), 4),
        "weakest_sector": round(float(support.min()), 4),
        "outer_error": round(disagreement, 3),
        "contrast_to_noise": round(strength, 3),
        "delta_L": round(float(med[0]), 3),
        "review_only": not bool(automatic),
    }


def _islands(fields, core, rgb, lab, ink, depth, opaque, grid, width, used, *, weak):
    count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(core))
    # Repeated patterns on clothing and ornaments are not isolated. Look for
    # matching, similarly-sized chromatic components beyond the sample ring.
    cluster = [
        j for j in range(1, count) if 6 <= stats[j, 4] <= 2.1 * width**2 and max(stats[j, 2:4]) <= width * 2
    ]
    if not cluster:
        return
    centers = np.float32([stats[j, :2] + stats[j, 2:4] * 0.5 for j in cluster])
    tree = cKDTree(centers)
    shapes = {}

    def profile(label):
        # The same dab can be rotated. Compare its two principal extents,
        # not the enclosing rectangle, to distinguish dots from filaments.
        if label not in shapes:
            col, row, w, h, _ = map(int, stats[label])
            part = np.s_[row : row + h, col : col + w]
            use = cc[part] == label
            extent = np.sqrt(np.linalg.eigvalsh(np.cov(np.where(use))) + 0.15)
            shapes[label] = (extent, np.median(lab[part][use], axis=0))
        return shapes[label]

    # Even the smallest working scale must contain the entire outer
    # annulus. Clipping it at a crop edge would overstate its coverage.
    margin = max(8, width) if weak else width
    for index, i in enumerate(cluster):
        x, y, w, h, n = map(int, stats[i])
        if n < 7 or max(w, h) > width * 1.35 or n < 0.49 * w * h or max(w, h) > 2.6 * min(w, h):
            continue
        if min(x, y, opaque.shape[1] - x - w, opaque.shape[0] - y - h) < margin:
            continue
        sl = np.s_[y - margin : y + h + margin, x - margin : x + w + margin]
        island = cc[sl] == i
        if used[sl].any() and np.any(
            used[sl] & (cv2.dilate(np.uint8(island), np.ones((5, 5), np.uint8)) > 0)
        ):
            continue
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
        proof = None
        if not weak:
            if gap < 14.5:
                continue
        else:
            proof = _confirmation(z, target, dist, own, ink[sl], island, width, med, error)
            if proof is None:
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
        core_ok = proj > max(6.0 if proof is None else 3.5, 0.29 * np.linalg.norm(med))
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
            n2 = int(stats[k2, 4])
            if not 0.48 <= n2 / n <= 2.1:
                continue
            length, pigment = profile(i)
            other_length, other_pigment = profile(k2)
            if np.max(np.maximum(length / other_length, other_length / length)) > 1.65:
                continue
            # Nearby peers with the same area, shape and palette are
            # strong print evidence. Distant noise on a similar ground
            # needs an actual colour match, not just a similar lightness.
            spacing = np.linalg.norm(centers[index] - centers[other])
            distance_limit = 4.0 if spacing > 5 * max(w, h) else 9.0
            if np.linalg.norm(other_pigment - pigment) < min(distance_limit, 0.65 * gap):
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
        # One owner per pixel, including the antialiased fringe.
        blend[used[sl]] = 0
        start = len(fields)
        patches(
            fields,
            "foreign_pigment",
            0,
            "unassigned",
            grid,
            (x - margin, y - margin),
            rgb[sl],
            target,
            blend,
            {
                "purpose": "local colour enclosed by one continuous wash",
                "detector": "two_rings" if proof is not None else "saturated",
                **(proof or {}),
                "reference_lab": np.median(z[ring], 0).astype(float).round(3).tolist(),
                "chroma_gap": round(float(gap), 3),
                "surface_residual_p91": error,
                "ring_samples": int(ring.sum()),
                "rim_fraction": round(float(rings), 3),
            },
        )
        for candidate in fields[start:]:
            used[slices(candidate.box)] |= candidate.mask()


def needs_track(info):
    return info.get("detector") == "two_rings" and np.linalg.norm(info["reference_lab"][1:]) >= 21


def for_reference(info):
    return not info.get("review_only", False) and info.get("detector") != "lock_wash"


def analysis_fields(fields):
    """Review candidates cannot reshape the very surfaces used to assess them."""
    return [c for c in fields if for_reference(c.info)]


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


def _contour_support(candidate, parts, alpha, part, width):
    """Ignore empty box corners only for an independently certified lock.

    A diagonal lock can be wide enough for the whole mark while missing
    part of its rectangular frame. Require a solid inner rim and measure
    the same owner fraction on an offset of the actual footprint.
    """
    proof = candidate.info
    if (
        proof.get("detector") != "lock_wash"
        or proof.get("review_only", True)
        or proof.get("interlaced")
        or proof.get("repeated")
        or min(proof.get("opposed_samples", (0,))) < 4
        or alpha is None
    ):
        return False
    hit = np.pad(candidate.mask(), width)
    if hit.shape != parts.shape or np.any((parts != part) & ((parts != 0) | (alpha > 32))):
        return False
    d = cv2.distanceTransform(np.uint8(~hit), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    inner = d <= max(2, width / 2)
    if np.any(inner & ((parts != part) | (alpha < 245))):
        return False
    return bool(np.mean(parts[d <= width] == part) >= 0.95)


def assign(fields, ids, names, allowed, roles, *, report=None, separators=None, alpha=None):
    """Confirm ownership after parsing. An anonymous proposal grants no write access."""
    result = []
    claimed = np.zeros_like(allowed, bool)
    for index, c in enumerate(fields, 1):
        sl = slices(c.box)
        hit = c.mask()
        parts = np.unique(ids[sl][hit])
        x, y, r, b = c.box
        width = max(3, round(min(ids.shape) * 0.003))
        halo = slices((max(0, x - width), max(0, y - width), r + width, b + width))
        part = int(parts[0]) if len(parts) == 1 else 0
        boundary = int(np.count_nonzero(separators[sl] & hit)) if separators is not None else 0
        sparse = float(np.mean(ids[halo] == part)) < 0.95
        contour = (
            sparse
            and names.get(part) == "hair"
            and _contour_support(c, ids[halo], alpha[halo] if alpha is not None else None, part, width)
        )
        if len(parts) != 1 or names.get(part) not in ("hair", "leg", "arm", "sleeve"):
            reason = "material_not_confirmed"
        elif names.get(part) == "hair" and (
            needs_track(c.info)
            or (c.info.get("detector") == "two_rings" and np.mean(roles[sl][hit] == hair_material.DYE) > 0.4)
        ):
            reason = "requires_lock_sampling"
        elif boundary:
            reason = "protected_boundary"
        elif not allowed[sl][hit].all() or claimed[sl][hit].any():
            reason = "overlap_or_protection"
        elif sparse and not contour:
            reason = "insufficient_surround"
        elif (roles[halo] == hair_material.GROUP).any():
            reason = "near_grouped_glint"
        else:
            reason = "passed_for_review"
            claimed[sl] |= hit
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
                    "contour_support": contour,
                    "reason": reason,
                    "detector": c.info.get("detector", "saturated"),
                    "used_for_parsing": for_reference(c.info),
                    "review_only": bool(c.info.get("review_only")),
                    **{
                        key: c.info[key]
                        for key in (
                            "ring_samples",
                            "outer_samples",
                            "outer_error",
                            "outer_coverage",
                            "weakest_sector",
                            "contrast_to_noise",
                            "delta_L",
                            "sample_id",
                            "lock",
                            "dye_zone",
                            "interlaced",
                            "narrow_donors",
                            "opposed_samples",
                            "tangent",
                            "repeated",
                        )
                        if key in c.info
                    },
                    "chroma_gap": c.info["chroma_gap"],
                    "surface_residual_p91": c.info["surface_residual_p91"],
                }
            )
    return result


def finish_checks(screening, decisions, patches):
    """Link a proposal to its verdict and separately report actual writes."""
    judged = {row["preflight_id"]: row for row in decisions if "preflight_id" in row}
    rendered = {row["preflight_id"]: row for row in patches if "preflight_id" in row}
    for check in screening:
        decision = judged.get(check["id"])
        patch = rendered.get(check["id"])
        check["decision"] = decision["status"] if decision else "rejected"
        check["decision_reason"] = decision["reason"] if decision else check["reason"]
        check["patch_status"] = patch["status"] if patch else "not_rendered"
        check["changed_pixels"] = patch.get("changed_pixels", 0) if patch else 0
        if check["changed_pixels"] and (check["decision"] != "repair" or check["review_only"]):
            raise RuntimeError("Unapproved pigment correction")
