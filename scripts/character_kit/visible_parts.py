"""Read-only evidence for visible material ownership, with explicit abstentions."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import surfaces

# These are visible families. "arm" includes upper-body skin, "shoe" legwear.
FAMILIES = ("outside", "hair", "face", "arm", "leg", "cloth", "trim", "shoe", "extra", "unknown")
OUT, HAIR, FACE, ARM, LEG, CLOTH, TRIM, SHOE, EXTRA, UNKNOWN = range(len(FAMILIES))
FROM_SURFACE = np.uint8([OUT, HAIR, HAIR, FACE, ARM, LEG, LEG, LEG, CLOTH, CLOTH, TRIM, SHOE, UNKNOWN, CLOTH])
REASONS = {
    1: "unassigned",
    2: "weak_view_support",
    4: "inferred_material_boundary",
    8: "detached_or_ambiguous_appendage",
    16: "translucent_edge",
    32: "unresolved_overlap",
    64: "ambiguous_paint",
    128: "unverified_occluded_joint",
}


def disk(radius):
    r = max(1, round(radius))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def islands(mask, minimum=1, margin=0):
    """Yield bounded windows. Never pool disconnected regions of one colour."""
    h, w = mask.shape
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask), connectivity=4)
    for index in range(1, n):
        x, y, u, v, area = map(int, stats[index])
        if area < minimum:
            continue
        sl = np.s_[max(0, y - margin) : min(h, y + v + margin), max(0, x - margin) : min(w, x + u + margin)]
        yield sl, cc[sl] == index, (x, y, u, v, area)


def _continues_behind(labels, head, depth, lab, x, y, patch, fw):
    """Check if a rear section continues into scalp hair across a visible occluder.

    A shared colour alone never joins islands. Look up from the upper edge
    of the lower island, testing multiple rays through the actual foreground.
    No missing hair pixels are filled in or given the other region's ID.
    """
    h, w = labels.shape
    rim = patch & ~cv2.erode(
        patch.astype("u1"), disk(1), borderType=cv2.BORDER_CONSTANT, borderValue=0
    ).astype(bool)
    yy, xx = np.nonzero(rim[: max(1, round(0.65 * len(patch)))])
    stride = max(1, len(xx) // 650)
    xx = xx[::stride] + x
    yy = yy[::stride] + y
    if len(xx) < 6:
        return None
    step = max(1, round(0.025 * fw))
    length = max(4, round(fw))
    d = np.arange(1, length + 1)
    supported = np.zeros(len(xx), bool)
    strongest = 0
    witness = None
    for slope in (-1.0, -0.5, 0.0, 0.5, 1.0):
        u = xx[:, None] + np.rint(slope * d).astype(int)
        v = yy[:, None] - d
        ix = v.clip(0, h - 1), u.clip(0, w - 1)
        owner = labels[ix]
        end = np.argmax(head[ix], axis=1)
        between = d <= end[:, None]
        cover = between & np.isin(owner, [ARM, CLOTH, TRIM])
        gap = between & np.isin(owner, [OUT, UNKNOWN])
        valid = (end > max(2, 0.06 * fw)) & (cover.sum(1) > 0.5 * end) & ~gap.any(1)
        ids = np.flatnonzero(valid)
        if not len(ids):
            continue
        # Sample slightly inside each bank, so a dark keyline cannot
        # substitute for evidence of a colour match across the crossing.
        ax, ay = xx[ids] - round(slope * step), yy[ids] + step
        bx, by = u[ids, end[ids]] + round(slope * step), v[ids, end[ids]] - step
        ok = (
            (ax >= x)
            & (ax < x + patch.shape[1])
            & (ay < y + patch.shape[0])
            & (bx >= 0)
            & (bx < w)
            & (by >= 0)
        )
        ids = ids[ok]
        a = ay[ok], ax[ok]
        b = by[ok], bx[ok]
        valid = patch[a[0] - y, a[1] - x] & head[b]
        delta = lab[a] - lab[b]
        valid &= (np.linalg.norm(delta[:, 1:], axis=1) < 14) & (np.abs(delta[:, 0]) < 34)
        valid &= np.abs(depth[a] - depth[b]) < 0.20
        # An arm or ribbon behind both banks cannot explain the interruption.
        front = np.where(cover[ids], depth[ix[0][ids], ix[1][ids]], -1).max(1)
        valid &= front > np.minimum(depth[a], depth[b]) + 0.03
        supported[ids[valid]] = True
        active = np.flatnonzero(valid)
        if len(active) > strongest:
            strongest = len(active)
            i = active[len(active) // 2]
            witness = [[int(p[1][i]), int(p[0][i])] for p in (a, b)]
    if not witness or int(supported.sum()) * stride < max(6, fw * 0.22):
        return None
    return {
        "banks": witness,
        "state": "possible_continuation",
        "supported": int(supported.sum()),
        "tested": len(supported),
        "stride": stride,
    }


def _satellites(labels, visible, info, depth, fw, height, lab, review, links):
    """Keep large separated islands and broad rear plumes out of scalp tracking.

    A plume could also be a train or side hair. It stays review-only.
    """
    face = info.get("face", {})
    if "eye_mid" not in face:
        return
    cx, cy = face["eye_mid"]
    primary = visible.sum()
    for sl, m, (x, y, w, h, area) in islands(visible, max(64, primary * 0.008)):
        if area > primary * 0.32 or min(w, h) < 0.26 * fw or max(w, h) > min(w, h) * 3.0:
            continue
        if abs(x + w * 0.5 - cx) > 1.15 * fw and abs(y + h * 0.5 - cy) < 1.9 * fw:
            labels[sl][m] = EXTRA

    # Estimate the reference depth only from hair near the measured face.
    y, x = np.nonzero(labels == HAIR)
    near = ((x - cx) ** 2 + (y - cy) ** 2) < (1.14 * fw) ** 2
    if near.sum() < 48:
        return
    ref = np.median(depth[y[near], x[near]])
    _, cc = cv2.connectedComponents(np.uint8(labels == HAIR), connectivity=4)
    adjacent = ((x - cx) ** 2 + (y - cy) ** 2) < (1.6 * fw) ** 2
    rooted = np.isin(cc, np.unique(cc[y[adjacent], x[adjacent]]))
    hips = [
        p["xy"][1]
        for name, p in info.get("joints", {}).items()
        if name.endswith("_hip") and p["status"] == "projected"
    ]
    for sl, m, (x, y, w, h, area) in islands(labels == HAIR, max(96, 0.45 * fw**2)):
        if h > 0.47 * height or w < 0.7 * fw or y < cy - 0.25 * fw:
            continue
        yy, xx = np.nonzero(m)
        if np.hypot(xx + x - cx, yy + y - cy).min() < 0.85 * fw:
            continue
        dist = cv2.distanceTransform(np.pad(m.astype("u1"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if dist.max() < 0.35 * fw:
            continue
        if y > cy + 0.6 * fw and not rooted[sl][m].any():
            # Keep the two visible IDs separate. The link is a hypothesis
            # and does not grant permission to paint on the farther island.
            link = _continues_behind(labels, rooted, depth, lab, x, y, m, fw)
            if link:
                links.append(link)
                review[sl][m] |= 4
                continue
        z = depth[sl]
        # A broad isolated plume starting at hip level has no observed
        # connection to the scalp. Its exact identity is left open.
        low = bool(hips and abs(y - np.mean(hips)) < 0.11 * height and h >= 1.25 * fw and y > cy + 2.1 * fw)
        if low:
            labels[sl][m] = EXTRA
            continue
        if np.median(z[m]) >= ref - 0.12:
            continue
        # A long front lock crossing a rear object should keep its identity.
        front = np.percentile(z[m], 20)
        keep = m & (z <= min(ref - 0.04, front + 0.20))
        for sub, part, _ in islands(keep, 0.16 * fw**2):
            if np.max(dist[sub][part]) > 0.28 * fw:
                labels[sl][sub][part] = EXTRA


def _ornaments(lab, labels, fw):
    """Find small, saturated islands on a larger quiet ground, including boots.

    Test the whole local surround before allowing a new label. Thin seam
    lines and large garment colour planes cannot become jewels by this rule.
    """
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    available = np.isin(labels, [CLOTH, SHOE])
    if not available.any():
        return
    radius = max(3, round(0.12 * fw))
    # Compare chroma with a robust local floor. A pale stone can sit
    # within a saturated rim, so include only small, truly enclosed holes.
    floor = cv2.morphologyEx(chroma, cv2.MORPH_OPEN, disk(radius))
    seeds = available & (chroma > 23) & (chroma > floor + 13)
    joined = cv2.morphologyEx(np.uint8(seeds), cv2.MORPH_CLOSE, disk(0.018 * fw)) > 0
    for sl, m, (_, _, w, h, area) in islands(joined, max(8, 0.0014 * fw**2), margin=radius):
        if max(w, h) > 0.55 * fw or max(w, h) > 3.6 * min(w, h) or area < 0.26 * w * h:
            continue
        region = labels[sl]
        carrier = int(np.bincount(region[m]).argmax())
        if carrier not in (SHOE, CLOTH) or np.mean(region[m] == carrier) < 0.84:
            continue
        edge = (cv2.dilate(np.uint8(m), disk(0.047 * fw)) > 0) & ~m
        if not edge.any() or (region[edge] == carrier).mean() < 0.64:
            continue
        tone = chroma[sl]
        if np.median(tone[m]) - np.median(tone[edge & (region == carrier)]) < 15:
            continue
        # The protruding corner of a much larger vivid panel is not
        # a separate object. Its hue/chroma continue beyond the footprint.
        ab = lab[sl][:, :, 1:]
        reference = np.median(ab[m], axis=0)
        if np.mean(np.linalg.norm(ab[edge] - reference, axis=1) < 12) > 0.19:
            continue
        closed = m.astype("u1")
        cv2.drawContours(
            closed, cv2.findContours(closed.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, 1, -1
        )
        region[(closed != 0) & (region == carrier)] = TRIM


def _fabric(lab, labels, info, fw):
    # A large panel interrupted by an emblem often votes for accessories.
    # Reassign it only if cloth colours also occur in neighbouring fabric.
    joints = info.get("joints", {})
    pts = [q["xy"] for n, q in joints.items() if n.endswith("_shoulder") and q["status"] == "projected"]
    if not pts or not (labels == CLOTH).any():
        return
    top = float(np.mean(pts, axis=0)[1])
    r = max(3, round(0.11 * fw))
    c = np.hypot(lab[:, :, 1], lab[:, :, 2])
    for sl, m, (x, y, w, h, area) in islands(labels == TRIM, max(48, 0.035 * fw**2), margin=r):
        if y + h < top - 0.14 * fw or y < top - 1.4 * fw or max(w, h) < 0.55 * fw:
            continue
        # Preserve thin bands and garters. A nearby dress can contain the
        # same colours without belonging to the accessory.
        thickness = cv2.distanceTransform(np.pad(np.uint8(m), 1), cv2.DIST_L2, 5)
        if thickness.max() < max(3, 0.1 * fw):
            continue
        region = labels[sl]
        surround = (cv2.dilate(np.uint8(m), disk(r)) > 0) & (region == CLOTH)
        if surround.sum() < max(24, 0.015 * area):
            continue
        local = lab[sl]
        # Quantised Lab bins are used for a colour lookup, never re-painted.
        colours = np.unique(np.rint(local[surround] / 4), axis=0) * 4
        yy, xx = np.nonzero(m)
        distances = cKDTree(colours).query(local[yy, xx])[0]
        support = np.zeros_like(m)
        support[yy, xx] = distances < 8
        # Do not empty a small object just because its rim resembles cloth.
        if support.sum() < 0.35 * area:
            continue
        fabric = support & (c[sl] < 48) & (local[:, :, 0] > 36)
        broad = cv2.morphologyEx(np.uint8(fabric), cv2.MORPH_OPEN, disk(0.022 * fw))
        fabric &= cv2.dilate(broad, disk(0.026 * fw)) > 0
        if fabric.sum() > max(0.048 * fw**2, 0.25 * area):
            # Leave isolated contrasting insets with their own identity.
            # Split matching cloth into colour bands before measuring area.
            for band in (fabric & (c[sl] < 12), fabric & (c[sl] >= 12)):
                for q, part, (_, _, _, _, count) in islands(band, 0.025 * fw**2):
                    region[q][part] = CLOTH


def read_materials(raw, maps, info, *, links=None):
    frame = raw[:, :, 3]
    support = frame >= 64
    zone, _ = surfaces.zones(raw, maps["labels"], info, maps["depth"])
    labels = FROM_SURFACE[zone].copy()
    labels[support & (labels == OUT)] = UNKNOWN
    base = labels.copy()
    face = info.get("face", {})
    height = info["body_xywh"][3]
    fw = max(12, float(face.get("face_width", height * 0.10)))
    lab = cv2.cvtColor(np.float32(raw[:, :, :3]) / 255.0, cv2.COLOR_RGB2Lab)
    reasons = np.zeros_like(labels)
    _satellites(
        labels, support, info, maps["depth"], fw, height, lab, reasons, links if links is not None else []
    )
    _fabric(lab, labels, info, fw)
    _ornaments(lab, labels, fw)
    reasons[support & (labels == UNKNOWN)] |= 1
    reasons[support & (maps["votes"] < max(2, info.get("views", 0) * 0.5))] |= 2
    reasons[labels != base] |= 4
    reasons[labels == EXTRA] |= 8
    reasons[(frame > 0) & (frame < 230)] |= 16
    return labels, base, reasons, zone


def number_regions(family, original_labels, zones):
    """Split islands and left/right skin, retaining garment type for fold tracing."""
    from studio_grid import PART_NAMES

    from .surfaces import ID

    names = {
        HAIR: "hair",
        FACE: "face",
        ARM: "arm",
        LEG: "leg",
        CLOTH: "dress",
        TRIM: "ornament",
        SHOE: "boot",
        EXTRA: "appendage",
    }
    cloth_types = {"sleeve", "frill", "collar", "skirt", "top", "dress", "ribbon", "bodice", "apron", "pants"}
    groups = family.astype("u2")
    groups[(family == LEG) & (zones == ID["leg_right"])] += 16
    for i, s in enumerate(PART_NAMES):
        if s in ("sleeve", "frill", "collar", "skirt", "bodice", "apron"):
            groups[(original_labels == i) & (family == CLOTH)] += 32 * (i + 1)
    ids = np.zeros_like(family, np.uint16)
    kinds = {}
    for code in np.unique(groups):
        kind = int(code % 16)
        if kind not in names:
            continue
        for sl, area, _ in islands(groups == code, max(4, int(family.size * 0.000004))):
            i = len(kinds) + 1
            if i > 65535:
                raise ValueError("Too many regions for a 16-bit index")
            old = PART_NAMES[np.bincount(original_labels[sl][area]).argmax()]
            kinds[i] = (
                old
                if (kind == CLOTH and old in cloth_types) or (kind == ARM and old == "neck")
                else names[kind]
            )
            ids[sl][area] = i
    return ids, kinds
