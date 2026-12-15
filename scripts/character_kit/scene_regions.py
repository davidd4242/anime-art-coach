"""Competing explanations for visible regions, independent of writing permission."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import find_objects
from scipy.spatial import cKDTree

from . import boundary_fields as bf
from . import material_regions as ev
from . import ornament_shape
from . import visible_parts as vp


@dataclass
class Claim:
    source: int
    current: int
    target: int
    rect: tuple
    mask: np.ndarray
    centre: tuple
    kind: str
    score: float
    proof: dict

    @property
    def sl(self):
        x, y, r, b = self.rect
        return np.s_[y:b, x:r]

    @property
    def area(self):
        return int(self.mask.sum())

    def describe(self):
        return {
            "source": self.source,
            "before": vp.FAMILIES[self.current],
            "candidate": vp.FAMILIES[self.target],
            "kind": self.kind,
            "score": round(self.score, 4),
            "work_box": list(self.rect),
            "work_centre": list(self.centre),
            "samples": self.area,
            "evidence": self.proof,
        }


def _window(shape, sl, pad):
    y, x = sl
    return np.s_[
        max(0, y.start - pad) : min(shape[0], y.stop + pad),
        max(0, x.start - pad) : min(shape[1], x.stop + pad),
    ]


def _representative(mask):
    dist = cv2.distanceTransform(np.pad(mask.astype("u1"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.nonzero(mask)
    # Prefer an interior pixel near the actual mass, not a bounding-box centre.
    density = dist[y, x] - 0.04 * np.hypot(x - x.mean(), y - y.mean())
    best = int(density.argmax())
    return int(x[best]), int(y[best])


def _offer(f, sl, mask, target, kind, score, proof, *, minimum=6):
    if score < 0.43 or not mask.any():
        return
    for win, island, (x, y, w, h, n) in vp.islands(mask, minimum):
        if min(w, h) < 2 or n > max(32, 0.013 * f.visible.size):
            continue
        a, b = _representative(island)
        px, py = x + a + sl[1].start, y + b + sl[0].start
        source = int(f.ids[py, px])
        original = int(f.family[py, px])
        if (
            not source
            or original in (vp.OUT, vp.UNKNOWN)
            or original == target
            or (original == vp.FACE and kind != "foreground_hair")
        ):
            continue
        if not np.all(f.ids[sl][win][island] == source):
            raise ValueError("One proposal crossed original surfaces")
        x += sl[1].start
        y += sl[0].start
        yield Claim(
            source,
            original,
            int(target),
            (x, y, x + w, y + h),
            island.copy(),
            (px, py),
            kind,
            float(min(score, 0.98)),
            {k: round(float(v), 4) for k, v in proof.items()},
        )


def _votes(f, sl, m, target):
    key = {vp.CLOTH: "cloth", vp.HAIR: "hair", vp.ARM: "skin", vp.LEG: "skin", vp.TRIM: "detail"}.get(target)
    anime = float(f.anime[key][sl][m].mean()) if key in f.anime else 0.0
    parser = float((f.other[sl][m] == target).mean())
    return anime, parser


def _continuations(f):
    """Follow a real colour component through an old semantic seam."""
    areas = np.bincount(f.cells.ravel())
    for idx, sl in enumerate(f.cell_boxes, 1):
        if sl is None or areas[idx] < 24:
            continue
        m = f.cells[sl] == idx
        local = f.family[sl]
        hist = np.bincount(local[m], minlength=len(vp.FAMILIES))
        target = int(hist.argmax())
        if target not in (vp.CLOTH, vp.ARM, vp.LEG, vp.HAIR, vp.SHOE) or hist[target] < 0.65 * areas[idx]:
            continue
        intrusion = m & (local != target) & f.interior[sl]
        if intrusion.sum() < 5:
            continue
        host = m & (local == target)
        ab = f.lab[sl]
        ids = f.ids[sl]
        for source in np.unique(ids[intrusion]):
            patch = intrusion & (ids == source)
            if not source or patch.sum() < 5:
                continue
            rim = ev.rim(patch) & host
            if rim.sum() < max(3, 0.14 * np.sqrt(patch.sum())):
                continue
            reference = np.median(ab[rim], axis=0)
            dist = np.linalg.norm(ab - reference, axis=2)
            patch &= dist < 13.0
            if patch.sum() < 5 or (ev.rim(patch) & rim).sum() < 3:
                continue
            anatomy = 0.0
            original = int(local[patch][0])
            if target in (vp.ARM, vp.LEG):
                if original not in (vp.TRIM, vp.CLOTH, vp.SHOE) or f.skin_tone[sl][patch].mean() < 0.62:
                    continue
                supported = (
                    (f.leg[sl] < 1.5) & f.below[sl] if target == vp.LEG else ((f.arm[sl] < 1.5) | f.chest[sl])
                )
                anatomy = float(supported[patch].mean())
                if anatomy < 0.6:
                    continue
            elif target == vp.HAIR:
                if original not in (vp.TRIM, vp.CLOTH, vp.ARM) or f.hair_gap[sl][patch].mean() > 6:
                    continue
            elif target == vp.SHOE:
                if original not in (vp.TRIM, vp.CLOTH) or f.footward[sl][patch].mean() < 0.72:
                    continue
            elif original != vp.TRIM:
                continue
            anime, parser = _votes(f, sl, patch, target)
            x, y = _representative(patch)
            context = f.context((x + sl[1].start, y + sl[0].start), target=vp.FAMILIES[target])
            gap = float(np.median(dist[patch]))
            dominance = hist[target] / areas[idx]
            score = (
                0.36
                + 0.15 * dominance
                + 0.12 * (gap < 5)
                + 0.13 * anime
                + 0.12 * parser
                + 0.11 * context
                + 0.13 * anatomy
            )
            if target == vp.CLOTH and f.fabric_gap[sl][patch].mean() > 6:
                score -= 0.15
            yield from _offer(
                f,
                sl,
                patch,
                target,
                "shared_paint",
                score,
                {
                    "delta": gap,
                    "dominance": dominance,
                    "anime": anime,
                    "parser": parser,
                    "context": context,
                    "anatomy": anatomy,
                },
            )


def _exposed(f):
    """Find skin even if a previous mask swallowed an entire opening."""
    skin = f.skin_tone & f.interior
    warm = skin & (f.lab[..., 1] >= 2.5) & (f.lab[..., 2] >= -3.7)
    upper = f.chest | ((f.arm < 1.28) & ~f.footward)
    bottom = f.below & (f.leg < 1.4)
    for target, where, markers in (
        (vp.ARM, upper, ("neck", "hand", "bare_shoulder")),
        (vp.LEG, bottom & ~upper, ("bare_leg",)),
    ):
        eligible = warm & where & np.isin(f.family, [vp.CLOTH, vp.TRIM, vp.SHOE])
        ids = np.where(eligible, f.ids, 0)
        for source, sl in enumerate(find_objects(ids), 1):
            if sl is None:
                continue
            area = ids[sl] == source
            if area.sum() < 8:
                continue
            for win, m, (_, _, w, h, n) in vp.islands(area, 8):
                if min(w, h) < 2 or n > f.visible.size * 0.012:
                    continue
                start_y = sl[0].start + win[0].start
                start_x = sl[1].start + win[1].start
                crop = np.s_[start_y : start_y + h, start_x : start_x + w]
                thickness = cv2.distanceTransform(np.pad(m.astype("u1"), 1), cv2.DIST_L2, 5).max()
                if thickness < max(1.36, 0.95 * f.pen):
                    continue
                x, y = _representative(m)
                p = (x + start_x, y + start_y)
                anime, parser = _votes(f, crop, m, target)
                evidence = f.context(p, markers)
                near = float((f.near_skin[crop][m] < max(4 * f.pen, 0.008 * f.height)).mean())
                preference = float((f.skin_gap[crop][m] + 1.3 < f.fabric_gap[crop][m]).mean())
                body = float(f.chest[crop][m].mean()) if target == vp.ARM else float(f.direct[crop][m].mean())
                clothes = float((f.other[crop][m] == vp.CLOTH).mean())
                # Clothing may have the same base hue as skin. Reject a
                # region supported by colour alone or only by the skeleton.
                if max(anime, parser, near) < 0.4 and not (
                    evidence > 0.6 and preference > 0.7 and body > 0.75
                ):
                    continue
                openness = (
                    target == vp.ARM
                    and f.profile["shoulders"] in ("bare", "mixed")
                    or target == vp.LEG
                    and f.profile["legs"] in ("bare", "mixed")
                )
                edge = float(((f.structure[crop][m] & bf.LAYERED) != 0).mean())
                score = (
                    0.37
                    + 0.22 * anime
                    + 0.14 * parser
                    + 0.13 * near
                    + 0.13 * preference
                    + 0.10 * evidence
                    + 0.06 * body
                    + 0.11 * edge
                    + 0.055 * openness
                    - 0.09 * clothes
                )
                if target == vp.LEG and f.profile["legs"] == "stockings" and anime < 0.7:
                    score -= 0.14
                yield from _offer(
                    f,
                    crop,
                    m,
                    target,
                    "exposed_skin",
                    score,
                    {
                        "anime": anime,
                        "parser": parser,
                        "near_skin": near,
                        "colour_advantage": preference,
                        "mixed_edge": edge,
                        "context": evidence,
                        "body_support": body,
                        "cloth_agreement": clothes,
                    },
                )


def _neighbours(f):
    """Look at the support of small shapes, including complete old surfaces."""
    pad = max(3, round(0.007 * f.height))
    for key, box in enumerate(f.boxes, 1):
        if box is None:
            continue
        sizes = [s.stop - s.start for s in box]
        if min(sizes) < 3 or max(sizes) > 0.24 * f.height:
            continue
        sl = _window(f.shape, box, pad)
        own = (f.ids[sl] == key) & f.visible[sl]
        active = own & f.interior[sl]
        n = int(active.sum())
        if n < 8 or n > 0.009 * f.visible.size:
            continue
        original = int(f.family[sl][active][0])
        if original not in (vp.CLOTH, vp.HAIR, vp.TRIM, vp.SHOE, vp.ARM, vp.LEG):
            continue
        ring = ev.rim(own, max(2, round(2.7 * f.pen))) & f.solid[sl]
        if ring.sum() < 4:
            continue
        hist = np.bincount(f.family[sl][ring], minlength=len(vp.FAMILIES)) / ring.sum()
        x, y = _representative(active)
        p = (x + sl[1].start, y + sl[0].start)
        local = f.lab[sl]
        context = f.context(p, target="trim")
        if original in (vp.TRIM, vp.CLOTH, vp.ARM, vp.HAIR):
            for target in (vp.HAIR, vp.CLOTH, vp.SHOE):
                if original == target or hist[target] < 0.32:
                    continue
                if original in (vp.ARM, vp.HAIR) and target != vp.HAIR:
                    continue
                if target == vp.SHOE and not f.footward[p[1], p[0]]:
                    continue
                adjacent = ring & (f.family[sl] == target)
                if adjacent.sum() < 4:
                    continue
                ref = local[adjacent]
                samples = local[active]
                d = cKDTree(ref).query(samples)[0]
                overlap = float((d < 7).mean())
                if overlap < 0.44:
                    continue
                anime, parser = _votes(f, sl, active, target)
                supporting = f.context(p, target=vp.FAMILIES[target])
                if target == vp.SHOE and f.direct[sl][active].mean() < 0.5:
                    continue
                if target == vp.HAIR and original == vp.ARM and f.skin_tone[sl][active].mean() > 0.4:
                    continue
                seam = float(
                    (
                        (f.structure[sl][active] & (bf.LAYERED | bf.STRAND | bf.OFFSET | bf.ENCLOSED)) != 0
                    ).mean()
                )
                score = (
                    0.25
                    + 0.21 * overlap
                    + 0.16 * hist[target]
                    + 0.16 * anime
                    + 0.14 * parser
                    + 0.14 * supporting
                    + 0.1 * seam
                )
                if target == vp.SHOE and original == vp.TRIM:
                    score += 0.11 * overlap
                if target == vp.CLOTH and context >= 0.70:
                    score -= 0.08
                yield from _offer(
                    f,
                    sl,
                    own,
                    target,
                    "carrier_continuity",
                    score,
                    {
                        "colour_overlap": overlap,
                        "host_share": hist[target],
                        "context": supporting,
                        "anime": anime,
                        "parser": parser,
                        "seam": seam,
                    },
                )
        if original in (vp.CLOTH, vp.HAIR, vp.SHOE) and min(sizes) >= 6:
            if max(sizes) > 0.108 * f.height or max(sizes) > 3.3 * min(sizes):
                continue
            geometry = ornament_shape.describe(local, f.ink[sl], own, f.pen)
            flower = f.context(p, ("jewel", "flower", "bow", "headpiece"))
            concentric = geometry["radial"]
            if max(concentric, geometry["structure"]) < 0.25:
                continue
            anime, parser = _votes(f, sl, active, vp.TRIM)
            score = (
                0.24
                + 0.31 * concentric
                + 0.10 * geometry["enclosed"]
                + 0.13 * geometry["structure"]
                - 0.19 * geometry["fold"]
                + 0.10 * anime
                + 0.10 * parser
                + 0.18 * flower
            )
            if original == vp.HAIR and not flower:
                score -= 0.18
            yield from _offer(
                f,
                sl,
                own,
                vp.TRIM,
                "ornament_relief",
                score,
                {**geometry, "context": flower, "anime": anime, "parser": parser},
            )


def _head_features(f):
    """A hair-coloured tuft may belong to a raised ear with a visible inner rim."""
    x, y = f.head
    yy, xx = np.ogrid[: f.shape[0], : f.shape[1]]
    side = np.abs(xx - x)
    crown = (
        (side > 0.25 * f.face_width)
        & (side < 1.28 * f.face_width)
        & (yy < y - 0.14 * f.face_width)
        & (yy > y - 1.34 * f.face_width)
    )
    hair = (f.family == vp.HAIR) & crown & f.visible
    if not hair.any():
        return
    # Use an earlier *description* of enclosure, never the veto bit.
    inside = ((f.structure & bf.APPENDAGE) != 0) & hair
    warm = (f.lab[..., 1] > 7) & (f.lab[..., 2] > -6) & (f.lab[..., 0] > 45) & crown & f.solid
    radius = max(4, round(0.16 * f.face_width))
    for sl, mask, _ in vp.islands(inside, 5, margin=radius):
        x0, y0 = _representative(mask)
        point = x0 + sl[1].start, y0 + sl[0].start
        context = f.context(point, ("animal_ear", "horn"))
        if not context:
            continue
        surround = ev.rim(mask, max(2, round(0.10 * f.face_width)))
        if not surround.any():
            continue
        interior = int((warm[sl] & surround).sum())
        border = int((f.ink[sl] & surround).sum())
        if min(interior, border) < 5:
            continue
        for k in np.unique(f.ids[sl][mask]):
            zone = mask & (f.ids[sl] == k)
            score = 0.57 + 0.21 * context + 0.065 * (border > 0.12 * mask.sum())
            yield from _offer(
                f,
                sl,
                zone,
                vp.EXTRA,
                "raised_appendage",
                score,
                {"context": context, "rim": border, "inner_colour": interior},
            )


def propose(fields):
    """All proposals are measured before any one explanation changes the image."""
    result = []
    for rule in (_continuations, _exposed, _neighbours, _head_features):
        result.extend(rule(fields))
    return sorted(result, key=lambda r: (-r.score, -r.area, r.centre, r.source, r.kind))
