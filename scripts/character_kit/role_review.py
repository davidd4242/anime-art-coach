"""Independent second reading of edge-role proposals at physical seams.

``review(fields, proposal, confidence)`` takes a working-size class map and confidence map from
``edge_roles.propose`` and returns ``scene_regions.Claim`` objects only for narrow slivers whose
own evidence agrees. Every sliver must:

* stay inside one source owner, touch unflagged pixels of the target class in another owner
  with no ink between them, and lie within ``reach`` of that seam;
* not border a third object, and not be dominated by an enclosure or print description;
* match the target side's colours clearly better than its own owner's remaining colours
  (median nearest-neighbour dE in Lab).

On top of that, at least two independent cues must hold: target palette (hair, skin or fabric),
skeleton or body zone, a pigment cell shared across the seam, a drawn far edge (ink or background
on the sliver's other side, or an ``OFFSET`` seam description), or a whole-image object prior.
The parsers (second parser and anime votes) count as extra witnesses, never as sufficient ones.

Eyes, brows and outlined head appendages are never claimed. A face pixel may become fringe hair,
and a hair pixel may become face, only in the forehead and temple zone and outside the eye boxes
lifted to cover the brows. Old protection is not read. The target side is evidence of colour
continuity only: claims keep their source owner, and the neighbouring host is not treated as the
same object.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import boundary_fields as bf
from . import visible_parts as vp
from .scene_regions import _offer, _representative, _window

SOURCES = (vp.HAIR, vp.FACE, vp.ARM, vp.LEG, vp.CLOTH, vp.TRIM, vp.SHOE)
TARGETS = (vp.HAIR, vp.FACE, vp.ARM, vp.LEG, vp.CLOTH, vp.SHOE)
_VOTE = {
    vp.HAIR: "hair",
    vp.FACE: "skin",
    vp.ARM: "skin",
    vp.LEG: "skin",
    vp.CLOTH: "cloth",
    vp.SHOE: "cloth",
}
_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


def _validate(f, proposal, confidence):
    prop, conf = np.asarray(proposal), np.asarray(confidence)
    if prop.shape != tuple(f.shape) or prop.dtype != np.uint8 or int(prop.max(initial=0)) >= len(vp.FAMILIES):
        raise ValueError("proposal must be a uint8 family map of the working shape")
    if (
        conf.shape != tuple(f.shape)
        or not np.issubdtype(conf.dtype, np.floating)
        or not np.isfinite(conf).all()
        or conf.min(initial=0) < 0
        or conf.max(initial=0) > 1
    ):
        raise ValueError("confidence must be a finite float map in [0, 1] of the working shape")
    return prop, conf.astype(np.float32)


def _face_zone(f):
    """Forehead and temples only; eye boxes are lifted by their height to cover the brows."""
    u, v = f.head
    y, x = np.ogrid[: f.shape[0], : f.shape[1]]
    zone = f.cranium & ((y < v + 0.12 * f.face_width) | (np.abs(x - u) > 0.3 * f.face_width))
    for eye in f.original.landmarks.get("face", {}).get("eyes", []):
        if eye.get("box"):
            l, t, r, b = np.rint(np.asarray(eye["box"]) * np.tile(f.scale, 2)).astype(int)
            lift = max(b - t, round(0.15 * f.face_width))
            zone[max(0, t - 1 - lift) : b + 1, max(0, l - 1) : r + 1] = False
    return zone


def _candidates(f, prop):
    fam = f.family
    ok = (
        (prop != 0)
        & (prop != fam)
        & f.interior
        & np.isin(fam, SOURCES)
        & np.isin(prop, TARGETS)
        & ((f.structure & bf.APPENDAGE) == 0)
    )
    facial = ok & ((fam == vp.FACE) | (prop == vp.FACE))
    if facial.any():
        pair = ((fam == vp.FACE) & (prop == vp.HAIR)) | ((fam == vp.HAIR) & (prop == vp.FACE))
        ok &= ~facial | (pair & _face_zone(f))
    return ok


def _body(f, win, mm, target, current):
    arm, leg = f.arm[win][mm], f.leg[win][mm]
    if target == vp.ARM:
        body = ((arm < 1.5) | f.chest[win][mm]) & ((arm + 0.35 < leg) | (current != vp.LEG))
    elif target == vp.LEG:
        body = (leg < 1.5) & f.below[win][mm] & ((leg + 0.35 < arm) | (current != vp.ARM))
    elif target == vp.SHOE:
        body = f.footward[win][mm]
    elif target in (vp.HAIR, vp.FACE):
        body = f.cranium[win][mm]
    else:
        body = (f.chest[win] | f.below[win])[mm] | (arm < 1.5) | (leg < 1.5)
    return float(np.mean(body))


def _check(f, win, m, source, target, prop, conf, reach, probe):
    ids, fam, lab = f.ids[win], f.family[win], f.lab[win]
    vis, ink, interior = f.visible[win], f.ink[win], f.interior[win]
    # Only unflagged target pixels in other owners can witness the seam.
    side = (fam == target) & (ids != source) & f.solid[win] & (prop == 0)
    if side.sum() < 3:
        return
    dist = cv2.distanceTransform(np.uint8(~side), cv2.DIST_L2, 3)
    for sl, island, _ in vp.islands(m, 6):
        mm = np.zeros_like(m)
        mm[sl] = island
        # A sliver deeper than the seam band is withheld whole, never cut into a partial move.
        if dist[mm].max() > reach:
            continue
        grown = cv2.dilate(mm.astype(np.uint8), _CROSS) > 0
        contact = int((grown & side).sum())
        if contact < max(3, round(f.pen)):
            continue
        ring = grown & ~mm & ~side
        n = max(1, int(ring.sum()))
        bounded = float((ring & (ink | ~vis)).sum() / n) if ring.any() else 0.0
        third = float((ring & vis & ~ink & (ids != source) & (fam != target)).sum() / n)
        s = f.structure[win][mm]
        if third > 0.25 or np.mean((s & bf.ENCLOSED) != 0) > 0.5:
            continue
        near = cv2.distanceTransform(np.uint8(~mm), cv2.DIST_L2, 3) <= probe
        tref = lab[side & interior & near]
        sref = lab[(ids == source) & interior & near & ~mm & (prop == 0)]
        if len(tref) < 3:
            continue
        own = lab[mm]
        d_t = float(np.median(cKDTree(tref).query(own)[0]))
        d_s = float(np.median(cKDTree(sref).query(own)[0])) if len(sref) >= 3 else 99.0
        if d_t > 9.0 or d_t + 3.0 > d_s:
            continue
        x, y = _representative(mm)
        current = int(fam[y, x])
        cells = f.cells[win]
        shared = np.unique(cells[side])
        cell = float(np.isin(cells[mm], shared[shared > 0]).mean())
        gap = {
            vp.HAIR: f.hair_gap,
            vp.FACE: f.skin_gap,
            vp.ARM: f.skin_gap,
            vp.LEG: f.skin_gap,
            vp.CLOTH: f.fabric_gap,
        }.get(target)
        palette = float((gap[win][mm] < 6.0).mean()) if gap is not None else 0.0
        skeleton = _body(f, win, mm, target, current)
        parser = float((f.other[win][mm] == target).mean())
        anime = float(f.vote(_VOTE[target])[win][mm].mean())
        seam = max(bounded, float(np.mean((s & bf.OFFSET) != 0)))
        context = f.context((x + win[1].start, y + win[0].start), target=vp.FAMILIES[target])
        independent = sum((palette >= 0.6, skeleton >= 0.6, cell >= 0.5, seam >= 0.5, context >= 0.5))
        if independent < 2 or independent + (parser >= 0.5) + (anime >= 0.5) < 3:
            continue
        confidence = float(conf[mm].mean())
        margin = min(1.0, (d_s - d_t) / 10.0)
        score = (
            0.40
            + 0.10 * confidence
            + 0.08 * margin
            + 0.07 * palette
            + 0.07 * skeleton
            + 0.06 * parser
            + 0.05 * anime
            + 0.05 * context
            + 0.07 * cell
            + 0.07 * seam
            - 0.10 * third
        )
        proof = {
            "contact": contact,
            "delta_target": d_t,
            "delta_source": min(d_s, 99.0),
            "palette": palette,
            "skeleton": skeleton,
            "shared_cell": cell,
            "drawn_edge": seam,
            "third_part": third,
            "parser": parser,
            "anime": anime,
            "context": context,
            "proposal": confidence,
        }
        kind = "foreground_hair" if current == vp.FACE else "edge_role"
        yield from _offer(f, win, mm, target, kind, score, proof)


def review(fields, proposal, confidence):
    f = fields
    prop, conf = _validate(f, proposal, confidence)
    labels, _ = ndimage.label(_candidates(f, prop))
    # Same seam depth as edge_roles.propose (about 26-42 px at a 1640 long side); colour is
    # sampled from a narrower probe so a distant shade cannot become a reference.
    reach = max(3.0, min(42.0, max(5.0, 7.0 * f.pen, 0.016 * max(f.shape))))
    probe = max(4.0, 3.0 * f.pen)
    pad = math.ceil(reach + probe) + 2
    claims = []
    for idx, box in enumerate(ndimage.find_objects(labels), 1):
        if box is None:
            continue
        win = _window(f.shape, box, pad)
        comp = labels[win] == idx
        keys = np.unique(f.ids[win][comp].astype(np.int64) * 16 + prop[win][comp])
        for key in keys.tolist():
            source, target = key // 16, key % 16
            m = comp & (f.ids[win] == source) & (prop[win] == target)
            claims.extend(_check(f, win, m, source, target, prop[win], conf[win], reach, probe))
    return sorted(claims, key=lambda r: (-r.score, -r.area, r.centre, r.source, r.kind))
