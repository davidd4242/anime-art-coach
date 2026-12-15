"""Check provisional object assignments against the original paint and body."""

from __future__ import annotations

import cv2
import numpy as np

from . import attachment_review
from . import material_regions as ev
from . import visible_parts as vp
from .scene_regions import _offer, _window


def _measure(f, source, target):
    """Observe the native outline. A piece may share colours with its carrier."""
    tag = (source, target)
    if tag not in f.assessments:
        obs = f.original
        box = f.boxes[source - 1]
        rect = [s.start for s in box][::-1] + [s.stop for s in box][::-1]
        radius = np.sqrt(f.owner_size[source] / np.pi)
        pad = max(4 * f.pen, 2 * radius) + 2 * f.pen
        padding = max(6.0, pad / min(f.scale))
        xy = np.array(rect) / np.tile(f.scale, 2)
        l, t = np.maximum(0, np.floor(xy[:2] - padding).astype(int))
        r, b = np.minimum(f.size, np.ceil(xy[2:] + padding).astype(int))
        sl = np.s_[t:b, l:r]
        # Bound the cost of analysing details on large production canvases.
        if max(b - t, r - l) > 512:
            sl = _window(f.shape, box, max(6, int(np.ceil(pad))))
            own = f.ids[sl] == source
            adjacent = (f.family[sl] == target) & f.visible[sl]
            result = attachment_review.assess(f.lab[sl], f.ink[sl], own, adjacent, f.pen)
        else:
            own = obs.owners[sl] == source
            raw = obs.rgba[sl]
            lab = cv2.cvtColor(raw[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
            adjacent = (obs.material[sl] == target) & (raw[..., 3] >= 190)
            result = attachment_review.assess(lab, obs.ink[sl], own, adjacent, obs.pen)
        f.assessments[tag] = result
    return f.assessments[tag]


def objection(f, c):
    """Return an explicit optical objection, independent of whether an edit is safe."""
    if c.kind in ("ornament_relief", "framed_relief") and c.source in f.original.pleats:
        return "pleated_fabric"
    if c.kind == "carrier_continuity":
        witness = _measure(f, c.source, c.target)
        edge, shape = witness["crossing"], witness["shape"]
        if witness["independent"]:
            return witness["reason"]
        if c.source in f.original.attached and c.current == vp.TRIM and edge["continuity"] < 0.8:
            return "existing_attached_piece"
        if witness["same_material"] and edge["continuity"] >= 0.47:
            return None
        # A pleated extension can have seams of its own. Require directional
        # folds, a real garment contact and measured fabric agreement.
        if (
            c.target == vp.CLOTH
            and shape["fold"] > 0.33
            and shape["radial"] < 0.12
            and c.proof.get("parser", 0) > 0.65
            and edge["continuity"] >= 0.3
            and edge["coverage"] > 0.45
        ):
            return None
        return "unproven_material_continuity"
    if c.kind == "ornament_relief" and (c.proof["radial"] < 0.25 or c.proof["fold"] > 0.42):
        return "no_independent_relief"
    # Never eliminate an entire small subject because of one shared
    # paint island. The whole object has its own independent assessment.
    if c.kind == "shared_paint":
        if c.area > f.owner_size[c.source] * 0.4:
            return "island_would_replace_object"
        if c.current == vp.TRIM and c.target in (vp.ARM, vp.LEG):
            if max(c.proof["anime"], c.proof["parser"]) < 0.45:
                return "unverified_skin_in_an_accessory"
            if c.source in f.original.attached and c.proof["anime"] < 0.45:
                return "preserve_visible_attachment"
    if (
        c.kind == "exposed_skin"
        and c.current == vp.SHOE
        and c.proof["anime"] < 0.4
        and c.proof["parser"] < 0.55
    ):
        return "no_exposed_foot_support"
    return None


def _body(f, sl, own, core, original):
    """A visible joint chain can challenge a hand that was labelled as leg skin."""
    assigned = f.limbs[sl][core]
    if not assigned.size or not assigned.any():
        return
    groups = np.bincount(assigned)
    group = 1 + int(groups[1:].argmax())
    support = float(groups[group] / len(assigned))
    bone = f.bones[group - 1]
    if support < 0.55:
        return
    arm = bone["bone"].endswith(("forearm", "upper_arm"))
    target = vp.ARM if arm else vp.LEG
    if target == original:
        return
    skin = float(f.skin_tone[sl][core].mean())
    human = float((f.other[sl][core] == target).mean())
    anime = float(f.vote("skin")[sl][core].mean())
    matching = (f.arm if arm else f.leg)[sl][core]
    opposite = (f.leg if arm else f.arm)[sl][core]
    # A missing elbow may leave a projected forearm with an uncertainty
    # surcharge. Permit it only with two visual witnesses.
    reach = 1.1 if bone["direct"] else 1.5
    exclusive = float(np.mean((matching + 0.35 < opposite) & (matching < reach)))
    if not bone["direct"] and (human < 0.55 or max(anime, skin) < 0.60):
        return
    proof = {"skin": skin, "anatomy": support, "exclusive": exclusive, "parser": human, "anime": anime}
    if original in (vp.LEG, vp.ARM) and exclusive > 0.65 and max(skin, human, anime) > 0.46:
        yield from _offer(
            f,
            sl,
            own,
            target,
            "limb_chain",
            0.56 + 0.16 * exclusive + 0.13 * support + 0.11 * max(skin, human, anime),
            proof,
        )
    if original == vp.TRIM and skin > 0.68 and exclusive > 0.58 and max(anime, human) > 0.58:
        yield from _offer(
            f,
            sl,
            own,
            target,
            "skin_inside_outline",
            0.44 + 0.18 * skin + 0.14 * support + 0.12 * max(human, anime),
            proof,
        )


def _relief(f, sl, own, core, key):
    # A light rosette or jewel may be surrounded by a frame of the same
    # material. Look for a closed relief *inside* a distinct host.
    ring = ev.rim(own, 2) & f.visible[sl]
    if ring.sum() < 6 or np.mean(f.family[sl][ring] == vp.TRIM) < 0.38:
        return
    shape = _measure(f, key, vp.TRIM)
    geom, edge = shape["shape"], shape["crossing"]
    if (
        edge["coverage"] < 0.55
        or edge["barrier"] < 0.52
        or geom["enclosed"] < 0.66
        or geom["structure"] < 0.20
        or geom["radial"] < 0.11
        or geom["fold"] > 0.22
    ):
        return
    _x, _y, w, h = cv2.boundingRect(own.astype("u1"))
    fill = own.sum() / (w * h)
    # A thin irregular frame around an opening is not its central jewel.
    if fill < 0.5 or max(w, h) > 1.75 * min(w, h):
        return
    score = (
        0.33
        + 0.18 * edge["coverage"]
        + 0.16 * geom["enclosed"]
        + 0.12 * edge["barrier"]
        + 0.2 * geom["radial"]
    )
    yield from _offer(
        f,
        sl,
        own,
        vp.TRIM,
        "framed_relief",
        score,
        {**geom, "fill": fill, "coverage": edge["coverage"], "barrier": edge["barrier"]},
    )


def _fringe(f):
    """Follow hair pigment across a coarse face boundary, away from the eyes."""
    u, v = f.head
    y, x = np.ogrid[: f.shape[0], : f.shape[1]]
    near = ((y < v + 0.12 * f.face_width) | (np.abs(x - u) > 0.3 * f.face_width)) & f.cranium
    inside = near & (f.family == vp.FACE) & f.interior & (f.hair_gap < 4) & (f.hair_gap + 3 < f.skin_gap)
    inside &= (f.near_hair < 0.13 * f.face_width) & ((f.vote("hair") >= 0.5) | (f.other == vp.HAIR))
    for eye in f.original.landmarks.get("face", {}).get("eyes", []):
        if eye.get("box"):
            l, t, r, b = np.rint(np.asarray(eye["box"]) * np.tile(f.scale, 2)).astype(int)
            inside[max(0, t - 1) : b + 1, max(0, l - 1) : r + 1] = False
    for win, region, _ in vp.islands(inside, 7, margin=2):
        link = ev.rim(region) & (f.family[win] == vp.HAIR) & f.solid[win]
        if link.sum() < max(3, 0.22 * np.sqrt(region.sum())):
            continue
        for k in np.unique(f.ids[win][region]):
            m = region & (f.ids[win] == k)
            anime = float(f.vote("hair")[win][m].mean())
            parser = float((f.other[win][m] == vp.HAIR).mean())
            yield from _offer(
                f,
                win,
                m,
                vp.HAIR,
                "foreground_hair",
                0.66 + 0.18 * anime + 0.13 * parser,
                {"anime": anime, "parser": parser, "contact": link.sum()},
            )


def _panel(f, sl, own, core, key):
    """Reclassify a fitted sleeve/boot panel while retaining its own outline.

    Separate outlines can be sewn into a garment. Require a matching
    projected limb and clothing class over the full panel. Existing
    pendants and attached decorations need stronger evidence elsewhere.
    """
    if key in f.original.attached:
        return
    limb = f.limbs[sl][core]
    if not limb.any():
        return
    idx = int(np.bincount(limb)[1:].argmax()) + 1
    bone = f.bones[idx - 1]
    if not bone["direct"] or (limb == idx).mean() < 0.6:
        return
    leg = bone["bone"].endswith("calf")
    if not leg and not bone["bone"].endswith(("forearm", "upper_arm")):
        return
    target = vp.SHOE if leg else vp.CLOTH
    consensus = float((f.other[sl][core] == target).mean())
    if consensus < 0.85 or f.skin_tone[sl][core].mean() > 0.4:
        return
    witness = _measure(f, key, target)
    across = witness["crossing"]
    if across["samples"] < 8 or across["coverage"] < 0.60:
        return
    if leg and (f.footward[sl][core].mean() < 0.7 or across["coverage"] < 0.9):
        return
    if not leg and f.vote("cloth")[sl][core].mean() < 0.72:
        return
    if witness["shape"]["radial"] > 0.4 or witness["reason"] == "foreign_texture":
        return
    idx0, idx1 = np.nonzero(core)
    pt = sl[1].start + np.median(idx1), sl[0].start + np.median(idx0)
    landmark = f.context(pt, ("shoe", "boot", "sock") if leg else ("sleeve", "frill", "drape"))
    if (
        f.context(pt, ("jewel", "bow", "flower", "headpiece"), host=vp.FAMILIES[target]) > 0.9
        and landmark < 0.5
    ):
        return
    yield from _offer(
        f,
        sl,
        own,
        target,
        "garment_panel",
        0.46 + 0.22 * consensus + 0.18 * across["coverage"] + 0.08 * landmark,
        {
            "parser": consensus,
            "contact": across["coverage"],
            "context": landmark,
            "axis": float((limb == idx).mean()),
        },
    )


def alternatives(f):
    """Question whole objects with continuous anatomical or relief evidence."""
    for key, box in enumerate(f.boxes, 1):
        if box is None or f.owner_size[key] < 8:
            continue
        sl = _window(f.shape, box, 4)
        own = (f.ids[sl] == key) & f.visible[sl]
        core = own & f.interior[sl]
        if core.sum() < 6 or own.sum() > 0.014 * f.visible.size:
            continue
        original = int(f.family[sl][core][0])
        if original in (vp.ARM, vp.LEG, vp.TRIM):
            yield from _body(f, sl, own, core, original)
        if original == vp.TRIM and max(own.shape) < 0.21 * f.height:
            yield from _panel(f, sl, own, core, key)
        if original == vp.CLOTH and max(own.shape) < 0.17 * f.height:
            yield from _relief(f, sl, own, core, key)
    yield from _fringe(f)
