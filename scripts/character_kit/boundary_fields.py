"""Local carrier evidence over a frozen, verified surface map.

All distances refer to the current drawing. The analysis has no input for
a scoring location, a reference name or a user-selected region.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import layer_anatomy
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp
from .reading_review import _project

OFFSET, ENCLOSED, LAYERED, APPENDAGE, TETHER, LIMB, STRAND, AMBIGUOUS = (1 << i for i in range(8))
REASONS = {
    OFFSET: "unsupported_semantic_seam",
    ENCLOSED: "enclosure_or_print",
    LAYERED: "narrow_layer_over_skin",
    APPENDAGE: "outlined_head_appendage",
    TETHER: "detached_flap_on_a_limb",
    LIMB: "appearance_disagrees_with_limb",
    STRAND: "continuous_hair_or_trim",
    AMBIGUOUS: "competing_local_owners",
}


def grow(m, n):
    return cv2.dilate(np.uint8(m), vp.disk(n)) != 0


def inside(m):
    # Padding matters for an object cut off by the canvas.
    return cv2.distanceTransform(np.pad(np.uint8(m), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]


class Fields:
    def __init__(self, view, scene, marks):
        factor = min(1.0, 1400 / max(view.size))
        self.shape = tuple(max(1, round(a * factor)) for a in view.size[::-1])
        self.scale = np.array(self.shape[::-1]) / view.size
        self.family = _project(scene.material, self.shape)
        self.owner = _project(scene.owners, self.shape)
        self.tone = _project(view["paint"], self.shape)
        self.depth = _project(view["inverse_depth"], self.shape).astype("f") / 65535.0
        self.track = _project(view["lock_id"], self.shape)
        raw = _project(view.raw, self.shape)
        self.solid = (self.owner > 0) & (raw[..., 3] >= 230)
        self.lab = cv2.cvtColor(raw, cv2.COLOR_RGB2LAB)
        self.lab[~self.solid] = (238, 128, 128)
        self.l, self.a, self.b = cv2.split(self.lab.astype("f") - [0, 128, 128])
        self.chroma = np.hypot(self.a, self.b)
        self.pen = max(0.75, view.width * self.scale.mean())
        self.height = max(30, cv2.boundingRect(np.uint8(self.solid))[3])
        self.unit = max(1, round(max(self.pen, 0.00135 * self.height)))
        self.ink = ev.coverage(view["paint"] == paint.LINE, self.shape)
        self.barrier = self.ink | ev.coverage((view["motif_id"] != 0) | (view["feature_id"] != 0), self.shape)
        self.block = self.barrier | ~self.solid | (self.track > 0) | (self.tone == paint.HIGHLIGHT)
        self.block |= _project(scene.veto, self.shape)
        self.skin = ev.skin_palette(self.family, self.tone, self.lab, self.barrier | ~self.solid)
        packed = _project(scene.ownership.parser, self.shape)
        self.vote = np.where((packed & 255) >= 184, ev.ATR[packed >> 8], 0).astype("u1")
        self.arm, self.leg, self.limbs, self.bones = layer_anatomy.supports(
            self.shape, self.scale, marks.get("joints", {})
        )
        self.direct = np.array([False] + [b["direct"] for b in self.bones])[self.limbs]
        self.risk = np.zeros(self.shape, "u1")
        self.offer = np.zeros_like(self.risk)
        self.eyes = [
            np.asarray(e["box"]).reshape(2, 2).mean(axis=0) * self.scale
            for e in marks.get("face", {}).get("eyes", [])
            if e.get("box")
        ]

    def note(self, sl, m, cue, target=None):
        """A structural warning does not by itself propose a change."""
        near = m & self.solid[sl]
        self.risk[sl][near] |= cue
        if target is None:
            return
        old = self.offer[sl]
        mask = near & ~self.block[sl] & (self.family[sl] != target)
        conflict = mask & (old != 0) & (old != target)
        self.risk[sl][conflict] |= AMBIGUOUS
        old[mask] = target
        old[(self.risk[sl] & AMBIGUOUS) != 0] = 0


def _continuity(f, side_a, side_b, sl, piece, lab, depth):
    """Is a small semantic incursion on the wrong side of the optical edge?"""
    ids = f.family[sl]
    a, b = piece & (ids == side_a), piece & (ids == side_b)
    if not a.any() or not b.any():
        return
    if a.sum() < b.sum():
        a, b = b, a
        side_a, side_b = side_b, side_a
    # Only repair a short incursion, with matching nearby colours on the
    # larger bank. An entire ribbon could have the same colour as a sleeve.
    if b.sum() < 5 or b.sum() > 0.42 * a.sum():
        return
    reach = max(3, round(0.009 * f.height))
    close = a & grow(b, reach)
    if close.sum() < 8 or inside(close).max() < 1.8:
        return
    sample = b & grow(a, reach)
    if sample.sum() < 0.72 * b.sum():
        return
    colour = np.median(lab[close], axis=0)
    d = np.abs(lab[sample].astype("f") - colour)
    if np.median(d[:, 0]) > 10 or np.median(np.hypot(d[:, 1], d[:, 2])) > 5:
        return
    if abs(np.median(depth[sample]) - np.median(depth[close])) > 0.022:
        return
    vote = f.vote[sl]
    parser_matches = np.mean(vote[sample] == side_a) > 0.52 and np.mean(vote[close] == side_a) > 0.55
    skin = np.mean(f.skin[sl][sample]) > 0.65
    projected = np.mean(f.direct[sl][sample]) > 0.60
    anchors = {vp.ARM: f.arm[sl], vp.LEG: f.leg[sl]}
    standing = side_a in anchors and projected and np.mean(anchors[side_a][sample] < 1.05) > 0.75
    physical_skin = side_a in anchors and skin and standing
    fabric = side_a == vp.CLOTH and side_b in anchors and not skin and np.mean(f.skin[sl][sample]) < 0.1
    hair = side_a == vp.HAIR and side_b in (vp.TRIM, vp.CLOTH, vp.ARM)
    parallel = hair and np.mean(f.track[sl][close] != 0) > 0.52
    if not (physical_skin or fabric or parallel or parser_matches):
        return
    # The second parser cannot both supply the candidate and certify it.
    change = parser_matches and (physical_skin or fabric or parallel) and a.sum() > 3 * b.sum()
    f.note(sl, sample, STRAND if hair else OFFSET, side_a if change else None)


def unsupported_edges(f):
    """Require an actual connected optical component, not proximity across ink.

    Two optically continuous banks separated by semantic labels are suspect.
    Adaptive gradient barriers keep cast shadows and printing on their own side.
    """
    select = f.solid & ~f.barrier & np.isin(f.family, [vp.HAIR, vp.ARM, vp.CLOTH, vp.LEG, vp.TRIM, vp.SHOE])
    colour = cv2.morphologyEx(f.lab, cv2.MORPH_GRADIENT, vp.disk(1))
    step = cv2.morphologyEx(f.depth, cv2.MORPH_GRADIENT, vp.disk(1))
    flat = select & (colour[..., 0] < 25) & (colour[..., 1:].max(axis=2) < 9) & (step < 0.024)
    flat &= np.isin(f.tone, [paint.BASE, paint.SHADOW, paint.TRANSITION])
    for sl, m, (_, _, w, h, n) in vp.islands(flat, max(24, round(0.000024 * f.height**2))):
        if min(w, h) < 3:
            continue
        classes, counts = np.unique(f.family[sl][m], return_counts=True)
        if not 2 <= len(classes) <= 3:
            continue
        base = int(classes[counts.argmax()])
        for k in classes:
            if k != base and {base, k} != {vp.SHOE, vp.LEG}:
                _continuity(f, base, int(k), sl, m, f.lab[sl], f.depth[sl])


def mixed_boundaries(f):
    """A band crossing exposed skin or a garment turning into a thin loop.

    Keep the two readings as alternatives: a cast shadow, a translucent ribbon
    and an opaque seam do not authorize a skin repaint.
    """
    h = f.height
    r = max(4, round(0.012 * h))
    on_cloth = f.family == vp.CLOTH
    on_skin = np.isin(f.family, [vp.ARM, vp.LEG])
    trim = f.family == vp.TRIM
    # A real contour in the ambiguous area must also have another visible
    # bank. Only mark the narrow ribbon/neckline inside the object.
    neighbourhood = grow(on_skin, r) & grow(on_cloth, r)
    latent = neighbourhood & on_cloth & f.solid
    ridge = grow(f.ink, max(1, f.unit))
    # Do not promote shared colour at a broad skirt/skin transition.
    edge = cv2.morphologyEx(f.lab, cv2.MORPH_GRADIENT, vp.disk(1))
    trace = (edge[..., 1:].max(axis=2) > 8) | (edge[..., 0] > 32) | ridge
    ink_on_skin = grow(trace & on_skin, 2 * f.unit)
    prong = (f.b < 0) & (f.chroma > 6) & (f.chroma < 36)
    narrow = on_cloth & (inside(on_cloth) < r * 0.74)
    side = (f.family == vp.LEG) & (f.leg < 1.4)
    # A local, thin tongue of pale textile among warm skin pixels. Demand
    # skin on opposing sides or a visible rim and a second garment accent.
    above = grow(side, 2 * r)
    bank = cv2.boxFilter(np.float32(on_skin), -1, (2 * r + 1, 2 * r + 1))
    changing = (bank > 0.22) & (bank < 0.88) & (grow(ink_on_skin | ridge, r // 2))
    tier = (prong & narrow & above & (bank > 0.34)) | (f.skin & grow(trim, r) & ~above)
    suspect = latent & changing & tier
    # A colour transition which moves away from a transverse keyline at the
    # shoulder is a registration concern even when the boundary is not ink.
    anchors = grow(on_skin & (f.family == vp.ARM), r)
    junction = latent & anchors & grow(trim, r) & grow(trace & on_cloth, 2 * f.unit)
    suspect |= junction & (f.l > 184) & (f.chroma < 26) & (bank > 0.12)
    f.note(np.s_[:, :], grow(suspect, 2 * f.unit) & latent, LAYERED)
    # The first parser may have labelled the visible skin under a sheer
    # layer as trim. Check for two exposed banks of actual skin pigment.
    visible_limb = grow((f.family == vp.LEG) | (trim & f.skin), 2 * r)
    under = f.direct & visible_limb & on_cloth & (f.b >= 0) & (f.leg < 0.92)
    bare = f.skin & (f.leg < 1.28) & f.solid & (np.isin(f.family, [vp.LEG, vp.ARM, vp.TRIM]) | under)
    reach = max(4, round(0.021 * h))
    half = np.ones((1, reach + 1), "u1")
    left = cv2.dilate(bare.astype("u1"), half, anchor=(reach, 0)) > 0
    right = cv2.dilate(bare.astype("u1"), half, anchor=(0, 0)) > 0
    overlap = left & right & prong & on_cloth & (f.l > 148) & (f.leg < 1.22) & ~bare
    f.note(np.s_[:, :], overlap & grow(trace, 3 * f.unit), LAYERED)
    # An interior hole bounded by the same trim can show the underlying
    # garment. Detect closed loops geometrically, including weak colour rims.
    solid_trim = trim & f.solid
    loop_radius = max(1, round(h * 0.002))
    closed = cv2.morphologyEx(np.uint8(solid_trim), cv2.MORPH_CLOSE, vp.disk(loop_radius))
    for sl, m, (_, _, w, hh, n) in vp.islands(closed, max(16, 0.000045 * h * h), margin=r):
        if max(w, hh) > 0.29 * h or min(w, hh) < 0.008 * h:
            continue
        outside = ~m
        cnt, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(outside), connectivity=4)
        for i in range(1, cnt):
            x, y, a, b, area = stats[i]
            if (
                x <= 0
                or y <= 0
                or x + a >= m.shape[1]
                or y + b >= m.shape[0]
                or area < max(6, 0.00001 * h * h)
            ):
                continue
            hole = cc == i
            if np.mean(on_cloth[sl][hole]) < 0.46:
                continue
            around = ev.rim(hole, max(2, r // 2)) & solid_trim[sl]
            if np.any(around) and np.mean(trace[sl][around]) > 0.18:
                f.note(
                    sl,
                    grow(around, 2 * f.unit)
                    & solid_trim[sl]
                    & (grow(trace[sl], f.unit) | (f.chroma[sl] > 18)),
                    ENCLOSED,
                )


def head_edges(f):
    """A tuft inside a raised ear often looks identical to the adjacent hair.

    Locate a separate warm interior near the outer silhouette, bounded by a
    rim and alternating with the scalp class. Never remove an existing lock.
    """
    if len(f.eyes) != 2:
        return
    left, right = sorted(f.eyes, key=lambda p: p[0])
    mid = (left + right) / 2
    dist = np.linalg.norm(right - left)
    if dist < 9:
        return
    y, x = np.ogrid[: f.shape[0], : f.shape[1]]
    # Keep both sides independent. A single visible ear is quite common.
    side = (np.abs(x - mid[0]) > 0.52 * dist) & (np.abs(x - mid[0]) < 2.55 * dist)
    top = (y < mid[1] - 0.24 * dist) & (y > mid[1] - 2.24 * dist)
    hair = f.family == vp.HAIR
    surround = grow(~f.solid, max(4, 0.46 * dist))
    crown = side & top
    warm = crown & np.isin(f.family, [vp.TRIM, vp.HAIR, vp.ARM, vp.EXTRA])
    warm &= (f.a > 6) & (f.l > 114) & (f.b > -3) & (f.chroma > 11) & surround
    radius = max(4, round(0.42 * dist))
    for sl, m, (_, _, w, h, n) in vp.islands(warm, max(9, 0.008 * dist**2), margin=radius):
        if min(w, h) < 0.09 * dist or max(w, h) > 0.89 * dist or n < 0.24 * w * h:
            continue
        shell = ev.rim(m, max(1, 0.11 * dist))
        nearby = ev.rim(m, radius)
        field = f.family[sl]
        if not (nearby & (field == vp.OUT)).any() or np.mean(f.ink[sl][shell]) < 0.025:
            continue
        if not (nearby & (field == vp.TRIM)).any() or np.mean(hair[sl][nearby]) < 0.12:
            continue
        region = grow(m, max(3, 0.30 * dist)) & crown[sl]
        tuft = region & hair[sl] & (f.l[sl] > 175) & (f.chroma[sl] < 26)
        if tuft.sum() > 0.018 * dist**2:
            f.note(sl, tuft, APPENDAGE)


def details(f):
    """Small relief with a keyline and an internally distinct material.

    A saturated fabric field, plate of flat print, or facial accent is not
    enough. The outline is measured on the *outside* of each core.
    """
    r = max(3, round(0.009 * f.height))
    k = vp.disk(r)
    diff = np.zeros(f.shape, "f")
    for channel in [f.a, f.b]:
        channel = channel.astype("f")
        base = cv2.morphologyEx(channel, cv2.MORPH_OPEN, k)
        other = cv2.morphologyEx(channel, cv2.MORPH_CLOSE, k)
        diff += np.maximum(channel - base, other - channel) ** 2
    eligible = f.solid & np.isin(f.family, [vp.CLOTH, vp.HAIR, vp.ARM, vp.SHOE, vp.TRIM])
    accents = eligible & (diff > 15**2) & (f.chroma > 21)
    accents = cv2.morphologyEx(np.uint8(accents), cv2.MORPH_CLOSE, vp.disk(f.unit))
    level = f.lab[..., 0]
    ridge = f.ink | (cv2.morphologyEx(level, cv2.MORPH_GRADIENT, vp.disk(1)) > 46)
    for sl, m, (_, _, w, h, n) in vp.islands(accents, max(8, 0.085 * r * r), margin=r):
        if max(w, h) > 6 * r or min(w, h) < 0.24 * r or n < 0.17 * w * h or max(w, h) > 3.4 * min(w, h):
            continue
        field = f.family[sl]
        ring = ev.rim(m, max(1, r // 2))
        exterior = ring & f.solid[sl]
        if not ring.any() or exterior.sum() < 0.86 * ring.sum():
            continue
        host = int(np.bincount(field[exterior]).argmax())
        if host not in (vp.CLOTH, vp.HAIR, vp.SHOE, vp.ARM) or np.mean(field[exterior] == host) < 0.62:
            continue
        dst = m & (field == host)
        if dst.sum() < 0.35 * n or np.mean(f.skin[sl][dst]) > 0.38:
            continue
        pigment = f.lab[sl].astype("f")
        ref = np.median(pigment[m], axis=0)
        surround = pigment[exterior]
        delta = np.linalg.norm(surround[:, 1:] - ref[1:], axis=1)
        if np.median(delta) < 22 or np.mean(delta < 9) > 0.18:
            continue
        outline = ev.rim(m, 1)
        if not outline.any() or np.mean(ridge[sl][outline]) < 0.34:
            continue
        core = pigment[m, 0]
        relief = np.ptp(core) > 72 and np.mean(core > 212) > 0.02 and np.mean(core < 168) > 0.08
        rim_support = np.mean(field[m] == vp.TRIM) > 0.10 or np.mean(f.vote[sl][m] == vp.TRIM) > 0.55
        if not (relief or rim_support):
            continue
        strong = relief and rim_support and n > 0.24 * r * r and np.mean(ridge[sl][outline]) > 0.53
        f.note(sl, dst, ENCLOSED, vp.TRIM if strong else None)


def surrounded_details(f):
    """Trace a closed graphic element cut in two by a semantic boundary.

    Use a complete outer contour and a concentric inner structure. An open
    sleeve seam or a flat fabric hole alone does not define an ornament.
    """
    light = f.lab[..., 0]
    gradient = cv2.morphologyEx(light, cv2.MORPH_GRADIENT, vp.disk(1))
    ridges = (f.ink | (gradient > 34)) & f.solid
    outline = cv2.morphologyEx(np.uint8(ridges), cv2.MORPH_CLOSE, vp.disk(1))
    paths, tree = cv2.findContours(outline, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    if tree is None:
        return
    r = max(3, 0.007 * f.height)
    for p, link in zip(paths, tree[0], strict=True):
        if link[3] < 0 or len(p) < 5:
            continue
        x, y, w, h = cv2.boundingRect(p)
        if min(w, h) < 0.52 * r or max(w, h) > 5.2 * r or max(w, h) > 2.35 * min(w, h):
            continue
        area = cv2.contourArea(p)
        if area < 0.36 * w * h or 4 * np.pi * area / max(1, cv2.arcLength(p, True) ** 2) < 0.38:
            continue
        pad = round(r * 0.95)
        l, t = max(0, x - pad), max(0, y - pad)
        sl = np.s_[t : y + h + pad, l : x + w + pad]
        ids = f.family[sl]
        patch = np.zeros_like(ids)
        cv2.drawContours(patch, [p - [l, t]], -1, 1, -1)
        interior = patch > 0
        envelope = ev.rim(interior, max(2, round(0.35 * min(w, h))))
        if not envelope.any() or (f.solid[sl][interior].mean() < 0.96):
            continue
        attaches = ids == vp.TRIM
        carrier = np.isin(ids, [vp.CLOTH, vp.HAIR, vp.SHOE])
        if np.mean(carrier[interior]) < 0.24 or np.mean(attaches[envelope]) < 0.15:
            continue
        # A simple empty loop lacks its own core. Seek relief on a local
        # surround, either a colour reversal or multiple keylines.
        frame = ev.rim(interior, pad)
        contrast = f.chroma[sl][frame]
        if len(contrast) < 8 or np.ptp(f.l[sl][frame]) < 47:
            continue
        central = np.median(f.chroma[sl][interior])
        separate = abs(np.median(contrast) - central) > 12
        if not separate or np.mean(ridges[sl][frame]) < 0.17:
            continue
        region = (interior | envelope) & carrier & grow(ridges[sl], f.unit)
        f.note(sl, region, ENCLOSED)


def occluded_tips(f):
    """Follow a visible hair tongue into a different label without crossing ink."""
    hair = f.family == vp.HAIR
    if not hair.any():
        return
    # Measurements from the same drawing. Two touching hair banks with
    # different roots are never treated as the continuation of one lock.
    distance = max(4, round(0.014 * f.height))
    uncertain = np.isin(f.family, [vp.CLOTH, vp.TRIM, vp.ARM]) & f.solid
    narrow = (inside(~hair) < distance) & uncertain
    vote = narrow & (f.vote == vp.HAIR)
    seeds = hair & (f.track > 0)
    if not seeds.any():
        return
    allowed = (hair | vote) & f.solid & ~f.barrier
    edge = cv2.morphologyEx(f.lab, cv2.MORPH_GRADIENT, vp.disk(1))
    allowed &= (edge[..., 1:].max(axis=2) < 12) & (edge[..., 0] < 39)
    region = allowed & grow(vote, distance)
    for sl, m, (_, _, w, h, n) in vp.islands(region, max(18, 0.12 * distance**2)):
        fragment = m & vote[sl]
        if fragment.sum() < max(7, 0.04 * n) or fragment.sum() > 0.55 * n:
            continue
        base = m & seeds[sl]
        labels, count = np.unique(f.track[sl][base], return_counts=True)
        if len(labels) != 1 or count[0] < 0.26 * n:
            continue
        if min(w, h) < 3 or max(w, h) < distance * 0.9:
            continue
        lab = f.lab[sl]
        diff = np.median(lab[base], axis=0) - np.median(lab[fragment], axis=0)
        if np.linalg.norm(diff[1:]) > 6 or abs(diff[0]) > 21:
            continue
        cloud = np.argwhere(m)
        eigen, vectors = np.linalg.eigh(np.cov(cloud.T))
        if eigen[1] < 3.6 * max(0.5, eigen[0]):
            continue
        axis = vectors[:, -1]
        # Project the finite 2-D coordinates once. Some Accelerate GEMV
        # paths report spurious floating-point errors on small tall arrays.
        along = cloud[:, 0] * axis[0] + cloud[:, 1] * axis[1]
        core = along[base[m]]
        tip = along[fragment[m]]
        continuous = abs(np.median(tip) - np.median(core)) > 0.27 * np.ptp(along)
        stable = abs(np.median(f.depth[sl][fragment]) - np.median(f.depth[sl][base])) < 0.014
        if stable and continuous:
            # The remote original track id is not transferred onto the
            # fragment. It would amount to guessing a hidden connection.
            f.note(sl, fragment, STRAND, vp.HAIR if np.mean(f.skin[sl][fragment]) < 0.1 else None)
