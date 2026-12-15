"""Check lower-limb appearance along observed joints and visible silhouettes."""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp


def _axis(f, chain):
    """Project a shaft into a local along/across frame without extrapolating a joint."""
    h, w = f.shape
    points = (np.array([chain[0]["start"]] + [s["end"] for s in chain]) + 0.5) * f.scale - 0.5
    radii = np.array([b["radius"] for b in chain]) * f.scale.mean()
    pad = 2.6 * radii.max()
    l, t = np.maximum(0, np.floor(points.min(axis=0) - pad).astype(int))
    r, b = np.minimum([w, h], np.ceil(points.max(axis=0) + pad).astype(int) + 1)
    if l >= r or t >= b:
        return None
    sl = np.s_[t:b, l:r]
    y, x = np.ogrid[t:b, l:r]
    distance = np.full((b - t, r - l), np.inf, "f")
    along = np.zeros_like(distance)
    across = np.zeros_like(distance)
    for i, (start, end, radius) in enumerate(zip(points[:-1], points[1:], radii, strict=True)):
        u, v = end - start
        length = np.hypot(u, v)
        if length < 2:
            return None
        a = ((x - start[0]) * u + (y - start[1]) * v) / length**2
        d = (v * (x - start[0]) - u * (y - start[1])) / (length * radius)
        gap = np.hypot(d, (a - a.clip(0, 1)) * length / radius)
        use = gap < distance
        distance[use] = gap[use]
        along[use] = a[use] + i - len(chain) + 1
        across[use] = d[use]
    return sl, along, across, radii[-1]


def _shaft(f, sl, s, u, on_leg, radius):
    """Look for a stocking starting below a visible band and reaching the ankle.

    Test the projected centreline in both directions at the knee. This avoids
    classifying a long, light skirt or a narrow, dangling sash as a stocking.
    """
    family = f.family[sl]
    skin = f.skin[sl]
    supported = on_leg & (np.abs(u) < 1.65) & (s > -0.87) & (s < 1.06)
    textile = supported & np.isin(family, [vp.CLOTH, vp.LEG, vp.SHOE])
    cold = (f.lab[sl][..., 2] <= 128) & (f.chroma[sl] < 32)
    pigment = textile & ~skin & cold
    step = max(1, round(0.055 * radius))
    connected = cv2.morphologyEx(np.uint8(pigment), cv2.MORPH_CLOSE, vp.disk(step))
    connected[~textile] = 0
    for win, m, (_, _, _, _, n) in vp.islands(connected, max(16, 0.8 * radius**2)):
        zone = np.zeros_like(textile)
        zone[win] = m
        a, b = np.quantile(s[zone], [0.03, 0.97])
        if a > 0.15 or b < 0.36 or b - a < 0.54 or np.mean(pigment[zone]) < 0.72:
            continue
        # Check the actual cross sections. An uninterrupted broad skirt
        # occupying both outside banks is not a fitted lower segment.
        axes = np.linspace(a, b, 10)
        widths, centred, banks = [], [], []
        for lo, hi in itertools.pairwise(axes):
            strip = (s >= lo) & (s < hi)
            transverse = u[strip & zone]
            if len(transverse) < 4:
                continue
            left, right = np.quantile(transverse, [0.07, 0.93])
            widths.append(right - left)
            centred.append(left < -0.10 and right > 0.10)
            exterior = strip & (np.abs(u) > 1.45) & (np.abs(u) < 1.9)
            if exterior.any():
                banks.append(np.mean(family[exterior] == vp.CLOTH))
        if (
            len(widths) < 7
            or np.mean(centred) < 0.67
            or not 0.45 < np.median(widths) < 1.94
            or (banks and np.median(banks) > 0.36)
        ):
            continue
        proximal = (s > a - 0.34) & (s < a + 0.015) & (np.abs(u) < 0.75)
        warm = proximal & ((family == vp.LEG) | (family == vp.ARM)) & skin
        if warm.sum() < max(9, 0.07 * proximal.sum()):
            continue
        neck = (s >= np.quantile(s[warm], 0.65)) & (s < a + 0.12) & (np.abs(u) < 0.75)
        boundary = neck & (f.ink[sl] | (family == vp.TRIM))
        # Band must run *across* the limb, not merely down a shaded side.
        transverse = np.histogram(u[boundary], bins=np.linspace(-0.75, 0.75, 9))[0]
        if np.count_nonzero(transverse) < 5:
            continue
        foot = (s > max(a + 0.45, b - 0.12)) & (s < 1.21) & (np.abs(u) < 1.25)
        terminal = b > 0.79 or np.sum(foot & (family == vp.SHOE)) > max(10, 0.10 * foot.sum())
        if not terminal:
            continue
        candidate = zone & ~skin
        f.look[sl][candidate] = ev.FABRIC
        f.cues[sl][candidate] |= ev.CUFF | ev.AXIS
        f.propose(sl, candidate, vp.SHOE, ev.CUFF | ev.AXIS, accept=True, look=ev.FABRIC)


def _straps(f, sl, s, u, on_leg, radius, length):
    """Pigment through crossed straps. Never extend a leg through a single warm shoe panel."""
    family = f.family[sl]
    axis = (s > -0.07) & (s < 1.05) & on_leg & (np.abs(u) < 1.2)
    shoe = (family == vp.SHOE) & axis
    warm = shoe & f.skin[sl] & ~f.ink[sl]
    if warm.sum() < max(12, 0.24 * radius**2) or np.ptp(s[warm]) < 0.21:
        return
    # Skin must continue from an independently assigned, visible bare calf.
    start = np.quantile(s[warm], 0.06)
    above = (np.abs(u) < 1) & (s > start - 0.42) & (s < start + 0.04) & on_leg
    reference = above & (family == vp.LEG) & f.skin[sl]
    if reference.sum() < max(8, 0.12 * radius**2):
        return
    ref = np.median(f.lab[sl][reference], axis=0)
    delta = f.lab[sl].astype("f") - ref.astype("f")
    same = (np.abs(delta[..., 0]) < 25) & (np.hypot(delta[..., 1], delta[..., 2]) < 5.5)
    warm &= same
    bank = warm | reference
    reach = max(2, round(0.19 * radius))
    # A strap has two skin banks and a darker core. Count disjoint along-axis
    # runs. Merely matching peach-coloured leather is not sufficient.
    bridge = cv2.morphologyEx(np.uint8(bank), cv2.MORPH_CLOSE, vp.disk(reach)).astype(bool)
    strips = bridge & ~bank & (delta[..., 0] < -23) & (np.abs(u) < 0.87) & axis
    bins = np.linspace(-0.05, 1.05, 25)
    bonds = np.histogram2d(s[strips], u[strips], bins=[bins, np.linspace(-0.87, 0.87, 10)])[0]
    present = np.count_nonzero(bonds, axis=1) >= 2
    centres = np.flatnonzero(present)
    if len(centres) < 2 or np.ptp(centres) < 3:
        return
    # A badge or a diamond printed on a boot also creates dark islands.
    # Compare longitudinal and lateral spans in the same units. A row
    # of studs is wide across the leg but short along its axis.
    span = 0
    for win, m, _ in vp.islands(strips, max(4, 0.012 * radius**2)):
        lateral = u[win][m]
        if np.ptp(lateral) > 0.36 and np.ptp(s[win][m]) * length > 0.78 * radius:
            span += 1
    if not span:
        return
    # Use complete skin islands between bands. A horizontal crop at the
    # last observed strap would invent a seam across the foot.
    inner = np.zeros_like(warm)
    for win, m, _ in vp.islands(warm, max(8, 0.036 * radius**2), margin=3):
        position = s[win][m]
        if position.max() > 1.02 or np.median(position) > bins[centres[-1] + 1] + 0.08:
            continue
        if not np.any(ev.rim(m, 2) & strips[win]):
            continue
        inner[win][m] = True
    if inner.sum() < 0.15 * radius**2:
        return
    agree = np.mean(f.vote[sl][inner] == vp.LEG) >= 0.40
    f.propose(sl, inner, vp.LEG, ev.SKIN | ev.AXIS | ev.STRAP, accept=agree, look=ev.FLESH)


def align_skin(view, evidence, edges, proposed, radius):
    """Snap the edge of each supported skin island to native pigment.

    Only a narrow shell around the initial mask is movable. Reconstruct
    from its eroded interior, without using another foot or another part as
    a reference. The caller reapplies every native detail veto afterwards.
    """
    patches = edges & ((evidence.cues & ev.STRAP) != 0) & (proposed == vp.LEG)
    for sl, m, _ in vp.islands(patches, max(12, radius**2), margin=radius + 1):
        owners = view["part_id"][sl]
        source = np.unique(owners[m])
        if len(source) != 1 or not source[0]:
            continue
        seed = cv2.erode(np.uint8(m), vp.disk(max(1, radius // 2))) != 0
        if seed.sum() < 10:
            continue
        lab = cv2.cvtColor(view.raw[sl], cv2.COLOR_RGB2LAB)
        tone = np.median(lab[seed], axis=0)
        delta = lab.astype("f") - tone.astype("f")
        same = (np.abs(delta[..., 0]) < 19) & (np.hypot(delta[..., 1], delta[..., 2]) < 6)
        valid = (owners == source[0]) & (view["material"][sl] == vp.SHOE) & (view.raw[sl][..., 3] >= 230)
        valid &= (
            (view["paint"][sl] != paint.LINE) & (view["feature_id"][sl] == 0) & (view["motif_id"][sl] == 0)
        )
        valid &= (view["lock_id"][sl] == 0) & ((view["review"][sl] & 56) == 0)
        valid &= m | ((evidence.alt[sl] == 0) & ((evidence.cues[sl] & ev.CONFLICT) == 0))
        allowed = valid & same & (m | ev.rim(m, radius))
        _, components = cv2.connectedComponents(np.uint8(allowed), connectivity=4)
        kept = np.unique(components[seed & allowed])
        if not len(kept):
            continue
        fitted = np.isin(components, kept)
        # Retain any interior shading which is away from the moving shell.
        fitted |= seed & valid
        added = fitted & ~m
        edges[sl][m] = False
        edges[sl][fitted] = True
        proposed[sl][added] = vp.LEG
        evidence.cues[sl][added] |= ev.AXIS | ev.SKIN | ev.STRAP | ev.REVIEW
        evidence.alt[sl][added] = vp.LEG
        evidence.look[sl][added] = ev.FLESH


def _pendant(f, sl, s, u, radius):
    """A tethered, lobed side silhouette separated from the foot by air."""
    family = f.family[sl]
    near_ankle = (s > 0.48) & (s < 1.32)
    coloured = (family == vp.SHOE) & ~f.skin[sl] & (f.chroma[sl] > 13)
    shoe = (family == vp.SHOE) | (family == vp.LEG)
    # A real gap is directional; the part must stay on one side of the axis.
    for sign in (-1, 1):
        side = u * sign
        possible = coloured & near_ankle & (side > 0.32)
        for win, patch, (_, _, w, h, n) in vp.islands(possible, max(8, radius**2 * 0.05)):
            if max(w, h) < 0.58 * radius or min(w, h) < 0.12 * radius or n > 2.4 * radius**2:
                continue
            region = np.zeros_like(shoe)
            region[win] = patch
            if np.median(side[region]) < 0.65 or np.ptp(s[region]) < 0.15:
                continue
            bank = (family == vp.OUT) & (side > 0.02)
            void, attached = 0, 0
            widths = []
            a, b = np.quantile(s[region], [0.02, 0.98])
            ticks = np.linspace(a, b, 13)
            for low, high in itertools.pairwise(ticks):
                row = (s >= low) & (s < high)
                edge = side[row & region]
                if not len(edge):
                    continue
                widths.append(np.ptp(edge))
                gap = row & bank & (side < np.min(edge)) & (side > 0.1)
                inner = row & (side < 0.4) & (side > -0.45) & shoe
                if inner.any() and gap.sum() >= 2:
                    void += 1
                elif inner.any() and (row & f.skin[sl] & shoe).any():
                    attached += 1
            if void < 3 or attached < 1 or len(widths) < 7:
                continue
            folded = np.quantile(widths, 0.8) > 1.55 * max(0.08, np.quantile(widths, 0.2))
            f.propose(sl, region, vp.TRIM, ev.ATTACHED | ev.AXIS, accept=folded, look=ev.FABRIC)


def lower_limbs(f, bones, limbs):
    for i, bone in enumerate(bones, 1):
        if not bone["direct"] or not bone["bone"].endswith("_calf"):
            continue
        thigh = bone["bone"].replace("_calf", "_thigh")
        chain = [(j, row) for j, row in enumerate(bones, 1) if row["bone"] == thigh and row["direct"]]
        chain.append((i, bone))
        local = _axis(f, [row for _, row in chain])
        if local is None:
            continue
        sl, s, u, radius = local
        observed = np.isin(limbs[sl], [j for j, _ in chain])
        _shaft(f, sl, s, u, observed, radius)
        length = np.linalg.norm(np.subtract(bone["end"], bone["start"]) * f.scale)
        _straps(f, sl, s, u, observed, radius, length)
        _pendant(f, sl, s, u, radius)
