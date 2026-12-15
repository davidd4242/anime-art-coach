"""Footwear, loose ankle details and hands crossing the waist of a character."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from . import material_regions as ev
from . import material_wear
from . import visible_parts as vp
from .boundary_fields import LIMB, TETHER, grow
from .cuff_evidence import cuff_supported


def _hanging(f, sl, s, u, r, observed):
    """Find a flap alternately fastened to and separated from a bare shaft.

    The inward scan must encounter air, then a nearby exposed shaft of the
    same foot, as well as a fastened section without the gap. A normal shoe
    edge, a garment train or an uninterrupted laced boot fails this test.
    """
    field = f.family[sl]
    shoe = field == vp.SHOE
    upper = (s > 0.32) & (s < 1.27)
    skin = upper & np.isin(field, [vp.SHOE, vp.LEG]) & f.skin[sl] & (np.abs(u) < 1.1)
    if skin.sum() < 0.19 * r * r:
        return
    vivid = shoe & upper & ~f.skin[sl] & (f.chroma[sl] > 14)
    # Seed the suspended part from pixels separated by a transparent slit.
    # Do not join the entire connected shoe to a side bow by its thin tie.
    for sign in [-1, 1]:
        behind = np.zeros_like(shoe)
        touching = np.zeros_like(shoe)
        rows = np.flatnonzero(skin.any(1))
        if len(rows) < 5:
            continue
        anchors = []
        for y in rows:
            pts = np.flatnonzero(skin[y])
            anchor = pts[-1] if sign > 0 else pts[0]
            anchors.append(anchor)
            x = anchor + sign * np.arange(1, max(4, round(1.15 * r)))
            x = x[(x >= 0) & (x < shoe.shape[1])]
            in_row = vivid[y, x]
            gap = np.cumsum(field[y, x] == vp.OUT)
            behind[y, x] = in_row & (gap >= max(1, 0.045 * r))
            touching[y, x] = in_row & (gap == 0)
        # Estimate the outer skin edge across horizontal ties. Use the
        # gap to identify the flap, never a rectangular cutoff at the gap.
        side_edge = np.interp(np.arange(shoe.shape[0]), rows, anchors)
        side_edge = median_filter(side_edge, size=max(3, 2 * round(0.09 * r) + 1), mode="nearest")
        lateral = sign * (np.arange(shoe.shape[1])[None, :] - side_edge[:, None])
        area = vivid & (lateral > 0)
        # A visible gap in image coordinates is meaningful only for a
        # substantially upright local calf. Recheck projected side support.
        for win, m, (_, _, w, h, n) in vp.islands(area, max(12, 0.06 * r * r), margin=2):
            if h < 0.63 * r or w < 0.10 * r or w > 1.25 * r or h > 3.3 * r or n > 1.27 * r * r:
                continue
            gap = m & behind[win]
            joint = m & touching[win]
            # The other ankle can be inside this search window. Both the
            # free tail and its fastening must stay on this projected leg.
            same = observed[win]
            if np.count_nonzero(same & m) < 0.75 * n:
                continue
            gap &= same
            joint &= same
            if gap.sum() < 0.13 * n or joint.sum() < 0.08 * n:
                continue
            if np.ptp(s[win][gap]) < 0.06 or np.mean(f.leg[sl][win][m] < 1.6) < 0.45:
                continue
            widths = m.sum(axis=1)
            widths = widths[widths > 0]
            flare = np.quantile(widths, 0.82) > 1.65 * max(1, np.quantile(widths, 0.18))
            if not flare or np.median(f.chroma[sl][win][m]) < 17:
                continue
            boundary = ev.rim(m, 1)
            dark = f.ink[sl][win] | (f.l[sl][win] < 159)
            # Require a genuine outline or overlapping fold and a local
            # contrast with the ankle. No decision from horizontal position.
            line = grow(dark, 1)
            ok = boundary.any() and np.mean(line[boundary]) > 0.18 and np.ptp(f.l[sl][win][m]) > 31
            region = np.zeros_like(shoe)
            region[win] = m & same
            f.note(sl, region, TETHER, vp.TRIM if ok else None)


def _socks(f, sl, s, u, r, observed):
    """Trace a distinct, continuous lower section between a cuff and a foot."""
    field = f.family[sl]
    limb = observed & (np.abs(u) < 1.16)
    bare = limb & (field == vp.LEG) & f.skin[sl]
    covered = limb & np.isin(field, [vp.LEG, vp.CLOTH]) & ~f.skin[sl] & (s > -0.82) & (s < 1.09)
    foot = limb & (field == vp.SHOE) & (s > 0.42)
    if foot.sum() < 0.10 * r * r or covered.sum() < 0.32 * r * r or bare.sum() < 0.10 * r * r:
        return
    ref = np.median(f.lab[sl][bare], axis=0)
    delta = f.lab[sl].astype("f") - ref.astype("f")
    coloured = (np.hypot(delta[..., 1], delta[..., 2]) > 13) | ((delta[..., 0] < -61) & (f.chroma[sl] < 24))
    near = covered & coloured
    for win, part, (_, _, _, _, n) in vp.islands(near, max(25, 0.48 * r * r), margin=max(4, round(0.28 * r))):
        a, b = np.quantile(s[win][part], [0.03, 0.97])
        if b - a < 0.51 or b < 0.36:
            continue
        band = limb & (s > a - 0.27) & (s < a + 0.06) & (np.abs(u) < 0.84)
        if np.sum(band & bare) < 0.07 * r * r:
            continue
        cuff = band & (f.ink[sl] | (field == vp.TRIM))
        if np.count_nonzero(np.histogram(u[cuff], bins=np.linspace(-0.75, 0.75, 9))[0]) < 5:
            continue
        occupied = limb & np.isin(field, [vp.LEG, vp.TRIM, vp.SHOE, vp.CLOTH])
        if not cuff_supported(f.ink[sl], field == vp.TRIM, s, u, occupied, float(a), float(r)):
            continue
        iff = np.quantile(s[foot], 0.05) - b
        if iff > 0.17 or iff < -0.25:
            continue
        # Occupied on both sides of the joint over most of the run and
        # spatially bounded. A small cast shadow does not encircle a limb.
        grid = np.histogram2d(
            s[win][part], u[win][part], bins=(np.linspace(a, b, 10), [-1.13, -0.09, 0.09, 1.13])
        )[0]
        if np.sum(np.minimum(grid[:, 0], grid[:, 2]) >= 2) < 7:
            continue
        zone = np.zeros_like(bare)
        zone[win] = part
        ends = grow(zone, 0.14 * r) & foot
        base = ends.sum() > 0.015 * r * r and np.median(delta[zone, 0]) < -35
        if base:
            median = np.median(f.lab[sl][zone], axis=0)
            boot = np.median(f.lab[sl][ends], axis=0)
            base = abs(median[0] - boot[0]) < 36 and np.linalg.norm(median[1:] - boot[1:]) < 13
        f.note(sl, zone, LIMB, vp.SHOE if base else None)


def analyse(f):
    for j, bone in enumerate(f.bones, 1):
        if not bone["direct"]:
            continue
        if bone["bone"].endswith("forearm"):
            p, q = (np.asarray(bone["end"]) + 0.5) * f.scale - 0.5
            r = bone["radius"] * f.scale.mean()
            y, x = np.ogrid[: f.shape[0], : f.shape[1]]
            around = (np.hypot(y - q, x - p) < 1.38 * r) & (f.arm < 1.15) & (f.leg > 1.18)
            possible = around & f.skin & np.isin(f.family, [vp.TRIM, vp.LEG, vp.CLOTH])
            for sl, m, (_, _, w, h, n) in vp.islands(possible, max(9, 0.03 * r * r), margin=round(0.2 * r)):
                if max(w, h) > 0.95 * r and n > 0.31 * w * h:
                    silhouette = ev.rim(m, 2)
                    exposed = np.mean(f.family[sl][silhouette] == vp.OUT) if silhouette.any() else 0
                    support = np.mean(f.vote[sl][m] == vp.ARM) > 0.64
                    if exposed > 0.14 or support:
                        f.note(sl, m, LIMB, vp.ARM if exposed > 0.14 and support else None)
        if not bone["bone"].endswith("calf"):
            continue
        pair = bone["bone"].replace("calf", "thigh")
        chain = [(i, b) for i, b in enumerate(f.bones, 1) if b["direct"] and b["bone"] == pair] + [(j, bone)]
        local = material_wear._axis(f, [b for _, b in chain])
        if local is None:
            continue
        sl, s, u, r = local
        x, y = np.subtract(bone["end"], bone["start"])
        observed = np.isin(f.limbs[sl], [i for i, _ in chain])
        if abs(y) > 1.6 * abs(x):
            _hanging(f, sl, s, u, r, observed)
        _socks(f, sl, s, u, r, observed)
