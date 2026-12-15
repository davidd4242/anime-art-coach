"""Bind visible surfaces to limbs. Geometric support cannot paint a missing surface."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import find_objects

from . import paint_native
from . import reading_paint as paint
from . import visible_parts as vp
from .reading_review import _project

POSITION = 1
WEAR = 2
INSET = 4
CHANGED = 8
BOUNDARY = 16
DISPUTED = 32
HIDDEN = 64
STRAND = 128
FLAGS = {
    POSITION: "limb_position_conflict",
    WEAR: "legwear_or_skin",
    INSET: "separate_detail",
    CHANGED: "material_changed",
    BOUNDARY: "unsupported_contact",
    DISPUTED: "opposing_order_evidence",
    HIDDEN: "possible_continuation_below",
    STRAND: "trim_aligned_with_hair",
}
SEGMENTS = (
    ("shoulder", "elbow", "upper_arm", 0.048),
    ("elbow", "wrist", "forearm", 0.040),
    ("hip", "knee", "thigh", 0.059),
    ("knee", "ankle", "calf", 0.044),
)


def supports(shape, scale, joints):
    """Projected bone capsules. An inferred endpoint may explain a pose but cannot reassign skin."""
    h, w = shape
    # Distance is in units of the local limb envelope. Retain the competing
    # chain to distinguish a hand in front of a skirt from the leg behind it.
    arm = np.full(shape, 10, "f")
    leg = arm.copy()
    codes = np.zeros(shape, "u1")
    rows = []
    for side in ("left", "right"):
        for a, b, name, size in SEGMENTS:
            u, v = [joints.get(side + "_" + part, {}) for part in (a, b)]
            if not u.get("grid") or not v.get("grid"):
                continue
            both = u["state"] == v["state"] == "projected"
            start, end = [(np.asarray(node["xy"]) + 0.5) * scale - 0.5 for node in (u, v)]
            d = end - start
            length = np.linalg.norm(d)
            if length < 0.025 * h or length > 0.49 * h:
                continue
            radius = max(2, min(size * h, 0.4 * length))
            is_arm = name in ("upper_arm", "forearm")
            field = arm if is_arm else leg
            lo = np.maximum(0, np.floor(np.minimum(start, end) - 2 * radius).astype(int))
            hi = np.minimum([w, h], np.ceil(np.maximum(start, end) + 2 * radius).astype(int) + 1)
            l, t = lo
            r, bottom = hi
            if l >= r or t >= bottom:
                continue
            sl = np.s_[t:bottom, l:r]
            yy, xx = np.ogrid[t:bottom, l:r]
            s = ((xx - start[0]) * d[0] + (yy - start[1]) * d[1]) / length**2
            # Allow a short continuation from the wrist into the hand.
            q = np.clip(s, 0.0, 1.24 if name == "forearm" else 1.0)
            gap = np.hypot(xx - start[0] - q * d[0], yy - start[1] - q * d[1]) / radius
            if not both:
                gap += 0.8
            closer = (gap < 1.5) & (gap < arm[sl]) & (gap < leg[sl])
            codes[sl][closer] = len(rows) + 1
            field[sl] = np.minimum(field[sl], gap)
            rows.append(
                {
                    "bone": side + "_" + name,
                    "start": u["xy"],
                    "end": v["xy"],
                    "direct": both,
                    "radius": round(float(radius / scale.mean()), 2),
                }
            )
    return arm, leg, codes, rows


def _legwear(family, lab, tone, limbs, bones, flags, labels):
    """A long differently tinted lower segment ending at an ankle can be a stocking.

    Require support from the visible palette, projected anatomy and a coherent
    connected surface. A warm gradient or a narrow strap is not enough.
    """
    skin = np.isin(family, [vp.ARM, vp.FACE]) & (tone == paint.BASE) & (lab[:, :, 0] > 135)
    if skin.sum() < 80:
        return
    ab = lab[:, :, 1:].astype("f") - 128
    reference = np.median(ab[skin], axis=0)
    if reference[0] < 3:
        return
    a, b = ab[:, :, 0], ab[:, :, 1]
    difference = np.hypot(a - reference[0], b - reference[1])
    cool = (b < min(-3.0, reference[1] - 5.0)) | (
        (a < min(4.0, reference[0] * 0.55)) & (b < reference[1] - 3)
    )
    tinted = (difference > 16) & (lab[:, :, 0] < 148)
    h, _w = family.shape
    start = max(2, round(h * 0.002))
    for k, bone in enumerate(bones, 1):
        if not bone["direct"] or not bone["bone"].endswith("calf"):
            continue
        region = (limbs == k) & (family == vp.LEG)
        weak = region & (cool | tinted)
        flags[weak] |= WEAR
        flags[(limbs == k) & (family == vp.SHOE) & (difference < 5) & (lab[:, :, 0] > 175)] |= WEAR
        # The distal end must meet visible footwear or an ankle, rather than
        # just a cast shadow on the inner side of the leg.
        yy, _xx = np.nonzero(limbs == k)
        if len(yy) < 10:
            continue
        surface = cv2.morphologyEx(np.uint8(weak), cv2.MORPH_CLOSE, vp.disk(start))
        surface[~region] = 0
        for sl, m, (_, _, width, height, area) in vp.islands(
            surface, max(18, int(0.00042 * h * h)), margin=2 * start
        ):
            if height < 0.08 * h or width < 0.012 * h or area < 0.43 * region.sum():
                continue
            around = (cv2.dilate(np.uint8(m), vp.disk(start * 2)) > 0) & ~m
            bottom = int(np.nonzero(m)[0].max()) + sl[0].start
            anchored = bool(np.any(around & (family[sl] == vp.SHOE))) or bottom >= np.percentile(yy, 88)
            if anchored and np.mean(cool[sl][m]) > 0.62 and np.median(difference[sl][m]) >= 7:
                labels[sl][m] = vp.SHOE


def _attached_details(family, owner, lab, ink, flags, labels):
    """Detect enclosed, differently coloured insets with their own keyline."""
    h, _w = family.shape
    ground = np.isin(family, [vp.CLOTH, vp.SHOE])
    colour = np.hypot(lab[:, :, 1].astype("f") - 128, lab[:, :, 2].astype("f") - 128)
    edge = max(1, round(0.0018 * h))
    ridge = cv2.morphologyEx(np.uint8(ink), cv2.MORPH_CLOSE, vp.disk(edge)) != 0
    eligible = (colour > 22) & ground & ~ridge
    smallest = max(8, round(0.000025 * h * h))
    for sl, m, (_, _, a, b, n) in vp.islands(eligible, smallest, margin=5 * edge):
        if n > 0.002 * h * h or max(a, b) > 3.8 * min(a, b) or n < 0.32 * a * b:
            continue
        key = int(np.bincount(owner[sl][m]).argmax())
        if not key or np.mean(owner[sl][m] == key) < 0.97:
            continue
        ring = (cv2.dilate(np.uint8(m), vp.disk(edge)) != 0) & ~m
        surround = (cv2.dilate(np.uint8(m), vp.disk(4 * edge)) != 0) & ~m & ~ridge[sl]
        bank = surround & (owner[sl] == key)
        if not ring.any() or bank.sum() < max(12, 0.7 * surround.sum()):
            continue
        inner = np.median(lab[sl][m, 1:], axis=0)
        outward = lab[sl][bank, 1:].astype("f")
        delta = np.linalg.norm(outward - inner, axis=1)
        if np.median(delta) < 22 or (delta < 10).mean() > 0.18:
            continue
        flags[sl][m] |= INSET
        # A printed motif sometimes has the same outline as a sewn patch.
        # Only promote an enclosed, internally highlighted, separate island.
        bright = lab[sl][m, 0]
        if (
            np.mean(ridge[sl][ring]) > 0.7
            and np.ptp(bright) > 68
            and np.mean(bright > 225) > 0.025
            and np.mean(bright < 164) > 0.08
            and n > 0.000065 * h * h
        ):
            labels[sl][m & (owner[sl] == key)] = vp.TRIM


def _strand_or_ribbon(family, lab, ink, flags, chosen):
    """Compare the long sides of a thin trim island with adjoining hair.

    A high-key ribbon with its own ink rim remains an accessory. A poorly
    supported material split is reversible and always has a review bit.
    """
    span = max(family.shape)
    margin = max(3, round(0.008 * span))
    for sl, m, (_, _, w, h, n) in vp.islands(family == vp.TRIM, max(16, 0.00005 * span**2), margin):
        if max(w, h) < 0.036 * span or n / max(w, h) > 0.035 * span:
            continue
        y, x = np.nonzero(m)
        z = np.column_stack([x - x.mean(), y - y.mean()])
        var, dirs = np.linalg.eigh(np.einsum("ni,nj->ij", z, z) / n)
        if var[1] < 10 * max(1.0, var[0]):
            continue
        tangent = dirs[:, -1]
        normal = np.array([-tangent[1], tangent[0]])
        rim = (cv2.dilate(np.uint8(m), vp.disk(margin)) != 0) & ~m
        q, p = np.nonzero(rim)
        side = (p - x.mean()) * normal[0] + (q - y.mean()) * normal[1]
        values = family[sl][q, p]
        both = [np.mean(values[k] == vp.HAIR) if k.any() else 0.0 for k in (side < 0, side >= 0)]
        if min(both) < 0.24:
            continue
        flags[sl][m] |= STRAND
        inside = lab[sl][m & ~ink[sl]]
        hair = lab[sl][rim & (family[sl] == vp.HAIR) & ~ink[sl]]
        if min(both) < 0.64 or min(len(inside), len(hair)) < 12:
            continue
        perimeter = m & ~cv2.erode(np.uint8(m), vp.disk(1)).astype(bool)
        if not perimeter.any() or ink[sl][perimeter].mean() > 0.16:
            continue
        gap = abs(np.median(inside, axis=0) - np.median(hair, axis=0))
        if gap[0] < 14 and np.linalg.norm(gap[1:]) < 6:
            chosen[sl][m] = vp.HAIR


def _split(view, original, chosen, flags, scale_shape, *, ownership=None):
    """Lift decisions to native pixels only within the original owner and material."""
    shape = view["material"].shape
    changed = chosen != original
    family = view["material"].copy()
    owners = view["part_id"].copy()
    high = _project(flags, shape)
    high[family == vp.OUT] = 0
    if not changed.any():
        return family, owners, high, []
    small_ids = _project(owners, scale_shape)
    edges = _project(changed, shape) & (_project(original, shape) == family)
    edges &= (_project(small_ids, shape) == owners) & (owners > 0) & (view.raw[:, :, 3] >= 230)
    proposed = _project(chosen, shape)
    if ownership is not None:
        ownership.align(view, edges, proposed)
    edges &= (view["feature_id"] == 0) & (view["motif_id"] == 0)
    if ownership is not None:
        edges &= (view["paint"] != paint.HIGHLIGHT) & (view["paint_evidence"] != paint_native.ISOLATED)
        edges &= (view["lock_id"] == 0) & ((view["review"] & (8 | 16 | 32)) == 0)
    serial = int(owners.max())
    splits = []
    # Retain source identifiers for untouched components, including tiny ones.
    for k, sl in enumerate(find_objects(np.where(edges, owners, 0)), 1):
        if sl is None:
            continue
        within = edges[sl] & (owners[sl] == k)
        for tag in np.unique(proposed[sl][within]):
            where = within & (proposed[sl] == tag)
            for win, m, stats in vp.islands(where, max(5, int(0.000004 * edges.size))):
                if serial >= 65534:
                    raise ValueError("Too many virtual layers")
                serial += 1
                family[sl][win][m] = tag
                owners[sl][win][m] = serial
                high[sl][win][m] |= CHANGED
                splits.append(
                    {
                        "id": serial,
                        "source_part": int(k),
                        "material": vp.FAMILIES[int(tag)],
                        "pixels": int(stats[4]),
                    }
                )
    return family, owners, high, splits


def light_carriers(view, owners):
    """Allow a highlight and a suspected lit/shaded carrier to coexist.

    A bilateral match is a statement about the visible flanks only. Never
    substitute an estimated colour for the unknown paint below a mark.
    """
    role = view["paint"]
    core = (role == paint.HIGHLIGHT) | (view["paint_evidence"] == paint_native.ISOLATED)
    out = np.zeros(role.shape, "u1")
    yy, xx = np.nonzero(core & (owners > 0) & (view.raw[:, :, 3] >= 230))
    if not len(yy):
        return out
    h, w = role.shape
    radius = max(3, min(20, round(4 * view.width)))
    for start in range(0, len(xx), 60000):
        x = xx[start : start + 60000]
        y = yy[start : start + 60000]
        surface = owners[y, x]
        strand = view["lock_id"][y, x]
        vote = np.zeros((2, len(y)), "u1")
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            ends = []
            for sign in (-1, 1):
                active = np.ones(len(y), bool)
                mode = np.zeros(len(y), "u1")
                for step in range(1, radius + 1):
                    a = x + sign * step * dx
                    b = y + sign * step * dy
                    active &= (a >= 0) & (b >= 0) & (a < w) & (b < h)
                    ix = b.clip(0, h - 1), a.clip(0, w - 1)
                    active &= (
                        (owners[ix] == surface)
                        & (view["lock_id"][ix] == strand)
                        & (view.raw[ix][:, 3] >= 230)
                    )
                    tones = role[ix]
                    found = active & ((tones == paint.BASE) | (tones == paint.SHADOW))
                    mode[found] = tones[found]
                    active &= core[ix]
                    if not active.any():
                        break
                ends.append(mode)
            for i, tag in enumerate((paint.BASE, paint.SHADOW)):
                vote[i] += (ends[0] == tag) & (ends[1] == tag)
        for i, tag in enumerate((paint.BASE, paint.SHADOW)):
            select = (vote[i] >= 2) & (vote[1 - i] == 0)
            out[y[select], x[select]] = tag
    return out


def analyse(view, landmarks, *, ownership=None):
    w, h = view.size
    factor = min(1, 1400 / max(w, h))
    shape = (max(1, round(h * factor)), max(1, round(w * factor)))
    scale = np.asarray(shape[::-1]) / view.size
    family = _project(view["material"], shape)
    owner = _project(view["part_id"], shape)
    tone = _project(view["paint"], shape)
    lab = cv2.cvtColor(_project(view.raw, shape), cv2.COLOR_RGB2LAB)
    arm, leg, limbs, bones = supports(shape, scale, landmarks["joints"])
    flags = np.zeros_like(family)
    chosen = family.copy()
    # Correct a connected skin patch as a unit, never a whole half-plane.
    for previous, target, near, far in ((vp.ARM, vp.LEG, leg, arm), (vp.LEG, vp.ARM, arm, leg)):
        opposite = (family == previous) & (near < 0.79) & (far > 1.45)
        flags[opposite] |= POSITION
        for sl, m, (_, _, _, _, n) in vp.islands(family == previous, max(8, int(0.00015 * shape[0] ** 2))):
            if np.mean(opposite[sl][m]) < 0.60:
                continue
            direct = np.array([False] + [b["direct"] for b in bones])[limbs[sl][m]]
            if direct.mean() >= 0.60 and np.mean(far[sl][m] < 0.70) < 0.06:
                chosen[sl][m] = target
    _legwear(family, lab, tone, limbs, bones, flags, chosen)
    _attached_details(family, owner, lab, tone == paint.LINE, flags, chosen)
    _strand_or_ribbon(family, lab, tone == paint.LINE, flags, chosen)
    if ownership is not None:
        ownership.resolve(view, landmarks, family, owner, lab, tone, bones, limbs, chosen)
    family, owners, alerts, splits = _split(view, family, chosen, flags, shape, ownership=ownership)
    if ownership is not None:
        ownership.finish(view, family)
    return family, owners, alerts, splits, bones, _project(limbs, (h, w))


def inventory(view, family, owners, splits, bones, limbs):
    """One visible carrier, with optional pigment roles. No invented pixels under other layers."""
    old = {p["id"]: p["source_part"] for p in splits}
    items = []
    for k, sl in enumerate(find_objects(owners), 1):
        if sl is None:
            continue
        m = owners[sl] == k
        group = int(np.bincount(family[sl][m]).argmax())
        roles = np.bincount(view["paint"][sl][m], minlength=len(paint.TONES))
        attached = []
        if group in (vp.ARM, vp.LEG, vp.SHOE, vp.CLOTH, vp.TRIM):
            hits = np.bincount(limbs[sl][m], minlength=len(bones) + 1)
            for j in np.argsort(-hits[1:].astype(int))[:2] + 1:
                if hits[j] >= max(3, 0.08 * m.sum()):
                    attached.append(
                        {
                            "bone": bones[j - 1]["bone"],
                            "direct": bones[j - 1]["direct"],
                            "overlap": round(float(hits[j] / m.sum()), 4),
                        }
                    )
        items.append(
            {
                "id": k,
                "source_part": old.get(k, k),
                "material": vp.FAMILIES[group],
                "pixels": int(m.sum()),
                "box": [sl[1].start, sl[0].start, sl[1].stop, sl[0].stop],
                "supports": attached,
                "roles": {t: int(n) for t, n in zip(paint.TONES, roles, strict=True) if n},
            }
        )
    return items
