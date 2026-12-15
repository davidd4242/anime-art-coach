"""Additional local checks, kept separate from both the native labels and editing authority."""

from __future__ import annotations

import cv2
import numpy as np

from . import reading_paint as paint
from . import visible_parts as vp

ALERTS = {
    1: "possible_low_value_base",
    2: "possible_unlabelled_reflection",
    4: "shadow_without_lighter_neighbours",
    8: "thin_dark_detail_in_flat_area",
}


def _lower_limbs(shape, joints, scale):
    """A loose support envelope only. Never use a projected joint to reveal hidden skin."""
    band = np.zeros(shape, "u1")
    for side in ("left", "right"):
        nodes = [joints.get(side + "_" + k, {}) for k in ("knee", "ankle")]
        if any(q.get("state") != "projected" for q in nodes):
            continue
        a, b = [np.rint((np.asarray(q["xy"]) + 0.5) * scale - 0.5).astype(int) for q in nodes]
        length = np.linalg.norm(b - a)
        if 0.055 * shape[0] <= length <= 0.46 * shape[0]:
            cv2.line(band, tuple(a), tuple(b), 1, max(4, round(min(0.085 * shape[0], length * 0.4))))
    return band != 0


def materials(family, tone, raw, joints, scale):
    """Question skin/stocking conflicts, inconclusive narrow trim and nearby silhouettes."""
    flags = np.zeros_like(family)
    lab = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_RGB2LAB)
    bright = lab[:, :, 0]
    coloured = lab[:, :, 1:].astype("i2") - 128
    skin = (family == vp.FACE) | (family == vp.ARM)
    anchor = skin & (tone == paint.BASE) & (bright > 125) & (raw[:, :, 3] > 245)
    limbs = _lower_limbs(family.shape, joints, scale)
    if np.count_nonzero(anchor) >= 50:
        reference = np.median(coloured[anchor], axis=0)
        gap = cv2.magnitude(*(coloured - reference).astype("f").transpose(2, 0, 1))
        unusual = (family == vp.LEG) & (
            (gap > 12)
            | (bright < 100)
            | ((coloured[:, :, 1] < -3) & (coloured[:, :, 0] < reference[0] * 0.65))
        )
        matched = (family == vp.SHOE) & (gap <= 6) & (bright >= 174)
        flags[limbs & (unusual | matched | (family == vp.CLOTH))] |= 32
    # A region disappearing into similar-coloured surroundings is easy to
    # assign to the wrong surface. Sample only within the original silhouette.
    radius = max(2, round(max(family.shape) * 0.012))
    trim = family == vp.TRIM
    cloth = (family == vp.CLOTH) | (family == vp.SHOE)
    paired = trim | cloth
    similar = np.zeros_like(family)
    varied = np.zeros_like(family)
    near_hair = np.zeros_like(family)
    for dx, dy in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for sign in (-1, 1):
            x, y = dx * sign * radius, dy * sign * radius
            if abs(x) >= family.shape[1] or abs(y) >= family.shape[0]:
                continue
            a, b = _shift(family.shape, x, y)
            other = paired[a] & paired[b] & (trim[a] != trim[b])
            diff = cv2.absdiff(lab[a], lab[b])
            close = (diff[:, :, 0] < 27) & (diff[:, :, 1] < 9) & (diff[:, :, 2] < 9)
            similar[a] += other & close
            varied[a] += other & ~close
            near_hair[a] += (family[b] == vp.HAIR) & (family[a] != vp.HAIR)
    flags[(similar >= 2) & (similar >= varied)] |= 64
    flags[(near_hair >= 3) & (trim | (family == vp.ARM) | (family == vp.CLOTH))] |= 128
    return flags


def _shift(shape, x, y):
    h, w = shape
    return (
        np.s_[max(0, -y) : min(h, h - y), max(0, -x) : min(w, w - x)],
        np.s_[max(0, y) : min(h, h + y), max(0, x) : min(w, w + x)],
    )


def contrast(raw, tone, owner, tracks):
    """Look for disagreement with independent two-sided and surface-rank evidence."""
    shape = tone.shape
    light = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY).astype("i2")
    base = (tone == paint.BASE) & (owner != 0)
    shade = (tone == paint.SHADOW) & (owner != 0)
    seen = np.zeros_like(tone)
    brighter = seen.copy()
    dimmer = seen.copy()
    peak = seen.copy()
    low = seen.copy()
    step = max(1, round(max(shape) * 0.002))
    visible = (raw[:, :, 3] >= 230) & (owner != 0)
    for dx, dy in ((1, 0), (0, 1), (1, -1), (1, 1)):
        # Distinguish local extrema from a one-sided edge of a cast shadow.
        light_vote = np.zeros_like(base)
        ink_vote = light_vote.copy()
        for span in (1, step * 2, step * 5, step * 10):
            x, y = dx * span, dy * span
            if abs(x) * 2 >= shape[1] or abs(y) * 2 >= shape[0]:
                continue
            centre = np.s_[abs(y) : shape[0] - abs(y), abs(x) : shape[1] - abs(x)]
            common = visible[centre].copy()
            gaps = []
            for sign in (-1, 1):
                col, row = abs(x) + sign * x, abs(y) + sign * y
                side = np.s_[row : row + common.shape[0], col : col + common.shape[1]]
                use = visible[side] & (owner[side] == owner[centre]) & (tracks[side] == tracks[centre])
                gap = light[centre] - light[side]
                if span >= 2 * step:
                    surface = use & (base[side] | shade[side])
                    seen[centre] += surface
                    brighter[centre] += surface & (gap < -27)
                    dimmer[centre] += surface & (gap > 20)
                common &= use
                gaps.append(gap)
            light_vote[centre] |= common & (np.minimum(*gaps) > 12)
            if span <= step * 2:
                ink_vote[centre] |= common & (np.maximum(*gaps) < -7)
        peak += light_vote
        low += ink_vote
    result = np.zeros_like(tone)
    result[base & (seen >= 8) & (brighter * 4 >= seen) & (dimmer <= 1)] |= 1
    result[base & (light > 174) & (peak >= 2)] |= 2
    result[shade & (seen >= 10) & (dimmer * 3 > seen) & (brighter == 0)] |= 4
    result[(base | shade) & (low >= 2)] |= 8
    return result


def evidence(view, landmarks, project):
    h, w = view.size[::-1]
    scale = min(1.0, 1450 / max(h, w))
    shape = (max(1, round(h * scale)), max(1, round(w * scale)))
    factors = np.asarray(shape[::-1]) / view.size
    raw = project(view.raw, shape)
    family = project(view["material"], shape)
    tone = project(view["paint"], shape)
    owners = project(view["part_id"], shape)
    tracks = project(view["lock_id"], shape)
    cls = materials(family, tone, raw, landmarks["joints"], factors)
    alt = contrast(raw, tone, owners, tracks)
    native = project(alt, (h, w))
    native[project(tone, (h, w)) != view["paint"]] = 0
    native[project(owners, (h, w)) != view["part_id"]] = 0
    proposed = project(cls, (h, w))
    proposed[project(family, (h, w)) != view["material"]] = 0
    return proposed, native
