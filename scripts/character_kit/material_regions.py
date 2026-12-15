"""Visible pigment regions and independent evidence about their carriers.

All decisions here concern a *visible* piece of a surface. A class boundary from
a segmenter is not a keyline. Conversely, connectedness alone never licenses a
merge across a strand, a strong depth step, a highlight, or a printed motif.
"""

from __future__ import annotations

import itertools

import cv2
import numpy as np

from . import reading_paint as paint
from . import visible_parts as vp
from .reading_review import _project

# Keys shared by the working image, the native evidence map and point queries.
PARSER = 1
CONTINUOUS = 2
SKIN = 4
AXIS = 8
CUFF = 16
CORD = 32
REPEAT = 64
FOLD = 128
ENCLOSED = 256
STRAP = 512
ATTACHED = 1024
PRIOR = 2048
CONFLICT = 4096
WITHHELD = 8192
REVIEW = 16384
APPLIED = 32768
DETAIL_CUES = {
    "pleated_panel": (FOLD, vp.CLOTH),
    "hanging_detail": (CORD, vp.TRIM),
    "nested_detail": (ENCLOSED, vp.TRIM),
    "exposed_skin": (STRAP, vp.LEG),
    "legwear": (CUFF, vp.SHOE),
}
CUES = {
    PARSER: "independent_parser_disagrees",
    CONTINUOUS: "continuous_pigment_across_label",
    SKIN: "local_skin_palette",
    AXIS: "direct_limb_support",
    CUFF: "transverse_cuff_and_shaft",
    CORD: "suspended_on_a_narrow_support",
    REPEAT: "matching_object_on_another_support",
    FOLD: "pleated_head_panel",
    ENCLOSED: "enclosed_relief",
    STRAP: "visible_skin_between_straps",
    ATTACHED: "on_another_carrier",
    PRIOR: "earlier_layer_rule",
    CONFLICT: "competing_interpretations",
    WITHHELD: "not_transferred_to_native_surface",
    REVIEW: "ownership_needs_review",
    APPLIED: "changed_visible_class",
}

UNKNOWN, HAIR, FLESH, FABRIC, METALLIC, SOFT, GLASS = range(7)
LOOKS = ("undetermined", "hair_like", "skin_like", "fabric_like", "metal_like", "soft_trim", "glossy_inset")
LOOKUP = np.uint8([UNKNOWN, HAIR, FLESH, FLESH, FLESH, FABRIC, UNKNOWN, UNKNOWN, UNKNOWN, UNKNOWN])

# ATR hat is intentionally not interpreted as either "textile" or "jewellery".
# Legs can include stockings. These labels describe coarse semantic support.
ATR = np.uint8(
    [
        0,
        vp.TRIM,
        vp.HAIR,
        vp.TRIM,
        vp.CLOTH,
        vp.CLOTH,
        vp.CLOTH,
        vp.CLOTH,
        vp.TRIM,
        vp.SHOE,
        vp.SHOE,
        vp.FACE,
        vp.LEG,
        vp.LEG,
        vp.ARM,
        vp.ARM,
        vp.TRIM,
        vp.TRIM,
    ]
)


def second_view(raw, visible, directory):
    """One optional, pinned, offline inference. Plain local geometry needs no weights."""
    if directory is None:
        return np.zeros(visible.shape, "u1"), np.zeros(visible.shape, "u1"), None
    import studio_models
    from PIL import Image

    from .frame_match import _on_paper

    path = studio_models.verified(directory, "parts")
    rgb = Image.fromarray(_on_paper(raw, (230, 230, 230)))
    labels, prob = studio_models.parts(path, rgb, visible)
    if labels.max() >= len(ATR) or not np.isfinite(prob).all():
        raise ValueError("Invalid clothing model output")
    score = np.uint8(np.rint(255 * np.clip(prob, 0, 1)))
    score[~visible] = 0
    return labels, score, studio_models.MODELS["parts"][2]


def coverage(mask, shape, minimum=0.12):
    """Retain narrow barriers that nearest sampling would drop at the working scale."""
    if mask.shape == shape:
        return mask
    return cv2.resize(mask.astype("f"), shape[::-1], interpolation=cv2.INTER_AREA) >= minimum


def rim(mask, radius=1):
    return (cv2.dilate(mask.astype("u1"), vp.disk(radius)) > 0) & ~mask


def skin_palette(family, tone, lab, protected):
    """Estimate lit skin on this drawing. A large sleeve cannot swamp the face."""
    refs = []
    for k in [vp.FACE, vp.ARM]:
        valid = (family == k) & (tone == paint.BASE) & ~protected & (lab[..., 0] > 106)
        if valid.sum() >= 35:
            refs.append(np.median(lab[valid], axis=0))
    if not refs:
        return np.zeros_like(family, bool)
    ref = refs[0]
    # Neutral paper and pale chiffon are common confounders. Decline if there
    # is no chromatic anchor. Only accept the second cluster if it agrees.
    if np.linalg.norm(ref[1:] - 128) < 3.5:
        return np.zeros_like(family, bool)
    delta = lab.astype("f") - ref.astype("f")
    result = (np.hypot(delta[..., 1], delta[..., 2]) <= 6.5) & (np.abs(delta[..., 0]) < 36)
    if len(refs) == 2 and np.linalg.norm(refs[1][1:] - ref[1:]) <= 8:
        diff = lab.astype("f") - refs[1].astype("f")
        result |= (np.hypot(diff[..., 1], diff[..., 2]) <= 5) & (np.abs(diff[..., 0]) < 29)
    return result


class Fields:
    """One immutable frame of evidence with an order-independent proposal register."""

    def __init__(self, view, family, owner, lab, tone, chosen, directory):
        self.family, self.owner, self.lab, self.tone = family, owner, lab, tone
        self.shape = family.shape
        self.span = max(self.shape)
        self.scale = np.asarray(self.shape[::-1]) / view.size
        raw = _project(view.raw, self.shape)
        self.visible = (family > 0) & (owner > 0) & (raw[..., 3] >= 230)
        self.depth = _project(view["inverse_depth"], self.shape).astype("f") / 65535.0
        self.tracks = _project(view["lock_id"], self.shape)
        self.review = _project(view["review"], self.shape)
        self.ink = coverage(view["paint"] == paint.LINE, self.shape)
        marks = (view["feature_id"] > 0) | (view["motif_id"] > 0) | (view["paint"] == paint.HIGHLIGHT)
        self.protected = coverage(marks, self.shape) | ~self.visible
        self.skin = skin_palette(family, tone, lab, self.protected)
        self.chroma = np.hypot(lab[..., 1].astype("f") - 128, lab[..., 2].astype("f") - 128)
        self.parser, self.confidence, self.model_hash = second_view(raw, self.visible, directory)
        self.vote = np.where(self.confidence >= 184, ATR[self.parser], 0).astype("u1")
        self.cues = np.zeros(self.shape, "u2")
        self.cues[(self.vote > 0) & (self.vote != family)] |= PARSER
        self.alt = np.zeros_like(family)
        self.look = np.zeros_like(family)
        self.support = np.zeros(self.shape, bool)
        earlier = chosen != family
        self.cues[earlier] |= PRIOR
        self.alt[earlier] = chosen[earlier]
        self.support[earlier] = True

    def propose(self, sl, mask, target, reason, *, accept, look=UNKNOWN):
        """Conflicting visual proposals tie. A parser disagreement is only a cue."""
        # The detail can be real even when its class was correct to begin
        # with. Keep the local structural support separate from a relabel.
        if accept and reason & (FOLD | CORD):
            same = mask & self.visible[sl] & (self.family[sl] == target)
            self.cues[sl][same] |= reason
            self.look[sl][same] = look
        m = mask & self.visible[sl] & (self.family[sl] != target)
        if not m.any():
            return
        alt, cues = self.alt[sl], self.cues[sl]
        conflict = m & (alt != 0) & (alt != target)
        cues[m] |= reason
        cues[conflict] |= CONFLICT
        first = m & (alt == 0)
        alt[first] = target
        if look:
            self.look[sl][first] = look
        if accept:
            self.support[sl][m] = True

    def decide(self, chosen):
        """Only independently supported proposals enter the split pass."""
        prior = (self.cues & PRIOR) > 0
        blocked = self.protected | ((self.review & (8 | 16 | 32)) != 0)
        blocked |= (self.family == vp.HAIR) & (self.tracks > 0)
        blocked |= np.isin(self.family, [vp.UNKNOWN, vp.EXTRA, vp.OUT, vp.FACE])
        allowed = self.support & ((self.cues & CONFLICT) == 0) & (prior | ~blocked)
        chosen[:] = self.family
        chosen[allowed] = self.alt[allowed]
        conflict = (self.cues & CONFLICT) != 0
        self.alt[conflict] = 0
        self.look[conflict] = UNKNOWN
        self.cues[conflict | (self.alt != 0)] |= REVIEW


def continuous_fields(f):
    """Find unsupported seams *inside* an optically connected island.

    Exclude keylines, changes of tone, depth jumps and high-frequency motifs.
    Vote with an eroded consensus interior, then require the competing sliver
    to be both spatially close and photometrically indistinguishable.
    """
    kernel = vp.disk(1)
    gradient = cv2.morphologyEx(f.lab, cv2.MORPH_GRADIENT, kernel)
    depth_edge = cv2.morphologyEx(f.depth, cv2.MORPH_GRADIENT, kernel)
    edge = (gradient[..., 0] >= 19) | (gradient[..., 1:].max(axis=2) >= 8) | (depth_edge > 0.032)
    free = ~edge & ~f.ink & ~f.protected & (f.tracks == 0)
    free &= np.isin(f.family, [vp.ARM, vp.CLOTH, vp.HAIR, vp.TRIM, vp.LEG, vp.SHOE])
    core = (cv2.morphologyEx(f.family, cv2.MORPH_GRADIENT, kernel) == 0) & free
    size = max(16, round(f.span**2 * 0.000018))
    radius = max(3, round(f.span * 0.006))
    for role in [paint.BASE, paint.SHADOW]:
        for sl, m, (_, _, w, h, n) in vp.islands(free & (f.tone == role), size):
            if min(w, h) < 3:
                continue
            values = f.family[sl]
            counts = np.bincount(values[m], minlength=len(vp.FAMILIES))
            if counts.max() == n or counts.max() < 0.68 * n:
                continue
            target = int(counts.argmax())
            seed = m & (values == target)
            interior = seed & core[sl]
            if interior.sum() < max(9, 0.35 * n):
                continue
            distance = cv2.distanceTransform(np.uint8(~seed), cv2.DIST_L2, 5)
            near = m & ~seed & (distance <= radius)
            if not near.any():
                continue
            bank = seed & rim(near, radius)
            if bank.sum() < 6:
                continue
            colour = np.median(f.lab[sl][bank], axis=0)
            z = np.median(f.depth[sl][bank])
            for other in np.flatnonzero(counts):
                if other == target:
                    continue
                pair = {int(other), target}
                if pair not in (
                    {vp.CLOTH, vp.ARM},
                    {vp.CLOTH, vp.LEG},
                    {vp.CLOTH, vp.TRIM},
                    {vp.CLOTH, vp.HAIR},
                    {vp.TRIM, vp.HAIR},
                    {vp.SHOE, vp.LEG},
                ):
                    continue
                dst = near & (values == other)
                if dst.sum() < 4:
                    continue
                diff = np.abs(f.lab[sl][dst].astype("f") - colour)
                if (
                    np.median(diff[:, 0]) > 9
                    or np.linalg.norm(np.median(diff[:, 1:], axis=0)) > 4.5
                    or abs(np.median(f.depth[sl][dst]) - z) > 0.022
                ):
                    continue
                votes = f.vote[sl][m]
                support = np.mean(votes == target) >= 0.62 and np.mean(f.vote[sl][dst] == target) >= 0.55
                # Do not spread the colour of a broad surface into a long
                # narrow decoration just because the palettes happen to match.
                same = counts[target] >= 0.82 * n and dst.sum() >= 0.80 * counts[other]
                pigment = np.mean(f.skin[sl][dst])
                safe = target == vp.CLOTH and other in (vp.ARM, vp.LEG) and pigment < 0.22
                safe |= target in (vp.ARM, vp.LEG) and other == vp.CLOTH and pigment > 0.87
                safe |= target == vp.HAIR and other in (vp.CLOTH, vp.TRIM) and counts[target] >= 0.92 * n
                safe |= target == vp.CLOTH and other == vp.HAIR and counts[target] >= 0.92 * n
                f.propose(sl, dst, target, CONTINUOUS, accept=safe and same and support)


def strand_continuity(f):
    """Test both banks and the narrow end of an apparent trim strip.

    The longitudinal slices follow the local centre; a curved lock need not
    have one straight axis. A separately inked edge or a blunt end can still
    be a ribbon even when the generic parser calls the whole head hair.
    """
    radius = max(4, round(0.012 * f.span))
    for sl, m, (_, _, w, h, n) in vp.islands(f.family == vp.TRIM, max(12, 0.00004 * f.span**2), radius):
        if max(w, h) < 0.035 * f.span or n / max(w, h) > 0.034 * f.span:
            continue
        hair = f.family[sl] == vp.HAIR
        if not (rim(m, radius) & hair).any():
            continue
        yy, xx = np.nonzero(m)
        points = np.column_stack((xx, yy)).astype("f")
        origin = points.mean(axis=0)
        centered = points - origin
        var, axis = np.linalg.eigh(centered.T @ centered / n)
        if var[-1] < 7 * max(0.7, var[0]):
            continue
        t, u = (centered @ axis[:, ::-1]).T
        ends = np.linspace(t.min(), t.max() + 0.001, 13)
        banks, widths = [], []
        for low, high in itertools.pairwise(ends):
            line = u[(t >= low) & (t < high)]
            if len(line) < 2:
                continue
            a, b = np.quantile(line, [0.07, 0.93])
            widths.append(b - a + 1)
            mid = origin + axis[:, 1] * (low + high) * 0.5
            bank = []
            for base, sign in [(a, -1), (b, 1)]:
                samples = np.arange(1, radius + 1)
                ix, iy = np.rint(mid[:, None] + axis[:, 0, None] * (base + sign * samples)).astype(int)
                valid = (ix >= 0) & (iy >= 0) & (ix < m.shape[1]) & (iy < m.shape[0])
                bank.append(float(np.mean(hair[iy[valid], ix[valid]])) if valid.any() else 0.0)
            banks.append(bank)
        if len(widths) < 8 or min(np.mean(banks, axis=0)) < 0.31:
            continue
        narrow = np.median(widths[:2]) < np.median(widths[-2:])
        end = t < ends[2] if narrow else t >= ends[-3]
        taper = min(np.mean(widths[:2]), np.mean(widths[-2:])) < 0.63 * np.median(widths[3:-3])
        tip = np.zeros_like(m)
        tip[yy[end], xx[end]] = True
        beyond = rim(tip, radius) & hair & ~f.ink[sl] & ~f.protected[sl]
        inside = tip & ~f.ink[sl] & ~f.protected[sl]
        if min(beyond.sum(), inside.sum()) < 4:
            continue
        perimeter = m & rim(~m)
        distinct = perimeter.any() and np.mean(f.ink[sl][perimeter]) > 0.23
        colours = f.lab[sl]
        diff = np.median(colours[inside], axis=0) - np.median(colours[beyond], axis=0)
        matching = abs(diff[0]) < 17 and np.linalg.norm(diff[1:]) < 8
        depth = abs(np.median(f.depth[sl][inside]) - np.median(f.depth[sl][beyond]))
        vote = np.mean(f.vote[sl][m] == vp.HAIR) > 0.68
        if not (matching or vote) or depth > 0.045:
            continue
        accept = matching and taper and not distinct and vote and min(np.mean(banks, axis=0)) > 0.53
        f.propose(sl, m, vp.HAIR, CONTINUOUS, accept=accept)
