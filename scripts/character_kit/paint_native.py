"""Re-evaluate material and mark evidence on the oriented original pixel grid."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import paint_marks, paint_strokes
from . import reading_paint as paint
from . import visible_parts as vp

PENDING_IRIS = 255

# Explanations are categorical and not ratings of artistic intent.
REASONS = (
    "outside",
    "flat_pigment",
    "smooth_gradient",
    "limited_local_support",
    "relative_shade",
    "tinted_skin_shade",
    "shade_on_gradient",
    "coarse_shade",
    "light_peak",
    "subtle_reflection",
    "eye_reflection",
    "ink_trough",
    "coloured_outline",
    "silhouette_ink",
    "eyelid_or_brow",
    "midtone",
    "isolated_light_mark",
    "insufficient_support",
    "light_side_of_step",
    "shadow_side_of_step",
    "compact_trim_reflection",
)
(
    OUT,
    FLAT,
    GRADIENT,
    LIMITED,
    SHADE,
    WARM_SHADOW,
    GRADIENT_SHADOW,
    OLD_SHADOW,
    PEAK,
    SUBTLE,
    GLINT,
    INK,
    TINT,
    RIM,
    LID,
    MID,
    ISOLATED,
    UNRESOLVED,
    LIGHT_BANK,
    DARK_BANK,
    METAL_POINT,
) = range(len(REASONS))
ROLES = np.uint8(
    [paint.OUT]
    + [paint.BASE] * 3
    + [paint.SHADOW] * 4
    + [paint.HIGHLIGHT] * 3
    + [paint.LINE] * 4
    + [paint.TRANSITION]
    + [paint.UNCERTAIN] * 2
    + [paint.BASE, paint.SHADOW]
    + [paint.HIGHLIGHT]
)


def stroke_width(profiles, shape):
    """Choose support radii from local pen profiles, bounded at small and large scales."""
    estimates = [
        q["ink"]["native_px"][1]
        for q in profiles.values()
        if q["ink"].get("n", 0) >= 16 and "native_px" in q["ink"]
    ]
    baseline = max(1.0, max(shape) * 0.00044)
    pen = np.median(estimates) if estimates else baseline
    # The spread of a downsampled step can be wider than the original
    # stroke. Do not use that blur as a large sampling radius on thumbnails.
    ceiling = min(4.5, baseline * 1.75, max(1.0, max(shape) / 400.0))
    return round(float(np.clip(pen, min(ceiling, max(1.0, baseline * 0.55)), ceiling)), 2)


def bank_owners(planes, contacts):
    """Pool across a split only if the observed surfaces are continuous.

    Removing every merge in a contradictory group is conservative: a chain
    of seemingly safe joins cannot bypass a known overlay or an ink barrier.
    Unknown strips and all other materials retain their original part IDs.
    """
    lock = planes["lock_id"]
    n = int(lock.max()) + 1
    if n == 1:
        return planes["part_id"]
    allowed = []
    conflict = []
    for edge in contacts:
        solid = edge["order"] == "continuous" and not edge["local_ink_guard"]
        (allowed if solid else conflict).append(edge["tracks"])
    group = np.arange(n, dtype=np.int32)
    if allowed:
        # Some tracks may have no pixels after reapplying native alpha.
        links = np.asarray(allowed, dtype=np.int64)
        links = links[np.max(links, axis=1) < n]
        graph = coo_matrix((np.ones(len(links)), links.T), shape=(n, n))
        _, group = connected_components(graph, directed=False)
        for a, b in conflict:
            if max(a, b) < n and group[a] == group[b]:
                members = np.flatnonzero(group == group[a])
                group[members] = members + n
    return np.where(lock != 0, 65536 + group[lock], planes["part_id"])


def classify(raw, owners, families, prior, features, reference, glints, irises, lids, span, pad, eye):
    lab, chroma, valid, ink, tint, peak, outer, edge, relief = paint_strokes.measurements(
        raw, owners, families, span, pad
    )
    middle = np.s_[pad:-pad, pad:-pad]
    family = families[middle]
    visible = family > 0
    surface = owners[middle]
    tag = np.zeros(family.shape, "u1")
    tag[visible] = UNRESOLVED
    L = lab[:, :, 0]
    cut = reference["threshold"]
    reliable = (cut > 0) & valid & (surface > 0)
    skin = np.isin(family, [vp.FACE, vp.ARM, vp.LEG])
    deficit = reference["lit"] - L
    # Local cheek warmth can be blush. Do not make a hue-only change a
    # cast shadow. Keep the warm-skin cue on the limbs.
    deficit += np.where(
        skin & (family != vp.FACE), 0.4 * np.clip(lab[:, :, 1] - reference["skin_a"], 0, 8), 0
    )
    fallback = ~reliable & valid & (surface > 0)
    tag[fallback] = LIMITED
    tag[fallback & (prior == paint.SHADOW)] = OLD_SHADOW
    tag[fallback & (prior == paint.TRANSITION)] = MID
    sloped = reference["sloped"]
    tag[reliable] = FLAT
    tag[reliable & sloped] = GRADIENT
    tag[reliable & (deficit > cut * 0.76)] = MID
    dark = reliable & (deficit >= cut)
    tag[dark] = SHADE
    tag[dark & sloped] = GRADIENT_SHADOW
    tag[dark & skin] = WARM_SHADOW
    coherent = valid & (abs(reference["working_L"] - L) < 3.0)
    tag[coherent & (reference["steps"] == 1)] = LIGHT_BANK
    tag[coherent & (reference["steps"] == -1)] = DARK_BANK
    under = tag.copy()
    eye, outside_iris = eye
    # A bright accent has to return to the surface on both sides.
    lit = valid & (surface > 0)
    primary = lit & (L > 64) & (peak >= 7.5) & ((outer > 2) | (peak > 15))
    primary &= (family != vp.HAIR) | (L > 72) | (outer >= 8) | (chroma >= 24)
    # A polished metal band can show a broad reflection in its own pigment.
    metal = lit & (family == vp.TRIM) & (L > 50) & (outer >= 10) & (peak > 1.4) & (chroma >= 35)
    sparkle = lit & (L >= 88) & (peak > 4) & (outer > 3.0) & (deficit < 1.5) & reliable
    gentle = lit & skin & reliable & (outer > 1.9) & (L > 90) & (L > reference["lit"] + 1.0)
    tag[(sparkle | metal) & (relief > 2.2) | (gentle & (relief > 1.0))] = SUBTLE
    tag[primary & (relief > 3.0)] = PEAK
    tag[lit & (family == vp.TRIM) & (L >= 92) & (peak > 13) & (relief > 11)] = METAL_POINT
    white = outside_iris & (family == vp.FACE) & (L > 75)
    tag[white] = under[white]
    # Narrow ink stays distinct from an ordinary one-sided hard shadow.
    stroke = valid & (ink >= 4.25) & ((L < 82) | (ink >= 7.5))
    pigment = valid & (tint >= 8) & (L < 90)
    tag[stroke] = INK
    tag[pigment & ~stroke] = TINT
    tag[valid & (lids[features] | (eye & (features == 0) & (family == vp.FACE))) & (L < 42)] = LID
    tag[valid & glints[features] & (L > 79) & (outer > 3)] = GLINT
    # The colour of an iris glint can be darker than lit skin. Require
    # local prominence instead of a white-point test. Pending values are
    # resolved on the complete eye window after all tiles are available.
    coloured = valid & eye & irises[features] & ~outside_iris & (peak > 23) & (relief > 16) & (outer > 15)
    tag[coloured & ((L > 55) | ((peak > 30) & (relief > 25)))] = PENDING_IRIS
    tag[edge & visible] = RIM
    return tag, under


def read_pixels(master, planes, reference, feature_names, profiles, *, eyes=(), contacts=(), tile=576):
    """Bound peak memory on very large canvases using an overlapping halo."""
    h, w = master.shape[:2]
    span = stroke_width(profiles, (h, w))
    banks = bank_owners(planes, contacts)
    pad = int(np.ceil(span * 8)) + 3
    glints = np.array([name.endswith("_catchlight") for name in feature_names])
    irises = np.array(
        [
            name.startswith("eye_") and name.endswith(("_iris", "_upper_dark", "_lower_light"))
            for name in feature_names
        ]
    )
    lids = np.array(
        [
            name.startswith(("brow_", "upper_lid", "lower_lid", "outer_corner", "inner_corner"))
            for name in feature_names
        ]
    )
    tags = np.zeros((h, w), "u1")
    under = np.zeros_like(tags)
    fy, fx = reference["lit"].shape
    xx = np.floor((np.arange(w) + 0.5) * fx / w).astype(int)
    yy = np.floor((np.arange(h) + 0.5) * fy / h).astype(int)
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            right, bottom = min(w, x + tile), min(h, y + tile)
            target = np.s_[y:bottom, x:right]
            if not planes["material"][target].any():
                continue
            left, top = max(0, x - pad), max(0, y - pad)
            r, b = min(w, right + pad), min(h, bottom + pad)
            margins = [(top - y + pad, bottom + pad - b), (left - x + pad, right + pad - r)]

            def chunk(arr, window=np.s_[top:b, left:r], margins=margins):
                sub = arr[window]
                return (
                    np.pad(sub, margins + [(0, 0)] * (arr.ndim - 2), mode="edge")
                    if any(i for p in margins for i in p)
                    else sub
                )

            cells = np.ix_(yy[y:bottom], xx[x:right])
            values = {name: a[cells] for name, a in reference.items()}
            eye = paint_marks.eye_windows(eyes, (x, y, right, bottom))
            tags[target], under[target] = classify(
                chunk(master),
                chunk(banks),
                chunk(planes["material"]),
                planes["paint"][target],
                planes["feature_id"][target],
                values,
                glints,
                irises,
                lids,
                span,
                pad,
                eye,
            )
    paint_marks.compact_glints(tags, under, eyes, PENDING_IRIS, GLINT)
    unresolved = tags == PENDING_IRIS
    tags[unresolved] = under[unresolved]
    paint_marks.resolve(
        tags, under, planes, span, master, highlight=PEAK, subtle=SUBTLE, metal=METAL_POINT, isolated=ISOLATED
    )
    return tags, span


def metadata(tags, span):
    count = np.bincount(tags.ravel(), minlength=len(REASONS))
    return {
        "method": "visible-pigment-1",
        "profile_width_px": span,
        "codes": list(REASONS),
        "roles": [paint.TONES[i] for i in ROLES],
        "counts": {name: int(n) for name, n in zip(REASONS, count, strict=True)},
        "scope": "visible evidence only; an isolated bright stroke is neither a confirmed highlight nor an error",
    }


def refine(master, raw, planes, low, features, profiles, eyes, contacts):
    from . import paint_reference

    reference = paint_reference.estimate(raw, low)
    tags, span = read_pixels(master, planes, reference, features, profiles, eyes=eyes, contacts=contacts)
    planes["paint"] = ROLES[tags]
    planes["review"][planes["paint"] == paint.UNCERTAIN] |= 64
    return tags, metadata(tags, span)


def validate(tags, planes, record, profiles):
    if tags.shape != planes["paint"].shape or tags.dtype != np.uint8 or tags.max() >= len(REASONS):
        raise ValueError("Invalid native paint evidence")
    if not np.array_equal(ROLES[tags], planes["paint"]):
        raise ValueError("Paint evidence differs from visible roles")
    if np.any((planes["paint"] == paint.UNCERTAIN) & ((planes["review"] & 64) == 0)):
        raise ValueError("Unmarked paint uncertainty")
    if metadata(tags, stroke_width(profiles, tags.shape)) != record:
        raise ValueError("Changed paint evidence summary")
