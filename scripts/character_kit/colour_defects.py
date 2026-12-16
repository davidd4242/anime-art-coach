"""Colour defect proposals on a new illustration. No access to truth or repair permissions."""

from __future__ import annotations

import numpy as np

from . import (
    colour_haze,
    colour_seam,
    paint_intent,
    paint_support,
    pigment_evidence,
    pigment_margin,
    pigment_model,
    reciprocal_seam,
    shadow_evidence,
    spill_direction,
    spill_faces,
)
from .pigment_scan import bounds, distance, grow, norm, surface

MIN_SCORE = 0.975


def _place(item, origin):
    x, y, r, b = item["box"]
    l, t, u, v = origin
    mask = np.zeros((v - t, u - l), bool)
    mask[y - t : b - t, x - l : r - l] = item["mask"]
    return mask


def _xy(pt, l, t):
    if pt is None:
        return None
    return [int(pt[0] + l), int(pt[1] + t)]


def _surface_intent(frame, mask, context):
    """Check that the candidate follows the host gradient, not a mixed-material fit."""
    if context["reason"] != "smooth_gradient":
        return context
    result = surface(frame, mask)
    if result is None:
        return context
    field, _, _, noise = result
    delta = norm(frame.lab - field)
    if np.median(delta[mask]) < max(3.5, 4 * noise):
        return context
    face = (delta < max(4.0, 3 * noise)) | mask
    return paint_intent.assess(frame.lab, mask, frame.valid & face, frame.ink, frame.pen)


def _local_claim(frame, mask, proposal):
    """Disambiguate spill, dark region and local stain with different physical criteria."""
    signals = frame.lab, mask, frame.valid, frame.ink, frame.pen
    context = paint_intent.assess(*signals)
    keep = _surface_intent(frame, mask, context)
    dark = shadow_evidence.assess(*signals)
    spill = spill_direction.assess(*signals)
    chances = proposal["probabilities"].copy()
    if dark["shadow"]:
        # The independent shadow vote can resolve a close class tie.
        # Such a change still requires review below.
        chances["shadow"] += 0.14 * dark["score"]
    if spill["bleed"]:
        chances["bleed"] += 0.15 * spill["score"]
    kind = max(chances, key=chances.get)
    veto = keep["protect"] or keep["reason"] in ("no_candidate", "insufficient_context")
    runner, support = sorted(proposal["probabilities"].values())[-2:]
    # Darkening on an otherwise closed, coloured crease needs a second
    # observation. Two high scores from the independent heads are a conflict.
    second, first = sorted(chances.values())[-2:]
    veto |= runner > 0.55 or support < 0.88 or first - second < 0.24
    veto |= kind != max(proposal["probabilities"], key=proposal["probabilities"].get)
    return kind, {
        "context": context,
        "intent": keep,
        "shade": dark,
        "direction": spill,
        "conflict": bool(veto),
    }


def _witnesses(candidate, evidence, mask, window):
    l, t, r, b = window

    def outside(pt):
        if pt is None:
            return False
        x, y = pt
        return l <= x < r and t <= y < b and not mask[y - t, x - l]

    options = [(candidate["donor_xy"], candidate["receiver_xy"])]
    side = evidence["direction"]
    if side["bleed"]:
        options.append((_xy(side["donor_xy"], l, t), _xy(side["receiver_xy"], l, t)))
    for donor, receiver in options:
        if donor != receiver and outside(donor) and outside(receiver):
            return donor, receiver
    return None, None


def _host_point(part, mask, window, previous):
    """Recheck the receiver after refining the mask. Prefer a representative
    same-pigment sample close to the stain over a distant broad flat region.
    """
    fit = surface(part, mask)
    if fit is None:
        return previous
    field, d, _, _ = fit
    usable = part.valid & ~mask & ~part.ink & (d <= 16) & (part.edge < 5.2) & (norm(part.lab - field) < 5)
    if not usable.any():
        return previous
    cy, cx = np.nonzero(mask)
    y, x = np.indices(mask.shape)
    centre = np.hypot(x - cx.mean(), y - cy.mean())
    chroma = norm(part.lab - np.median(field[mask], axis=0))
    cost = 0.08 * centre + 0.15 * d - np.minimum(distance(usable), 2) + 0.26 * chroma
    j, i = np.unravel_index(np.argmin(np.where(usable, cost, np.inf)), mask.shape)
    return _xy([i, j], *window[:2])


def _donor_point(part, mask, window, previous):
    """Represent a colour patch with its medoid, not one unstable edge pixel."""
    x, y = np.subtract(previous, window[:2])
    yy, xx = np.indices(mask.shape)
    radius = np.hypot(xx - x, yy - y)
    colours = part.lab
    allowed = part.valid & ~mask & ~part.ink
    original = norm(colours - colours[y, x])
    disk = allowed & (radius <= max(3, round(part.pen * 2.8))) & (original < 8)
    if not disk.any():
        return previous
    delta = norm(colours - np.median(colours[disk], axis=0))
    stable = allowed & (delta < 5) & (original < 6)
    cost = delta + 0.2 * radius - 0.30 * np.minimum(distance(stable), 4)
    j, i = np.unravel_index(np.argmin(np.where(disk, cost, np.inf)), mask.shape)
    return _xy([i, j], *window[:2])


def _resolve(scene, candidate):
    x, y, r, b = candidate["box"]
    window = bounds(scene.valid.shape, candidate["box"], max(18, round(max(r - x, b - y) * 0.6)))
    part = scene.window(window)
    mask = _place(candidate, window)
    features = candidate["values"]
    near = candidate["probabilities"]["bleed"] > 0.9 and 0 < features[pigment_evidence.DONOR_DISTANCE] < 3
    mask, core, average = pigment_margin.region(part, mask, close_bank=near)
    if candidate["probabilities"]["bleed"] > 0.9:
        mask = pigment_margin.include_tips(part, mask)
    ratio = float(core.sum() / max(1, mask.sum()))
    confidence = candidate["confidence"]
    kind, evidence = _local_claim(part, mask, candidate)
    donor = receiver = None
    if kind == "bleed":
        donor, receiver = _witnesses(candidate, evidence, mask, window)
        if donor is None:
            evidence["conflict"] = True
        else:
            receiver = _host_point(part, mask, window, receiver)
            donor = _donor_point(part, mask, window, donor)
            if donor == receiver:
                evidence["conflict"] = True
    bounds_out, trimmed = pigment_evidence.tight(mask, window)
    ul, ut, ur, ub = bounds_out
    # A distant patch of sky does not constitute an adjacent light face.
    if kind == "spot" and evidence["shade"]["shadow"] and evidence["shade"]["score"] > 0.90:
        ix, iy = evidence["shade"]["light_xy"]
        jx, jy = evidence["shade"]["dark_xy"]
        contrast = part.lab[iy, ix, 0] - part.lab[jy, jx, 0]
        # Distinguish a small illuminated plane perpendicular to the
        # stain from a large bright background seen through a gap.
        cross = (
            features[pigment_evidence.TRANSVERSE_LIGHT] > 0.84
            and features[pigment_evidence.FIRST_LIGHT] <= 10
            and features[pigment_evidence.LIGHT_FRACTION] >= 0.125
        )
        if 8 < contrast < 50 and (features[pigment_evidence.FAR_LIGHT] > 0.12 or cross):
            evidence["conflict"] = True
            if cross or (
                candidate["probabilities"]["shadow"] > 0.25 and distance(~mask)[iy, ix] < 9 * scene.pen
            ):
                kind = "shadow"
    if kind == "shadow" and evidence["shade"]["shadow"]:
        # The light side may be a different garment or reflected light.
        # Unless appearance or geometry independently confirms a shadow,
        # do not authorize a categorical change from this distant sample.
        ix, iy = evidence["shade"]["light_xy"]
        remote = distance(~mask)[iy, ix] > max(8 * scene.pen, 1.25 * np.sqrt(mask.sum()))
        if remote and evidence["shade"]["score"] < 0.95 and candidate["probabilities"]["shadow"] < 0.98:
            evidence["conflict"] = True
    if kind == "bleed":
        enclosed = (
            features[pigment_evidence.HOST_SECTORS] >= 7 and features[pigment_evidence.LIGHT_SHIFT] < -5
        )
        if enclosed and not (evidence["direction"]["bleed"] and _two_faces(candidate)):
            evidence["conflict"] = True
    evidence.update(pixel_support=round(average, 5), core_ratio=round(ratio, 5))
    corroborated = (
        confidence >= 0.87
        and _two_faces(candidate)
        and ratio >= 0.80
        and average > 0.95
        and (not near or (average > 0.985 and evidence["direction"]["bleed"]))
    )
    protected = bool(
        evidence["conflict"] or (confidence < 0.989 and not corroborated) or average < 0.91 or ratio < 0.74
    )
    return {
        "box": list(bounds_out),
        "mask": trimmed,
        "core": core[ut - window[1] : ub - window[1], ul - window[0] : ur - window[0]],
        "kind": kind,
        "confidence": round(confidence, 6),
        "source": candidate["source"],
        "probabilities": candidate["probabilities"],
        "evidence": evidence,
        "donor_xy": donor,
        "receiver_xy": receiver,
        "context": list(window),
        "review_only": protected,
    }


def _is_fold(frame, candidate, item):
    """An enclosed, darker instance of the host hue can be an intentional pleat."""
    features = candidate["values"]
    # A small brighter knee plane or a dark knuckle is primarily a change
    # of value. A chroma-dominated deviation can still be a real stain.
    light = abs(features[pigment_evidence.LIGHT_SHIFT])
    if (
        item["kind"] == "spot"
        and light > 5
        and light > 0.65 * features[pigment_evidence.CHROMA_SHIFT]
        and features[pigment_evidence.LEVEL] > 60
    ):
        return True
    evidence = item["evidence"]
    # A completely surrounded dark detail without a continuous path to
    # the alleged donor is not sufficient evidence of a colour spill.
    if (
        item["kind"] == "bleed"
        and features[pigment_evidence.HOST_SECTORS] == 8
        and features[pigment_evidence.LIGHT_SHIFT] < -5
        and evidence["direction"]["reason"] == "no_continuity"
    ):
        return True
    if evidence["context"]["reason"] != "smooth_gradient":
        return False
    if features[pigment_evidence.HOST_SECTORS] < 7 or features[pigment_evidence.LIGHT_SHIFT] > -5:
        return False
    # Lack of a consistent material interpretation plus a normal tonal
    # relationship is evidence against calling a crease a stain.
    classification = sorted(item["probabilities"].values())
    if classification[-1] < 0.5 or classification[-2] > 0.75:
        return True
    if item["kind"] != "bleed":
        return False
    x, y = item["donor_xy"]
    u, v = item["receiver_xy"]
    src, dst = frame.lab[y, x], frame.lab[v, u]
    hue = np.dot(src[1:], dst[1:]) / max(0.1, norm(src[1:]) * norm(dst[1:]))
    return bool(hue > 0.94 and dst[0] - src[0] > 10 and norm(dst[1:]) > norm(src[1:]))


def _two_faces(candidate):
    f = candidate["values"]
    return bool(
        candidate["probabilities"]["bleed"] > 0.98
        and f[pigment_evidence.DONOR_SUPPORT] > 24
        and f[pigment_evidence.COLOUR_FIT] > 0.90
        and candidate["donor_xy"] is not None
        and candidate["receiver_xy"] is not None
    )


def _glint(values):
    """Use relative chroma. Reflections on warm skin and gold can still be colourful."""
    return bool(
        values[pigment_evidence.LEVEL] > 88
        and values[pigment_evidence.LIGHT_SHIFT] > 1.25
        and values[pigment_evidence.CANDIDATE_CHROMA] < 0.81 * values[pigment_evidence.HOST_CHROMA]
    )


def _narrow_spills(frame, proposals, accepted):
    """A narrow receiving face can lose the outer-ring vote to a larger neighbour."""
    plateaux = [p for p in proposals if p["source"] == "plateau" and _two_faces(p)]
    for p in proposals:
        if p["source"] != "spill" or not _two_faces(p):
            continue
        if any(pigment_model.overlap(p, old) > 0.30 for old in accepted):
            continue
        if not any(pigment_model.overlap(p, other) >= 0.85 for other in plateaux):
            continue
        row = _resolve(frame, p)
        ev = row["evidence"]
        if (
            row["kind"] != "bleed"
            or row["donor_xy"] is None
            or ev["conflict"]
            or not ev["direction"]["bleed"]
            or ev["core_ratio"] < 0.8
            or ev["pixel_support"] < 0.95
        ):
            continue
        window = row["context"]
        part = frame.window(window)
        mask = _place(row, window)
        if (part.ink & grow(mask, 2)).sum() < 3 * part.pen:
            continue
        wide = surface(part, mask)
        near = paint_support.contacted_bank(part, mask, wide)
        if near is None:
            continue
        # Reverse only if both original witness points corroborate the swap.
        donor, receiver = row["receiver_xy"], row["donor_xy"]
        if not paint_support.agree(
            part, mask, wide, near, np.subtract(donor, window[:2]), np.subtract(receiver, window[:2])
        ):
            continue
        ev["direction"] = {
            **ev["direction"],
            "reason": "direct_contact",
            "donor_xy": np.subtract(donor, window[:2]).tolist(),
            "receiver_xy": np.subtract(receiver, window[:2]).tolist(),
        }
        row.update(source="narrow_spill", donor_xy=donor, receiver_xy=receiver, review_only=False)
        yield row


def select(frame, proposals, *, rgba=None):
    pigment_model.rank(proposals)
    qualified = [
        p for p in proposals if p["confidence"] >= MIN_SCORE or (p["confidence"] > 0.87 and _two_faces(p))
    ]
    # Prefer broad supported cores when several scales find one stain. The count is never prescribed.
    qualified.sort(key=lambda i: (-i["confidence"] * i["mask"].sum() ** 0.35, i["box"]))
    # Resolve specific physical evidence before classifying compact
    # islands. One side of an ink crossing can itself look like a spot.
    result = list(reciprocal_seam.detect(rgba, frame)) if rgba is not None else []
    for detector in (colour_seam, colour_haze):
        for item in detector.detect(frame):
            if not any(pigment_model.overlap(item, old) > 0.30 for old in result):
                item["review_only"] = True
                result.append(item)
    seen = list(result)
    for item in qualified:
        if any(pigment_model.overlap(item, old) > 0.30 for old in seen):
            continue
        seen.append(item)
        reviewed = _resolve(frame, item)
        if _glint(item["values"]):
            continue
        if max(item["probabilities"].values()) < 0.35:
            # A clear chromatic island may be ambiguous between a
            # shadow and a spot. Keep the alert, never write through it.
            if item["confidence"] < 0.999 or reviewed["evidence"]["core_ratio"] < 0.85:
                continue
            reviewed["review_only"] = True
            if not reviewed["evidence"]["shade"]["shadow"] and not reviewed["evidence"]["direction"]["bleed"]:
                reviewed["kind"] = "spot"
                reviewed["donor_xy"] = reviewed["receiver_xy"] = None
        if item["confidence"] < 0.95 and not reviewed["evidence"]["direction"]["bleed"]:
            continue
        if item["confidence"] < 0.95 and reviewed["evidence"]["core_ratio"] < 0.78:
            continue
        if reviewed["evidence"]["core_ratio"] < 0.60 and item["confidence"] < MIN_SCORE:
            continue
        if reviewed["kind"] == "bleed" and reviewed["donor_xy"] is None:
            continue
        if _is_fold(frame, item, reviewed):
            continue
        result.append(reviewed)
    result.extend(_narrow_spills(frame, proposals, result))
    for row in result:
        if row["source"] != "reciprocal_seam":
            spill_faces.orient(frame, row)
    return sorted(result, key=lambda a: (a["box"][1], a["box"][0], a["kind"]))


def find(rgba):
    # The lightweight scan and the reviewed workflow must agree on
    # coordinates, sampling direction and the pre-review candidate ID.
    from . import colour_review

    rows = []
    for row in colour_review.find(rgba):
        _, state, reason = colour_review.decide(row)
        data = {k: v for k, v in row.items() if k != "maps"}
        data.update(offline_state=state, offline_reason=reason)
        rows.append(data)
    return rows


def plane(shape, item):
    x, y, r, b = item["box"]
    mask = np.zeros(shape, bool)
    mask[y:b, x:r] = item["mask"]
    return mask
