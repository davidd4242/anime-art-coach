"""Compare original-size SVG paint trials without a clean image or labels.

Each candidate is synthesized from an unmodified crop. The evidence is
computed on the raster actually returned by the vector renderer. The
non-editable area, the full alpha channel and the optional locks are exact
invariants regardless of the visual or analytical scores.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from . import (
    chromatic_repair,
    colour_patch,
    colourspace,
    paint_support,
    pigment_evidence,
    shade_planes,
    spill_direction,
    spill_unmix,
    surface_verifier,
)
from .pigment_scan import Frame, bounds, distance, norm, surface


def _verify(frame, mask, active, before, after, kind, fit):
    delta = np.any(after != before, axis=2)
    if np.any(delta & ~active) or np.any(after[..., 3] != before[..., 3]):
        raise ValueError("Trial changed a locked pixel, the alpha channel, or the context")
    if not delta.any():
        return {"accepted": False, "reason": "unchanged", "quality": 0.0, "changed": 0}
    painted = frame.lab.copy()
    painted[delta] = cv2.cvtColor(after[delta, :3].astype("f")[None, :] / 255, cv2.COLOR_RGB2Lab)[0]
    diagnostics = surface_verifier.assess(
        frame.lab,
        painted,
        mask,
        frame.valid,
        frame.ink,
        frame.pen,
        kind=kind,
        breakdown=True,
        receiver_fit=fit if kind == "bleed" else None,
    )
    for k in ("seam_before", "seam_after"):
        if not math.isfinite(diagnostics[k]):
            diagnostics[k] = None
    diagnostics["p95_delta_l"] = float(np.percentile(np.abs(painted[delta, 0] - frame.lab[delta, 0]), 95))
    # A slope on the far bank can keep the visible seam strong even
    # when the correct side was restored. Also inspect the same-side
    # palette, separately from the two-sided seam metric.
    gain = 0.0
    reliable = False
    excess = 0.0
    if fit is not None:
        field, _, _, sigma = fit
        reliable = sigma < 2.75
        weight = np.array([0.36 if kind == "shadow" else 0.7, 1, 1], dtype="f")
        old = norm((frame.lab[delta] - field[delta]) * weight)
        new = norm((painted[delta] - field[delta]) * weight)
        if np.median(old) > max(1.0, 1.7 * sigma):
            gain = float(np.clip(1 - np.median(new) / max(0.1, float(np.median(old))), -1.0, 1.0))
        excess = float(np.mean(new > old + max(4.0, 2.5 * sigma)))
    severe = diagnostics["reason"] in ("ink_change", "invalid_change", "outside_change", "new_colour")
    loss = diagnostics["damage"]
    parts = diagnostics.get("parts", {})
    # A second problem can be hidden by the single highest-scoring reason.
    severe |= any(
        parts.get(key, 0) > surface_verifier.DAMAGE_LIMIT
        for key in ("new_colour", "line_loss", "over_smoothed", "trend_loss")
    )
    if reliable and excess > 0.22:
        severe = True
    fraction = float(delta.sum() / max(1, int(active.sum())))
    coverage = delta.sum() / mask.sum()
    accepted = not severe and (
        (diagnostics["supported"] and (not reliable or gain > -0.35))
        or (reliable and gain > 0.55 and excess < 0.10 and loss < 0.86)
        or (kind == "bleed" and diagnostics["score"] > 0.18 and loss < 0.6 and gain > 0.18)
    )
    quality = (
        0.43 * diagnostics["score"] + 0.41 * max(0.0, gain) + 0.16 * fraction - 0.13 * loss - 0.22 * excess
    )
    return {
        **diagnostics,
        "changed": int(delta.sum()),
        "accepted": bool(accepted),
        "coverage": round(float(coverage), 5),
        "surface_gain": round(gain, 5),
        "surface_reliable": bool(reliable),
        "quality": round(float(quality), 6),
    }


def _paint(before, colours, active):
    if not active.any():
        return before.copy(), None
    svg, pixels, opaque = colour_patch._paint(active, colours)
    new = before.copy()
    new[active & opaque, :3] = pixels[active & opaque]
    moved = np.any(new != before, axis=2)
    return new, colour_patch._clipped(svg, moved) if moved.any() else None


def _witnesses(frame, mask, origin, donor_xy, receiver_xy):
    if donor_xy is not None:
        return tuple(colour_patch._translate(pt, origin, mask.shape) for pt in (donor_xy, receiver_xy))
    votes = spill_direction.assess(frame.lab, mask, frame.valid, frame.ink, frame.pen)
    if votes["donor_xy"] is not None:
        return votes["donor_xy"], votes["receiver_xy"]
    fallback = pigment_evidence.describe(frame, mask)
    return (None, None) if fallback is None else fallback[1:]


def _display(lab):
    linear, _ = colourspace.gamut(lab)
    return np.rint(colourspace.encode(linear) * 255).astype("u1")


def _retain_detail(frame, base, active):
    """Continue the uncorrelated grain of the original across a recoloured area."""
    lab = frame.lab
    colours = cv2.cvtColor(base[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    diff = lab - colours
    body = active & (norm(diff) > 0.3)
    if body.sum() < 8:
        return None
    sigma = max(1.3, frame.pen)

    def smooth(v):
        weight = cv2.GaussianBlur(body.astype("f"), (0, 0), sigma)
        return cv2.GaussianBlur(v * body, (0, 0), sigma) / np.maximum(0.01, weight)

    freq = diff[..., 0] - smooth(diff[..., 0])
    direction = np.median(diff[body, 1:], axis=0)
    if norm(direction) > 2:
        stain = np.sum(diff[..., 1:] * direction, axis=2) / norm(direction)
        band = stain - smooth(stain)
        slope = np.sum(band[body] * freq[body]) / max(0.001, np.sum(band[body] ** 2))
        freq -= np.clip(slope, -3, 3) * band
    if np.std(freq[body]) < 0.65:
        return None
    colours[body, 0] = np.clip(colours[body, 0] + np.clip(freq[body], -6, 6), 0, 100)
    return _display(colours), body


def _alternatives(frame, before, mask, active, kind, points, base):
    texture = _retain_detail(frame, base, active)
    if texture is not None:
        yield "texture_preserved", *_paint(before, *texture), 1.0
    valid, ink = frame.valid, frame.ink
    planes = shade_planes.analyse(frame.lab, mask, valid, ink, frame.pen)
    if kind == "bleed":
        trial = spill_unmix.solve(colourspace.decode(before[..., :3]), mask, valid, ink, frame.pen, *points)
        ok = trial["fit"] & active
        if ok.any() and trial["supported"]:
            colours = np.rint(255 * colourspace.encode(trial["restored"])).astype("u1")
            yield "linear_unmix", *(_paint(before, colours, ok)), trial["score"]
    else:
        trial = chromatic_repair.estimate(frame.lab, mask, valid, ink, frame.pen, planes)
        if trial["supported"]:
            measured = trial["restored"]
            if not np.array_equal(measured[..., 0], frame.lab[..., 0]):
                raise ValueError("Chroma estimation changed lightness")
            ok = active & (norm(measured - frame.lab) > 0.15)
            colours = _display(measured)
            yield "chroma_only", *(_paint(before, colours, ok)), trial["score"]


def _uncertain_rim(rgba, mask, core):
    """Narrow a mixed-value spill at a fringe indistinguishable from local noise."""
    x, y, w, h = cv2.boundingRect(np.uint8(mask))
    l, t, r, b = bounds(mask.shape, (x, y, x + w, y + h), max(24, math.ceil(0.25 * max(w, h))))
    area = np.s_[t:b, l:r]
    frame = Frame.read(rgba[area], native_side=max(mask.shape))
    local = mask[area]
    fit = surface(frame, local)
    if fit is None or not core[area].any():
        return core
    field, _, _, scatter = fit
    residual = frame.lab - field
    step = np.median(residual[core[area]], axis=0)
    if abs(step[0]) < 3 or norm(step) < 5:
        return core
    # A percentage of the whole colour vector alone is too permissive
    # along a dark fold. Require a displacement distinct from the
    # receiver noise floor on the single outermost pixel.
    projected = np.sum(residual * step, axis=2) / norm(step)
    # On low-contrast fabric the estimated scatter can itself be a
    # large fraction of the dye. Protect only pixels weak in both units.
    floor = min(3.5, 2.8 * scatter, 0.20 * float(norm(step)))
    near = (distance(local) <= 1) & (projected < floor)
    result = core.copy()
    result[area] &= ~near
    return result


def restore(rgba, mask, kind, *, donor_xy=None, receiver_xy=None, protected=None, linked=False, core=None):
    """Only the original request grants scope. Never widen it while scoring."""
    excluded = 0
    if (
        kind == "bleed"
        and linked
        and core is not None
        and core.shape == mask.shape == rgba.shape[:2]
        and mask.dtype == np.bool_
        and core.dtype == np.bool_
        and not np.any(core & ~mask)
        and mask.any()
    ):
        allowed = _uncertain_rim(rgba, mask, core)
        excluded = int(core.sum() - allowed.sum())
        core = allowed
    original, info, svg = colour_patch.restore(
        rgba,
        mask,
        kind,
        donor_xy=donor_xy,
        receiver_xy=receiver_xy,
        protected=protected,
        linked=linked,
        core=core,
        separate_pigment=True,
    )
    l, t, r, b = info["box"]
    region = np.s_[t:b, l:r]
    before = rgba[region]
    frame = Frame.read(before, native_side=max(mask.shape))
    selection = mask[region] & frame.valid
    frame.ink = colour_patch._barrier(frame, selection, spill=kind == "bleed", separate_pigment=True)
    active = selection & ~frame.ink
    if protected is not None:
        active &= ~protected[region]
    if core is not None:
        active &= core[region]
    points = _witnesses(frame, selection, (l, t), donor_xy, receiver_xy) if kind == "bleed" else None
    witness = frame.lab[points[1][1], points[1][0]] if points and points[1] is not None else None
    fit = surface(frame, selection, reference=witness)
    if kind == "bleed" and receiver_xy is None and witness is not None:
        # A tiny contrasting neighbour can be a bad automatic witness.
        # Prefer the well-supported surrounding surface in that case.
        # Never replace a receiver explicitly supplied by the caller.
        main = surface(frame, selection)
        if main is not None and (
            fit is None or (main[2].sum() >= 1.25 * fit[2].sum() and main[3] <= max(1.5, 1.2 * fit[3]))
        ):
            fit = main
    contacted = None
    if kind == "bleed" and receiver_xy is None and active.any():
        contacted = paint_support.contacted_bank(frame, selection, fit)
        if contacted is not None:
            fit = contacted
    base = _verify(frame, selection, active, before, original[region], kind, fit)
    base["name"] = info["method"]
    attempts = [base]
    winner = base if base["accepted"] else None
    output = original[region]
    # A shadow without a dark reference is not a licence to paint the
    # bright bank over it, even if doing that would minimize a seam.
    if active.any() and info["method"] != "missing_shadow_bank":
        for name, after, vector, confidence in _alternatives(
            frame, before, selection, active, kind, points, original[region]
        ):
            check = _verify(frame, selection, active, before, after, kind, fit)
            check.update(name=name, fit_support=round(float(confidence), 6))
            if name == "chroma_only" and check.get("p95_delta_l", 0) > 0.6:
                check.update(accepted=False, reason="rendered_lightness_drift")
            attempts.append(check)
            if not check["accepted"] or confidence < 0.25:
                continue
            if winner is not None and (
                check["quality"] <= winner["quality"] + 0.025 or check["changed"] < 0.95 * winner["changed"]
            ):
                continue
            output, svg, winner = after, vector, check
        if contacted is not None:
            alternate, vector = _paint(before, _display(contacted[0]), active)
            check = _verify(frame, selection, active, before, alternate, kind, contacted)
            check.update(name="contacted_bank", samples=int(contacted[2].sum()))
            attempts.append(check)
            if check["accepted"] and (not winner or check["quality"] > winner["quality"]):
                output, svg, winner = alternate, vector, check
        if kind == "shadow" and winner is not None:
            planes = shade_planes.analyse(frame.lab, selection, frame.valid, frame.ink, frame.pen)
            adjustment = paint_support.soft_light(frame, selection, active, planes, fit)
            if adjustment is not None:
                lightness, profile = adjustment
                corrected = cv2.cvtColor(output[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
                corrected[active, 0] = lightness[active]
                alternate, vector = _paint(before, _display(corrected), active)
                check = _verify(frame, selection, active, before, alternate, kind, fit)
                check.update(name="tangential_tint", profile=profile)
                attempts.append(check)
                # Keep the original microstructure when the statistical
                # quality of both colour repairs is comparable.
                if (
                    check["accepted"]
                    and check["quality"] >= winner["quality"] - 0.08
                    and check["changed"] >= 0.95 * winner["changed"]
                ):
                    output, svg, winner = alternate, vector, check
    if winner is None:
        output = before
        svg = None
    result = rgba.copy()
    result[region] = output
    diff = np.any(result != rgba, axis=2)
    if (
        np.any(diff & ~mask)
        or (core is not None and np.any(diff & ~core))
        or (protected is not None and np.any(diff & protected))
        or np.any(result[..., 3] != rgba[..., 3])
    ):
        raise ValueError("Final colour selection does not respect the original permission")
    changed = int(diff.sum())
    info = {
        **info,
        "changed": changed,
        "status": "repaired" if changed else "abstained",
        "method": winner["name"] if winner else "no_supported_trial",
        "trials": attempts,
        "uncertain_fringe": excluded,
        "scope_verified": True,
    }
    return result, info, svg
