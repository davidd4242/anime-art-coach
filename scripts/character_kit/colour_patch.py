"""One user-scoped, full-resolution colour repair. Draw the colour field through a cubic SVG."""

from __future__ import annotations

from base64 import b64encode

import colour_field
import cv2
import numpy as np
import svg_repair

from . import (
    colour_haze,
    colour_seam,
    paint_support,
    pigment_evidence,
    shadow_restore,
    spill_direction,
    spill_restore,
    surface_restore,
)
from .pigment_scan import Frame, bounds, distance, norm, surface


def _paint(mask, rgb):
    # Extend the carrier beneath the permission mask by one pixel so the
    # antialiased outline cannot leave a seam along the repaired edge.
    d, idx = cv2.distanceTransformWithLabels(np.uint8(~mask), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    palette = np.zeros((int(idx.max()) + 1, 3), "u1")
    palette[idx[mask]] = rgb[mask]
    support = d <= 1.45
    body = colour_field._field(support, palette[idx], (0, 0))
    svg = svg_repair.document(mask.shape, body)
    painted = svg_repair.render(svg)
    return svg, np.rint(painted[..., :3] * 255).astype("u1"), painted[..., 3] > 0.98


def _clipped(svg, changed):
    """Clip the editable carrier to the actual write footprint even outside this tool."""
    height, width = changed.shape
    ok, png = cv2.imencode(".png", np.uint8(changed) * 255)
    if not ok:
        raise ValueError("Could not encode the change mask")
    matte = b64encode(png.tobytes()).decode("ascii")
    size = f'width="{width}" height="{height}"'
    body = svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
    return svg_repair.document(
        changed.shape,
        f'<defs><mask id="actual-pixels" maskUnits="userSpaceOnUse" x="0" y="0" {size}>'
        f'<image xmlns:xlink="http://www.w3.org/1999/xlink" {size} '
        f'xlink:href="data:image/png;base64,{matte}"/></mask></defs>'
        f'<g mask="url(#actual-pixels)">{body}</g>',
    )


def _translate(pt, offset, shape):
    if pt is None:
        return None
    if len(pt) != 2 or not all(isinstance(a, (int, np.integer)) and not isinstance(a, bool) for a in pt):
        raise ValueError("Use two integer source coordinates")
    x, y = int(pt[0]) - offset[0], int(pt[1]) - offset[1]
    if x < 0 or y < 0 or x >= shape[1] or y >= shape[0]:
        return None
    return (x, y)


def _barrier(frame, chosen, *, spill=False, separate_pigment=False):
    """Keep strokes continuing outside the selected stain, including antialiased ink."""
    n, components, stats, _ = cv2.connectedComponentsWithStats(frame.ink.astype("u1"))
    exterior = np.bincount(components[~chosen], minlength=n)
    strong = frame.lab[..., 0] < 20
    length = np.maximum(stats[:, 2], stats[:, 3])
    fine = (length > 4 * frame.pen) & (stats[:, 4] < 2 * frame.pen * length)
    fixed = (exterior[components] >= max(3, round(frame.pen * 2))) | strong | fine[components]
    if spill and np.any(frame.ink & chosen):
        # An isolated trough may be the core of a dark spill. Release it
        # only if the *surrounding stain* supports the same pigment vector.
        # A line leaving the mask or sitting on a different hue stays ink.
        enclosed = frame.ink & chosen & (exterior[components] == 0)
        faint = enclosed & ~strong
        if separate_pigment:
            # Inspect, but never release, a black nib or a narrow line.
            broad = stats[:, 4] / np.maximum(length, 1) >= 1.6 * frame.pen
            faint |= enclosed & broad[components] & (frame.lab[..., 0] >= 14)
        fit = surface(frame, chosen) if faint.any() else None
        if fit is not None:
            residual = frame.lab - fit[0]
            direction = np.median(residual[chosen], axis=0)
            chroma = norm(direction[1:])
            depth = float(norm(direction))
            if depth >= 5 and chroma >= 3 and direction[0] < 0:
                amount = np.sum(residual * direction, axis=-1) / (depth * depth)
                normal = norm(residual - amount[..., None] * direction)
                supported = (amount > 0.33) & (amount < 1.42) & (normal < max(2.1, 0.13 * depth))
                if separate_pigment:
                    # Strong shadows can resemble ink in dark skin or fabric.
                    # Demand agreement with a broad coloured patch *outside*
                    # the ridge. A narrow line leaving the region stays ink.
                    stable = (
                        chroma >= 12
                        and direction[0] < -10
                        and (supported & chosen & ~frame.ink).sum() > 0.50 * chosen.sum()
                    )
                    if not stable:
                        faint &= ~strong
                    else:
                        faint &= ~strong | ((normal < 0.10 * depth) & (amount > 0.6))
                if (supported & chosen & ~frame.ink).sum() >= 0.20 * chosen.sum():
                    fixed &= ~(faint & supported)
    return frame.ink & (~chosen | fixed)


def _boundary_value(frame, mask, field):
    """Recover the value drift coupled to the contaminating pigment.

    Across a short boundary segment, the original value gradient is usually
    small. Estimate how much L* changes per unit change in the projected
    colour contamination, ignoring a crossing to a different tone.
    """
    raw = frame.lab
    shade = raw - field
    interior = distance(mask)
    core = mask & (interior >= min(2, interior.max()))
    dye = np.median(shade[core, 1:], axis=0)
    if norm(dye) < 3:
        return raw[..., 0], 0
    alpha = np.clip(np.sum(shade[..., 1:] * dye, axis=-1) / np.sum(dye * dye), 0.0, 1.05)
    reliable = frame.valid & ~frame.ink
    surround = reliable & ~mask & (norm(shade[..., 1:]) < max(6, norm(dye) * 0.42))
    slopes = []
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        for r in (1, 2):
            a = (dy * r, dx * r)
            delta = alpha - np.roll(alpha, a, (0, 1))
            step = raw[..., 0] - np.roll(raw[..., 0], a, (0, 1))
            use = mask & np.roll(surround, a, (0, 1)) & (delta > 0.36) & (np.abs(step) < 5)
            if dy > 0:
                use[:r] = False
            if dy < 0:
                use[-r:] = False
            if dx > 0:
                use[:, :r] = False
            if dx < 0:
                use[:, -r:] = False
            slopes.extend((step[use] / delta[use]).tolist())
    bias = float(np.clip(np.median(slopes), -3, 3)) if len(slopes) >= 4 else 0.0
    return raw[..., 0] - alpha * bias, bias


def _shade_lightness(frame, field, mask, support):
    raw = frame.lab
    shift = field[..., 0] - raw[..., 0]
    span = np.ptp(np.percentile(raw[support, 0], [5, 95]))
    scatter = np.ptp(np.percentile(shift[mask], [5, 95]))
    paired, bias = _boundary_value(frame, mask, field)
    # On a quiet background both methods agree. Across a fold the plane
    # may have fitted a different level: trust the short paired steps.
    if span > 4.5 or scatter > 4 or abs(np.median(shift[mask]) + bias) > 1.4:
        return paired
    return raw[..., 0] + np.clip(shift, -3.1, 3.1)


def restore(
    rgba,
    mask,
    kind,
    *,
    donor_xy=None,
    receiver_xy=None,
    protected=None,
    linked=False,
    core=None,
    separate_pigment=False,
):
    """Input is an explicit write mask. No automatic expansion or edits to another surface."""
    if (
        kind not in ("spot", "bleed", "shadow")
        or mask.shape != rgba.shape[:2]
        or mask.dtype != np.bool_
        or not mask.any()
    ):
        raise ValueError("Choose one nonempty original-size defect mask and its kind")
    if rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
        raise ValueError("Expected uint8 RGBA")
    if protected is not None and (protected.shape != mask.shape or protected.dtype != np.bool_):
        raise ValueError("Expected an original-size protective mask")
    if core is not None and (core.shape != mask.shape or core.dtype != np.bool_ or np.any(core & ~mask)):
        raise ValueError("Repaired pixels must be inside the frozen detection")
    if linked and core is None:
        raise ValueError("A linked repair needs a frozen write core")
    if (donor_xy is None) != (receiver_xy is None):
        raise ValueError("Supply both colour witnesses or neither")
    x, y, w, h = cv2.boundingRect(mask.astype("u1"))
    pad = max(24, int(np.ceil(0.25 * max(w, h))))
    l, t, r, b = bounds(mask.shape, (x, y, x + w, y + h), pad)
    sl = np.s_[t:b, l:r]
    frame = Frame.read(rgba[sl], native_side=max(mask.shape))
    chosen = mask[sl].copy()
    blocked = ~frame.valid
    if protected is not None:
        blocked = blocked | protected[sl]
    chosen &= frame.valid
    if not np.any(chosen & ~blocked):
        raise ValueError("No writable colour in the approved area")
    raw = frame.lab
    # A read-only mask only controls writing. In particular, the intact
    # donor may be locked and still supply valid evidence of the spill.
    valid = frame.valid
    # An abrupt local dark stain may masquerade as ink. A drawn line that
    # continues across the selection remains a barrier on both sides.
    ink = _barrier(frame, chosen, spill=kind == "bleed", separate_pigment=separate_pigment)
    donor, receiver = (_translate(p, (l, t), chosen.shape) for p in (donor_xy, receiver_xy))
    if donor_xy is not None and (
        kind != "bleed"
        or donor is None
        or receiver is None
        or donor == receiver
        or any(chosen[j, i] or not frame.valid[j, i] or frame.ink[j, i] for i, j in (donor, receiver))
    ):
        raise ValueError("Use distinct visible colour witnesses outside the selection and inside its crop")
    if kind == "bleed" and (donor is None or receiver is None):
        side = spill_direction.assess(raw, chosen, valid, ink, frame.pen)
        donor, receiver = side["donor_xy"], side["receiver_xy"]
        if donor is None:
            detail = pigment_evidence.describe(frame, chosen)
            if detail is not None:
                donor, receiver = detail[1:]
    signals = raw, chosen, valid, ink, frame.pen
    estimate = None
    if kind == "bleed" and max(w, h) > 30 * frame.pen:
        estimate = colour_seam.restore(frame, chosen & ~ink, donor, receiver)
        method = "ink_crossing"
    if kind == "shadow" and max(w, h) > 22 * frame.pen:
        estimate = colour_haze.restore(frame, chosen & ~ink)
        method = "diffuse_cast"
    special = estimate is not None
    if not special:
        if kind == "bleed" and donor is not None and receiver is not None:
            estimate = spill_restore.restore(*signals, donor, receiver)
            method = "oriented_spill"
        elif kind == "shadow":
            estimate = shadow_restore.restore(*signals)
            method = "local_shadow"
        else:
            estimate = surface_restore.restore(*signals)
            method = "same_surface"
    # The model-specific solution is checked against a robust, local fit.
    # A single coherent field may safely continue through a stain, while
    # the more specialized estimate remains useful for complex shading.
    fit = None if special else surface(frame, chosen)
    if fit is not None and kind == "bleed" and receiver_xy is not None:
        near = paint_support.contacted_bank(frame, chosen, fit)
        if near is not None and paint_support.agree(frame, chosen, fit, near, donor, receiver):
            fit = near
    if fit is not None:
        field, _, support, sigma = fit
        if kind == "shadow" and abs(np.median((raw - field)[chosen, 0])) > max(
            5.0, min(9.0, 0.8 * norm(np.median((raw - field)[chosen, 1:], axis=0)))
        ):
            # No supported dark plateau. A clear projected shadow is not a stain.
            estimate = raw.copy()
            method = "missing_shadow_bank"
        elif sigma <= 2.75:
            diff = estimate - field
            agree = norm(diff) < max(3, 2.3 * sigma)
            good = chosen & ~ink
            mix = 0.3 if kind == "bleed" else 0.16
            estimate[good] = field[good] + diff[good] * mix * agree[good, None]
            if kind == "shadow":
                estimate[good, 0] = _shade_lightness(frame, field, chosen, support)[good]
            method += "_fitted"
    paint = chosen & ~ink & ~blocked & (norm(estimate - raw) > 0.15)
    if core is not None:
        paint &= core[sl]
    output = rgba.copy()
    svg = None
    if paint.any():
        colours = (
            np.rint(255 * cv2.cvtColor(estimate.astype("f"), cv2.COLOR_Lab2RGB)).clip(0, 255).astype("u1")
        )
        svg, pixels, opaque = _paint(paint, colours)
        paint &= opaque
        output[sl][paint, :3] = pixels[paint]
    diff = np.any(output[sl] != rgba[sl], axis=-1)
    if np.any(diff & (~mask[sl] | blocked)) or not np.array_equal(output[sl][..., 3], rgba[sl][..., 3]):
        raise ValueError("A local repair crossed its boundary")
    svg = _clipped(svg, diff) if diff.any() else None
    return (
        output,
        {
            "box": [l, t, r, b],
            "method": method,
            "changed": int(diff.sum()),
            "kind": kind,
            "status": "repaired" if diff.any() else "abstained",
            "requested": int(mask.sum()),
        },
        svg,
    )
