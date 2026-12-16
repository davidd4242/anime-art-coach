"""Resolve the two sides of a possible colour leak before assigning write permissions."""

from __future__ import annotations

import numpy as np

from . import paint_support, surface_contact
from .pigment_scan import distance, grow, norm, surface


def _xy(pt):
    return [int(pt[0]), int(pt[1])]


def _representative(frame, selected, point, distance_to_mark, *, receiver):
    """Keep the witness on the same material, away from fringe and line antialiasing."""
    x, y = point
    lab = frame.lab
    distance_from_pt = np.hypot(*np.ogrid[-y : lab.shape[0] - y, -x : lab.shape[1] - x])
    zone = frame.valid & ~selected & ~frame.ink & (distance_from_pt <= max(5, 4 * frame.pen))
    zone &= (norm(lab - lab[y, x]) < 6) & (frame.edge < 5.2)
    if zone.sum() < 8:
        return point
    # Sample the interior medoid rather than the first colour along a normal.
    centre = np.median(lab[zone], axis=0)
    delta = norm(lab - centre)
    matching = frame.valid & ~selected & ~frame.ink & (delta < 5)
    clearance = np.minimum(distance(matching), max(3, 3.5 * frame.pen))
    cost = delta + 0.14 * distance_from_pt - 0.35 * clearance + 0.09 * distance_to_mark
    if receiver:
        cost += 0.35 * distance_to_mark
    row, col = np.unravel_index(np.argmin(np.where(zone, cost, np.inf)), selected.shape)
    return int(col), int(row)


def measure(frame, mask, donor, receiver):
    """Compare both orderings. The colour segment alone is symmetric under reversal."""
    if donor is None or receiver is None or donor == receiver:
        return donor, receiver, {"strong": False, "reason": "missing_pair"}
    for x, y in (donor, receiver):
        if (
            not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1])
            or not frame.valid[y, x]
            or frame.ink[y, x]
            or mask[y, x]
        ):
            return donor, receiver, {"strong": False, "reason": "blocked_witness"}
    away = distance(~mask)
    signals = frame.lab, mask, frame.valid, frame.ink, frame.pen
    a = surface_contact.measure(*signals, donor, receiver)
    direct = a["second_contact"] - a["first_contact"]
    opposed = a["first_across"] - a["second_across"]
    flipped = False
    if direct < -0.22 and opposed <= 0.03 and a["support"] >= 0.5:
        fit = surface(frame, mask)
        near = paint_support.contacted_bank(frame, mask, fit)
        if near is not None and paint_support.agree(frame, mask, fit, near, receiver, donor):
            donor, receiver = receiver, donor
            direct, opposed = -direct, -opposed
            flipped = True
    if direct < 0.22 or direct + 0.5 * opposed < 0.28:
        return (
            donor,
            receiver,
            {"strong": False, "reason": "uncertain_sides", "contact": a, "margin": round(direct, 4)},
        )
    first = _representative(frame, mask, donor, away, receiver=False)
    second = _representative(frame, mask, receiver, away, receiver=True)
    src, host = [frame.lab[y, x] for x, y in (first, second)]
    axis = src - host
    span = float(norm(axis))
    if span < 12 or norm(axis[1:]) < 6:
        return donor, receiver, {"strong": False, "reason": "value_only"}
    residual = frame.lab - host
    alpha = np.sum(residual * axis, axis=2) / span**2
    err = norm(residual - alpha[..., None] * axis)
    # Require the mixture to tend toward intact host colour outside the brush.
    valid = frame.valid & ~mask & ~frame.ink
    bank = valid & (norm(frame.lab - src) < max(5, 0.12 * span))
    gap = distance(~bank)
    radius = max(8, 6 * frame.pen)
    band = valid & (away <= max(2, frame.pen * 1.5))
    shade = band & (norm(residual) < max(5, span * 0.11))
    directions = mask & (gap <= radius)
    interior = mask & (distance(mask) > 1)
    if interior.sum() < 0.25 * mask.sum():
        interior = mask
    amount = float(np.median(alpha[interior]))
    fraction = float(
        np.mean((alpha[interior] > 0.08) & (alpha[interior] < 0.95) & (err[interior] < max(3.8, 0.14 * span)))
    )
    adjacency = float(directions.sum() / mask.sum())
    back = float(shade.sum() / max(1, band.sum()))
    continuity = bank & (away <= radius)
    across_ink = opposed >= 0.15 and direct >= 0.42
    credible = (
        a["support"] >= 0.55
        and direct >= 0.38
        and fraction >= 0.82
        and 0.15 < amount < 0.85
        and back >= 0.36
        and ((adjacency >= 0.05 and continuity.sum() >= max(4, round(3 * frame.pen))) or across_ink)
    )
    # Do not shift either sample onto the other side of a keyline.
    if credible and opposed >= -0.10:
        for old, new in ((donor, first), (receiver, second)):
            line = np.rint(
                np.linspace(old, new, 2 * max(abs(old[0] - new[0]), abs(old[1] - new[1])) + 1)
            ).astype(int)
            if not valid[line[:, 1], line[:, 0]].all():
                if old == donor:
                    first = old
                else:
                    second = old
        donor, receiver = first, second
    return (
        donor,
        receiver,
        {
            "strong": bool(credible),
            "reason": "reversed" if flipped else "measured",
            "contact": a,
            "margin": round(direct, 4),
            "across": round(opposed, 4),
            "fraction": round(fraction, 4),
            "adjacency": round(adjacency, 4),
            "return_to_host": round(back, 4),
            "alpha": round(amount, 4),
            "separation": round(span, 3),
        },
    )


def orient(scene, row):
    """Re-evaluate conventional, narrow and secondary proposals in the same coordinate frame."""
    if row["kind"] != "bleed" or row.get("donor_xy") is None or row.get("receiver_xy") is None:
        return row
    ctx = row["context"]
    l, t = ctx[:2]
    part = scene.window(ctx)
    x, y, r, b = row["box"]
    m = np.zeros_like(part.valid)
    m[y - t : b - t, x - l : r - l] = row["mask"]
    a, b = [(row[k][0] - l, row[k][1] - t) for k in ("donor_xy", "receiver_xy")]
    d, h, ev = measure(part, m, a, b)
    row["evidence"]["ownership"] = ev
    if ev.get("reason") == "uncertain_sides" and ev.get("margin", 0) < -0.22:
        row["review_only"] = True
    if d != a or h != b:
        row["donor_xy"] = _xy((d[0] + l, d[1] + t))
        row["receiver_xy"] = _xy((h[0] + l, h[1] + t))
        if ev["reason"] == "reversed":
            row["evidence"]["direction"] = {
                "reason": "direct_contact",
                "bleed": True,
                "score": ev["fraction"],
                "donor_xy": _xy(d),
                "receiver_xy": _xy(h),
            }
    return row


def extend(frame, mask, core, donor, receiver):
    """Continue a narrow stain along its own pigment vector before a review is sealed."""
    if donor is None or receiver is None or not core.any():
        return mask, core
    D = frame.lab[donor[1], donor[0]]
    H = frame.lab[receiver[1], receiver[0]]
    fit = surface(frame, mask, reference=H)
    if fit is None or fit[3] > 2.5:
        return mask, core
    field, _, _, noise = fit
    observed = frame.lab - field
    shift = np.median(observed[core], axis=0)
    length = float(norm(shift))
    if length < max(6, 4 * noise) or norm(shift[1:]) < 3.0:
        return mask, core
    vec = D - H
    if np.dot(shift, vec) < 0.86 * length * norm(vec):
        return mask, core
    amt = np.sum(observed * shift, axis=-1) / (length * length)
    off = norm(observed - amt[..., None] * shift)
    outside = frame.valid & ~mask & ~frame.ink
    donor_zone = outside & (norm(frame.lab - D) < max(6, 0.14 * norm(vec)))
    ok = frame.valid & ~frame.ink & ~grow(donor_zone) & (norm(frame.lab - H) > 2.0)
    for x, y in (donor, receiver):
        ok[y, x] = False
    # No growth across an intact colour break or a gap at the original value.
    strong = ok & (amt > 0.47) & (amt < 1.21) & (off < min(4.2, max(2.5, noise * 2.6, 0.13 * length)))
    plausible = mask.copy()
    for _ in range(round(7 * frame.pen)):
        nxt = strong & ~plausible & grow(plausible)
        if not nxt.any():
            break
        plausible |= nxt
    if plausible.sum() > 1.75 * mask.sum():
        return mask, core
    # A tail may add evidence without adding paintable pixels. Limit
    # editing to a strongly supported continuation with a clean margin.
    extension = plausible & ~mask
    if extension.sum() >= 3:
        fringe = ok & (amt > 0.18) & (amt < 0.60) & (off < max(1.9, noise * 2.1))
        plausible |= fringe & grow(extension)
    if plausible.sum() > 1.8 * mask.sum():
        return mask, core
    # Tiny outward bulges tend to be antialiasing on a different surface.
    # Only measure a separate extension when a stroke was visibly truncated.
    continued = extension.sum() >= max(6, 0.10 * mask.sum())
    if not continued:
        plausible = mask
    if core.sum() >= 0.82 * plausible.sum():
        return plausible, core
    inside = distance(plausible)
    reinforced = np.zeros_like(mask)
    if continued:
        # An extension has to explain the full chromatic displacement.
        # A plausible lightness slope by itself can be a fold or a glint.
        reinforced = strong & plausible & (inside > 1.1) & (off < min(2.8, 1.25 * noise + 0.1 * length))
        stable = ok & (amt > 0.36) & (amt < 1.12) & (off < min(1.5, 1.8 * noise))
        reinforced |= plausible & stable & ~grow(donor_zone, 2)
    # Relatively dark troughs can be pigment. Keep every outline that
    # continues outside the observed stain, even a one-pixel connection.
    if shift[0] < -10 and norm(shift[1:]) > 6:
        from .colour_patch import _barrier

        lines = _barrier(frame, plausible, spill=True, separate_pigment=True)
        strong_ink = (amt > 0.65) & (amt < 1.25) & (off < min(4.0, 0.13 * length))
        reinforced |= plausible & frame.ink & ~lines & strong_ink & (frame.lab[..., 0] > 22)
    return plausible, core | reinforced
