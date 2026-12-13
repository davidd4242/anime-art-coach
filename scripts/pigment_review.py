"""Require support from the whole material before approving local pigment replacement."""

from __future__ import annotations

import cv2
import hair_material
import numpy as np
import stroke_context as marks
from paint_planes import HAIR
from studio_grid import slices


def neighborhood(lab, ink, ids, depth, study, box, mask, part):
    x, y, r, b = box
    reach = max(9, round(min(ids.shape) * 0.027))
    left = max(0, x - reach)
    top = max(0, y - reach)
    sl = np.s_[top : b + reach, left : r + reach]
    select = np.zeros_like(ids[sl], bool)
    select[y - top : b - top, x - left : r - left] = mask
    d = cv2.distanceTransform(np.uint8(~select), cv2.DIST_L2, 5)
    area = ids[sl] == part
    near = (d > 0) & (d <= reach * 0.5)
    halo = (d > 2) & (d <= reach) & area & (ink[sl] < 0.12)
    q = lab[sl]
    now = np.median(q[select], 0)
    common = area & near
    error = np.linalg.norm(q - now, axis=2)
    support = float(np.mean(error[common] < 5.0)) if common.any() else 0.0
    mid = np.median(q[halo], 0) if halo.any() else now
    # A second short stroke next to the target can sit on a different lock,
    # but look for it only on this part and within the local depth interval.
    z = np.median(depth[sl][select])
    similar = (np.linalg.norm(q[:, :, 1:] - now[1:], axis=2) < 7) & (
        q[:, :, 0] > max(now[0] - 2.0, mid[0] + 3.0)
    )
    peer = similar & halo & (np.abs(depth[sl] - z) < 0.04)
    strength = float((study.light[sl][select] > 90).mean())
    values = {
        "support": round(support, 4),
        "surround_L": round(float(mid[0]), 3),
        "rise_L": round(float(now[0] - mid[0]), 3),
        "adjacent_light": int(peer.sum()),
        "same_part_fraction": round(float(area[near].mean()), 4) if near.any() else 0.0,
        "shadow_fraction": round(float((study.shade[sl][select] >= 128).mean()), 4),
        "glint_fraction": round(strength, 4),
        "contour_fraction": round(float((ink[sl][near] > 0.1).mean()), 4) if near.any() else 0.0,
        "edge_fraction": round(float((study.edge[sl][select] >= 128).mean()), 4),
    }
    return values, now


def decide(action, record, fields, now):
    nominal = record.get("reference_lab")
    diff = now - np.float32(nominal) if nominal is not None else np.zeros(3)
    gap = float(np.linalg.norm(diff[1:]))
    chroma = float(np.linalg.norm(now[1:]))
    if action in ("hair_patch", "pale_stain"):
        if record.get("tint_peer"):
            return "review", "parallel_lock_tints"
        # A coloured strip running along the lock in partial shade can
        # be an intentional inlay. Strength alone is not evidence for a
        # break: require an actual discontinuity, or opposed pale banks.
        shaded = fields["shadow_fraction"]
        if fields.get("follows_lock") and shaded >= 0.35 and gap < 14 and abs(fields["rise_L"]) < 6:
            return "review", "aligned_shade"
        if (
            action == "pale_stain"
            and shaded > 0.50
            and fields["rise_L"] < -8
            and record.get("opposed_white", 1) < 0.20
        ):
            return "review", "unconfirmed_shadow_edge"
    if action == "taper_dye":
        return "repair", "dye_supported_on_both_sides"
    if action == "pale_stain":
        return "repair", "lock_relative_chroma"
    if action == "cross_residue":
        return "repair", "foreground_continuation"
    if action == "inner_lock":
        return "repair", "occluded_inset_" + record["mode"]
    if action == "foreign_pigment":
        if record.get("detector") == "lock_wash":
            if record.get("repeated"):
                return "keep", "matching_lock_accents"
            if record["review_only"] or fields["glint_fraction"] > 0.15 or fields["edge_fraction"] > 0.15:
                return "review", "uncertain_lock_colour"
            return "repair", "opposed_lock_samples"
        if record.get("review_only"):
            return "review", "unconfirmed_local_colour"
        if record.get("detector") == "two_rings":
            if fields["glint_fraction"] > 0.15 or fields["edge_fraction"] > 0.15:
                return "review", "possible_light_or_rim"
            return "repair", "two_ring_agreement"
        return "repair", "isolated_foreign_pigment"
    if action == "gradient":
        return "repair", "continuous_dye_cut"
    if action == "skin":
        return "repair", "opt_in_tint"
    if action == "transition":
        return "repair", "opt_in_transition"
    if action == "shadow_gap":
        return "repair", "light_between_two_shadows"
    if action == "shadow_tint":
        if fields.get("repeated_warmth"):
            return "keep", "recurring_warm_rim"
        return "repair", "local_chroma_spike"
    if action == "hair_line":
        return "repair", "isolated_dyed_streak"
    if action == "hair_underlay":
        return "repair", "occlusion_residue"
    if action == "hair_split":
        return "repair", "fork_colour_gap"
    if action == "hair_patch":
        return "repair", "warm_island"
    if action == "spot":
        # A donor from farther along the same lock may be in a different
        # lighting zone. If the apparent spot agrees with most of its
        # immediate surface, the distant sample cannot justify painting it.
        if fields["support"] > 0.50 and abs(fields["rise_L"]) < 3.0:
            return "keep", "local_ground"
        # Darkening dominated by value near a crossing is consistent with
        # contact shade. A chromatic discontinuity needs separate evidence.
        if (
            record.get("contact")
            and fields["rise_L"] < -3
            and gap < 8
            and (fields["support"] > 0.12 or fields["shadow_fraction"] > 0.40)
        ):
            return "review", "contact_shadow"
        if (
            diff[0] > 2.2
            and gap < max(7.0, 0.8 * diff[0])
            and (
                fields["glint_fraction"] > 0.10 or (fields["adjacent_light"] >= 5 and fields["rise_L"] > 2.5)
            )
        ):
            return "keep", "light_family"
        if diff[0] > 2.2 and fields["rise_L"] > 2.0 and fields["adjacent_light"] >= 8:
            return "review", "adjacent_light"
        if record.get("contact") and (fields["rise_L"] > 2 or fields["same_part_fraction"] < 0.7):
            return "review", "occluding_edge"
        if (
            (fields["shadow_fraction"] > 0.6 or (record.get("contact") and fields["shadow_fraction"] > 0.4))
            and gap < 6.0
            and fields["support"] > 0.045
        ):
            return "review", "contact_shadow"
        return "repair", "isolated_spot"
    if action == "spill":
        if fields["glint_fraction"] > 0.28 or (now[1] < -3 and fields["rise_L"] > 0):
            return "keep", "tinted_reflection"
        if fields["shadow_fraction"] > 0.55 and fields["support"] > 0.12 and gap < 13:
            return "keep", "continuous_shade"
        if (
            record.get("material") in HAIR
            and fields["same_part_fraction"] < 0.71
            and fields["contour_fraction"] > 0.048
            and chroma < 15.0
            and not record.get("fringe")
        ):
            return "review", "part_boundary"
        if fields["support"] > 0.16 and gap < 8.0:
            return "review", "recurring_colour"
        return "repair", "pigment_transfer"
    raise ValueError("Unrecognized pigment action")


def classify(lab, ids, ink, depth, study, action, box, mask, part, meta, reference=None):
    vals, now = neighborhood(lab, ink, ids, depth, study, box, mask, part)
    if "tint_peer" in meta:
        vals["tint_peer"] = meta["tint_peer"]
    if action in ("hair_patch", "pale_stain") and len(meta.get("flow_axis", ())) >= 2:
        y, x = np.where(mask)
        if len(x) >= 8:
            xy = np.column_stack((x + box[0], y + box[1]))
            variance, axes = np.linalg.eigh(np.cov(xy.T))
            tangent = axes[:, -1]
            span = np.ptp(np.einsum("ij,j->i", xy, tangent))
            track = np.asarray(meta["flow_axis"], float)
            k = int(np.argmin(np.linalg.norm(track - xy.mean(0), axis=1)))
            v = track[min(k + 1, len(track) - 1)] - track[max(0, k - 1)]
            alignment = float(abs(v @ tangent) / max(1.0e-8, np.linalg.norm(v)))
            vals.update(
                tangent_agreement=round(alignment, 4),
                follows_lock=bool(
                    span >= 0.035 * min(ids.shape) and variance[1] >= 36 * variance[0] and alignment > 0.94
                ),
            )
    if action == "shadow_tint" and reference is not None:
        scope = slices(box)
        inside = (study.edge[scope] >= 96) & mask
        if inside.sum() >= max(8, 0.20 * mask.sum()):
            peak = float(np.percentile(lab[scope][inside, 1], 95))
            vals.update(
                rim_a95=round(peak, 3), reference_a95=reference, repeated_warmth=bool(peak <= reference + 3.5)
            )
    decision, reason = decide(action, meta, vals, now)
    return {
        "action": action,
        "box": list(box),
        "part_id": int(part),
        "pixels": int(mask.sum()),
        "status": decision,
        "reason": reason,
        "evidence": vals,
    }


def typical_rim(lab, ids, parts, study):
    """Get independent reference accents from exposed arms and neck."""
    values = []
    for p in parts:
        if p["part"] not in ("arm", "neck"):
            continue
        sl = slices(p["box"])
        m = (ids[sl] == p["id"]) & (study.edge[sl] >= 96)
        if m.sum() < max(32, min(ids.shape) ** 2 * 0.000015):
            continue
        values.append(np.percentile(lab[sl][m, 1], 95))
    return round(float(np.median(values)), 3) if len(values) >= 2 else None


def assess(jobs, study, lab, ids, ink, depth, roles, parts):
    """Decide on complete proposals. The unmodified pixels are the only evidence."""
    state = np.zeros_like(ids, np.uint8)
    # Keep the backing plate, pattern, shadow and light independent. Even
    # when a detector proposed a smaller subset of a real mark, the
    # complete observed mark is protected in all later painting modes.
    blocked = study.strokes != 0 if study.strokes is not None else np.zeros_like(ids, bool)
    approved = []
    records = []
    reference = typical_rim(lab, ids, parts, study)
    for action, box, item, address in jobs:
        sl = slices(box)
        active = item.mask() & (ids[sl] == item.part_id)
        if not active.any():
            continue
        meta = item.data if action == "gradient" else item.info
        rec = classify(lab, ids, ink, depth, study, action, box, active, item.part_id, meta, reference)
        rec["grid"] = address
        if study.strokes is not None:
            overlap = study.strokes[sl][active]
            count = int(np.count_nonzero(overlap))
            rec["evidence"]["stroke_pixels"] = count
            if count:
                if (overlap & marks.ACCENT).any():
                    rec.update(status="keep", reason="recurring_dye")
                elif (overlap & marks.DOT).any():
                    rec.update(status="keep", reason="repeated_pattern")
                elif count >= 0.15 * len(overlap) or action == "hair_line":
                    rec.update(status="keep", reason="light_over_shadow")
        if "preflight_id" in meta:
            rec["preflight_id"] = meta["preflight_id"]
        if rec["reason"] == "light_family":
            study.light[sl][active] = np.maximum(study.light[sl][active], 192)
        if np.any(active & (roles[sl] == hair_material.GROUP)):
            rec.update(status="keep", reason="grouped_reflection")
        state[sl][active] = {"repair": 1, "keep": 2, "review": 3}[rec["status"]]
        if rec["status"] == "repair":
            approved.append(item.job())
        else:
            blocked[sl] |= active
        records.append(rec)
    # When diagnostics overlap, a veto wins irrespective of their ordering.
    state[blocked & (state == 1)] = 3
    return approved, blocked, state, records
