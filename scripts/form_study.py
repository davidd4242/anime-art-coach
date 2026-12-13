"""Source analysis and conservative stroke proposals for the optional form study."""

from __future__ import annotations

import json

import fold_study
import form_color
import form_pose
import hair_surface
import lock_flow
import numpy as np
import pigment_edge
from PIL import Image, ImageDraw
from shadow_color import swatches


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _propose(folds, locks, pins, grid, digest, rgb, ids):
    """Offer small strokes only; reject unsupported anatomy and crowded paths."""
    proposed = {"schema": "paint-form-1", "source_sha256": digest, "pins": {}, "strokes": []}
    spacing = min(grid.width, grid.height) * 0.018
    centers = []

    def append(label, points, kind, width, side, pin):
        middle = np.mean(points, axis=0)
        if any(np.linalg.norm(middle - other) < spacing * 2 for other in centers):
            return
        width = max(2, round(width))
        name = f"T{len(centers) + 1:02d}"
        proposed["strokes"].append(
            {
                "id": label,
                "pin": name,
                "points": points,
                "width": width,
                "part": kind,
                "amount": 0.42,
                "side": side,
                "mode": "turn",
            }
        )
        proposed["pins"][name] = {k: v for k, v in pin.items() if k not in ("part_id", "origin")}
        centers.append(middle)

    for row in folds:
        if (
            row["kind"] not in ("pull", "compression", "drape")
            or row["agreement"] < 0.57
            or row["length_px"] < 1.8 * spacing
            or row["agreement_banks"] < 0.85
            or not 6 < abs(row["signed_bank_gap"]) < 42
        ):
            continue
        anchor = pins[row["support"]]
        if "towards" not in anchor or (anchor["origin"] == "silhouette" and row["axis_angle_deg"] > 32):
            continue
        pin = {**anchor, "reach": anchor.get("reach", 0.16 * max(grid.width, grid.height))}
        if anchor["origin"] == "pose":
            pin["joint"] = row["support"]
        side = 1 if row["signed_bank_gap"] > 0 else -1
        append(
            f"F{row['id']}",
            [row["start"], row["end"]],
            row["part"],
            min(spacing * 0.55, row["length_px"] * 0.14),
            side,
            pin,
        )
        if len(centers) >= 6:
            break
    # Hair candidates must have a darker bank inside the same lock. Bias the
    # shadow towards this bank without redrawing an entire extracted centreline.
    count = len(centers)
    for row in sorted(locks, key=lambda v: -v["pixels"]):
        path = np.array(row["axis"])
        if row["part"] in ("braid", "possible_hair") or len(path) < 7:
            continue
        length = np.linalg.norm(path[-1] - path[0])
        width = row["median_width"]
        if width < spacing * 0.42 or length < max(2.7 * width, 2.6 * spacing):
            continue
        if length < 0.83 * np.linalg.norm(np.diff(path, axis=0), axis=1).sum():
            continue
        normal = form_color._normals(path)
        a, b = [path + delta * 0.29 * width * normal for delta in (-1, 1)]
        valid = (form_color._sample(ids, a) == row["id"]) & (form_color._sample(ids, b) == row["id"])
        if valid.mean() < 0.72:
            continue
        gap = (
            np.sum((form_color._sample(rgb, a) - form_color._sample(rgb, b)) * [0.299, 0.587, 0.114], axis=1)
            * 255
        )
        side = 1 if np.median(gap[valid]) > 0 else -1
        if np.mean((gap[valid] * side > 3) & (gap[valid] * side < 45)) < 0.67:
            continue
        curve = np.rint(path + side * 0.18 * width * normal).astype(int)
        if (curve < 0).any() or (curve >= [grid.width, grid.height]).any():
            continue
        curve = curve[np.linspace(0, len(curve) - 1, min(12, len(curve))).astype(int)]
        if np.any(np.all(np.diff(curve, axis=0) == 0, axis=1)):
            continue
        append(
            f"H{row['id']}",
            curve.tolist(),
            row["part"],
            min(0.20 * width, 0.50 * spacing),
            side,
            {"at": row["axis"][0], "towards": row["axis"][-1], "role": "root", "reach": float(width * 1.6)},
        )
        if len(centers) - count >= 5:
            break
    return proposed


def study(
    directory,
    guide,
    digest,
    pose_path,
    grid,
    plate,
    rgb,
    support,
    ids,
    names,
    depth,
    ink,
    blocked,
    automatic,
    reviewed,
    illustration_pose=None,
    fringe=None,
    illumination=(0, -1),
    material=None,
    boundary_rgb=None,
):
    folder = directory / "form"
    folder.mkdir()
    pose = illustration_pose or form_pose.body(plate, pose_path, support, grid, ids, names)
    pins = fold_study.anchors(pose["joints"], guide)
    for pin in pins.values():
        joint = pose["joints"].get(pin.get("joint"))
        if joint is not None:
            pin["joint_status"] = joint["status"]
            pin["projected_distance_px"] = round(
                float(np.linalg.norm(np.subtract(joint["xy"], pin["at"]))), 1
            )
    if illustration_pose is None:
        working, kinds, inferred = lock_flow.advisory_parts(support, pose, ids, names, depth, reviewed)
        support_mask = reviewed
    else:
        working, kinds, inferred = ids, names, np.zeros_like(reviewed)
        support_mask = np.isin(ids, [k for k, v in names.items() if v == "sleeve"])
    Image.fromarray(inferred).save(folder / "possible_hair.png")
    folds = fold_study.folds(rgb, working, kinds, depth, ink, pins, grid, support_mask)
    if illustration_pose:
        from paint_automation import cloth_supports

        cloth_supports(folds, pins, ids, pose, grid)
    locks, records = lock_flow.trace_locks(
        rgb, working, kinds, grid, profiles=illustration_pose is not None, boundary_rgb=boundary_rgb
    )
    surface = None
    if illustration_pose:
        if fringe is not None:
            pigment_edge.bind(fringe, locks, records, working, rgb, ink)
        lock_flow.complete_sections(locks, records, working, ink, depth)
        weave = lock_flow.crossing_guard(rgb, locks, records)
        surface = hair_surface.boundaries(locks, records, depth, ink, grid)
        relations, dividers = surface
        save(folder / "order.json", relations)
        Image.fromarray(dividers).save(folder / "dividers.png")
        hair_surface.preview(plate, locks, relations).save(folder / "order.png")
        blocked |= weave | dividers
        Image.fromarray(weave).save(folder / "crossings.png")
    palette = swatches(rgb, ids, names, depth, ink, blocked)
    proposal = _propose(folds, records, pins, grid, digest, rgb, locks)
    if illustration_pose:
        from paint_automation import suggest

        proposal = suggest(
            proposal,
            folds,
            records,
            pins,
            grid,
            rgb,
            ids,
            names,
            locks,
            depth,
            ink,
            blocked,
            pose,
            illumination,
            material=material,
        )
    save(folder / "pose.json", pose)
    save(folder / "folds.json", {"anchors": pins, "edges": folds})
    save(folder / "locks.json", records)
    save(folder / "swatches.json", palette)
    save(folder / "proposal.json", proposal)
    if guide["strokes"]:
        save(folder / "plan.json", guide)
    form_pose.pose_preview(plate, pose).save(folder / "pose.png")
    fold_study.preview(plate, folds, pins).save(folder / "folds.png")
    lock_flow.preview(plate, locks, records).save(folder / "locks.png")
    Image.fromarray(locks).save(folder / "lock_id.png")
    if automatic:
        guide = proposal
        pins = fold_study.anchors(pose["joints"], guide)
        fold_study.attach(pins, ids, names)
    tasks = form_color.jobs(guide, pins, grid)
    report = {
        "pose_model": pose["sha256"],
        "body_views": pose["view_count"],
        "usable_joints": sum(t["status"] == "projected" for t in pose["joints"].values()),
        "fold_edges": len(folds),
        "fold_classes": {k: sum(r["kind"] == k for r in folds) for k in fold_study.STYLES},
        "lock_segments": len(records),
        "lock_pixels": int(np.count_nonzero(locks)),
        "possible_hair_px": int(inferred.sum()),
        "advisory_segments": sum(r["part"] == "possible_hair" for r in records),
        "automatic_proposals": len(proposal["strokes"]),
        "applied_plan": "automatic" if automatic else "guided" if tasks else "analysis",
    }
    if illustration_pose:
        report["crossing_tracks"] = [r["id"] for r in records if r.get("interlaced")]
    return tasks, locks, palette, report, inferred, records, surface


def finish(directory, records, plate, before, after, summary):
    folder = directory / "form"
    rgb = after[..., :3]
    draw_on = plate.copy()
    d = ImageDraw.Draw(draw_on, "RGBA")
    changed = np.zeros(before.shape[:2], np.uint8)
    colors = ("#7650b6", "#106d86", "#a72d5e", "#be5d16")
    for rec in records:
        if rec["action"] not in form_color.MODES or rec["status"] != "applied":
            continue
        k = form_color.MODES.index(rec["action"]) + 1
        l, t, r, b = rec["crop"]
        sl = np.s_[t:b, l:r]
        with Image.open(directory / rec["folder"] / "opacity.png") as im:
            active = (np.asarray(im) > 0) & np.any(before[sl] != rgb[sl], axis=2)
        if np.any(changed[sl][active]) or active.sum() != rec["changed_pixels"]:
            raise RuntimeError("Form paint does not match the replay mask")
        changed[sl][active] = k
        path = [tuple(a) for a in rec["matched_path"]]
        pen = max(2, round(min(plate.size) / 470))
        d.line(path, fill="white", width=pen + 3)
        d.line(path, fill=colors[k - 1], width=pen)
        dif = rgb[sl][active].astype(np.float32) - before[sl][active]
        lum = np.sum(dif * [0.299, 0.587, 0.114], axis=1)
        rec["median_luma_change"] = round(float(np.median(lum)), 3)
        rec["max_channel_change"] = int(np.abs(dif).max())
    Image.fromarray(changed).save(folder / "wash_id.png")
    draw_on.save(folder / "brushes.png")
    modes = (
        form_color.MODES
        if summary["pose_model"] != form_pose.MODEL_SHA256 or (changed == 4).any()
        else form_color.MODES[:3]
    )
    summary["paint_pixels"] = {mode: int((changed == i).sum()) for i, mode in enumerate(modes, 1)}
