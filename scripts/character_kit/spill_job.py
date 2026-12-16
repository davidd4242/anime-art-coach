"""Whole-illustration spill pass. Every proposal reads the same immutable pixels."""

from __future__ import annotations

import re

import numpy as np
import svg_repair

from . import colour_jobs as jobs
from . import (
    colour_review,
    colour_ruling,
    colour_trials,
    host_trial,
    observe,
    spill_batch,
)


def _assess(rgba, stamp, review_dir):
    if review_dir is not None:
        return colour_ruling.verified(rgba, stamp, review_dir)
    items = []
    for row in colour_review.find(rgba):
        key = jobs._record(row, stamp)["id"]
        kind, state, why = colour_review.decide(row)
        items.append((row, {"id": key, "kind": kind, "state": state, "reason": why}))
    return items


def _layer(svg, key, box):
    """Namespace all gradient and clip ids before embedding several patches."""
    body = svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
    body = re.sub(r'(\bid="|url\(#|\bhref="#)', lambda m: m.group(1) + f"p{key}-", body)
    return f'<g id="spill-{key}" transform="translate({box[0]} {box[1]})">{body}</g>'


def compose(rgba, items, *, locked=None, candidates=None):
    """Do not combine permission masks until each independent patch is checked."""
    ids = [entry["id"] for _, entry in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Ambiguous source candidate ids")
    ready = {entry["id"] for _, entry in items if entry["kind"] == "bleed" and entry["state"] == "ready"}
    if candidates is not None:
        selected = set(candidates)
        if not selected or len(selected) != len(candidates) or not selected <= ready:
            raise ValueError("Select unique, ready spill IDs from this source")
        ready = selected
    records = {}
    edits = []
    layers = {}
    for row, entry in items:
        if entry["kind"] != "bleed":
            continue
        key = entry["id"]
        rec = records[key] = {
            "id": key,
            "box": row["box"],
            "donor": row["donor_xy"],
            "receiver": row["receiver_xy"],
            "evidence": row.get("evidence", {}).get("ownership"),
            "reason": entry["reason"],
            "status": entry["state"],
        }
        if key not in ready:
            if rec["status"] == "ready":
                rec["status"] = "not_selected"
            continue
        mask = jobs._native(rgba.shape[:2], row, "mask")
        core = jobs._native(rgba.shape[:2], row, "core")
        if locked is not None and not np.any(core & ~locked):
            rec["status"] = "locked"
            continue
        if row["source"] == "reciprocal_seam":
            try:
                result, info, vector = host_trial.repair(
                    rgba, core, row["receiver_xy"], row["donor_xy"], locked=locked
                )
            except ValueError as error:
                rec.update(status="abstained", reason=str(error))
                continue
        else:
            result, info, vector = colour_trials.restore(
                rgba,
                mask,
                "bleed",
                donor_xy=row["donor_xy"],
                receiver_xy=row["receiver_xy"],
                linked=True,
                core=core,
                protected=locked,
            )
        rec["trial"] = info
        if not info["changed"]:
            rec["status"] = "abstained"
            continue
        box = info["box"]
        x, y, r, b = box
        sl = np.s_[y:b, x:r]
        if vector is None or np.any((rgba != result).any(2) & ~core):
            raise ValueError("Missing SVG or out-of-scope spill edit")
        edits.append((key, box, result[sl].copy(), core[sl].copy()))
        layers[key] = vector
    merged, stats = spill_batch.combine(rgba, edits, locked=locked)
    allow = np.zeros(rgba.shape[:2], bool)
    overlay = []
    for key, box, _, permitted in edits:
        if key in stats["conflicts"]:
            records[key]["status"] = "conflict"
            del layers[key]
            continue
        records[key]["status"] = "repaired"
        x, y, r, b = box
        allow[y:b, x:r] |= permitted
        overlay.append(_layer(layers[key], key, box))
    if locked is not None:
        allow &= ~locked
    changed = (merged != rgba).any(2)
    if np.any(changed & ~allow) or not np.array_equal(merged[..., 3], rgba[..., 3]):
        raise ValueError("The merged result crossed a locked boundary")
    report = dict(**stats, spills=list(records.values()), outside_pixels=0, alpha_changes=0, locked_pixels=0)
    return merged, allow, report, layers, svg_repair.document(allow.shape, "".join(overlay))


def fix(source, output, *, review_dir=None, candidates=None, edit_lock=None):
    image, stamp = jobs._load(source)
    rgba = image.rgba
    lock = jobs._mask(edit_lock, rgba.shape[:2], locked=True) if edit_lock is not None else None
    items = _assess(rgba, stamp, review_dir)
    result, allowed, report, vectors, overlay = compose(rgba, items, locked=lock, candidates=candidates)
    with jobs._fresh(output) as root:
        changed = (result != rgba).any(2)
        image.save(root / "result.png", result)
        jobs._binary(root / "permission.png", allowed)
        jobs._binary(root / "changed.png", changed)
        if lock is not None:
            jobs._binary(root / "lock.png", lock)
        if vectors:
            (root / "overlay.svg").write_text(overlay, encoding="utf-8")
            (root / "patches").mkdir()
            for key, svg in vectors.items():
                (root / "patches" / (key + ".svg")).write_text(svg, encoding="utf-8")
        report.update(
            source_sha256=stamp,
            result_sha256=observe.digest(root / "result.png"),
            mode="review" if review_dir is not None else "offline",
        )
        observe.write(root / "spills.json", report)
    return {
        "applied": len(vectors),
        "changed": report["changed"],
        "conflicts": len(report["conflicts"]),
        "deferred": sum(x["status"] in ("abstained", "review") for x in report["spills"]),
        "output": str(output),
    }
