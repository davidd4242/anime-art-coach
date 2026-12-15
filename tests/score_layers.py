"""Compare committed annotations only after both immutable layer readings exist."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import score_inspection
from character_kit import layer_anatomy, reading_review, virtual_layers
from character_kit.observe import digest, read, write


def _state(r):
    return r.get("prediction") if r["group"] == "material" else r["state"]


def _paired(base, observed):
    """Unknown and ownership errors remain in the original denominator."""
    rows = []
    for a, b in zip(base["items"], observed["items"], strict=True):
        if any(a[k] != b[k] for k in ("group", "expected", "probe")):
            raise ValueError("Changed evaluation location")
        if a["group"] not in ("order", "material"):
            continue
        change = ("retained" if a["hit"] else "gain") if b["hit"] else ("loss" if a["hit"] else "unresolved")
        rows.append(
            {
                "kind": a["group"],
                "target": a["expected"],
                "grid": a["probe"],
                "before": _state(a),
                "after": _state(b),
                "old_hit": a["hit"],
                "hit": b["hit"],
                "change": change,
                "old_alerts": a.get("review"),
                "alerts": b.get("review"),
            }
        )
    return rows


def score(view, scene, questions):
    geometry = read(view.folder / "structure.json")
    landmarks = read(view.folder / "landmarks.json")
    base = score_inspection.evaluate(view.report, geometry, landmarks, view, questions)
    review = view["review"].astype("u2")
    # Keep weak indications separate from the primary priority mask.
    add = scene.flags & (
        layer_anatomy.CHANGED
        | layer_anatomy.POSITION
        | layer_anatomy.WEAR
        | layer_anatomy.DISPUTED
        | layer_anatomy.STRAND
    )
    review |= add.astype("u2") << 8
    if getattr(scene, "ownership", None) is not None:
        # Only structured alternatives count. A parser disagreement by
        # itself would flag large, otherwise unambiguous surfaces.
        review[scene.ownership.veto] |= 1 << 12
    if getattr(scene, "boundaries", None) is not None:
        from character_kit.boundary_fields import AMBIGUOUS

        # A soft fringe is conservatively blocked, but without a physical
        # reason it is not evidence that an ownership mistake was detected.
        review[(scene.boundaries.signals & (255 ^ AMBIGUOUS)) != 0] |= 1 << 14
    planes = {"material": scene.material, "part_id": scene.owners, "review": review, "paint": view["paint"]}
    updated = score_inspection.evaluate(
        view.report, dict(geometry, contacts=scene.rows), landmarks, planes, questions
    )
    items = _paired(base, updated)
    result = {"items": items, "changes": {}, "before": {}, "after": {}}
    for name in ("order", "material"):
        selections = [r for r in items if r["kind"] == name]
        result["before"][name] = base["summary"][name]
        result["after"][name] = updated["summary"][name]
        result["changes"][name] = dict(Counter(r["change"] for r in selections))
    for label, key, field in [("before", "old_hit", "old_alerts"), ("after", "hit", "alerts")]:
        rows = [r for r in items if r["kind"] == "material"]
        result[label]["self_check"] = {
            "wrong": sum(not r[key] for r in rows),
            "warned_wrong": sum(bool(r[field]) and not r[key] for r in rows),
            "correct": sum(bool(r[key]) for r in rows),
            "warned_correct": sum(bool(r[field]) and bool(r[key]) for r in rows),
        }
    return result


def run(source, inventory, scene, probes):
    view = reading_review.Reading(source, inventory)
    layers = virtual_layers.LayerMap(view, scene)
    result = score(view, layers, read(probes))
    result.update(source_sha256=view.source_hash, scene_sha256=layers.stamp, question_sha256=digest(probes))
    view.check()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "inspection", "scene", "questions", "output"):
        cli.add_argument(arg, type=Path)
    opts = cli.parse_args()
    if opts.output.exists():
        cli.error("Choose a new report name")
    data = run(opts.source, opts.inspection, opts.scene, opts.questions)
    write(opts.output, data)
    print(data["changes"])
