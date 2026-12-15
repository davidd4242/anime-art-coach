"""Audit exposure to existing misses after inference. No source pixels or new probes.

The crop can contain a mistake by accident. Report that separately from a
question actually addressing the same old surface(s) in its local window.
Never send a reference grid to the question selector or the vision reader.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import score_inspection
from character_kit import semantic_split, visible_parts
from character_kit.observe import digest, read, write
from character_kit.reading_review import plane


def _inside(rect, points):
    l, t, r, b = rect
    return all(l <= x < r and t <= y < b for x, y in points)


def exposure(points, ids, cards):
    """Return a mutually exclusive reach category. Even a match is only an upper bound."""
    category = "outside_crop"
    for row in cards:
        if not _inside(row["crop"], points):
            continue
        if category == "outside_crop":
            category = "crop_only"
        if not _inside(semantic_split._window(row["crop"], row["anchors"]), points):
            continue
        if (len(ids) == 1 and ids[0] in row["owners"]) or sorted(ids) == sorted(row["owners"]):
            return "same_surface_in_window"
        category = "other_surface_in_window"
    return category


def audit(previous, current, deck, questions):
    parent = read(previous / "scene.json")
    child = read(current / "scene.json")
    spec = read(deck / "cards.json")
    meta = child["semantics"]
    if (
        meta["mode"] != "automatic"
        or spec["mode"] != "automatic"
        or meta["deck_sha256"] != digest(deck / "cards.json")
        or meta["previous_sha256"] != digest(previous / "scene.json")
        or spec["previous_sha256"] != meta["previous_sha256"]
        or any(
            x["source_sha256"] != questions["sha256"] or x["size"] != questions["size"]
            for x in (parent, child, spec)
        )
    ):
        raise ValueError("Require paired automatic scenes, cards and original questions")
    for path, manifest, files in (
        (previous, parent, ("owner.png", "material.png", "relations.json", "protect.png")),
        (current, child, ("semantic_cases.png", "semantics.json")),
    ):
        if any(manifest["files"][f] != digest(path / f) for f in files):
            raise ValueError("A scored artifact was changed")
    old = plane(previous / "owner.png")
    family = plane(previous / "material.png")
    veto = plane(previous / "protect.png")
    changed = plane(current / "semantic_cases.png")
    rows = read(previous / "relations.json")["contacts"]
    results = read(current / "semantics.json")
    if results["meta"] != meta:
        raise ValueError("Mismatched answers")
    scale = np.asarray(parent["size"]) / questions["grid"]
    counts = {k: Counter() for k in ("material", "order")}

    def record(kind, coords, correct, state):
        points = np.floor((np.array(coords).reshape(-1, 2) + 0.5) * scale).astype(int)
        keys = [int(old[y, x]) for x, y in points]
        tally = counts[kind]
        tally["total"] += 1
        if any(changed[y, x] for x, y in points):
            tally["changed_at_sample"] += 1
        if not correct:
            tally["previous_misses"] += 1
            reach = exposure(points, keys, spec["questions"])
            tally[reach] += 1
            tally["cause_" + state] += 1
            if kind == "material" and any(veto[y, x] for x, y in points):
                tally["previously_protected"] += 1
                if reach == "same_surface_in_window":
                    tally["matched_but_protected"] += 1

    checks = questions["checks"]
    score_inspection._validate(questions["grid"], checks)
    for name in visible_parts.FAMILIES[1:-1]:
        for xy in checks.get(name, []):
            x, y = np.floor((np.asarray(xy) + 0.5) * scale).astype(int)
            assignment = visible_parts.FAMILIES[family[y, x]]
            record(
                "material",
                xy,
                assignment == name,
                "unassigned" if assignment in ("unknown", "outside") else "wrong_class",
            )
    for pair in checks.get("order", []):
        state = score_inspection._which_order(old, family, rows, pair, scale, old.shape[0])
        record("order", pair[2:], state in ("depth_or_contour", "attachment"), state)
    votes = [entry["decision"] for entry in results["cases"]]
    counts["visual"] = {
        "questions": len(votes),
        "same_with_distinct_classes": sum(d["front"] == "same" and d["A"] != d["B"] for d in votes),
        "reassigned": len(results["changes"]),
        "orders": sum(r["order"] == "resolved" for r in results["cases"]),
        "tentative": sum(d["confidence"] == "tentative" for d in votes),
    }
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("previous", "current", "deck", "questions", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new evidence report path")
    write(args.output, audit(args.previous, args.current, args.deck, read(args.questions)))
