"""Compare two frozen scenes against identical questions after inference.

Never imported from scripts/. A missing answer stays in the denominator.
Indirect answers cannot raise the direct contact score.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import score_layers
from character_kit import reading_review, virtual_layers
from character_kit.observe import digest, read, write


def pair(previous, current):
    result = []
    for old, new in zip(previous, current, strict=True):
        if any(old[k] != new[k] for k in ("kind", "grid", "target")):
            raise ValueError("Changed question or order")
        change = (
            ("retained" if old["hit"] else "gain") if new["hit"] else ("loss" if old["hit"] else "unresolved")
        )
        result.append(
            {k: new[k] for k in ("kind", "grid", "target")}
            | {
                "previous": old["after"],
                "current": new["after"],
                "old_hit": old["hit"],
                "hit": new["hit"],
                "change": change,
                "old_alert": bool(old["alerts"]),
                "alert": bool(new["alerts"]),
            }
        )
    return result


def report(view, original, updated, questions):
    if updated.boundaries is None or updated.boundaries.stamp != original.stamp:
        raise ValueError("Provide the actual parent of the reviewed scene")
    old = score_layers.score(view, original, questions)
    new = score_layers.score(view, updated, questions)
    rows = pair(old["items"], new["items"])
    scales = np.asarray(view.size) / np.asarray(questions["grid"])
    changes = {}
    for kind in ("material", "order"):
        changes[kind] = dict(Counter(r["change"] for r in rows if r["kind"] == kind))
    silent = Counter()
    indirect = Counter()
    notices = Counter()
    for r in rows:
        if r["kind"] == "material":
            x, y = np.floor((np.array(r["grid"]) + 0.5) * scales).astype(int)
            r["new_cues"] = updated.boundaries.point(x, y)
            if not r["old_hit"] and not r["old_alert"]:
                silent["total"] += 1
                silent["corrected" if r["hit"] else "newly_warned" if r["alert"] else "missed"] += 1
            if r["old_hit"] and r["hit"] and not r["old_alert"] and r["alert"]:
                notices["added_on_still_correct"] += 1
            continue
        if r["current"] != "unknown":
            continue
        x, y, u, v = np.floor((np.array(r["grid"]) + 0.5) * np.tile(scales, 2)).astype(int).tolist()
        hint = updated.pair(x, y, u, v)
        if hint["state"] != "indirect":
            continue
        r["indirect"] = {"front_point": hint["front_point"], "contacts": hint["contacts"], "via": hint["via"]}
        indirect["supported" if hint["front_point"] == 1 else "reversed"] += 1
    return {
        "previous": old["after"],
        "current": new["after"],
        "changes": changes,
        "previous_silent": dict(silent),
        "additional_reviews": dict(notices),
        "supplement_only": dict(indirect),
        "items": rows,
    }


def run(source, atlas, previous, current, questions):
    view = reading_review.Reading(source, atlas)
    before = virtual_layers.LayerMap(view, previous)
    after = virtual_layers.LayerMap(view, current)
    result = report(view, before, after, read(questions))
    result.update(
        previous_sha256=before.stamp, current_sha256=after.stamp, questions_sha256=digest(questions)
    )
    view.check()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ["source", "inspection", "previous", "current", "questions", "output"]:
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new report path")
    write(args.output, run(args.source, args.inspection, args.previous, args.current, args.questions))
