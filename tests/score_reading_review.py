"""Evaluate a completed, read-only inspection and its alerts. Never feed answers to the reader."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import score_folds
import score_inspection
import score_paint
from character_kit import reading_review
from character_kit.mark_intent import DECISIONS
from character_kit.observe import digest, read, write


def _ratio(a, b):
    return round(a / b, 6) if b else None


def summary(rows, field="priority"):
    """Use error as the positive class. Undefined rates are not perfect scores."""
    wrong = sum(not r["hit"] for r in rows)
    right = len(rows) - wrong
    caught = sum(bool(r[field]) and not r["hit"] for r in rows)
    extra = sum(bool(r[field]) and r["hit"] for r in rows)
    return {
        "n": len(rows),
        "correct": right,
        "wrong": wrong,
        "warned_wrong": caught,
        "missed_wrong": wrong - caught,
        "warned_correct": extra,
        "quiet_correct": right - extra,
        "recall": _ratio(caught, wrong),
        "false_positive_rate": _ratio(extra, right),
        "precision": _ratio(caught, caught + extra),
        "quiet_error_rate": _ratio(wrong - caught, len(rows) - caught - extra),
    }


def warnings(rows):
    return {name: summary(rows, name) for name in ("old_review", "scale", "any_cue", "priority")}


def contact_hints(view, geometry, evidence, grid):
    """Evaluate optional orders only on unresolved contacts; never replace an observed order."""
    hints = {r["id"]: r for r in evidence["structure"]["suggested_contacts"]}
    original = geometry["contacts"]
    extended = []
    for row in original:
        note = hints.get(row["id"])
        if note is not None:
            if row["front"] is not None or set(row["parts"]) != {note["front"], note["back"]}:
                raise ValueError("A review suggestion attempted to overwrite a resolved contact")
            row = dict(row, front=note["front"], back=note["back"], state="attachment")
        extended.append(row)
    scale = np.asarray(view.size) / grid["grid"]
    delta = Counter()
    for item in grid["checks"].get("order", []):
        pair = [
            score_inspection._which_order(
                view["part_id"], view["material"], records, item, scale, view.size[1]
            )
            for records in (original, extended)
        ]
        if pair[0] != pair[1]:
            if pair[0] != "unknown":
                raise ValueError("Resolved order changed during scoring")
            delta["matched" if pair[1] == "attachment" else "opposed"] += 1
    return {"suggestions": len(hints), "matched": delta["matched"], "opposed": delta["opposed"]}


def _sample(view, evidence, x, y, expected, actual, domain):
    field, bit = ("owner_alert", 1) if domain == "material" else ("paint_alert", 2)
    cue = int(evidence[field][y, x])
    if domain == "paint" and "contrast_alert" in evidence:
        cue |= int(evidence["contrast_alert"][y, x]) << 8
    return {
        "xy": [int(x), int(y)],
        "expected": expected,
        "observed": actual,
        "hit": expected == actual,
        "old_review": int(view["review"][y, x]),
        "scale": bool(cue & 2),
        "any_cue": cue,
        "priority": bool(evidence["priority"][y, x] & bit),
        "decision": DECISIONS[evidence["decision"][y, x]],
    }


def score(view, review, grid, native):
    """Score anatomy and contacts, native strokes and protected intent separately."""
    geometry = read(view.folder / "structure.json")
    landmarks = read(view.folder / "landmarks.json")
    score_paint.validate(view.source, native)
    legacy = score_inspection.evaluate(view.report, geometry, landmarks, view, grid)
    strict = score_paint.measure(view.folder, native)
    materials = []
    markers = []
    scale = np.asarray(view.size) / grid["grid"]
    for item in legacy["items"]:
        if item["group"] != "material":
            continue
        x, y = np.floor((np.asarray(item["probe"]) + 0.5) * scale).astype(int)
        materials.append(_sample(view, review, x, y, item["expected"], item["prediction"], "material"))
    for item in strict["items"]:
        x, y = item["measured_at"]
        markers.append(_sample(view, review, x, y, item["role"], item["prediction"], "paint"))
    folds = None
    if "mechanics" in view.report and "fold" in grid["checks"]:
        primary = read(view.folder / "mechanics/primary.json")
        if grid["grid"][1] != 1000:
            raise ValueError("Fold probes use the 1000-high grid")
        # No mechanical suggestions or secondary lines enter the score.
        result = score_folds.evaluate(
            primary["base"] + primary["visual"], scale, grid["checks"]["fold"], {"folds": [], "controls": []}
        )
        counts = result["counts"]["old"]
        folds = {"n": sum(counts.values()), "hit": counts.get("hit", 0), "states": counts}
    return {
        "source_sha256": view.source_hash,
        "inspection_sha256": view.stamp,
        "grid": legacy["summary"],
        "supplemental_order": contact_hints(view, geometry, review, grid),
        "visual_folds": folds,
        "exact": strict["overall"],
        "parts": legacy["material"],
        "material_warnings": warnings(materials),
        "paint_warnings": warnings(markers),
        "ordinary_mark_decisions": dict(Counter(r["decision"] for r in markers)),
        "correct_role_and_preserved": sum(r["decision"] == "preserve" and r["hit"] for r in markers),
        "material_items": materials,
        "paint_items": markers,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inspection", "review", "grid", "native", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh report file")
    view = reading_review.Reading(args.source, args.inspection)
    evidence = reading_review.load_review(view, args.review)
    report = score(view, evidence, read(args.grid), read(args.native))
    report["review_sha256"] = digest(args.review / "review.json")
    report["grid_sha256"] = digest(args.grid)
    report["native_sha256"] = digest(args.native)
    view.check()
    write(args.output, report)
    print({k: report[k]["priority"] for k in ("paint_warnings", "material_warnings")})
