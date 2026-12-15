"""Score a completed scene against immutable questions, after the model has exited."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import score_boundaries
from character_kit import reading_review, scene_pass, virtual_layers
from character_kit.observe import digest, read, write


def compare(view, before, after, questions):
    if not after.world:
        raise ValueError("The candidate must be a completed whole-image reading")
    safety = scene_pass.validate(before, after)
    report = score_boundaries.report(view, before, after, questions)
    data = after.world.data
    scale = np.asarray(view.size) / questions["grid"]
    work = np.array(data["meta"]["work_size"]) / view.size
    grouped = defaultdict(list)
    for candidate in data["claims"]:
        grouped[candidate["source"]].append(candidate)
    stats = Counter()
    for row in report["items"]:
        points = np.floor((np.array(row["grid"]).reshape(-1, 2) + 0.5) * scale).astype(int)
        row["xy"] = points.ravel().tolist()
        row["address"] = [view.grid.locate(int(x), int(y)) for x, y in points]
        row["on_prior_veto"] = [bool(before.veto[y, x]) for x, y in points]
        row["decisions"] = [int(after.world.mask[y, x]) for x, y in points]
        if row["kind"] == "order":
            if not row["old_hit"]:
                stats["order_miss_" + row["previous"]] += 1
            continue
        x, y = points[0]
        if row["old_hit"]:
            stats["changed_previously_correct"] += int(row["previous"] != row["current"])
            continue
        stats["material_misses"] += 1
        stats["previously_blocked"] += int(before.veto[y, x])
        stats["gains_on_blocked"] += int(before.veto[y, x] and row["hit"])
        origin = int(before.owners[y, x])
        px, py = np.floor((points[0] + 0.5) * work).astype(int)
        offers = []
        for claim in grouped[origin]:
            l, t, r, b = claim["work_box"]
            if l <= px < r and t <= py < b:
                offers.append(claim["id"])
        row["potential_claims"] = offers
        # A rectangle is only a potential match. Only an actual pixel
        # reassignment counts as an intervention.
        stats["matching_boxes"] += int(bool(offers))
        stats["actual_reassignments"] += int(after.world.mask[y, x] != 0)
    report.update(
        coverage=dict(stats),
        safety=safety,
        previous_sha256=before.stamp,
        current_sha256=after.stamp,
        activity=data["meta"],
    )
    return report


def run(source, inspection, previous, current, questions):
    view = reading_review.Reading(source, inspection)
    before = virtual_layers.LayerMap(view, previous)
    after = virtual_layers.LayerMap(view, current)
    result = compare(view, before, after, read(questions))
    result["questions_sha256"] = digest(questions)
    view.check()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "inspection", "previous", "current", "questions", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a new score sheet path")
    write(args.output, run(args.source, args.inspection, args.previous, args.current, args.questions))
