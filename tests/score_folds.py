"""Score immutable visual candidates before consulting separate mechanical suggestions."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from character_kit import fold_evidence, inspection
from character_kit.observe import digest, read, write
from score_inspection import _segment_query


def evaluate(rows, scale, legacy, extra, fallback=()):
    segments = [(np.array([q["start"], q["end"]]) + 0.5) / scale - 0.5 for q in rows]
    hints = [(np.array([q["start"], q["end"]]) + 0.5) / scale - 0.5 for q in fallback]

    def look(line, reach):
        raw = _segment_query(line, segments, reach)
        if raw["state"] != "absent":
            return dict(raw, basis="visual")
        hint = _segment_query(line, hints, reach)
        if hint["state"] != "absent":
            return dict(hint, basis="weak_corroborated")
        return dict(raw, basis="none")

    results = {"old": [], "added": [], "controls": []}
    for group, items, reach in (("old", legacy, 16.0), ("added", extra["folds"], 12.0)):
        for line in items:
            results[group].append(look(line, reach))
    for x, y, kind in extra["controls"]:
        sample = look([x - 0.05, y, x + 0.05, y], 6.0)
        results["controls"].append(
            {
                "kind": kind,
                "basis": sample["basis"],
                "state": "clear" if sample["state"] == "absent" else "triggered",
                "gap": sample.get("gap"),
            }
        )
    return {
        "segments": len(rows),
        "suggestions": len(fallback),
        "items": results,
        "counts": {name: dict(Counter(r["state"] for r in samples)) for name, samples in results.items()},
    }


def compare(geometry, report, original, extra):
    if (
        original["sha256"] != report["source_sha256"]
        or extra["sha256"] != report["source_sha256"]
        or original["size"] != report["size"]
        or original["grid"] != extra["grid"]
    ):
        raise ValueError("Fold checks are not bound to this source and grid")
    if original["grid"][1] != 1000:
        raise ValueError("The angular study uses 1000-high reference coordinates")
    points = [
        np.array(extra["folds"]).reshape(-1, 2),
        np.array([p[:2] for p in extra["controls"]]).reshape(-1, 2),
        np.array(original["checks"]["fold"]).reshape(-1, 2),
    ]
    if any(not np.isfinite(p).all() or (p < 0).any() or (p >= original["grid"]).any() for p in points):
        raise ValueError("Fold probes outside the evaluation grid")
    scale = np.asarray(original["size"]) / original["grid"]

    def score(rows, hints=()):
        return evaluate(rows, scale, original["checks"]["fold"], extra, hints)

    primary = report["base"] + report["visual"]
    output = {
        "original": score(geometry["folds"]),
        "screened": score(report["base"]),
        "primary": score(primary),
        "with_suggestions": {},
    }
    for name, run in report["trials"].items():
        proposals = [report["weak"][row["visual_id"] - 1] for row in run["suggestions"]]
        output["with_suggestions"][name] = score(primary, proposals)
    return output


def score(source, atlas, folder, probes, extra):
    inspection.verify(source, atlas)
    fold_evidence.verify(source, atlas, folder)
    report = read(folder / "folds.json")
    data = compare(read(atlas / "structure.json"), report, read(probes), read(extra))
    return {
        "source_sha256": digest(source),
        "folds_sha256": digest(folder / "folds.json"),
        "old_sha256": digest(probes),
        "extra_sha256": digest(extra),
        "results": data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "atlas", "folder", "probes", "extra", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new score file")
    data = score(args.source, args.atlas, args.folder, args.probes, args.extra)
    write(args.output, data)
    print({k: v["counts"] for k, v in data["results"]["with_suggestions"].items()})
