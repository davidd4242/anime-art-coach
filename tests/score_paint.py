"""Score fixed native paint samples. Labels are read only by this evaluator."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import colourspace, inspection, reading_paint
from character_kit.observe import digest, read, write

CLASSES = reading_paint.TONES[1:5]


def validate(source, probes):
    if probes["schema"] != "paint-points-1" or probes["sha256"] != digest(source):
        raise ValueError("Paint probes do not belong to this source")
    data = colourspace.load(source).rgba
    h, w = data.shape[:2]
    if probes["size"] != [w, h] or not probes["probes"]:
        raise ValueError("Invalid probe canvas")
    locations = set()
    names = set()
    for row in probes["probes"]:
        x, y = row["xy"]
        if type(x) is not int or type(y) is not int or not (0 <= x < w and 0 <= y < h):
            raise ValueError("Probe outside original")
        if (x, y) in locations or row["key"] in names:
            raise ValueError("Duplicate probe")
        locations.add((x, y))
        names.add(row["key"])
        if row["role"] not in CLASSES or row["split"] not in ("calibration", "check"):
            raise ValueError("Unexpected class or split")
        rgb = data[y, x, :3]
        if rgb.dtype == np.uint16:
            rgb = np.uint8((rgb.astype(np.uint32) + 128) // 257)
        if not data[y, x, 3] or row["alpha"] != data[y, x, 3] or "#" + bytes(rgb).hex() != row["rgb"].lower():
            raise ValueError("Probe is not on the declared visible colour")


def summary(items):
    labels = reading_paint.TONES
    counts = Counter((p["role"], p["prediction"]) for p in items)
    classes = {}
    for label in CLASSES:
        tp = counts[label, label]
        fp = sum(counts[c, label] for c in CLASSES if c != label)
        fn = sum(counts[label, c] for c in labels if c != label)
        classes[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "n": tp + fn,
            "precision": round(tp / (tp + fp), 5) if tp + fp else None,
            "recall": round(tp / (tp + fn), 5) if tp + fn else None,
            "f1": round(2 * tp / (2 * tp + fp + fn), 5) if tp + fn else None,
            "predicted": {c: counts[label, c] for c in labels if counts[label, c]},
        }
    return {
        "hits": sum(r["tp"] for r in classes.values()),
        "n": len(items),
        "classes": classes,
        "review": sum(bool(p["flags"]) for p in items),
        "unresolved": sum(p["prediction"] not in CLASSES for p in items),
    }


def measure(folder, probes):
    """Score the centre sample only, including any abstentions as misses."""
    record = read(folder / "inspection.json")
    w, h = record["size"]
    sw, sh = probes["size"]
    points = []
    used = set()
    for p in probes["probes"]:
        x, y = p["xy"]
        xy = ((2 * x + 1) * w // (2 * sw), (2 * y + 1) * h // (2 * sh))
        points.append(xy)
        used.add(xy)

    def samples(key):
        with Image.open(folder / (key + ".png")) as f:
            return [int(f.getpixel(xy)) for xy in points]

    roles = samples("paint")
    flags = samples("review")
    explanations = [None] * len(points)
    if "paint_analysis" in record:
        reasons = record["paint_analysis"]["codes"]
        explanations = [reasons[i] for i in samples("paint_evidence")]
    items = []
    for row, xy, code, reason, flag in zip(probes["probes"], points, roles, explanations, flags, strict=True):
        predicted = reading_paint.TONES[code]
        items.append(
            dict(
                row,
                measured_at=list(xy),
                prediction=predicted,
                reason=reason,
                flags=flag,
                hit=predicted == row["role"],
            )
        )
    splits = {name: summary([t for t in items if t["split"] == name]) for name in ("calibration", "check")}
    return {
        "size": [w, h],
        "source_sha256": record["source_sha256"],
        "inventory_sha256": digest(folder / "inspection.json"),
        "collisions": len(items) - len(used),
        "overall": summary(items),
        "splits": splits,
        "items": items,
    }


def score(source, folder, path, previous=None):
    inspection.verify(source, folder)
    probes = read(path)
    validate(source, probes)
    data = measure(folder, probes)
    data["probes_sha256"] = digest(path)
    if previous:
        inspection.verify(source, previous)
        old = measure(previous, probes)
        data["previous"] = old
        changes = Counter()
        for a, b in zip(old["items"], data["items"], strict=True):
            changes[
                ("both" if b["hit"] else "lost") if a["hit"] else ("gained" if b["hit"] else "neither")
            ] += 1
        data["changes"] = dict(changes)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "folder", "probes", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result file")
    result = score(args.source, args.folder, args.probes, args.previous)
    write(args.output, result)
    print(result["overall"])
