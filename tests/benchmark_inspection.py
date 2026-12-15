"""Repeat a frozen reading on reduced copies; never count them as new artworks."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_colour import reduced
from character_kit import colourspace, inspection
from character_kit.observe import digest, read, write
from score_inspection import score


def agreement(reference, smaller):
    """Point-wise agreement is distinct from matching the expected labels."""
    result = {}
    for key, field in [("material", "prediction"), ("paint", "centre"), ("eyes", "state")]:
        same = both = count = regressed = improved = 0
        for a, b in zip(reference["items"], smaller["items"], strict=True):
            if (a["group"], a["probe"], a["expected"]) != (b["group"], b["probe"], b["expected"]):
                raise ValueError("Misaligned evaluation points")
            if a["group"] != key:
                continue
            count += 1
            same += a[field] == b[field]
            both += a["hit"] and b["hit"]
            regressed += a["hit"] and not b["hit"]
            improved += not a["hit"] and b["hit"]
        result[key] = {
            "same_label": same,
            "both_correct": both,
            "lost": regressed,
            "gained": improved,
            "n": count,
        }
    return result


def benchmark(source, original, probes, models, sizes, *, fold_probes=None, paint_probes=None):
    native = score(source, original, probes)
    baseline = read(original / "inspection.json")
    rgba = colourspace.load(source).rgba
    longest = max(rgba.shape[:2])
    lengths = [round(longest / 2) if n == "half" else int(n) for n in sizes]
    if not lengths or min(lengths) < 24 or max(lengths) >= longest or len(set(lengths)) != len(lengths):
        raise ValueError("Use distinct, smaller long edges of at least 24 pixels")
    result = {
        "source_sha256": native["source_sha256"],
        "probes_sha256": native["probes_sha256"],
        "original_size": baseline["size"],
        "native": native["summary"],
        "native_inventory_sha256": native["inspection_sha256"],
        "scales": [],
    }
    if fold_probes is not None:
        from score_folds import compare

        extra = read(fold_probes)
        if "mechanics" not in baseline or extra["sha256"] != baseline["source_sha256"]:
            raise ValueError("Fold probes require an inspected original with matching mechanics")
        result["fold_probes_sha256"] = digest(fold_probes)
    if paint_probes is not None:
        import score_paint

        native_points = read(paint_probes)
        score_paint.validate(source, native_points)
        result["paint_probes_sha256"] = digest(paint_probes)
        result["native_paint"] = score_paint.measure(original, native_points)
    for label, n in zip(sizes, lengths, strict=True):
        with TemporaryDirectory(prefix="inspection-size-") as temp:
            out = Path(temp)
            src, dst, bound = out / "input.png", out / "reading", out / "probes.json"
            small = reduced(rgba, n)
            colourspace.save_srgb(src, small)
            inspection.run(src, dst, models, mechanics=baseline.get("mechanics"))
            if read(dst / "inspection.json")["model_sha256"] != baseline["model_sha256"]:
                raise ValueError("Reduced images require the original model weights")
            # Keep every point and the original coordinate grid unchanged.
            item = read(probes)
            item.update(sha256=digest(src), size=list(small.shape[1::-1]))
            write(bound, item)
            report = score(src, dst, bound)
            result["scales"].append(
                {
                    "label": label,
                    "size": item["size"],
                    "score": report,
                    "agreement": agreement(native, report),
                }
            )
            if fold_probes is not None:
                study = read(dst / "mechanics/folds.json")
                comparison = compare(
                    read(dst / "structure.json"), study, item, dict(extra, sha256=item["sha256"])
                )
                result["scales"][-1]["folds"] = comparison
            if paint_probes is not None:
                result["scales"][-1]["native_paint"] = score_paint.measure(dst, native_points)
    if paint_probes is not None and digest(paint_probes) != result["paint_probes_sha256"]:
        raise ValueError("Paint probes changed during benchmark")
    if digest(source) != native["source_sha256"] or digest(probes) != native["probes_sha256"]:
        raise ValueError("Source or evaluation probes changed during benchmark")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "original", "probes", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models/studio")
    parser.add_argument("--sizes", nargs="+", default=["half", "400"])
    parser.add_argument("--fold-probes", type=Path)
    parser.add_argument("--paint-probes", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    record = benchmark(
        args.source,
        args.original,
        args.probes,
        args.models,
        args.sizes,
        fold_probes=args.fold_probes,
        paint_probes=args.paint_probes,
    )
    write(args.output, record)
    print([(a["size"], a["agreement"]["material"]) for a in record["scales"]])
