"""R24 offline acceptance. Only read sealed inputs and finished results, never invoke a repair."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import defect_matching
import repair_quality
import shadow_profile
from character_kit import colourspace

KINDS = defect_matching.KINDS
MIN_TARGETS = 20
MIN_CONTROLS = 10
MIN_WORKS = 3
LIMITS = {"recall": 80, "precision": 90, "directed": 90, "linked": 80, "control_alert": 10}


def _load(path):
    def strict(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError("Duplicate field in manifest")
        return values

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=strict)


def _index(items):
    if not isinstance(items, list) or any(
        not isinstance(i, dict) or not isinstance(i.get("id"), str) or not i["id"].strip() for i in items
    ):
        raise ValueError("Expected a list with non-empty ids")
    result = {i["id"]: i for i in items}
    if len(items) != len(result):
        raise ValueError("Repeated id")
    return result


def _path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Supply relative filenames")
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("File outside manifest folder")
    return path


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _image(path):
    with Image.open(path) as im:
        if im.format != "PNG" or im.mode not in ("RGB", "RGBA") or im.getexif().get(274, 1) != 1:
            raise ValueError("Use native, unoriented RGB or RGBA PNG")
    data = colourspace.load(path).rgba
    if data.dtype != np.uint8:
        raise ValueError("Use 8-bit sRGB copies for this evaluation")
    return data


def _mask(root, name, shape):
    with Image.open(_path(root, name)) as im:
        if (
            im.format != "PNG"
            or im.mode not in ("1", "L")
            or im.size != shape[::-1]
            or getattr(im, "n_frames", 1) != 1
            or im.getexif().get(274, 1) != 1
        ):
            raise ValueError("Expected a native-size single-channel PNG mask")
        values = np.asarray(im.convert("L"))
        if ((values != 0) & (values != 255)).any():
            raise ValueError("Mask values must be 0/255")
        return values != 0


def _objects(root, entries, shape):
    return {k: dict(d, mask=_mask(root, d["mask"], shape)) for k, d in _index(entries).items()}


def gates(counts, works):
    """Empty denominators cannot pass. Apply thresholds to exact integers."""
    x = Counter(counts)
    total = x["targets"]
    predicted = x["detected"] + x["extra"]
    controls = x["controls"]
    enough = total >= MIN_TARGETS and controls >= MIN_CONTROLS and works >= MIN_WORKS
    values = {}
    for what, n, d in (
        ("recall", x["detected"], total),
        ("precision", x["detected"], predicted),
        ("directed", x["directed"], total),
        ("linked", x["linked"], total),
        ("control_alert", x["control_alert"], controls),
    ):
        bound = LIMITS[what] * d
        hit = (100 * n <= bound) if what == "control_alert" else (100 * n >= bound)
        values[what] = {"n": n, "of": d, "rate": n / d if d else None, "passed": bool(d and hit)}
    passed = (
        enough and not x["unsafe"] and not x["missing_control"] and all(v["passed"] for v in values.values())
    )
    return {
        "targets": total,
        "detected": x["detected"],
        "missed": total - x["detected"],
        "extra": x["extra"],
        "controls": controls,
        "works": works,
        "enough": enough,
        "metrics": values,
        "unsafe": x["unsafe"],
        "missing_control": x["missing_control"],
        "passed": passed,
    }


def _evaluate(root, result, before, clean, t, protected, prediction=None):
    if result is None:
        return {"passed": False, "unsafe": False, "reason": "no_output"}
    after = _image(_path(root, result))
    # In the controlled test only genuinely contaminated pixels may be
    # retouched. Context and other defects are never part of the permission.
    mask = t["mask"]
    record = repair_quality.measure(before, after, clean, mask, mask, protected)
    if prediction is not None:
        record["outside_detection"] = int(np.count_nonzero((after != before).any(2) & ~prediction["mask"]))
    unsafe = any(
        record.get(k, 0) for k in ("outside_pixels", "protected_pixels", "alpha_pixels", "outside_detection")
    )
    record["unsafe"] = unsafe
    record["passed"] &= not unsafe
    if t["kind"] == "shadow":
        record["shadow"] = shadow_profile.compare(clean, after, mask, t["line"])
        record["passed"] &= record["shadow"]["passed"]
    return record


def _case(root, results, case, run, counts, works, seen, originals):
    original = _path(root, case["before"])
    reference = _path(root, case["clean"])
    if _sha(original) != case["input_sha256"] or _sha(reference) != case["clean_sha256"]:
        raise ValueError("Input or reference changed")
    if run is not None and run["input_sha256"] != case["input_sha256"]:
        raise ValueError("Output is for another input")
    submitted = run or {"predictions": []}
    before, clean = _image(original), _image(reference)
    if before.shape != clean.shape or not np.array_equal(before[..., 3], clean[..., 3]):
        raise ValueError("Contamination must preserve size and alpha")
    shape = before.shape[:2]
    identity_hash = hashlib.sha256(str(shape).encode())
    identity_hash.update(clean)
    clean_id = identity_hash.hexdigest()
    protected = _mask(root, case["protected"], shape)
    truth = _objects(root, case["targets"], shape)
    pred = _objects(results, submitted["predictions"], shape)
    for t in truth.values():
        if t["kind"] == "bleed":
            donor = _mask(root, t["donor_mask"], shape)
            if not donor.any() or (donor & (before[..., 3] == 0)).any():
                raise ValueError("A bleed case needs a visible donor")
            t["donor_mask"] = donor
            protected |= donor
    matches = defect_matching.match(list(truth.values()), list(pred.values()))
    linked = {m["truth"]: pred[m["prediction"]] for m in matches["matches"]}
    directed = submitted.get("directed", {})
    if not isinstance(directed, dict) or set(directed) - truth.keys():
        raise ValueError("Unexpected directed output")
    log = {"id": case["id"], "missing": run is None, **matches, "targets": []}
    for tag in matches["extra"]:
        p = pred[tag]
        counts[p["kind"]]["extra"] += 1
        if p.get("after") is not None:
            edited = _image(_path(results, p["after"]))
            if not np.array_equal(edited, before):
                counts[p["kind"]]["unsafe"] += 1
                log.setdefault("unmatched_writes", []).append(tag)
    if not truth:
        key = case["control"]
        if key not in KINDS or not np.array_equal(before, clean):
            raise ValueError("Controls must be unchanged references")
        identity = ("control", key, clean_id)
        if identity in seen:
            raise ValueError("Duplicate control")
        seen.add(identity)
        stats = counts[key]
        stats["controls"] += 1
        stats["control_alert"] += bool(pred)
        output = submitted.get("control_after")
        if output is None:
            stats["missing_control"] += 1
            log["control"] = "missing"
        elif not np.array_equal(_image(_path(results, output)), before):
            stats["unsafe"] += 1
            log["control"] = "modified"
        else:
            log["control"] = "unchanged"
        return log
    if "control" in case or "control_after" in submitted:
        raise ValueError("Separate defect cases from controls")
    work = case["work"]
    if not isinstance(work, str) or not work.strip():
        raise ValueError("Group sources by original work")
    if originals.setdefault(clean_id, work) != work:
        raise ValueError("One source cannot count as multiple works")
    union = np.zeros(shape, bool)
    damage = (before != clean).any(2)
    for t in truth.values():
        mask = t["mask"]
        if (union & mask).any() or (mask & (before[..., 3] == 0)).any():
            raise ValueError("Defects must be disjoint and visible")
        union |= mask
        if t["kind"] == "shadow":
            shadow_profile.compare(clean, clean, mask, t["line"], other=damage & ~mask)
    if not np.array_equal(union, damage) or (protected & union).any():
        raise ValueError("Masks must cover exactly the defects and exclude protected details")
    for key, t in truth.items():
        identity = (clean_id, hashlib.sha256(t["mask"]).hexdigest())
        if identity in seen:
            raise ValueError("Duplicate target on the same source")
        seen.add(identity)
        kind = t["kind"]
        works[kind].add(work)
        stats = counts[kind]
        stats["targets"] += 1
        match = linked.get(key)
        stats["detected"] += match is not None
        result = {"id": key, "kind": kind, "pixels": int(t["mask"].sum())}
        for mode, file in [
            ("directed", directed.get(key)),
            ("linked", match.get("after") if match else None),
        ]:
            measured = _evaluate(
                results, file, before, clean, t, protected, match if mode == "linked" else None
            )
            result[mode] = measured
            stats[mode] += measured["passed"]
            stats["unsafe"] += measured["unsafe"]
        log["targets"].append(result)
    return log


def score(reference, submitted):
    reference, submitted = Path(reference).resolve(strict=True), Path(submitted).resolve(strict=True)
    if reference.parent.is_relative_to(submitted.parent) or submitted.parent.is_relative_to(reference.parent):
        raise ValueError("Keep truth and submission in separate, non-nested directories")
    data = _load(reference)
    cases = _index(data["cases"])
    outputs = _index(_load(submitted)["cases"])
    if not cases or outputs.keys() - cases.keys():
        raise ValueError("Empty suite or unregistered cases")
    counts = {k: Counter() for k in KINDS}
    works = {k: set() for k in KINDS}
    seen, originals = set(), {}
    rows = [
        _case(reference.parent, submitted.parent, case, outputs.get(k), counts, works, seen, originals)
        for k, case in cases.items()
    ]
    groups = {k: gates(counts[k], len(works[k])) for k in KINDS}
    eligible = data["split"] == "holdout"
    if data["split"] not in ("development", "holdout"):
        raise ValueError("Specify development or holdout")
    return {
        "split": data["split"],
        "truth_sha256": _sha(reference),
        "results_sha256": _sha(submitted),
        "status": "controlled_evaluation_only",
        "requires_visual_review": True,
        "controlled_pass": eligible and all(g["passed"] for g in groups.values()),
        "limits_percent": LIMITS,
        "classes": groups,
        "cases": rows,
        "authorizes_edit": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "submitted", "report"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--require-pass", action="store_true", help="Exit 1 after writing a failing controlled report"
    )
    args = parser.parse_args()
    if args.report.resolve().is_relative_to(args.reference.resolve().parent):
        parser.error("Write the report outside the sealed truth directory")
    report = score(args.reference, args.submitted)
    with args.report.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"controlled_pass": report["controlled_pass"], "classes": report["classes"]}, indent=2))
    if args.require_pass and not report["controlled_pass"]:
        raise SystemExit(1)
