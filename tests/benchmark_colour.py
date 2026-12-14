"""Measure cast recovery against an untouched illustration. Write metrics only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import calibration, colour_key, paint_reading
from character_kit import colourspace as cs
from character_kit.observe import digest, write
from character_kit.surfaces import ID

SEED = 873401
CASES = {
    "baseline": {
        "warm": (1, 2.5, 4.25),
        "cool": (1, -1.75, -3.5),
        "dull": (0.58, 0, 0),
        "rich": (1.30, 0, 0),
    },
    "cross": {"green": (1, -3, 2), "magenta": (1, 3, -2.5)},
}


def reduced(rgba, side):
    """Area reduction of premultiplied linear RGB. Hidden colours have no weight."""
    h, w = rgba.shape[:2]
    if not side or side >= max(w, h):
        return rgba
    size = tuple(max(1, round(x * side / max(w, h))) for x in (w, h))
    alpha = cs.unit(rgba[:, :, 3])
    coverage = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    result = np.zeros(coverage.shape + (4,), rgba.dtype)
    peak = np.iinfo(rgba.dtype).max
    for j in range(3):
        channel = cv2.resize(cs.decode(rgba[:, :, j]) * alpha, size, interpolation=cv2.INTER_AREA)
        value = np.clip(channel / np.maximum(coverage, 1e-8), 0, 1)
        result[:, :, j] = np.rint(cs.encode(value) * peak)
    result[:, :, 3] = np.rint(coverage.clip(0, 1) * peak)
    return result


def perturb(clean, gain, da, db):
    output = clean.copy()
    peak = np.iinfo(clean.dtype).max
    for y in range(0, len(clean), 160):
        part = output[y : y + 160]
        valid = part[:, :, 3] > 0
        lab = cs.lab(cs.decode(part[valid, :3]))
        lab[:, 1:] *= gain
        lab[:, 1:] += [da, db]
        part[valid, :3] = np.rint(peak * cs.encode(cs.gamut(lab)[0]))
    return output


def score(clean, tinted, restored, reference_ids):
    peak = np.iinfo(clean.dtype).max
    valid = np.flatnonzero(clean[:, :, 3] >= peak * (225 / 255))
    if not len(valid):
        raise ValueError("No opaque samples for evaluation")
    selection = np.random.default_rng(SEED).choice(len(valid), min(130000, len(valid)), replace=False)
    index = valid[selection]
    ref, src, dst = [cs.lab(cs.decode(x.reshape(-1, 4)[index, :3])) for x in (clean, tinted, restored)]
    before = deltaE_ciede2000(ref, src)
    after = deltaE_ciede2000(ref, dst)
    labels = reference_ids.ravel()[index]
    skin = np.isin(labels, [ID[k] for k in ("arm", "face", "leg", "leg_left", "leg_right")])
    hair = np.isin(labels, [ID["front_hair"], ID["back_hair"]])
    red = tinted.reshape(-1, 4)[index, 0]
    high = red >= peak * (250 / 255)
    groups = {
        "all": np.ones(len(index), bool),
        "hair": hair,
        "skin_r250": skin & high,
        "skin_other": skin & ~high,
        "other_r250": ~skin & high,
        "other": ~skin & ~high,
        "bright_clipped_skin": skin & (red == peak) & (src[:, 0] >= 80),
    }
    rows = {}
    for key, sel in groups.items():
        if not sel.any():
            continue
        a, b = before[sel], after[sel]
        rows[key] = {
            "n": len(a),
            "before": a.mean(),
            "after": b.mean(),
            "p95_before": np.percentile(a, 95),
            "p95_after": np.percentile(b, 95),
            "worse": np.count_nonzero(b > a + 0.1),
            "improved": np.count_nonzero(b < a - 0.1),
        }
    return rows


def measure(source, models, suite, side=0, lock_hue=False):
    stamp = digest(source)
    clean = reduced(cs.load(source).rgba, side)
    cases = {}

    def locate(data):
        # Re-run segmentation on every variant. Reference coordinates are
        # used only by the evaluator, never to correct the perturbed input.
        with TemporaryDirectory() as d:
            image = Path(d) / "input.png"
            study = Path(d) / "study"
            cs.save_srgb(image, data)
            paint_reading.analyze(image, study, models)
            return colour_key.region_map(image, data, study)

    ref_ids = locate(clean)
    profile = colour_key.profiles(clean, ref_ids)
    for name, change in {"neutral": (1, 0, 0), **CASES[suite]}.items():
        raw = clean if name == "neutral" else perturb(clean, *change)
        labels = ref_ids if name == "neutral" else locate(raw)
        fixed, doc = calibration.automatic(raw, labels, profile, lock_hue=lock_hue)
        if (
            doc["alpha_changes"]
            or doc["excluded_changes"]
            or doc["max_abs_delta_L"] > (0.3 if raw.dtype == np.uint8 else 0.002)
        ):
            raise ValueError("Alpha, excluded pixels or lightness changed beyond tolerance")
        if name == "neutral" and not np.array_equal(fixed, clean):
            raise ValueError("Changed the clean control")
        cases[name] = {
            "gain_da_db": change,
            "common_drift": doc["common_drift"],
            "common_selected": doc["common_selected"],
            "max_delta_L": doc["max_abs_delta_L"],
            "regions": score(clean, raw, fixed, ref_ids),
        }
    if digest(source) != stamp:
        raise ValueError("Source changed during the benchmark")
    return {
        "source_sha256": stamp,
        "size": clean.shape[1::-1],
        "seed": SEED,
        "lock_hue": lock_hue,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parents[1] / "models/studio")
    parser.add_argument("--suite", choices=CASES, default="baseline")
    parser.add_argument("--long-side", type=int, default=0)
    parser.add_argument("--lock-hue", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.long_side < 0:
        parser.error("Use a new output directory and a non-negative long side")
    record = measure(args.source, args.models, args.suite, args.long_side, args.lock_hue)
    args.output.mkdir(parents=True)
    write(args.output / "recovery.json", record)
    for label, entry in record["cases"].items():
        r = entry["regions"]["all"]
        print(f"{label}: {r['before']:.3f} -> {r['after']:.3f}  worse {r['worse']}/{r['n']}")
