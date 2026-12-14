"""Independently inspect colour files and protection masks written by character.py."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import colourspace as cs
from character_kit.observe import digest, read


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_mask(folder, name, shape):
    with Image.open(folder / name) as im:
        m = np.asarray(im.convert("L")) > 0
    require(m.shape == shape, "Wrong mask size")
    return m


def verify(source, folder):
    folder = Path(folder)
    report = read(folder / "report.json")
    require(digest(source) == report["input_sha256"], "Wrong original")
    mode = report["colour"]["source"]
    # Explicit untagged transfer declarations are stored by current versions.
    space = report["colour"].get("declared", "auto") if mode == "explicit" else "auto"
    base = cs.load(source, space)
    a = base.rgba
    visible = a[:, :, 3] != 0
    limit = np.iinfo(a.dtype).max

    def check(name, stamp=None):
        actual = folder / name
        if stamp:
            require(digest(actual) == stamp, "Changed file " + name)
        image = cs.load(actual, require_profile=True)
        require(image.metadata["source"] == "png_srgb", "Missing sRGB tag")
        data = image.rgba
        require(
            image.has_alpha == base.has_alpha and data.shape == a.shape and data.dtype == a.dtype,
            "Format or size changed",
        )
        require(np.array_equal(data[:, :, 3], a[:, :, 3]), "Changed alpha")
        require(np.array_equal(data[~visible], a[~visible]), "Changed invisible pixels")
        return data

    b = check("calibrated.png", report["calibrated_sha256"])
    highest = 0.0
    total = 0.0
    count = 0
    for y in range(0, len(a), 128):
        sl = slice(y, y + 128)
        view = a[sl, :, 3] >= limit * 0.05
        if not view.any():
            continue
        before, after = [cs.lab(cs.decode(x[sl][view, :3]))[:, 0] for x in (a, b)]
        diff = abs(after - before)
        highest = max(highest, float(diff.max()))
        total += float(diff.sum(dtype=np.float64))
        count += len(diff)
    require(highest <= (0.3 if a.dtype == np.uint8 else 0.002), "Unexpected lightness change")
    result = {
        "source_sha256": digest(source),
        "width": a.shape[1],
        "height": a.shape[0],
        "alpha_changes": 0,
        "hidden_changes": 0,
        "mean_delta_L": total / max(1, count),
        "max_delta_L": highest,
        "evaluated": count,
        "strict": {},
    }
    if not report.get("palettes"):
        return result
    require(digest(folder / "protected.png") == report["protected_sha256"], "Changed protection mask")
    locked = read_mask(folder, "protected.png", visible.shape)
    require(int(locked.sum()) == report["edge_and_feature_pixels"], "Wrong protection count")
    smoothed = check("smoothed.png", report.get("smoothed_sha256"))
    require(np.array_equal(smoothed[locked], b[locked]), "Smoothing altered a protected feature")
    if "regions_sha256" in report:
        require(digest(folder / "regions.png") == report["regions_sha256"], "Changed surface map")
    if report.get("visible_detail_pixels"):
        require(
            digest(folder / "visible-details.png") == report["visible_details_sha256"],
            "Changed visible layer mask",
        )
        layers = read_mask(folder, "visible-details.png", visible.shape)
        require(int(layers.sum()) == report["visible_detail_pixels"], "Wrong visible layer count")
        locked |= layers
    result["detail_pixels"] = int(locked.sum())
    result["detail_changes"] = {}
    palette_file = folder / "palettes.json"
    if not palette_file.is_file():
        batch = read(folder.parent / "batch.json")
        require(
            any(
                item["folder"] == folder.name and item["source_sha256"] == report["input_sha256"]
                for item in batch["items"]
            ),
            "Not a member of the palette batch",
        )
        palette_file = folder.parent / "palettes.json"
    key = read(palette_file)
    require(key["reference_sha256"] == report["reference_sha256"], "Wrong palette reference")
    for k, m in report["palettes"].items():
        require(key["palettes"][k] == m["palette"], "Palette changed")
        require(len(m["palette"]) == len(m["counts"]) <= int(k), "Wrong palette size")
        require(m["file"] == f"cel-{int(k)}.png", "Wrong palette entry")
        x = check(m["file"], m["sha256"])
        rgb = x[visible, :3].astype(np.uint32)
        require(np.all(rgb % (limit // 255) == 0), "Strict asset has non-palette colours")
        rgb //= limit // 255
        packed = (rgb[:, 0] << 16) + (rgb[:, 1] << 8) + rgb[:, 2]
        keys, values = np.unique(packed, return_counts=True)
        histogram = {f"#{int(v):06X}": int(n) for v, n in zip(keys, values, strict=True)}
        expected = {s: n for s, n in zip(m["palette"], m["counts"], strict=True) if n}
        require(histogram == expected and len(histogram) == m["used"] <= int(k), "Palette frequency mismatch")
        result["strict"][k] = len(keys)
        if m.get("detail_file"):
            require(m["detail_file"] == f"cel-{int(k)}-detail.png", "Wrong detail entry")
            panel = check(m["detail_file"], m["detail_sha256"])
            changes = int(np.count_nonzero(np.any(panel[locked] != b[locked], axis=1)))
            require(not changes, "Altered a protected feature")
            result["detail_changes"][k] = changes
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    a = parser.parse_args()
    try:
        print(json.dumps(verify(a.source, a.folder), ensure_ascii=False, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise SystemExit(str(error)) from error
