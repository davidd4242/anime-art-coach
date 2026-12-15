"""Optional scale-disagreement map. Never override a native label or authorize an edit."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from studio_grid import Grid

from . import colourspace as cs
from . import inspection
from . import reading_paint as paint
from .observe import digest, read, save, write

STATES = (
    "outside",
    "same",
    "base_shadow_flip",
    "mark_only_at_native",
    "mark_only_at_half",
    "line_highlight_flip",
    "unresolved_change",
    "coverage_loss",
)
COLOURS = np.uint8(
    [
        [238, 243, 246],
        [211, 220, 225],
        [100, 116, 189],
        [32, 125, 112],
        [204, 78, 26],
        [168, 35, 96],
        [145, 139, 159],
        [41, 66, 88],
    ]
)


def _project(axis, source, target):
    return ((2 * axis + 1) * target) // (2 * source)


def compare(native, small):
    """Evaluate pixel centres, without dilating an isolated mark to improve agreement."""
    if native.ndim != 2 or small.ndim != 2 or not native.size or not small.size:
        raise ValueError("Expected two nonempty role maps")
    h, w = native.shape
    sh, sw = small.shape
    if h <= sh or w <= sw:
        raise ValueError("Expected the reduced map second")
    if native.max() >= len(paint.TONES) or small.max() >= len(paint.TONES):
        raise ValueError("Unexpected paint role")
    xs = _project(np.arange(w), w, sw)
    ys = _project(np.arange(h), h, sh)
    states = np.zeros((h, w), "u1")
    pairs = np.zeros((len(paint.TONES), len(paint.TONES)), np.int64)
    for y in range(0, h, 160):
        sl = np.s_[y : y + 160]
        original = native[sl]
        thumb = small[np.ix_(ys[sl], xs)]
        keep = original != paint.OUT
        lost = keep & (thumb == paint.OUT)
        direct = keep & ~lost & (original != thumb)
        a = (original == paint.LINE) | (original == paint.HIGHLIGHT)
        b = (thumb == paint.LINE) | (thumb == paint.HIGHLIGHT)
        out = states[sl]
        out[keep] = 1
        out[direct] = 6
        out[direct & ~a & ~b & (original < paint.TRANSITION) & (thumb < paint.TRANSITION)] = 2
        out[direct & a & ~b] = 3
        out[direct & ~a & b] = 4
        out[direct & a & b] = 5
        out[lost] = 7
        codes = original[keep] * len(paint.TONES) + thumb[keep]
        pairs += np.bincount(codes, minlength=pairs.size).reshape(pairs.shape)
    return states, pairs


def audit(source, atlas, output, models, *, points=()):
    source, atlas, output = map(Path, (source, atlas, output))
    if output.exists():
        raise FileExistsError("Use a new scale audit directory")
    stamp = digest(atlas / "inspection.json")
    receipt = inspection.verify(source, atlas)
    report = read(atlas / "inspection.json")
    if "paint_analysis" not in report:
        raise ValueError("Read the original with the current paint model first")
    w, h = receipt["size"]
    grid = Grid(w, h)
    for x, y in points:
        grid.locate(x, y)
    image = cs.reduced(cs.load(source).rgba, round(max(w, h) / 2))
    sh, sw = image.shape[:2]
    Grid(sw, sh)
    with Image.open(atlas / "paint.png") as im:
        native = np.asarray(im)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".scale-") as temp:
        temp = Path(temp)
        src, dst = temp / "reduced.png", temp / "reading"
        cs.save_srgb(src, image)
        inspection.run(src, dst, models)
        inspection.verify(src, dst)
        second = read(dst / "inspection.json")
        if (
            report["model_sha256"] != second["model_sha256"]
            or report["paint_analysis"]["method"] != second["paint_analysis"]["method"]
        ):
            raise ValueError("Cannot compare different weights or paint methods")
        with Image.open(dst / "paint.png") as im:
            small = np.asarray(im)
        states, pairs = compare(native, small)
        out = temp / "audit"
        out.mkdir()
        save(out / "half_roles.png", small)
        save(out / "stability.png", states)
        save(out / "preview.png", COLOURS[states])
        queries = []
        for x, y in points:
            u, v = _project(x, w, sw), _project(y, h, sh)
            queries.append(
                {
                    "xy": [x, y],
                    "grid": grid.locate(x, y),
                    "native": paint.TONES[native[y, x]],
                    "half_xy": [u, v],
                    "half": paint.TONES[small[v, u]],
                    "comparison": STATES[states[y, x]],
                }
            )
        counts = dict(zip(STATES, np.bincount(states.ravel(), minlength=len(STATES)).tolist(), strict=True))
        summary = {
            "source_sha256": receipt["source_sha256"],
            "inventory_sha256": stamp,
            "reduced_source_sha256": digest(src),
            "size": [w, h],
            "half_size": [sw, sh],
            "method": report["paint_analysis"]["method"],
            "read_only": True,
            "authorizes_edit": False,
            "states": list(STATES),
            "counts": counts,
            "role_names": list(paint.TONES),
            "pairs_native_to_half": pairs.tolist(),
            "points": queries,
            "limit": "Scale sensitivity only. Agreement is not accuracy; disagreements are not an edit mask.",
            "files": {p.name: digest(p) for p in sorted(out.iterdir())},
        }
        write(out / "audit.json", summary)
        if (
            digest(source) != receipt["source_sha256"]
            or digest(atlas / "inspection.json") != stamp
            or digest(atlas / "paint.png") != report["files"]["paint.png"]
        ):
            raise ValueError("Inputs changed during scale audit")
        if output.exists():
            raise FileExistsError("Destination appeared during scale audit")
        out.rename(output)
    return summary
