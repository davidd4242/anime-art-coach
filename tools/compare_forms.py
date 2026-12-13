"""Combine three matching Studio runs into a switchable OpenRaster document.

The shared base holds the unmodified source and the original SVG repairs. Only
the new form strokes and a sparse reset layer are duplicated for each style.
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from export_ora import encoded, raster
from PIL import Image

TITLES = {"cel": "硬边 · 色块", "wash": "柔边 · 笔刷", "hybrid": "混合 · 主稿"}
MODES = {"turn", "contact", "bounce", "highlight"}


def load(path):
    report = json.loads((path / "report.json").read_text(encoding="utf-8"))
    if not report.get("form"):
        raise ValueError("Use a Studio form pass")
    return report


def read_layer(source, layer):
    with Image.open(BytesIO(source.read(layer.attrib["src"]))) as im:
        return np.array(im.convert("RGBA"))


def check_stroke(source, layer, image, active):
    stroke = read_layer(source, layer)
    x, y = int(layer.get("x", 0)), int(layer.get("y", 0))
    h, w = stroke.shape[:2]
    if x < 0 or y < 0 or x + w > image.shape[1] or y + h > image.shape[0]:
        raise ValueError("Cropped paint layer outside the canvas")
    sl = np.s_[y : y + h, x : x + w]
    hit = stroke[..., 3] > 0
    if not np.isin(stroke[..., 3], [0, 255]).all() or (active[sl] & hit).any():
        raise ValueError("Unexpected layer opacity or overlap")
    image[sl][hit, :3] = stroke[hit, :3]
    active[sl] |= hit


def _ungroup(group):
    """Recover original patch order from the numbered image payloads."""
    if not any(node.tag == "stack" for node in group):
        return
    strokes = sorted(group.iter("layer"), key=lambda el: el.get("src"))
    for item in list(group):
        group.remove(item)
    for layer in strokes[:-1]:
        layer.set("composite-op", "svg:src-atop")
    group.extend(strokes)


def combine(paths, destination):
    entries = {}
    for path in paths:
        report = load(path)
        entries[report["params"]["shadow_style"]] = (path, report)
    if set(entries) != set(TITLES) or len(paths) != 3:
        raise ValueError("Provide one hybrid, cel and wash pass")
    primary, first = entries["hybrid"]
    size = tuple(first["size"])
    with ZipFile(primary / "result.ora") as source:
        root = ET.fromstring(source.read("stack.xml"))
        paint = next(g for g in root.find("stack") if g.get("visibility") == "visible")
        _ungroup(paint)
        base = read_layer(source, paint[-1])
        protected = raster(primary / "protected.png", size, "L") != 0
        payload = {k: source.read(k) for k in source.namelist() if k != "stack.xml"}
        for e in list(paint)[:-1]:
            paint.remove(e)
            payload.pop(e.get("src"))
    branches = {}
    union = np.zeros(base.shape[:2], bool)
    shared = None
    for name in ("hybrid", "cel", "wash"):
        path, report = entries[name]
        if (
            report["source_sha256"] != first["source_sha256"]
            or report["size"] != first["size"]
            or any(
                report["params"].get(key) != first["params"].get(key)
                for key in ("part_guide_sha256", "form_guide_sha256", "strength", "protection_sha256")
            )
        ):
            raise ValueError("Different source or guide")
        if not np.array_equal(protected, raster(path / "protected.png", size, "L") != 0):
            raise ValueError("Different protected area")
        result = raster(path / "result.png", size)
        working = base.copy()
        active = np.zeros_like(union)
        style = []
        with ZipFile(path / "result.ora") as package:
            doc = ET.fromstring(package.read("stack.xml"))
            group = next(g for g in doc.find("stack") if g.get("visibility") == "visible")
            applied = [r for r in report["patches"] if r["status"] == "applied"]
            _ungroup(group)
            if len(group) != len(applied) + 1 or not np.array_equal(base, read_layer(package, group[-1])):
                raise ValueError("Unexpected base or layer count")
            pairs = list(zip(group[:-1], applied))
            for k, (layer, rec) in enumerate(pairs):
                if rec["action"] in MODES:
                    continue
                check_stroke(package, layer, working, active)
                if name == "hybrid":
                    payload[layer.get("src")] = package.read(layer.get("src"))
                    paint.insert(len(paint) - 1, layer)
            if shared is None:
                shared = working.copy()
            elif not np.array_equal(working, shared):
                raise ValueError("Different underlying repairs")
            for k, (layer, rec) in enumerate(pairs):
                if rec["action"] not in MODES:
                    continue
                check_stroke(package, layer, working, active)
                number = f"data/{name}-{k:03d}.png"
                payload[number] = package.read(layer.get("src"))
                layer.set("src", number)
                layer.set("composite-op", "svg:src-over")
                style.append(layer)
        if not np.array_equal(result, working) or (protected & active).any():
            raise ValueError(f"Failed layer replay for {name}")
        union |= np.any(result != shared, axis=2)
        branches[name] = style
    if not union.any():
        raise ValueError("No form strokes to compare")
    yy, xx = np.nonzero(union)
    l, t, r, b = int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1
    sl = np.s_[t:b, l:r]
    reset = np.zeros((b - t, r - l, 4), np.uint8)
    reset[union[sl], :3] = shared[sl][union[sl], :3]
    reset[union[sl], 3] = 255
    for i, name in enumerate(TITLES):
        group = ET.Element(
            "stack",
            {
                "name": TITLES[name],
                "visibility": "visible" if name == "hybrid" else "hidden",
                "isolation": "isolate",
                "composite-op": "svg:src-atop",
            },
        )
        group.extend(branches[name])
        path = f"data/{name}-reset.png"
        payload[path] = encoded(Image.fromarray(reset))
        ET.SubElement(
            group,
            "layer",
            {
                "name": "底稿取样 · 保持开启",
                "src": path,
                "x": str(l),
                "y": str(t),
                "visibility": "visible",
                "opacity": "1.0",
                "composite-op": "svg:src-over",
            },
        )
        paint.insert(i, group)
    paint.set("name", "成图 · 上方三组选择一种")
    with ZipFile(destination, "x") as out:
        out.writestr("mimetype", payload.pop("mimetype"), compress_type=ZIP_STORED)
        out.writestr(
            "stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True), compress_type=ZIP_DEFLATED
        )
        for key, data in payload.items():
            out.writestr(key, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pass_dirs", type=Path, nargs=3)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        combine(args.pass_dirs, args.output)
        print(f"Verified three styles -> {args.output}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
