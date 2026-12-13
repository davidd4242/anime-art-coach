"""Convert vision observations into non-overlapping visible layers and separate hypotheses."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .observe import digest, read, rgba, save, write
from .pieces import bbox, poly


def order(nodes, links):
    """Return front first. A change in order needs two separate regions."""
    keys = [row["id"] for row in nodes]
    if not keys or len(keys) != len(set(keys)) or len(keys) >= 65534:
        raise ValueError("Use distinct layer identifiers")
    graph = {k: set() for k in keys}
    for edge in links:
        src = edge["front"]
        dst = edge["back"]
        if src not in graph or dst not in graph or src == dst:
            raise ValueError("Unknown or self-referencing layer")
        graph[dst].add(src)
    done = []
    while graph:
        ready = next((k for k in keys if k in graph and not graph[k]), None)
        if ready is None:
            raise ValueError("Cyclic occlusion: split the crossing into two visible spans")
        del graph[ready]
        done.append(ready)
        for remaining in graph.values():
            remaining.discard(ready)
    return done


def _image(tile):
    buf = BytesIO()
    Image.fromarray(tile).save(buf, format="PNG", compress_level=4)
    return buf.getvalue()


def _layer(group, art, x, y, name, path, visible=True):
    ET.SubElement(
        group,
        "layer",
        {
            "name": name,
            "src": path,
            "x": str(x),
            "y": str(y),
            "opacity": "1.0",
            "visibility": "visible" if visible else "hidden",
            "composite-op": "svg:src-over",
        },
    )
    return (path, _image(art))


def _trace(shape, points, width, visible, covered):
    p = np.asarray(points, float)
    if p.shape != (4, 2) or not np.isfinite(p).all() or np.any((p < 0) | (p >= shape[::-1])):
        raise ValueError("Supply four in-frame cubic control points")
    if not 0 < width <= min(shape) * 0.3:
        raise ValueError("Invalid hypothesis width")
    t = np.linspace(0, 1, 200)[:, None]
    line = (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t**3 * p[3]
    line = np.int32(np.rint(line))
    path = np.zeros(shape, np.uint8)
    cv2.polylines(path, [line], False, 1, max(1, round(width)))
    tests = []
    radius = max(3, int(width * 0.85))
    for x, y in line[[0, -1]]:
        tests.append(
            bool(visible[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1].any())
        )
    # The suggestion must be completely behind an observed foreground.
    return (path > 0) & covered, tests


def _select(raw, node, scale):
    shape = raw.shape[:2]
    m = np.zeros(shape, bool)
    for contour in node["polygons"]:
        xy = np.array(contour, float) * scale
        if len(xy) < 3 or not np.isfinite(xy).all() or np.any((xy < 0) | (xy > shape[::-1])):
            raise ValueError("Invalid layer polygon")
        m |= poly(shape, xy)
    if node.get("island"):
        _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(raw[:, :, 3] > 24))
        areas = np.bincount(cc[m], minlength=len(stats))
        areas[0] = 0
        if not areas.max():
            raise ValueError("Missing detached island")
        k = int(np.argmax(areas))
        if stats[k, 4] < m.sum() * 2:
            m = cv2.dilate(np.uint8(cc == k), np.ones((7, 7), np.uint8)) > 0
    return m & (raw[:, :, 3] > 0)


def separate(source, spec_file, out):
    spec = read(spec_file)
    if digest(source) != spec.get("source_sha256"):
        raise ValueError("Layer observations belong to another image")
    arr = np.asarray(rgba(source))
    h, w = arr.shape[:2]
    dims = np.array(spec["size"], float)
    if dims.shape != (2,) or min(dims) < 1 or abs((dims[0] / dims[1]) / (w / h) - 1) > 0.003:
        raise ValueError("Mismatched layer coordinates")
    scale = np.array([w, h]) / dims
    nodes = spec["regions"]
    links = spec["relations"]
    sorted_keys = order(nodes, links)
    lookup = {n["id"]: n for n in nodes}
    labels = np.zeros((h, w), np.uint16)
    masks = {}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "visible").mkdir()
    (out / "hypotheses").mkdir()
    root = ET.Element(
        "image", w=str(w), h=str(h), version="0.0.3", name="Visible layers and occlusion hypotheses"
    )
    stack = ET.SubElement(root, "stack")
    hidden = ET.SubElement(
        stack,
        "stack",
        name="推测遮挡范围 · 默认关闭",
        visibility="hidden",
        opacity="1.0",
        isolation="isolate",
    )
    visible = ET.SubElement(
        stack,
        "stack",
        name="可见像素 · 按前后顺序分层",
        visibility="visible",
        opacity="1.0",
        isolation="isolate",
    )
    entries = []
    index = []
    reassembled = np.zeros_like(arr)
    for k, key in enumerate(sorted_keys + ["remaining_pixels"], 1):
        if not re.fullmatch(r"[a-z][a-z0-9_-]{0,70}", key):
            raise ValueError("Unsafe layer identifier")
        if key == "remaining_pixels":
            node = {"name": "其余可见像素", "id": key}
            area = arr[:, :, 3] > 0
        else:
            node = lookup[key]
            area = _select(arr, node, scale)
            masks[key] = np.packbits(area, axis=-1)
        here = (labels == 0) & area
        if not here.any():
            index.append(
                {
                    "id": key,
                    "name": node.get("name", key),
                    "pixels": 0,
                    "reason": "fully_occluded_or_unresolved",
                }
            )
            continue
        labels[here] = k
        x, y, r, b = bbox(here)
        cut = arr[y:b, x:r].copy()
        cut[~here[y:b, x:r]] = 0
        file = f"visible/{k:03d}-{key}.png"
        name = node.get("name", key)
        entries.append(_layer(visible, cut, x, y, name, file))
        reassembled[here] = arr[here]
        index.append(
            {
                "id": key,
                "name": name,
                "number": k,
                "pixels": int(here.sum()),
                "box": [x, y, r, b],
                "file": file,
                "origin": node.get("method", "vision_region"),
            }
        )
    if not np.array_equal(arr[:, :, 3], reassembled[:, :, 3]) or not np.array_equal(
        arr[arr[:, :, 3] > 0], reassembled[arr[:, :, 3] > 0]
    ):
        raise RuntimeError("Visible-layer recomposition failed")
    code = {row["id"]: row.get("number", 0) for row in index}
    suggestions = []
    relations = []
    mask_all = np.zeros((h, w), bool)
    for i, link in enumerate(links, 1):
        front, back = link["front"], link["back"]
        a = labels == code[front] if code[front] else np.zeros((h, w), bool)
        b = labels == code[back] if code[back] else np.zeros((h, w), bool)
        touch = a & (cv2.dilate(np.uint8(b), np.ones((7, 7), np.uint8)) > 0)
        overlap = a & np.unpackbits(masks[back], axis=-1, count=w).astype(bool)
        record = dict(
            link,
            contact_pixels=int(touch.sum()),
            overlap_pixels=int(overlap.sum()),
            order_evidence="visible_contact" if touch.any() else "vision_proposal",
        )
        if link.get("curve"):
            guess, support = _trace(
                (h, w), np.array(link["curve"]) * scale, float(link["width"]) * scale.mean(), b, a
            )
            record["support"] = support
            record["status"] = (
                "both_ends_visible"
                if all(support) and guess.any()
                else "one_end_visible"
                if any(support) and guess.any()
                else "unresolved"
            )
            if any(support) and guess.any():
                x0, y0, r, t = bbox(guess)
                fill = np.zeros((t - y0, r - x0, 4), np.uint8)
                fill[guess[y0:t, x0:r]] = [242, 137, 46, 204] if all(support) else [209, 77, 111, 204]
                file = f"hypotheses/{i:03d}-{back}-under-{front}.png"
                entries.append(_layer(hidden, fill, x0, y0, lookup[back].get("name", back) + " · 推测", file))
                record["hypothesis"] = file
                record["box"] = [x0, y0, r, t]
                record["pixels"] = int(guess.sum())
                mask_all |= guess
                suggestions.append(record)
        relations.append(record)
    if not suggestions:
        stack.remove(hidden)
    save(out / "owner.png", labels)
    save(out / "possible_hidden.png", mask_all)
    write(out / "parts.json", index)
    write(out / "relations.json", relations)
    write(out / "observations.json", spec)
    save(out / "reassembled.png", reassembled)
    # A layer is stored once at its source offset. Hypotheses contain no
    # reconstructed RGB and are excluded from the merged image.
    with zipfile.ZipFile(out / "layers.ora", "w") as z:
        z.writestr("mimetype", "image/openraster", compress_type=zipfile.ZIP_STORED)
        z.writestr("stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
        for path, stream in entries:
            z.writestr(path, stream)
            (out / path).write_bytes(stream)
        z.writestr("mergedimage.png", _image(arr))
        thumb = Image.fromarray(arr)
        thumb.thumbnail((256, 256))
        z.writestr("Thumbnails/thumbnail.png", _image(np.array(thumb)))
    report = {
        "source_sha256": digest(source),
        "observations_sha256": digest(spec_file),
        "owner_sha256": digest(out / "owner.png"),
        "visible_layers": sum(a["pixels"] > 0 for a in index),
        "relations": len(relations),
        "proposed_hidden": len(suggestions),
        "two_sided": sum(s["status"] == "both_ends_visible" for s in suggestions),
        "visible_changes": 0,
        "alpha_changes": 0,
    }
    write(out / "report.json", report)
    return report


def transport(original, observations, geometry, out):
    """Transport the original vision regions through a source-bound map, never a generated plate."""
    from scipy.spatial import cKDTree

    original, geometry = Path(original), Path(geometry)
    scene = read(observations)
    record = read(geometry / "report.json")
    if not digest(original) == scene["source_sha256"] == record["source_sha256"]:
        raise ValueError("Layer observations and rig must bind the same original")
    if (
        record.get("used_generated_images") is not False
        or digest(geometry / "map.npz") != record["grid_sha256"]
    ):
        raise ValueError("Unexpected geometry provenance")
    if digest(geometry / "result.png") != record["result_sha256"]:
        raise ValueError("Guide changed")
    with np.load(geometry / "map.npz", allow_pickle=False) as fields:
        x, y = fields["x"], fields["y"]
    size = np.array(x.shape[::-1])
    scale = size / np.asarray(scene["size"])
    # Invert the coordinate lookup at mask vertices, never the artwork.
    tree = cKDTree(np.column_stack([x.ravel(), y.ravel()]))

    def move(v, closed=True):
        a = np.asarray(v, float) * scale
        if closed:
            nxt = np.roll(a, -1, axis=0)
            a = np.vstack(
                [
                    np.linspace(u, w, max(1, round(np.linalg.norm(w - u) / 3)), endpoint=False)
                    for u, w in zip(a, nxt, strict=True)
                ]
            )
        dist, idx = tree.query(a)
        if not np.isfinite(dist).all():
            raise ValueError("Unavailable landmark")
        py, px = np.unravel_index(idx, x.shape)
        return np.column_stack([px, py]).tolist()

    for item in scene["regions"]:
        item["polygons"] = [move(polyline) for polyline in item["polygons"]]
    for edge in scene["relations"]:
        if edge.get("curve"):
            edge["curve"] = move(edge["curve"], False)
    scene.update(
        original_sha256=scene["source_sha256"], source_sha256=record["result_sha256"], size=size.tolist()
    )
    write(out, scene)
    return len(scene["regions"])
