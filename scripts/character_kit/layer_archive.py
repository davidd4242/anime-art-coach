"""Reversible visible surfaces and a separate, disabled guide stack for Krita."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import find_objects

from . import colourspace, hidden_curves, visible_parts

FAMILIES = ("背景", "头发", "脸部", "上身与手臂", "腿", "衣物", "装饰", "鞋袜", "附属物", "待辨认")
TONES = ("原有纸面", "底色", "阴影", "高光", "描线", "过渡", "待复核")


def save_paths(path, size, arcs):
    """No raw artwork embedded. Each path ends at the visible occluder boundary."""
    w, h = size
    root = ET.Element(
        "svg", xmlns="http://www.w3.org/2000/svg", width=str(w), height=str(h), viewBox=f"0 0 {w} {h}"
    )
    ET.SubElement(root, "title").text = "遮挡延续推测 · 仅供核对"
    group = ET.SubElement(
        root,
        "g",
        fill="none",
        stroke="#087d72",
        attrib={"stroke-width": "1.25", "stroke-dasharray": "4 3", "stroke-linecap": "round"},
    )
    for arc in arcs:
        pts = [f"{x + 0.5:.4f} {y + 0.5:.4f}" for x, y in arc["hidden_cubic"]]
        p = ET.SubElement(group, "path", id=f"bridge-{arc['id']}", d=f"M {pts[0]} C " + " ".join(pts[1:]))
        ET.SubElement(p, "title").text = f"{arc['kind']} · {arc['grid']} · behind {arc['front']}"
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def guide_mask(shape, arcs):
    result = np.zeros(shape, bool)
    for row in arcs:
        x, y = hidden_curves.raster_points(row["hidden_cubic"]).T
        result[y, x] = True
    return result


def _append(z, stack, tile, x, y, name, number):
    key = f"data/p{number:05d}.png"
    ET.SubElement(
        stack,
        "layer",
        name=name,
        src=key,
        x=str(x),
        y=str(y),
        opacity="1.0",
        visibility="visible",
        attrib={"composite-op": "svg:src-over"},
    )
    z.writestr(key, colourspace.png_srgb(tile))


def export(path, view, owners, nodes, arcs):
    """Pack cropped role masks. No multiply/screen guess is baked into the source pixels."""
    w, h = view.size
    root = ET.Element("image", version="0.0.3", w=str(w), h=str(h), name="可见部件与局部遮挡")
    tree = ET.SubElement(root, "stack")
    hidden = ET.SubElement(
        tree, "stack", name="遮挡假设 · 默认关闭", visibility="hidden", isolation="isolate"
    )
    visible = ET.SubElement(tree, "stack", name="原稿可见色面", visibility="visible", isolation="isolate")
    planes = {}
    original = view.image
    slices = find_objects(owners)
    count = 0
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_STORED) as z:
        z.writestr("mimetype", b"image/openraster")
        if arcs:
            mask = guide_mask(owners.shape, arcs)
            guide = np.zeros((h, w, 4), "u1")
            guide[mask] = [0, 153, 132, 255]
            _append(z, hidden, guide, 0, 0, "可能的延续线", 0)
            del guide, mask
        for node in nodes:
            code = node["id"]
            key = visible_parts.FAMILIES.index(node["material"])
            if key not in planes:
                planes[key] = ET.SubElement(visible, "stack", name=FAMILIES[key], isolation="isolate")
            title = f"{code:04d}  {FAMILIES[key]}"
            detail = {
                "pleated_panel": "头饰褶边",
                "hanging_detail": "悬挂绒球",
                "nested_detail": "嵌套饰件",
                "exposed_skin": "绑带间皮肤",
                "legwear": "袜身",
            }.get(node.get("attachment_type"))
            if detail:
                title += " · " + detail
            if node.get("source_part", code) != code:
                title += " · 归属待核"
            parent = ET.SubElement(planes[key], "stack", name=title, isolation="isolate")
            sl = slices[code - 1]
            selected = (owners[sl] == code) & (original[sl][:, :, 3] != 0)
            roles = view["paint"][sl]
            for tone in (4, 3, 2, 1, 5, 6, 0):
                mask = selected & (roles == tone)
                x, y, u, v = cv2.boundingRect(mask.astype("u1"))
                if u == 0:
                    continue
                crop = np.s_[y : y + v, x : x + u]
                tile = original[sl][crop].copy()
                tile[~mask[crop]] = 0
                count += 1
                _append(z, parent, tile, x + sl[1].start, y + sl[0].start, TONES[tone], count)
        remaining = (owners == 0) & (original[:, :, 3] != 0)
        if remaining.any():
            plate = original.copy()
            plate[~remaining] = 0
            count += 1
            _append(z, visible, plate, 0, 0, "背景与未归属可见像素", count)
        if not arcs:
            tree.remove(hidden)
        z.writestr("mergedimage.png", colourspace.png_srgb(original))
        thumb = Image.fromarray(view.raw)
        thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
        z.writestr("Thumbnails/thumbnail.png", colourspace.png_srgb(np.asarray(thumb)))
        z.writestr("stack.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
    return count


def verify(path, original):
    """Decode actual individual layers. A correct merged preview alone is insufficient."""
    seen = np.zeros(original.shape[:2], bool)
    count = 0
    with zipfile.ZipFile(path) as z:
        if z.read("mimetype") != b"image/openraster":
            raise ValueError("This is not an OpenRaster archive")
        root = ET.fromstring(z.read("stack.xml"))
        if (int(root.get("h")), int(root.get("w"))) != original.shape[:2]:
            raise ValueError("Mismatched canvas")
        for stack in root.find("stack"):
            if stack.get("visibility") == "hidden":
                continue
            for layer in stack.iter("layer"):
                l, t = int(layer.get("x")), int(layer.get("y"))
                data = np.frombuffer(z.read(layer.get("src")), dtype=np.uint8)
                tile = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
                if tile is None or tile.ndim != 3 or tile.shape[2] != 4 or tile.dtype != original.dtype:
                    raise ValueError("Layer lost precision or transparency")
                tile = cv2.cvtColor(tile, cv2.COLOR_BGRA2RGBA)
                h, w = tile.shape[:2]
                if l < 0 or t < 0 or l + w > original.shape[1] or t + h > original.shape[0]:
                    raise ValueError("Layer outside canvas")
                sl = np.s_[t : t + h, l : l + w]
                m = tile[:, :, 3] != 0
                if np.any(seen[sl] & m) or not np.array_equal(tile[m], original[sl][m]):
                    raise ValueError("A visible surface overlaps another or differs from the original")
                seen[sl] |= m
                count += 1
        merged = cv2.imdecode(np.frombuffer(z.read("mergedimage.png"), dtype="u1"), cv2.IMREAD_UNCHANGED)
        if not np.array_equal(cv2.cvtColor(merged, cv2.COLOR_BGRA2RGBA), original):
            raise ValueError("Merged preview differs")
    if not np.array_equal(seen, original[:, :, 3] != 0):
        raise ValueError("Missing visible pixels")
    return count
