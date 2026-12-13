"""Create a local OpenRaster document from an original and its verified Studio pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image


def encoded(image):
    data = BytesIO()
    image.save(data, format="PNG", compress_level=4)
    return data.getvalue()


def raster(path, size, mode="RGBA"):
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError(f"Expected {size}, got {image.size} in {path.name}")
        return np.asarray(image.convert(mode))


def export(source, folder, destination):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    if hashlib.sha256(source.read_bytes()).hexdigest() != report["source_sha256"]:
        raise ValueError("The pass and source file do not match")
    size = tuple(report["size"])
    before = raster(source, size)
    after = raster(folder / "result.png", size)
    delta = np.any(before != after, axis=-1)
    blocked = raster(folder / "protected.png", size, "L") > 0
    if (
        np.any(before[..., 3] != after[..., 3])
        or np.any(delta & (blocked | (before[..., 3] == 0)))
        or not np.array_equal(delta, raster(folder / "change_mask.png", size, "L") > 0)
    ):
        raise ValueError("Protection, alpha or change mask mismatch")
    doc = ET.Element("image", {"w": str(size[0]), "h": str(size[1]), "version": "0.0.6", "name": source.stem})
    root = ET.SubElement(doc, "stack")

    def group(parent, name, show=False, op="svg:src-over"):
        return ET.SubElement(
            parent,
            "stack",
            {
                "name": name,
                "visibility": "visible" if show else "hidden",
                "isolation": "isolate",
                "composite-op": op,
            },
        )

    maps = group(root, "定位与检查 · 独立开关")
    paint = group(root, "成图 · 关闭补笔可看原稿", True)
    layers = group(root, "原稿分层 · 单独显示")
    # This group composites on the original matte once, including fractional alpha.
    channels = group(layers, "绘画层 · 继承轮廓透明度", True, "svg:src-atop")
    files = {}

    def add(parent, title, data, op="svg:src-over", left=0, top=0, visible=True):
        filename = f"data/layer{len(files):03d}.png"
        files[filename] = data
        ET.SubElement(
            parent,
            "layer",
            {
                "src": filename,
                "name": title,
                "x": str(left),
                "y": str(top),
                "visibility": "visible" if visible else "hidden",
                "composite-op": op,
                "opacity": "1.0",
            },
        )

    for name, title in (
        ("paint/decisions", "红色修复 · 绿色保留 · 橙色复核"),
        ("paint/highlight", "局部高光证据"),
        ("paint/shadow", "阴影证据"),
        ("paint/warm_edge", "交界暖色证据"),
        ("form/pose", "关节投影与不确定点"),
        ("form/folds", "衣褶方向与固定点"),
        ("form/locks", "发束可见段"),
        ("form/hair_material", "白发底色与成组反光"),
        ("form/order", "发束前后与相接关系"),
        ("form/brushes", "取样后的笔触路径"),
        ("form/crossings", "交错发束保护"),
        ("eye_locations", "眼睑与瞳孔候选"),
        ("targets", "网格与问题框"),
        ("parts", "部位标注"),
        ("protected", "保护区"),
        ("change_mask", "实际改动"),
        ("original_layers/layer_depth", "相对深度"),
    ):
        path = folder / (name + ".png")
        if path.is_file():
            with Image.open(path) as im:
                if im.size != size:
                    raise ValueError("Invalid diagnostic dimensions")
                if name.endswith("depth"):
                    layer = Image.fromarray(
                        (np.asarray(im, dtype=np.uint16) // 257).astype(np.uint8)
                    ).convert("RGB")
                else:
                    layer = im.convert("RGB")
                add(maps, title, encoded(layer), visible=name == "targets")
    mark_file = folder / "paint/stroke_flags.png"
    if mark_file.is_file():
        flags = raster(mark_file, size, "L")
        if np.any((flags != 0) & delta):
            raise ValueError("A protected mark has been changed")
        for flag, title, tint in (
            (1, "重复点纹", (239, 161, 33)),
            (2, "平行色带", (23, 167, 146)),
            (4, "阴影内的局部反光", (96, 148, 255)),
        ):
            hit = (flags & flag) != 0
            if hit.any():
                rgba = np.zeros((*hit.shape, 4), np.uint8)
                rgba[hit] = [*tint, 220]
                add(maps, title, encoded(Image.fromarray(rgba)), visible=False)
    eye_file = folder / "eyes.json"
    if eye_file.exists():
        eyes = json.loads(eye_file.read_text(encoding="utf-8"))
        colors = np.uint8(eyes["colors"])
        evidence = group(root, "眼部分析 · 估计区域")
        # Above the painting, below the other diagnostics.
        root.remove(evidence)
        root.insert(1, evidence)
        for i, row in enumerate(eyes["eyes"], 1):
            l, t, r, b = row["box"]
            zones = raster(folder / f"eyes/{i:03d}/zones.png", (r - l, b - t), "L")
            for k, title in enumerate(("虹膜色", "上部暗面", "下部亮面", "瞳孔候选", "高光候选"), 1):
                if not (zones == k).any():
                    continue
                rgba = np.zeros((*zones.shape, 4), np.uint8)
                rgba[zones == k] = [*colors[k], 160]
                add(evidence, f"{row['grid']} · {title}", encoded(Image.fromarray(rgba)), left=l, top=t)
    claimed = np.zeros_like(delta)
    names = {
        "foreign_pigment": "孤立异色块",
        "glare": "亮纹",
        "contour": "轮廓",
        "shade": "暗斑",
        "ink": "接线",
        "turn": "转面阴影",
        "contact": "接触暗边",
        "bounce": "反光",
        "highlight": "发束高光",
        "spill": "边缘串色",
        "spot": "局部色斑",
        "transition": "顺束色阶",
        "skin": "肤色协调",
        "gradient": "发色过渡",
        "shadow_gap": "阴影内亮色条",
        "shadow_tint": "阴影边缘异色",
        "hair_patch": "白发串色",
        "hair_split": "分叉处亮点",
        "hair_underlay": "遮挡下的残色",
        "hair_line": "染发区孤立亮线",
        "taper_dye": "窄发束断白与渐变",
        "pale_stain": "白发残色",
        "inner_lock": "遮挡处内层发色",
        "cross_residue": "交叉处续接前发",
    }
    stages = {}
    automated = report["params"].get("auto_paint")
    for i, record in enumerate(report["patches"], 1):
        if record["status"] != "applied":
            continue
        l, t, r, b = record["crop"]
        sl = np.s_[t:b, l:r]
        cropped = (r - l, b - t)
        opacity = raster(folder / f"patches/{i:03d}/opacity.png", cropped, "L")
        target = raster(folder / f"patches/{i:03d}/target.png", cropped, "L")
        hit = delta[sl] & (opacity > 0) & (target > 0) & ~claimed[sl]
        if int(hit.sum()) != record["changed_pixels"]:
            raise ValueError(f"Patch {i} does not match its change count")
        claimed[sl] |= hit
        patch = np.zeros((*opacity.shape, 4), np.uint8)
        patch[hit, :3] = after[sl][hit, :3]
        patch[hit, 3] = 255
        title = f"{i:02} · {names[record['action']]} · {record['address']}"
        if record.get("stroke_id"):
            title = record["stroke_id"] + " · " + names[record["action"]] + " · " + record["address"]
        if automated:
            stage = {
                "foreign_pigment": "孤立异色块",
                "spill": "局部修色",
                "transition": "局部修色",
                "spot": "局部修色",
                "skin": "肤色协调",
                "gradient": "同束渐变与内线修复",
                "shadow_tint": "腿部阴影异色",
                "shadow_gap": "腿部阴影异色",
                "hair_patch": "白发串色",
                "hair_split": "发束分叉",
                "hair_underlay": "遮挡残片",
                "hair_line": "染发区孤立亮线",
                "taper_dye": "窄发束断白与渐变",
                "pale_stain": "白发残色",
                "inner_lock": "遮挡处内层发色",
                "cross_residue": "交叉处续接前发",
                "highlight": "发束高光",
                "bounce": "反光",
                "turn": "发束阴影" if record.get("material") == "hair" else "衣褶转面",
                "contact": "翻折与接触阴影",
            }.get(record["action"], "原有轮廓修复")
            if stage not in stages:
                stages[stage] = group(paint, stage, True, "svg:src-atop")
            add(stages[stage], title, encoded(Image.fromarray(patch)), "svg:src-over", l, t)
        else:
            add(paint, title, encoded(Image.fromarray(patch)), "svg:src-atop", l, t)
    if not np.array_equal(claimed, delta):
        raise ValueError("Change outside the recorded patches")
    add(paint, "原稿", encoded(Image.fromarray(before)))
    if "paint" in report:
        layers.set("name", "画法分层 · 关闭成图后显示")
        data = folder / "paint"
        if report["params"].get("colour_only"):
            add(
                channels,
                "修复前原色 · 关闭可看修色结果",
                encoded(Image.fromarray(raster(data / "original_marks.png", size))),
            )
        add(channels, "描线", encoded(Image.fromarray(raster(data / "ink.png", size))))
        for name, title, blend, format_ in [
            ("edge_paint", "交界暖色", "src-over", "RGBA"),
            ("light_paint", "表面高光与反光", "src-over", "RGBA"),
            ("multiply", "阴影 · 正片叠底", "multiply", "RGB"),
            ("base", "底色与染色渐变", "src-over", "RGB"),
        ]:
            add(
                channels,
                title,
                encoded(Image.fromarray(raster(data / (name + ".png"), size, format_))),
                "svg:" + blend,
            )
    else:
        for kind, title, blend in (
            ("lines", "描线", "src-over"),
            ("highlight", "高光 · 滤色", "screen"),
            ("shadow", "阴影 · 正片叠底", "multiply"),
            ("flat", "底色", "src-over"),
        ):
            path = folder / "original_layers" / f"layer_{kind}.png"
            with Image.open(path) as layer:
                if layer.size != size:
                    raise ValueError("Invalid paint layer dimensions")
                data = encoded(layer.convert("RGBA" if kind == "lines" else "RGB"))
            add(channels, title, data, "svg:" + blend)
    matte = Image.new("RGBA", size, "white")
    matte.putalpha(Image.fromarray(before[..., 3]))
    add(layers, "原始透明度", encoded(matte))
    thumb = Image.fromarray(after)
    thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x") as archive:
        archive.writestr("mimetype", "image/openraster", compress_type=ZIP_STORED)
        archive.writestr(
            "stack.xml", ET.tostring(doc, encoding="utf-8", xml_declaration=True), compress_type=ZIP_DEFLATED
        )
        archive.writestr("mergedimage.png", (folder / "result.png").read_bytes())
        archive.writestr("Thumbnails/thumbnail.png", encoded(thumb))
        for name, data in files.items():
            archive.writestr(name, data)
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("pass_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        count = export(args.source, args.pass_dir, args.output)
        print(f"Exported {count} layers to {args.output}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
