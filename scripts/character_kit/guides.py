"""Static guide sheets for the generator and a source-coordinate protection atlas."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .observe import write


def sheet(folder, items, name, columns=4, cell=330, labelled=False):
    if not items:
        return None
    rows = (len(items) + columns - 1) // columns
    band = 34 if labelled else 0
    page = Image.new("RGB", (columns * cell, rows * (cell + band)), (240, 241, 246))
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=16)
    for j, item in enumerate(items):
        x = (j % columns) * cell
        y = (j // columns) * (cell + band)
        with Image.open(folder / item["cutout"]) as tile:
            tile = tile.convert("RGBA")
            scale = min((cell - 22) / tile.width, (cell - 22) / tile.height, 4)
            tile = tile.resize(
                (max(1, int(scale * tile.width)), max(1, int(scale * tile.height))), Image.Resampling.LANCZOS
            )
            page.paste(tile, (x + (cell - tile.width) // 2, y + (cell - tile.height) // 2), tile)
        if labelled:
            draw.text((x + 12, y + cell), item["id"], fill=(44, 55, 78), font=font)
        draw.line((x, y, x + cell, y), fill=(255, 255, 255), width=4)
        draw.line((x, y, x, y + cell), fill=(255, 255, 255), width=4)
    page.save(folder / name)
    return name


def board(folder, items, info, observations):
    if observations:
        requests = observations.get("sheet_order", [])
    else:
        requests = []
    table = {s["id"]: s for s in items}
    chosen = [table[j] for j in requests if j in table]
    if not chosen:
        chosen = [s for s in items if s["kind"] in ("feature", "detached", "vision", "accessory")][:16]
    sheet(folder, chosen, "identity.png", 4, 380)
    sheet(folder, [s for s in items if s["kind"] not in ("limb",)], "catalog.png", 6, 208, True)
    parts = [s for s in items if s["kind"] in ("limb", "feature")]
    pairs = []
    for s in parts:
        pairs.extend(
            [{**s, "id": "original " + s["id"]}, {**s, "cutout": s["guide_cutout"], "id": "guide " + s["id"]}]
        )
    sheet(folder, pairs, "proportions.png", 6, 222, True)
    components = [s for s in items if s["kind"] in ("eye_component", "eye_detail")]
    if components:
        pairs = []
        for s in sorted(components, key=lambda r: (r["id"][-1], r["id"])):
            pairs.extend([{**s, "id": s["id"]}, {**s, "cutout": s["guide_cutout"], "id": "guide " + s["id"]}])
        sheet(folder, pairs, "eye-parts.png", 8, 184, True)
    # Geo-index with no text burned into the clean guide.
    img = Image.open(folder / "plate.png").convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    unit = max(12, w // 80)
    font = ImageFont.load_default(size=unit)
    for i in range(1, 16):
        x = round(i * w / 16)
        draw.line((x, 0, x, h), fill=(8, 96, 119, 95 if i % 4 == 0 else 35), width=2 if i % 4 == 0 else 1)
    for i in range(1, 24):
        y = round(i * h / 24)
        draw.line((0, y, w, y), fill=(8, 96, 119, 95 if i % 4 == 0 else 35), width=2 if i % 4 == 0 else 1)
    loc = []
    for j, item in enumerate(
        [s for s in items if s["kind"] == ("vision" if observations else "accessory")], 1
    ):
        l, t, r, b = item["source_box"]
        draw.rectangle((l, t, r - 1, b - 1), outline=(20, 109, 132, 175), width=1)
        draw.rectangle((l, t, l + unit * 2, t + unit + 5), fill=(14, 79, 105, 235))
        draw.text((l + 2, t + 2), str(j).zfill(2), fill=(255, 255, 255), font=font)
        loc.append(
            {
                key: item[key]
                for key in [
                    "id",
                    "description",
                    "owner",
                    "grid",
                    "relation",
                    "source_box",
                    "native_box",
                    "guide_box",
                    "method",
                ]
                if key in item
            }
            | {"number": j}
        )
    img.save(folder / "atlas.png")
    write(folder / "atlas.json", loc)


def swatches(folder, master, info):
    # Place swatch codes at their measured positions in a side legend.
    w, h = info["analysis_size"]
    img = Image.open(folder / "plate.png").convert("RGB")
    rows = []
    for key, limit in [("hair", 5), ("skin", 4), ("fabric", 6), ("hardware", 6), ("foot", 3)]:
        rows.extend((key, sw) for sw in info["materials"].get(key, {}).get("palette", [])[:limit])
    side = 375
    gap = 56
    out = Image.new("RGB", (w + side, max(h, 90 + len(rows) * gap)), (250, 250, 253))
    out.paste(img)
    draw = ImageDraw.Draw(out, "RGBA")
    font = ImageFont.load_default(size=20)
    small = ImageFont.load_default(size=15)
    for i, (part, s) in enumerate(rows, 1):
        x, y = s["xy"]
        y1 = 35 + (i - 1) * gap
        X = min(master.width - 1, int((x + 0.5) * master.width / w))
        Y = min(master.height - 1, int((y + 0.5) * master.height / h))
        draw.ellipse((x - 13, y - 13, x + 13, y + 13), fill=(10, 59, 78, 225), outline="white", width=1)
        draw.text((x, y), str(i), font=small, anchor="mm", fill="white")
        draw.rectangle((w + 24, y1, w + 96, y1 + 40), fill=s["hex"], outline="#BDC5D0")
        draw.text((w + 109, y1), f"{i:02d}  {part}  " + s["hex"], font=font, fill="#183544")
        draw.text((w + 109, y1 + 24), f"near source ({X}, {Y})", font=small, fill="#506878")
    draw.text((w + 24, 35 + gap * len(rows)), "Representative preview colours", font=small, fill="#183544")
    out.save(folder / "palette.png")


def detail_metrics(folder, items):
    for row in items:
        if row["kind"] not in ("limb", "feature", "eye_detail"):
            continue
        with Image.open(folder / row["cutout"]) as f:
            tile = np.asarray(f)
        valid = tile[:, :, 3] >= 135
        if valid.sum() < 4:
            continue
        ys, xs = np.where(valid)
        xy = np.column_stack((xs, ys))
        eig, axis = np.linalg.eigh(np.cov(xy.T))
        s = np.einsum("ij,j->i", xy, axis[:, -1])
        t = np.einsum("ij,j->i", xy, axis[:, 0])
        widths = []
        for a, b in zip([0.08, 0.36, 0.68], [0.32, 0.64, 0.92], strict=True):
            lo, hi = np.quantile(s, [a, b])
            used = t[(s >= lo) & (s <= hi)]
            if len(used) > 1:
                widths.append(round(float(np.ptp(used) / (1 + np.ptp(s))), 4))
        row["paint_measurement"] = {
            "span_length": round(float(np.ptp(s)), 3),
            "width_to_length_by_thirds": widths,
            "direction": axis[:, -1].round(5).tolist(),
            "elongation": round(float(np.sqrt((eig[1] + 0.1) / (eig[0] + 0.1))), 3),
        }
    write(folder / "parts.json", items)


def prepare_prompt(path, mode, character, style, notes):
    refs = (
        ["character/source-fit-light.png", "character/face-guide.png"] if style else ["character/plate.png"]
    )
    if not (path / "character/face-guide.png").exists() and style:
        refs.remove("character/face-guide.png")
    if style:
        refs.extend(["style/plate.png", "style/portrait.png"])
    if (path / "character/identity.png").exists():
        refs.append("character/identity.png")
    if not (path / "style/portrait.png").exists() and "style/portrait.png" in refs:
        refs.remove("style/portrait.png")
    text = [
        "Use the first full figure as the geometry guide and the corresponding character details as the sole identity reference. Preserve composition, left/right ownership and all small accessories."
    ]
    if mode == "transfer":
        text.append(
            "The style plate and its face detail supply stroke, rendering, proportion and lighting conventions only. Never borrow the style subject's identity, garments, anatomy additions or accessories."
        )
    else:
        text.append(
            "Keep the character palette, original iris structure, construction, rendering, line quality, and the original distribution of hard and soft shadows."
        )
    text.append(
        "Keep the complete silhouette, all extremities and detached companions with clean margins. Do not reproduce the contact sheet or any labels."
    )
    if notes:
        text.extend([r["description"] + "，" + r["relation"] for r in notes["regions"]])
    request = {
        "mode": mode,
        "task": "new_image_using_references",
        "references": refs,
        "transparent_background": True,
        "character_sha256": character["source_sha256"],
        "protect_colour": mode == "protect",
        "protect_shadow_style": mode == "protect",
        "style_sha256": style["source_sha256"] if style else None,
        "brief": "\n".join(text),
        "after_generation": "check",
    }
    write(path / "generation.json", request)
    return request
