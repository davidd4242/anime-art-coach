"""Read-only diagnostic figures. Only the numeric maps carry pixel labels."""

from __future__ import annotations

import form_pose
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_grid import Grid

FAMILY_COLOURS = np.uint8(
    [
        [239, 243, 245],
        [34, 147, 159],
        [245, 186, 106],
        [221, 117, 83],
        [213, 126, 158],
        [119, 109, 192],
        [240, 174, 41],
        [85, 137, 97],
        [131, 100, 87],
        [132, 142, 155],
    ]
)
TONE_COLOURS = np.uint8(
    [
        [239, 243, 245],
        [239, 208, 172],
        [111, 127, 192],
        [255, 168, 18],
        [31, 46, 68],
        [191, 153, 158],
        [147, 155, 165],
    ]
)
INK = "#183143"


def marks(folder, planes, evidence):
    """Native pixel preview. Distinguish unresolved light marks from glints."""
    from . import paint_native

    colours = np.uint8(
        [
            [236, 241, 244],
            [215, 224, 230],
            [152, 168, 179],
            [242, 142, 20],
            [23, 47, 70],
            [190, 203, 207],
            [161, 161, 173],
        ]
    )
    image = colours[planes["paint"]]
    image[evidence == paint_native.ISOLATED] = [167, 52, 126]
    image[evidence == paint_native.GLINT] = [0, 133, 122]
    Image.fromarray(image).save(folder / "views" / "marks.png")


FOLD_COLOURS = {
    "pull": "#08795f",
    "compression": "#b23762",
    "overlap": "#b46711",
    "drape": "#2f51d5",
    "unknown": "#747c86",
}


def _badge(d, x, y, txt, size, fill=INK):
    font = ImageFont.load_default(size=size)
    bbox = d.textbbox((x, y), txt, font=font, anchor="mm")
    a, b, c, e = bbox
    d.rounded_rectangle(
        (a - size * 0.32, b - size * 0.27, c + size * 0.32, e + size * 0.3),
        radius=max(2, size * 0.25),
        fill=fill,
    )
    d.text((x, y), txt, font=font, anchor="mm", fill="white")


def _plate(src, mask, colours=None):
    h, w = mask.shape
    out = np.empty((h, w, 3), "u1")
    for t in range(0, h, 192):
        r = np.s_[t : t + 192]
        weight = np.float32(src[r][:, :, 3:4]) / 255
        pixels = src[r][:, :, :3].astype("f")
        if colours is not None:
            pixels = 0.40 * pixels + 0.60 * colours[mask[r]]
        tile = np.rint(pixels * weight + (1 - weight) * [239, 243, 245]).astype("u1")
        tile[mask[r] == 0] = [239, 243, 245]
        out[r] = tile
    return Image.fromarray(out)


def _numbered(src, planes, rows):
    pic = _plate(src, planes["material"], FAMILY_COLOURS)
    d = ImageDraw.Draw(pic)
    scale = max(9, round(max(pic.size) / 103))
    space = []
    for rec in sorted(rows, key=lambda r: -r["pixels"]):
        x, y = rec["anchor"]
        if rec["pixels"] < 0.00016 * pic.width * pic.height or len(space) >= 72:
            continue
        if min(x, pic.width - 1 - x) < scale * 1.65 or min(y, pic.height - 1 - y) < scale:
            continue
        if any(abs(x - a) < scale * 3.35 and abs(y - b) < scale * 1.68 for a, b in space):
            continue
        _badge(d, x, y, str(rec["id"]), scale)
        space.append((x, y))
    return pic


def draw(folder, master, maps, rows, geometry, pose):
    folder = folder / "views"
    folder.mkdir()
    _numbered(master, maps, rows).save(folder / "numbered.png")
    h, w = maps["material"].shape
    s = min(1.0, 1800 / max(h, w))
    size = round(w * s), round(h * s)

    def pt(point):
        return tuple(round((z + 0.5) * s - 0.5) for z in point)

    def plate(name):
        im = Image.fromarray(maps[name])
        return np.asarray(im.resize(size, Image.Resampling.NEAREST))

    picture = _plate(master, maps["material"]).resize(size, Image.Resampling.LANCZOS)
    alpha = np.asarray(Image.fromarray(master[:, :, 3]).resize(size, Image.Resampling.BILINEAR))
    for key, colours, name in [
        ("material", FAMILY_COLOURS, "materials"),
        ("paint", TONE_COLOURS, "lighting"),
    ]:
        layer = Image.fromarray(colours[plate(key)])
        paper = Image.new("RGB", size, tuple(colours[0]))
        paper.paste(layer, mask=Image.fromarray(alpha))
        paper.save(folder / (name + ".png"))
    grid = Grid(*size)
    grid.draw(picture).save(folder / "grid.png")
    base = Image.blend(picture, Image.new("RGB", size, "#f4f7fa"), 0.36)
    review = base.copy()
    reasons = plate("review")
    for bits, colour in ((4, "#f9bb32"), (2 | 16 | 64, "#d97135"), (8 | 32 | 128, "#97469b"), (1, "#c33140")):
        review.paste(colour, (0, 0, *size), Image.fromarray(np.uint8(((reasons & bits) > 0) * 0.67 * alpha)))
    review.save(folder / "review.png")
    pen = max(1, round(max(size) / 580))

    def path(draw, xy, colour, width=pen):
        draw.line(xy, fill="white", width=width + 2, joint="curve")
        draw.line(xy, fill=colour, width=width, joint="curve")

    def mark(draw, p, colour, rad=pen * 2):
        x, y = pt(p)
        draw.ellipse(
            (x - rad, y - rad, x + rad, y + rad), fill=colour, outline="white", width=max(1, pen // 2)
        )

    anatomy = base.copy()
    d = ImageDraw.Draw(anatomy)
    joints = pose["joints"]
    for i, j in form_pose.BONES:
        a, b = [joints.get(form_pose.JOINTS[t]) for t in (i, j)]
        if not a or not b or None in (a["grid"], b["grid"]):
            continue
        if "uncertain" in (a["state"], b["state"]):
            continue
        p, q = [np.array(pt(t["xy"])) for t in (a, b)]
        if a["state"] == b["state"] == "projected":
            path(d, [tuple(p), tuple(q)], INK, pen + 1)
        else:
            for f in np.arange(0, 1, 0.10):
                d.line([tuple(p + u * (q - p)) for u in [f, f + 0.055]], fill="#8c3b9d", width=pen)
    for row in joints.values():
        if row["grid"] is None:
            continue
        colour = {"projected": "#047b73", "occluded": "#954e98", "inferred": "#ae6417"}.get(
            row["state"], "#cb384b"
        )
        mark(d, row["xy"], colour, pen * 3)
    for record in pose["face"]["features"].values():
        for p in record["points"]:
            mark(d, p, INK, max(pen, 2))
    for eye in pose["face"]["eyes"]:
        if "iris" in eye:
            mark(d, eye["iris"], "#1579af", pen * 2)
    anatomy.save(folder / "skeleton.png")

    flow = base.copy()
    d = ImageDraw.Draw(flow)
    for row in sorted(geometry["tracks"], key=lambda r: -r["pixels"]):
        path(
            d,
            [pt(p) for p in row["axis"]],
            "#aa4b75" if row.get("interlaced") else "#007f81",
            max(1, pen - 1),
        )
    for link in geometry["occluded_hair"]:
        for p in link["banks"]:
            mark(d, p, "#a06326", pen * 2)
    flow.save(folder / "locks.png")
    creases = base.copy()
    d = ImageDraw.Draw(creases)
    creases.paste("#f8ad26", (0, 0, *size), Image.fromarray(np.uint8(plate("motif_id") > 0) * 200))
    for edge in geometry["folds"]:
        kind = edge["kind"] if edge["state"] == "support_hypothesis" else "unknown"
        path(d, [pt(edge[x]) for x in ("start", "end")], FOLD_COLOURS[kind], pen)
    for edge in geometry["pleats"]:
        path(d, [pt(edge[x]) for x in ("start", "end")], "#67599e", pen)
    used = {e["support"] for e in geometry["folds"] if e["state"] == "support_hypothesis"}
    for name, pin in geometry["pins"].items():
        if name in used:
            mark(d, pin["at"], INK)
    creases.save(folder / "folds.png")

    order = base.copy()
    d = ImageDraw.Draw(order)
    for row in geometry["contacts"]:
        if row["samples"] < max(6, max(size) * 0.008):
            continue
        for part, at in zip(row["parts"], row["banks"], strict=True):
            if row["front"] is None:
                mark(d, at, "#b66923", pen + 1)
                break
            if row["front"] == part:
                mark(d, at, "#057d67", pen + 1)
    order.save(folder / "contacts.png")
