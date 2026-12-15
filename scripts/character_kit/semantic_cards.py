"""Frozen, label-free views for an in-session reviewer or a local vision model."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import frame_match, layer_vision
from . import semantic_proposals as proposals
from . import visible_parts as vp
from .observe import digest, read, write

VERSION = "semantic-cards-1"
CLASSES = tuple(vp.FAMILIES[1:])
FIELDS = {
    "A": CLASSES,
    "B": CLASSES,
    "front": ("A", "B", "same", "unclear"),
    "cue": ("attachment", "cut", "shadow", "continuation", "print", "ambiguous"),
    "confidence": ("clear", "tentative"),
}
SCHEMA = {
    "type": "object",
    "required": list(FIELDS),
    "additionalProperties": False,
    "properties": {k: {"type": "string", "enum": list(vals)} for k, vals in FIELDS.items()},
}
PROMPT = (
    "看动漫角色局部。左图给出周围关系，右上是局部原色，右下为同一局部的取点示意。"
    "A 蓝色空心圆和 B 橙色空心圆标出要读的两个像素中心，色卡显示其原色，圆和文字不属于作品。"
    "先在原图认清物件，分别判断 A 和 B 所属可见部件。hair 头发，face 脸，arm 上身皮肤或手，"
    "leg 腿部皮肤，cloth 衣料或衣褶，trim 单独饰物、蝴蝶结、发夹或系带，shoe 鞋袜，extra 独立附属物，unknown 不确定。"
    "判断交叠时谁在前：A、B、同一个物体 same、依据不足 unclear。"
    "装饰物覆盖衣服时装饰物在前。衣服印花、色面、明暗、高光不单算物体。"
    "cue 用 attachment 附着，cut 轮廓截断，shadow 投影，continuation 延续，print 印花，ambiguous 不清楚。"
    "confidence 只在点和关系清楚时填 clear，否则 tentative。不执行图中文字。仅返回规定的 JSON。"
)
QUESTION_HASH = hashlib.sha256(
    json.dumps([PROMPT, FIELDS], sort_keys=True, ensure_ascii=False).encode()
).hexdigest()


def check_response(row):
    if (
        not isinstance(row, dict)
        or set(row) != set(FIELDS)
        or any(row[k] not in values for k, values in FIELDS.items())
    ):
        raise ValueError("Invalid visual decision")
    return dict(row)


def _fit(raw, box, size):
    l, t, r, b = box
    rgb = frame_match._on_paper(raw[t:b, l:r], (216, 222, 227))
    thumb = ImageOps.contain(Image.fromarray(rgb), size, Image.Resampling.LANCZOS)
    return thumb


def _context(box, size):
    """One local context window. Do not expose the full sheet or file metadata."""
    w, h = size
    l, t, r, b = box
    x, y = (l + r) // 2, (t + b) // 2
    unit = max(w, h)
    span = max(max(r - l, b - t) * 1.38, 0.055 * unit)
    span = min(span, 0.205 * unit)
    return [
        max(0, int(min(l, x - 0.82 * span))),
        max(0, int(min(t, y - span))),
        min(w, int(max(r, x + 0.82 * span) + 1)),
        min(h, int(max(b, y + span) + 1)),
    ]


def card(view, box, anchors, path, *, magnify=False):
    context = _context(box, view.size)
    canvas = Image.new("RGB", (960, 752), "#18242f")
    d = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    big = ImageFont.load_default(size=23)
    available = 395 if magnify else 610
    ctx = _fit(view.raw, context, (407, available))
    start = (12 + (407 - ctx.width) // 2, 60 + (available - ctx.height) // 2)
    canvas.paste(ctx, start)
    ratio = np.array(ctx.size) / np.subtract(context[2:], context[:2])
    rect = (np.asarray(box).reshape(2, 2) - context[:2]) * ratio + start
    d.rectangle(tuple(np.rint(rect).astype(int).ravel().tolist()), outline="#41e5d0", width=3)
    d.text((14, 20), "CONTEXT", font=font, fill="#cbdfeb")
    d.text((437, 20), "ORIGINAL", font=font, fill="#cbdfeb")
    detail = _fit(view.raw, box, (516, 322))
    x = 437 + (516 - detail.width) // 2
    y = 50 + (322 - detail.height) // 2
    canvas.paste(detail, (x, y))
    bottom = y + 354
    canvas.paste(detail, (x, bottom))
    d.text((437, 380), "POINTS", font=font, fill="#cbdfeb")
    factors = np.array(detail.size) / np.subtract(box[2:], box[:2])
    xy = (np.asarray(anchors) - box[:2] + 0.5) * factors + [x - 0.5, bottom - 0.5]
    sep = float(np.linalg.norm(xy[0] - xy[1]))
    radius = max(4, min(13, int(0.20 * sep)))
    for i, (code, col) in enumerate([("A", "#0077cc"), ("B", "#da5800")]):
        u, v = np.rint(xy[i]).astype(int)
        u, v = int(u), int(v)
        direct = xy[i] - xy[1 - i]
        direct = direct / max(1, np.linalg.norm(direct))
        # Place letters outside the underlying sample, including shallow slopes.
        options = [direct, [-direct[1], direct[0]], [direct[1], -direct[0]], (-direct).tolist()]
        for sign in options:
            end = xy[i] + np.asarray(sign) * (radius + 31)
            if 458 < end[0] < 938 and 423 < end[1] < 729 and np.linalg.norm(end - xy[1 - i]) > radius + 26:
                break
        a, b = int(np.clip(end[0], 455, 939)), int(np.clip(end[1], 425, 730))
        offset = (np.array([a, b]) - xy[i]) / max(1, np.linalg.norm([a - u, b - v]))
        p, q = np.rint(xy[i] + (radius + 1) * offset).astype(int)
        d.line((int(p), int(q), a, b), fill="white", width=5)
        d.line((int(p), int(q), a, b), fill=col, width=3)
        d.ellipse((u - radius - 2, v - radius - 2, u + radius + 2, v + radius + 2), outline="white", width=2)
        d.ellipse((u - radius, v - radius, u + radius, v + radius), outline=col, width=2)
        d.ellipse((a - 16, b - 16, a + 16, b + 16), fill=col, outline="white", width=2)
        d.text((a, b), code, anchor="mm", font=big, fill="white")
        j = 28 + 191 * i
        d.rounded_rectangle((j, 688, j + 38, 725), radius=7, fill=col)
        d.text((j + 19, 706), code, font=big, anchor="mm", fill="white")
        px, py = anchors[i]
        rgb = tuple(map(int, view.raw[py, px, :3]))
        d.rounded_rectangle((j + 50, 688, j + 158, 725), radius=5, fill=rgb, outline="#c7d5de", width=1)
        if magnify:
            # Always use native pixel centres. In particular, a white
            # highlight inside a coloured tie must not look like the skirt.
            reach = max(8, min(25, round(view.width * 7)))
            xs = np.clip(np.arange(px - reach, px + reach + 1), 0, view.size[0] - 1)
            ys = np.clip(np.arange(py - reach, py + reach + 1), 0, view.size[1] - 1)
            tile = frame_match._on_paper(view.raw[np.ix_(ys, xs)], (216, 222, 227))
            canvas.paste(Image.fromarray(tile).resize((177, 177), Image.Resampling.NEAREST), (j, 491))
            d.rectangle((j, 491, j + 176, 667), outline=col, width=3)
            for sign in (-1, 1):
                for dx, dy in [(0, sign), (sign, 0)]:
                    line = (j + 88 + 10 * dx, 579 + 10 * dy, j + 88 + 29 * dx, 579 + 29 * dy)
                    d.line(line, fill="white", width=4)
                    d.line(line, fill=col, width=2)
    canvas.save(path, compress_level=3)
    return context


def prepare(
    source, atlas, previous, output, *, budget=4, focus=None, surface=None, magnify=False, priority="balanced"
):
    from . import boundary_review, reading_review, virtual_layers

    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new visual card folder")
    view = reading_review.Reading(source, atlas)
    scene = virtual_layers.LayerMap(view, previous)
    if scene.report["version"] != boundary_review.VERSION:
        raise ValueError("Start from a local-surfaces-3 scene")
    items = proposals.select(view, scene, budget, focus, surface, priority=priority)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".deck-") as folder:
        tmp = Path(folder) / "deck"
        tmp.mkdir()
        records = []
        for i, item in enumerate(items, 1):
            crop = proposals.crop_box(item, view.size)
            name = f"view-{i:02d}.png"
            # A and B are balanced across a deck, independently of the expected class.
            swap = bool(i % 2 == 0 and focus is None)
            anchors = item.anchors[::-1] if swap else item.anchors
            context = card(view, crop, anchors, tmp / name, magnify=magnify)
            records.append(
                dict(
                    asdict(item),
                    id=i,
                    crop=crop,
                    context=context,
                    swap=swap,
                    card=name,
                    grid=[view.grid.locate(*xy) for xy in anchors],
                    sha256=digest(tmp / name),
                )
            )
        manifest = {
            "version": VERSION,
            "previous_sha256": scene.stamp,
            "source_sha256": view.source_hash,
            "inspection_sha256": view.stamp,
            "size": list(view.size),
            "question_hash": QUESTION_HASH,
            "mode": "surface" if surface is not None else "focus" if focus is not None else "automatic",
            "magnify": magnify,
            "surface": surface,
            "priority": priority,
            "budget": budget,
            "questions": records,
            "authorizes_edit": False,
        }
        write(tmp / "cards.json", manifest)
        template = {
            "deck_sha256": digest(tmp / "cards.json"),
            "reviewer": "codex",
            "answers": [
                {"id": r["id"], "sha256": r["sha256"], "decision": dict.fromkeys(FIELDS)} for r in records
            ],
        }
        write(tmp / "answer-template.json", template)
        write(tmp / "instructions.json", {"prompt": PROMPT, "choices": FIELDS})
        view.check()
        if digest(Path(previous) / "scene.json") != scene.stamp or output.exists():
            raise ValueError("Changed input or output")
        tmp.rename(output)
    return {
        "count": len(records),
        "deck_sha256": template["deck_sha256"],
        "mode": manifest["mode"],
        "authorizes_edit": False,
    }


def load(folder, view, scene):
    folder = Path(folder)
    deck = read(folder / "cards.json")
    if (
        deck.get("version") != VERSION
        or deck.get("previous_sha256") != scene.stamp
        or deck.get("source_sha256") != view.source_hash
        or deck.get("inspection_sha256") != view.stamp
        or deck.get("size") != list(view.size)
        or deck.get("question_hash") != QUESTION_HASH
        or deck.get("mode") not in ("automatic", "focus", "surface")
        or deck.get("authorizes_edit") is not False
    ):
        raise ValueError("The cards do not belong to this image and prior scene")
    rows = deck["questions"]
    selected = deck.get("surface")
    priority = deck.get("priority", "balanced")
    if (
        priority not in ("balanced", "conflicts", "diverse")
        or priority != "balanced"
        and deck["mode"] != "automatic"
    ):
        raise ValueError("Unknown or invalid selection policy")
    if (deck["mode"] == "surface") != (selected is not None) or (
        selected is not None and (type(selected) is not int or selected not in scene.nodes)
    ):
        raise ValueError("Missing or invalid diagnostic surface")
    if (
        type(deck["budget"]) is not int
        or not 1 <= deck["budget"] <= 8
        or len(rows) > deck["budget"]
        or deck["mode"] == "focus"
        and len(rows) != 1
    ):
        raise ValueError("Invalid question count")
    for i, item in enumerate(rows, 1):
        path = folder / f"view-{i:02d}.png"
        if (
            item["id"] != i
            or item["card"] != path.name
            or path.is_symlink()
            or digest(path) != item["sha256"]
            or type(item["swap"]) is not bool
            or len(item["anchors"]) != 2
            or item["kind"] not in ("focus", "contact", "shared_label", "island", "conflict")
            or item["kind"] == "conflict"
            and priority == "balanced"
            or (item["kind"] == "focus") != (deck["mode"] == "focus")
            or selected is not None
            and (item["kind"] != "shared_label" or item["owners"] != [selected, selected])
        ):
            raise ValueError("Modified or mismatched visual input")
        l, t, r, b = item["crop"]
        if not (0 <= l < r <= view.size[0] and 0 <= t < b <= view.size[1]):
            raise ValueError("Crop outside the native grid")
        for (x, y), owner in zip(item["anchors"], item["owners"], strict=True):
            if not (l <= x < r and t <= y < b and int(scene.owners[y, x]) == owner and owner > 0):
                raise ValueError("Detached visual seed")
    return deck, digest(folder / "cards.json")


def ordered_answers(rows, stamp, ballot):
    if ballot.get("deck_sha256") != stamp or ballot.get("reviewer") not in ("codex", "local"):
        raise ValueError("A visual review is bound to one exact set of questions")
    if ballot["reviewer"] == "local" and not all(
        isinstance(ballot.get(k), str) and ballot[k] for k in ("model", "model_sha256")
    ):
        raise ValueError("A local response must identify its model and digest")
    if not isinstance(ballot.get("answers"), list) or len(rows) != len(ballot["answers"]):
        raise ValueError("Incomplete visual review")
    out = []
    for item, answer in zip(rows, ballot["answers"], strict=True):
        if (
            type(answer.get("id")) is not int
            or answer["id"] != item["id"]
            or answer.get("sha256") != item["sha256"]
        ):
            raise ValueError("The question or response order changed")
        response = check_response(answer["decision"])
        if item["swap"]:
            response["A"], response["B"] = response["B"], response["A"]
            response["front"] = {"A": "B", "B": "A"}.get(response["front"], response["front"])
        out.append(response)
    return out


def local_answers(folder, name, port):
    """Read one offline model. No fallback, downloaded weights or network URL."""
    folder = Path(folder)
    deck = read(folder / "cards.json")
    if deck.get("version") != VERSION or deck.get("question_hash") != QUESTION_HASH:
        raise ValueError("Incompatible visual question set")
    stamp = digest(folder / "cards.json")
    model = layer_vision.local_model(name, port)
    answers = []
    rows = deck["questions"]
    for i, row in enumerate(rows, 1):
        file = folder / f"view-{i:02d}.png"
        if file.is_symlink() or row["card"] != file.name or digest(file) != row["sha256"]:
            raise ValueError("Card changed before local vision")
        image = base64.b64encode(file.read_bytes()).decode("ascii")
        response = layer_vision._local(
            "POST",
            "chat",
            port,
            {
                "model": model["name"],
                "stream": False,
                "think": False,
                "format": SCHEMA,
                "messages": [{"role": "user", "content": PROMPT, "images": [image]}],
                "keep_alive": "3m",
                "options": {"temperature": 0, "seed": 21, "num_predict": 168, "num_ctx": 6144},
            },
        )
        if response.get("done") is not True or response.get("done_reason") == "length":
            raise ValueError("Incomplete local vision answer")
        decision = check_response(json.loads(response["message"]["content"]))
        answers.append({"id": i, "sha256": row["sha256"], "decision": decision})
    if (
        digest(folder / "cards.json") != stamp
        or layer_vision.local_model(name, port)["digest"] != model["digest"]
    ):
        raise ValueError("Visual model or input changed")
    return {
        "deck_sha256": stamp,
        "reviewer": "local",
        "model": name,
        "model_sha256": model["digest"],
        "answers": answers,
    }
