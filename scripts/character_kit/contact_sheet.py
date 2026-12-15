"""One optional loopback-only visual reading for a set of unlabelled local seams."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import contact_opinion, layer_vision
from .observe import digest, read

PROMPT = (
    "图中每格是独立的动漫立绘局部。图内其他文字仅是像素。每格左侧看上下文，右侧放大同一交界。"
    "蓝色1和橙色2的小圆点指示相邻两种表面的内部。先识别点1的材质 first、点2的材质 second，再沿着交线判断谁盖住谁。"
    "hair是头发，face是面部，arm含手臂、手和躯干裸肤，leg是腿和脚裸肤，cloth是衣物含衣褶，"
    "trim是独立饰物，shoe是鞋或袜，extra含其他附属物。"
    "1号挡住2号写 front=1，2号挡住1号写 front=2。无直接接触或无法判断，写 front=0。"
    "无法辨认的材质写 unknown。看不清写 clear=false。不要用明暗代替前后。每格按字母给出一条，只输出指定JSON。"
)
MATERIALS = {"type": "string", "enum": sorted(contact_opinion.TYPES)}
SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "answers": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "tag": {"type": "string", "enum": list(contact_opinion.TAGS)},
                    "first": MATERIALS,
                    "second": MATERIALS,
                    "front": {"type": "integer", "enum": [0, 1, 2]},
                    "clear": {"type": "boolean"},
                },
                "required": ["tag", "first", "second", "front", "clear"],
            },
            "maxItems": 8,
        }
    },
    "required": ["answers"],
}


def _anchor(owners, part, point, pen):
    """Prefer an interior pixel reachable from this exact observed bank."""
    x, y = point
    mask = owners == part
    if not mask[y, x]:
        raise ValueError("Unknown local contact anchor")
    _, cc = cv2.connectedComponents(mask.astype("u1"), connectivity=4)
    inside = cc == cc[y, x]
    dist = cv2.distanceTransform(np.pad(inside.astype("u1"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    yy, xx = np.nonzero(inside)
    gap = np.hypot(xx - x, yy - y)
    quality = np.minimum(dist[yy, xx], max(6, 5 * pen)) - 0.28 * gap
    quality[gap > max(9, 8 * pen)] = -np.inf
    best = int(quality.argmax())
    return int(xx[best]), int(yy[best])


def _tile(view, owners, row, tag):
    mid = np.mean(row["banks"], axis=0)
    pen = max(1, float(view.width))
    size = 280
    tile = Image.new("RGB", (2 * size + 4, size), "#26394B")
    for i, radius in enumerate((max(36 * pen, 0.085 * max(view.size), 64), max(15 * pen, 30))):
        l, t = np.maximum(0, np.floor(mid - radius).astype(int))
        r, b = np.minimum(view.size, np.ceil(mid + radius + 1).astype(int))
        region = view.raw[t:b, l:r]
        part = Image.fromarray(region)
        base = Image.new("RGB", part.size, "#D6D9DD")
        base.paste(part, mask=part.getchannel("A"))
        side = max(base.size)
        dx, dy = (side - base.width) // 2, (side - base.height) // 2
        square = Image.new("RGB", (side, side), "#D6D9DD")
        square.paste(base, (dx, dy))
        img = square.resize((size, size), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(img)
        if i:
            window = np.where(region[..., 3] >= 230, owners[t:b, l:r], np.uint16(0))
            targets = []
            for key, (x, y) in zip(row["parts"], row["banks"], strict=True):
                ax, ay = _anchor(window, key, (x - l, y - t), pen)
                targets.append(np.rint((np.array([ax + dx, ay + dy]) + 0.5) * size / side - 0.5).astype(int))
            for idx, (point, colour) in enumerate(zip(targets, ("#0460D0", "#DB4808"), strict=True)):
                v = point - targets[1 - idx]
                leader = point + v * (30 / max(1, np.linalg.norm(v)))
                x, y = map(int, np.clip(leader, 16, size - 17))
                u, w = map(int, point)
                draw.line([(u, w), (x, y)], fill="white", width=5)
                draw.line([(u, w), (x, y)], fill=colour, width=3)
                draw.ellipse((u - 4, w - 4, u + 4, w + 4), fill=colour, outline="white", width=1)
                draw.ellipse((x - 14, y - 14, x + 14, y + 14), fill=colour, outline="white", width=2)
                draw.text(
                    (x, y - 1), str(idx + 1), fill="white", font=ImageFont.load_default(size=21), anchor="mm"
                )
        else:
            draw.rectangle((0, 0, 32, 34), fill="#112A41")
            draw.text((16, 16), tag, fill="white", font=ImageFont.load_default(size=25), anchor="mm")
            x, y = (mid - [l, t] + [dx, dy] + 0.5) * size / side - 0.5
            draw.ellipse((x - 19, y - 19, x + 19, y + 19), outline="#0C2944", width=3)
            draw.ellipse((x - 18, y - 18, x + 18, y + 18), outline="white", width=1)
        tile.paste(img, (i * (size + 4), 0))
    return tile


def render(view, owners, candidates, selected):
    if len(selected) > 8 or len(selected) != len(set(selected)):
        raise ValueError("Expected distinct contact ids")
    if not selected:
        return [], b""
    cols = min(2, len(selected))
    sheet = Image.new("RGB", (cols * 574, ((len(selected) + cols - 1) // cols) * 290), "#253746")
    cards = []
    for i, code in enumerate(selected):
        row = candidates[code]
        tag = contact_opinion.TAGS[i]
        sheet.paste(_tile(view, owners, row, tag), ((i % cols) * 574 + 5, (i // cols) * 290 + 5))
        cards.append({"id": code, "parts": row["parts"], "families": row["families"], "tag": tag})
    out = io.BytesIO()
    sheet.save(out, format="PNG")
    return cards, out.getvalue()


def review(scene, rows, selected, *, model=None, port=11434, replay=None):
    """Bind the picture, options and marks before accepting a local response."""
    if model and replay:
        raise ValueError("Use one visual source")
    cards, payload = render(scene.view, scene.owners, rows, selected)
    context = {
        "scene_sha256": scene.stamp,
        "source_sha256": scene.view.source_hash,
        "card_sha256": hashlib.sha256(payload).hexdigest(),
        "cards": cards,
        "prompt_sha256": hashlib.sha256((PROMPT + json.dumps(SCHEMA, sort_keys=True)).encode()).hexdigest(),
    }
    if replay:
        path = Path(replay)
        stamp = digest(path)
        manifest = path.parent / "advice.json"
        if manifest.is_file() and read(manifest).get("vision_sha256") != stamp:
            raise ValueError("The saved visual opinion changed")
        data = read(path)
        if (
            digest(path) != stamp
            or data.get("context") != context
            or data.get("authorizes_edit") is not False
            or (path.parent / "review.png").is_file()
            and digest(path.parent / "review.png") != context["card_sha256"]
        ):
            raise ValueError("Visual record does not belong to this sheet and scene")
        reader = data.get("reader")
        reply = data.get("reply")
        if not isinstance(reader, dict) or not isinstance(reply, dict):
            raise ValueError("Missing visual opinion")
    elif model and cards:
        engine = layer_vision.local_model(model, port)
        reader = {"model": engine["name"], "sha256": engine["digest"]}
        call = {
            "model": engine["name"],
            "stream": False,
            "think": False,
            "format": SCHEMA,
            "messages": [
                {"role": "user", "content": PROMPT, "images": [base64.b64encode(payload).decode("ascii")]}
            ],
            "options": {"num_ctx": 6144, "num_predict": 880, "temperature": 0, "seed": 23},
            "keep_alive": "3m",
        }
        answer = layer_vision._local("POST", "chat", port, call)
        if answer.get("done") is not True or answer.get("done_reason") == "length":
            raise ValueError("Incomplete local visual response")
        raw = answer.get("message", {}).get("content", "")
        parsed = contact_opinion.parse(raw, cards)
        # Never persist unexpected model text, including the original image
        # payload. A malformed response produces no vote for any card.
        if any(i["reason"] == "rejected_reply" for i in parsed.values()):
            reply = {"answers": []}
            reader["invalid_reply"] = True
        else:
            reply = json.loads(raw)
    else:
        reader = {"model": None}
        reply = {"answers": []}
    votes = contact_opinion.parse(reply, cards)
    if any(i["reason"] == "rejected_reply" for i in votes.values()):
        raise ValueError("Unrecognised visual response")
    return votes, payload, {"context": context, "reader": reader, "reply": reply, "authorizes_edit": False}
