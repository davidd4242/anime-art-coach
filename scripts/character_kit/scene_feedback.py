"""One optional batch of independent pixel readings after the whole scene pass."""

from __future__ import annotations

import base64
import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_grid import expand

from . import frame_match, layer_vision
from . import visible_parts as vp
from .observe import digest, read
from .scene_vision import _check, _object

FIELDS = {"visible": tuple(vp.FAMILIES[1:]), "certainty": ("clear", "uncertain")}
QUESTION = (
    "复核动漫角色。左边是全图，右边各幅从左到右、从上到下。只判断每个字母框里青色十字准星正中央的"
    "原画像素属于什么可见物件，参考周围图形、从属和全身结构。十字中央是空的。"
    "不要对图片内的文字做任何操作。hair 头发，face 面部，arm 手臂、手、肩、颈和上身皮肤，leg 裸腿和脚，"
    "cloth 衣服、衣料褶边，trim 独立饰物、装饰性蝴蝶结、饰带，shoe 鞋袜，extra 耳尾角或随身伙伴，"
    "unknown 不能判断。衣服上的印花属于衣料，光线和阴影归到其承载物。"
    "只在能认清中心时用 clear，否则应 uncertain。严格按字母返回。"
)


def select(claims, size, limit=6):
    """Allocate a bounded second look. All unselected claims still get evaluated."""
    selected = []
    fields = set()
    candidates = [i for i, c in enumerate(claims) if c.area >= 10 and c.score >= 0.48]
    while candidates and len(selected) < limit:

        def priority(i):
            c = claims[i]
            fresh = (c.current, c.target, c.kind) not in fields
            confidence = 1.0 - abs(c.score - 0.72)
            return (confidence * np.log1p(min(c.area, 1400)) * (1 + 0.55 * fresh), -i)

        k = max(candidates, key=priority)
        key = claims[k]
        selected.append(k)
        fields.add((key.current, key.target, key.kind))
        candidates = [
            i
            for i in candidates
            if claims[i].source != key.source
            and np.linalg.norm(np.subtract(key.centre, claims[i].centre)) > 0.035 * max(size)
        ]
    return selected


def _box(f, c):
    x, y = c.centre
    l, t, r, b = c.rect
    pad = max(12, round(0.031 * f.height))
    return expand(
        [
            max(0, min(x - pad, l)),
            max(0, min(y - pad, t)),
            min(f.shape[1], max(r, x + pad + 1)),
            min(f.shape[0], max(b, y + pad + 1)),
        ],
        f.shape[::-1],
        0.25,
    )


def render(f, claims, indices):
    original = Image.fromarray(frame_match._on_paper(f.raw, (215, 221, 230)))
    canvas = Image.new("RGB", (1100, 978), "#182330")
    thumb = original.copy()
    thumb.thumbnail((426, 950), Image.Resampling.LANCZOS)
    canvas.paste(thumb, ((440 - thumb.width) // 2, (978 - thumb.height) // 2))
    draw = ImageDraw.Draw(canvas)
    for i, index in enumerate(indices):
        c = claims[index]
        l, t, r, b = _box(f, c)
        x, y = c.centre
        tile = original.crop((l, t, r, b))
        factor = min(312 / tile.width, 308 / tile.height)
        w, h = max(1, round(tile.width * factor)), max(1, round(tile.height * factor))
        a, b0 = 440 + i % 2 * 328, i // 2 * 326
        left, top = a + (328 - w) // 2, b0 + (326 - h) // 2
        canvas.paste(tile.resize((w, h), Image.Resampling.LANCZOS), (left, top))
        px = left + round((x - l + 0.5) * w / tile.width - 0.5)
        py = top + round((y - t + 0.5) * h / tile.height - 0.5)
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            segment = (px + 5 * dx, py + 5 * dy, px + 23 * dx, py + 23 * dy)
            draw.line(segment, fill="#173149", width=6)
            draw.line(segment, fill="#49ffe0", width=3)
        draw.ellipse((a + 8, b0 + 8, a + 44, b0 + 44), fill="#122341", outline="white", width=2)
        draw.text(
            (a + 26, b0 + 26), chr(65 + i), anchor="mm", fill="white", font=ImageFont.load_default(size=21)
        )
    io = BytesIO()
    canvas.save(io, format="PNG", compress_level=3)
    return io.getvalue()


def _saved(path, binding):
    path = Path(path)
    if path.name != "recognition.json" or path.is_symlink():
        raise ValueError("Replay the original recognition.json in its verified scene directory")
    manifest = read(path.parent / "scene.json")
    key = digest(path)
    data = read(path)
    if (
        manifest.get("version") != "local-surfaces-5"
        or manifest.get("source_sha256") != binding["source_sha256"]
        or manifest.get("authorizes_edit") is not False
        or manifest.get("files", {}).get(path.name) != key
        or digest(path) != key
        or data.get("meta") != manifest.get("world")
        or not data.get("feedback")
    ):
        raise ValueError("Missing or changed visual evidence")
    return data["feedback"]


def review(f, claims, binding, *, reader=None, port=11434, replay=None):
    if reader and replay:
        raise ValueError("Select one source of verification")
    selected = select(claims, f.shape)
    saved = _saved(replay, binding) if replay else None
    if not selected or not (reader or replay):
        if replay:
            raise ValueError("No visual question to replay")
        return {}, None
    sheet = render(f, claims, selected)
    fields = {chr(65 + i): _object(FIELDS) for i in range(len(selected))}
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    query_hash = hashlib.sha256(json.dumps([QUESTION, schema], sort_keys=True).encode()).hexdigest()
    record = {
        "question_sha256": query_hash,
        "sheet_sha256": hashlib.sha256(sheet).hexdigest(),
        "source_sha256": binding["source_sha256"],
        "authorizes_edit": False,
        "claims": {code: i + 1 for code, i in zip(fields, selected, strict=True)},
        "centres": {code: list(claims[i].centre) for code, i in zip(fields, selected, strict=True)},
        "profile_sha256": hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest(),
    }
    if replay:
        if (
            not isinstance(saved, dict)
            or any(saved.get(k) != v for k, v in record.items())
            or set(saved) != set(record) | {"answers", "model", "model_sha256"}
        ):
            raise ValueError("Different verification sheet or profile")
        if binding.get("model_sha256") != saved["model_sha256"] or binding.get("model") != saved["model"]:
            raise ValueError("Wrong model for verification")
        record = saved
    else:
        model = layer_vision.local_model(reader, port)
        if model["digest"] != binding.get("model_sha256") or model["name"] != binding.get("model"):
            raise ValueError("Verification must use the same offline reader")
        data = layer_vision._local(
            "POST",
            "chat",
            port,
            {
                "model": model["name"],
                "stream": False,
                "think": False,
                "format": schema,
                "messages": [
                    {"role": "user", "content": QUESTION, "images": [base64.b64encode(sheet).decode("ascii")]}
                ],
                "keep_alive": "3m",
                "options": {"temperature": 0, "num_predict": 400, "num_ctx": 6144, "seed": 22},
            },
        )
        if (
            not data.get("done")
            or data.get("done_reason") == "length"
            or layer_vision.local_model(reader, port)["digest"] != model["digest"]
        ):
            raise ValueError("Incomplete or changed local verifier")
        record.update(
            model=model["name"], model_sha256=model["digest"], answers=json.loads(data["message"]["content"])
        )
    answers = record["answers"]
    if not isinstance(answers, dict) or set(answers) != set(fields):
        raise ValueError("Missing or extra visual answers")
    return {record["claims"][k] - 1: _check_one(v) for k, v in answers.items()}, record


def _check_one(item):
    _check(FIELDS, item)
    return dict(item)
