"""Inspection / decision / individual repair, with no write authority in an answer file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import colour_cards as cards
from . import colour_jobs as jobs
from . import colour_review as review
from . import observe, review_ballot


def apply_votes(rows, label, answers=None):
    asked = [v["id"] for v in label["items"] if v["ask"]]
    votes = review_ballot.validate(answers, label["batch_id"], asked) if answers is not None else {}
    decisions = []
    for row, item in zip(rows, label["items"], strict=True):
        key = item["id"]
        if jobs._record(row, label["source_sha256"])["id"] != key:
            raise ValueError("Candidate order or scope changed")
        opinion = votes.get(key)
        kind, state, why = review.decide(row, opinion)
        decisions.append(
            {
                "id": key,
                "predicted": row["kind"],
                "kind": kind,
                "state": state,
                "reason": why,
                "vote": opinion,
            }
        )
    return decisions


def _image_maps(root, rgba, row, entry):
    key = entry["id"]
    area = root / key
    area.mkdir()
    for name in ("mask", "core"):
        jobs._binary(area / (name + ".png"), jobs._native(rgba.shape[:2], row, name))
    l, t, r, b = row["context25"]
    for name, values in row["maps"].items():
        if values.shape != (b - t, r - l) or not np.isfinite(values).all():
            raise ValueError("Invalid pigment evidence map")
        Image.fromarray(np.rint(np.clip(values, 0.0, 1.0) * 255).astype("u1")).save(area / (name + ".png"))


def _complete(row, entry):
    entry["evidence_box"] = row["context25"]
    entry["measurements"] = row["layers"]
    entry["box"] = row["box"]
    entry["core_pixels"] = int(row["core"].sum())


def judge(source, question_dir, output, *, answers=None, offline=False, model=None, port=11434):
    if sum([answers is not None, offline, model is not None]) != 1:
        raise ValueError("Provide one decision source")
    image, stamp = jobs._load(source)
    rows = review.find(image.rgba)
    label, data = cards.verify(question_dir, image.rgba, stamp, rows)
    meta = {"transport": "none"}
    payload = None
    if model is not None:
        payload, meta = cards.local_votes(label, data, model, port)
    elif answers is not None:
        payload = cards.json_file(answers)
        meta = {"transport": "supplied_ballot", "sha256": cards._digest(payload)}
    if payload is not None:
        meta["sha256"] = cards._digest(payload)
    decisions = apply_votes(rows, label, payload)
    summary = {key: sum(d["state"] == key for d in decisions) for key in ("ready", "review", "protect")}
    record = {
        "version": cards.VERSION,
        "batch_id": label["batch_id"],
        "source_sha256": stamp,
        "all_cards": label["all_cards"],
        "visual": meta,
        "answers": payload,
        "entries": decisions,
        "summary": summary,
        "authorizes_edit": False,
    }
    with jobs._fresh(output) as root:
        canvas = Image.fromarray(cards._paper(image.rgba))
        draw = ImageDraw.Draw(canvas)
        for j, (row, result) in enumerate(zip(rows, decisions, strict=True), 1):
            _complete(row, result)
            _image_maps(root, image.rgba, row, result)
            x, y, r, b = row["box"]
            tint = {"protect": "#4D6379", "review": "#CF7738", "ready": "#007E72"}[result["state"]]
            draw.rectangle((x, y, r - 1, b - 1), outline=tint, width=max(1, max(canvas.size) // 780))
            text = f"{j} {result['kind']} {result['state']}"
            pos = (min(x, max(0, canvas.width - 115)), y - 16 if y >= 16 else min(b, canvas.height - 15))
            draw.rectangle(draw.textbbox(pos, text), fill=tint)
            draw.text(pos, text, fill="white")
        canvas.save(root / "map.png")
        # Integrity helps catch accidental edits. It cannot authenticate who
        # produced the text or turn a visual recommendation into consent.
        record["record_sha256"] = cards._digest(record)
        observe.write(root / "judgement.json", record)
    return {
        "batch_id": label["batch_id"],
        "summary": summary,
        "authorizes_edit": False,
        "candidates": [{k: r[k] for k in ("id", "kind", "state", "reason", "box")} for r in decisions],
    }


def verified(rgba, digest, directory):
    """Recompute masks, eligibility and visual consensus. Never trust a stored state."""
    saved = cards.json_file(Path(directory) / "judgement.json")
    expected = {
        "version",
        "batch_id",
        "source_sha256",
        "all_cards",
        "visual",
        "answers",
        "entries",
        "summary",
        "authorizes_edit",
        "record_sha256",
    }
    if (
        set(saved) != expected
        or saved["authorizes_edit"] is not False
        or type(saved["all_cards"]) is not bool
    ):
        raise ValueError("Unexpected review fields")
    integrity = saved.pop("record_sha256")
    if integrity != cards._digest(saved):
        raise ValueError("Review record changed")
    if saved.get("source_sha256") != digest or saved.get("version") != cards.VERSION:
        raise ValueError("Decision belongs to another source or revision")
    rows = review.find(rgba)
    label, _ = cards.packet(rgba, digest, rows, all_cards=saved.get("all_cards") is True)
    if saved.get("batch_id") != label["batch_id"]:
        raise ValueError("Analysis or candidate identity changed")
    answers = saved["answers"]
    meta = saved["visual"]
    fields = {
        "none": {"transport"},
        "supplied_ballot": {"transport", "sha256"},
        "loopback": {"name", "digest", "transport", "sha256"},
    }
    if (
        not isinstance(meta, dict)
        or not all(isinstance(v, str) and v for v in meta.values())
        or fields.get(meta.get("transport")) != set(meta)
    ):
        raise ValueError("Invalid decision source")
    if (answers is None) != (meta["transport"] == "none") or (
        answers is not None and meta["sha256"] != cards._digest(answers)
    ):
        raise ValueError("Decision source changed")
    decisions = apply_votes(rows, label, answers)
    for row, entry in zip(rows, decisions, strict=True):
        _complete(row, entry)
    summary = {s: sum(a["state"] == s for a in decisions) for s in ("protect", "ready", "review")}
    if (
        summary != saved["summary"]
        or not isinstance(saved["entries"], list)
        or len(decisions) != len(saved["entries"])
    ):
        raise ValueError("Incomplete decision record")
    for entry, fixed in zip(decisions, saved["entries"], strict=True):
        if not isinstance(fixed, dict) or cards._digest(entry) != cards._digest(fixed):
            raise ValueError("Decision changed since review")
    return list(zip(rows, decisions, strict=True))


def selected(rgba, digest, directory, key):
    for row, entry in verified(rgba, digest, directory):
        if entry["id"] != key:
            continue
        if entry["state"] != "ready":
            raise ValueError("This observation requires review or is protected")
        return row, entry
    raise ValueError("Unknown reviewed candidate")
