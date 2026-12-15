"""Optional read-only evidence from independent contacts in the same drawing.

Only previously undecided contacts are eligible. An inferred direction is
published as a separate hypothesis, never as a new mask or writing permission.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy, deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import (
    contact_choices,
    contact_context,
    contact_examples,
    contact_extent,
    contact_prior,
    contact_sheet,
    occlusion_banks,
    occlusion_pass,
    reading_review,
    scene_order,
    scene_pass,
    virtual_layers,
)
from .observe import digest, read, write

VERSION = "contact-advice-1"


def _profile(layers, parts, names):
    votes = {
        parts[names.index(r["front"])]
        for r in layers
        if r["strength"] == "clear" and {r["front"], r["back"]} == set(names)
    }
    return {"front": votes.pop(), "confidence": 0.5} if len(votes) == 1 else None


def _optical(m, cue):
    """Estimate local support without referring to a previous verdict.

    The depth step already has its within-surface slope removed. Require
    the sign to recur and the effect to exceed the typical scatter. A
    weak effect can corroborate a different family but cannot lead alone.
    """
    a, b = m["parts"]
    edge, soft = scene_order._edge(m)
    if soft or m["paired"] < 4 or m.get("obstruction"):
        return None
    values = []
    if m["cast"]:
        values.append((m["cast"]["front"], 0.8, "cast"))
    if cue and cue["front"] and cue["scales"] >= 2:
        values.append((cue["front"], min(0.75, cue["confidence"]), "stroke"))
    step, noise, n, consensus = abs(m["step"]), max(m["noise"], 0.003), m["paired"], m["consensus"]
    if n >= 7 and consensus >= 0.73 and edge >= 0.32 and step >= 0.008 and step > noise:
        z = step * np.sqrt(n) / (1.2533 * noise)
        if z >= 2.6:
            weight = 0.6 * edge + 0.4 * (2 * consensus - 1)
            values.append(
                (a if m["step"] > 0 else b, min(0.84, weight * min(1.0, z / 5)), "slope_corrected_depth")
            )
    if not values:
        return None
    if len({i[0] for i in values}) != 1:
        return {"front": None, "confidence": 0.0, "reason": "conflicting_measurements"}
    key, w, reason = max(values, key=lambda x: x[1])
    return {"front": int(key), "confidence": round(float(w), 4), "reason": reason}


def _extent(view, owners, m):
    x, y = np.mean(m["banks"], axis=0)
    pad = max(27, round(14 * view.width))
    l, t = max(0, int(x) - pad), max(0, int(y) - pad)
    sl = np.s_[t : int(y) + pad + 2, l : int(x) + pad + 2]
    ids = np.where(view.raw[sl][..., 3] >= 230, owners[sl], np.uint16(0))
    from .reading_paint import LINE

    hint = contact_extent.estimate(
        ids,
        view["paint"][sl] == LINE,
        m["parts"],
        (np.asarray(m["banks"]) - [l, t]).tolist(),
        float(view.width),
    )
    # A hole in a cloth panel and an appliqué can share exactly this shape.
    if hint["reason"] == "enclosed_island":
        hint = dict(hint, confidence=min(0.55, hint["confidence"]))
    return hint


def survey(scene):
    """Match an existing contact before deriving any supporting examples."""
    view = scene.view
    examples = contact_examples.select(scene.rows)
    tags = {key: item["material"] for key, item in scene.nodes.items()}
    by_pair = defaultdict(list)
    for row in scene.rows:
        pair = tuple(sorted(row["parts"]))
        names = [tags[k] for k in pair]
        if (
            row["front"] is None
            and row["cue"] != "local_cycle"
            and len(set(names)) == 2
            and not set(names) & {"outside", "unknown"}
        ):
            by_pair[pair].append(row)
    native = occlusion_banks.collect(scene.owners, view.raw[..., 3])
    extent = max(12 * view.width, 0.012 * max(view.size))
    result = {}
    for pair, rows in sorted(by_pair.items()):
        if pair not in native:
            continue
        names = [tags[k] for k in pair]
        peer = contact_prior.estimate(pair, names, examples, scene.fragments)
        prior = _profile(scene.world.answer["profile"]["layers"], pair, names)
        for window in occlusion_banks.windows(pair, native[pair], rows, view.size[0], view.width, extent):
            if window.row is None:
                continue
            key = window.row["id"]
            m, cue = occlusion_banks.inspect(view, scene.owners, window)
            if (
                m["samples"] < 6
                or m["paired"] < 3
                or m["obstruction"]
                or (m["ink"] < 0.15 and m["delta_e"] < 4)
                or (
                    cue
                    and cue["reason"] in ("competing_evidence", "competing_scales", "optical_disagreement")
                )
            ):
                continue
            if key in result:
                raise ValueError("A contact cannot have two visual assignments")
            shape = _extent(view, scene.owners, m)
            local = _optical(m, cue)
            centre = np.mean(m["banks"], axis=0)
            result[key] = {
                "id": key,
                "parts": list(pair),
                "families": names,
                "banks": m["banks"],
                "grid": window.row["grid"],
                "samples": m["samples"],
                "paired": m["paired"],
                "ink": m["ink"],
                "delta_e": m["delta_e"],
                "xy": ((centre + 0.5) / view.size).tolist(),
                "peer_confidence": peer["confidence"],
                "shape_confidence": shape["confidence"],
                "peers": peer,
                "extent": shape,
                "profile": prior,
                "local": local,
            }
    return result, len(examples)


def decide(item, visual):
    """Disagreements on the visible materials require identity review first."""

    def abstain(reason):
        return {"front": None, "confidence": 0.0, "reason": reason, "conflict": True, "sources": []}

    if visual and visual["disagreement"]:
        return abstain("review_material")
    if item["extent"].get("reason") == "competing_evidence":
        return abstain("conflicting_shape")
    if (item["local"] or {}).get("reason") == "conflicting_measurements":
        return abstain("conflicting_measurements")
    local = item["local"]
    if local and local["reason"] == "stroke" and item["extent"]["front"] is not None:
        if local["front"] != item["extent"]["front"]:
            return abstain("conflicting_shape")
        local = None  # both measurements depend on the same drawn contour
    answer = contact_context.combine(
        item["parts"], item["extent"], item["peers"], item["profile"], visual, local
    )
    if answer["front"] and answer["conflict"]:
        return abstain("disputed_direction")
    if answer["front"] and answer["confidence"] < 0.65:
        return abstain("insufficient_consensus")
    return answer


def _overlay(scene, entries):
    """No contact creation, id changes, extra mask or permission changes."""
    candidate = copy(scene)
    candidate.rows = deepcopy(scene.rows)
    rows = {r["id"]: r for r in candidate.rows}
    pending = []
    for key, item in entries.items():
        row = rows[key]
        if row["front"] is not None or set(row["parts"]) != set(item["parts"]):
            raise ValueError("Advice applies to undecided original contacts only")
        (x, y), (u, v) = item["banks"]
        if (
            abs(x - u) + abs(y - v) != 1
            or not (
                0 <= x < scene.view.size[0]
                and 0 <= y < scene.view.size[1]
                and 0 <= u < scene.view.size[0]
                and 0 <= v < scene.view.size[1]
            )
            or [int(scene.owners[y, x]), int(scene.owners[v, u])] != item["parts"]
            or min(scene.view.raw[y, x, 3], scene.view.raw[v, u, 3]) < 230
        ):
            raise ValueError("Missing physical contact in suggestion")
        if item["decision"]["front"]:
            front = item["decision"]["front"]
            if front not in item["parts"]:
                raise ValueError("Unknown proposed front")
            witness = {k: item[k] for k in ("banks", "parts", "samples", "paired", "decision")}
            pending.append((row, (front, "same_drawing_advice"), witness))
    changes = occlusion_pass._commit(candidate.rows, pending)
    for c in changes:
        entries[c["id"]]["accepted"] = c["accepted"]
    virtual_layers._check_cycles(candidate.rows)
    return candidate


def assess(scene, *, model=None, port=11434, replay=None, limit=6):
    if scene.report["version"] != scene_pass.OCCLUSION:
        raise ValueError("Provide a verified sixth version scene")
    if type(limit) is not int or not 0 <= limit <= 8:
        raise ValueError("Choose a limit from 0 to 8")
    if model and replay:
        raise ValueError("Choose either live or frozen vision")
    entries, n_examples = survey(scene)
    use_cards = bool(model)
    if replay:
        metadata = read(Path(replay))
        use_cards = bool((metadata.get("context") or {}).get("cards"))
    chosen = contact_choices.choose(list(entries.values()), limit) if use_cards else []
    votes, board, observation = contact_sheet.review(
        scene, entries, chosen, model=model, port=port, replay=replay
    )
    for key, item in entries.items():
        item["visual"] = votes.get(key)
        item["decision"] = decide(item, votes.get(key))
        item["accepted"] = False
    overlay = _overlay(scene, entries)
    summary = {
        "reference_examples": n_examples,
        "eligible": len(entries),
        "visual_cards": len(chosen),
        "advised": sum(bool(i["accepted"]) for i in entries.values()),
        "reasons": dict(Counter(i["decision"]["reason"] for i in entries.values())),
    }
    report = {
        "version": VERSION,
        "scene_sha256": scene.stamp,
        "read_only": True,
        "authorizes_edit": False,
        "summary": summary,
        "contacts": list(entries.values()),
    }
    return overlay, report, board, observation


def run(source, inspection, folder, output, *, model=None, port=11434, replay=None, limit=6, pairs=()):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new advice directory")
    view = reading_review.Reading(source, inspection)
    scene = virtual_layers.LayerMap(view, folder)
    review, data, board, observations = assess(scene, model=model, port=port, replay=replay, limit=limit)
    data["queries"] = [{"original": scene.pair(*pair), "advice": review.pair(*pair)} for pair in pairs]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".advice-", dir=output.parent) as temp:
        path = Path(temp) / "results"
        path.mkdir()
        if board:
            (path / "review.png").write_bytes(board)
        write(path / "vision.json", observations)
        data["vision_sha256"] = digest(path / "vision.json")
        write(path / "advice.json", data)
        view.check()
        if digest(scene.path / "scene.json") != scene.stamp or output.exists():
            raise ValueError("Scene or destination changed")
        path.rename(output)
    return {k: v for k, v in data.items() if k != "contacts"}
