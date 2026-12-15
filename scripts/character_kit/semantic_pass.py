"""Apply one frozen semantic ballot to one verified boundary scene."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path

import numpy as np

from . import (
    adaptive_order,
    boundary_review,
    junction_trace,
    layer_anatomy,
    layer_order,
    semantic_guard,
    semantic_order_guard,
    semantic_split,
)
from . import reading_paint as paint
from . import semantic_cards as cards
from . import visible_parts as vp
from .observe import digest, read, save, write
from .reading_review import _project, plane

VERSION = "local-surfaces-4"
FILES = ("semantic_cases.png", "semantics.json", "semantic_support.png")


def _attachment_support(split, vote, contact, front):
    """Measure the attachment separately from the language model's cue."""
    if split["state"] != "applied" or contact["samples"] < 6:
        return None
    if contact["families"][contact["parts"].index(front)] != "trim":
        return None
    if split.get("compact_attachment") and front == split["surface"] and vote["cue"] in ("attachment", "cut"):
        return "observed_limb_patch"
    if front != split["source"] or vote["cue"] != "attachment":
        return None
    if split.get("exterior_continuity"):
        return "exterior_host_continuity"
    if split.get("skin_palette") and split.get("opposing_skin_banks"):
        return "visible_through_opening"
    return None


def _order(view, owners, family, rows, entry, *, ink=None):
    """Only combine a visual order with an actual contact at this crossing."""
    vote = entry["decision"]
    (x, y), (u, v) = entry["anchors"]
    a, b = int(owners[y, x]), int(owners[v, u])
    if not a or not b or a == b:
        return "unseparated"
    if [vp.FAMILIES[family[y, x]], vp.FAMILIES[family[v, u]]] != [vote["A"], vote["B"]]:
        return "class_conflict"
    if (
        vote["confidence"] != "clear"
        or vote["front"] not in ("A", "B")
        or vote["cue"] in ("ambiguous", "print")
    ):
        return "abstain"
    front = a if vote["front"] == "A" else b
    where = np.array([(x + u) * 0.5, (y + v) * 0.5])
    candidates = [r for r in rows if set(r["parts"]) == {a, b}]
    if not candidates:
        return "no_direct_contact"

    def gap(row):
        return float(np.linalg.norm(np.mean(row["banks"], axis=0) - where))

    closest = min(candidates, key=gap)
    limit = min(0.08 * view.size[1], max(6 * view.width, 0.8 * np.hypot(x - u, y - v)))
    if gap(closest) > limit:
        return "not_local"
    entry["contact"] = closest["id"]
    if closest["front"] is not None:
        return "corroborated" if closest["front"] == front else "preserved_opposite"
    if closest["cue"] == "local_cycle":
        return "cycle"
    if any(r["front"] not in (None, front) and gap(r) <= gap(closest) + 3 * view.width for r in candidates):
        return "competing_contacts"
    # Do not use the new cut as evidence for itself. A shared-label
    # correction needs measured exterior pigment beyond the old mask.
    proof = [r for r in closest["evidence"] if r["source"] not in ("vision", "semantic", "scale")]
    opposed = [r for r in proof if r["front"] != front and r["weight"] >= 1]
    supporting = [r for r in proof if r["front"] == front]
    if opposed:
        return "contradicted"
    if closest.get("bank_review", {}).get("taper") and not any(
        r["source"] in ("cast", "bridge") for r in supporting
    ):
        return "pen_taper"
    if ink is not None and not closest.get("bank_review", {}).get("taper"):
        curve = junction_trace.trace(owners, ink, closest, view.width)
        entry["junction_fit"] = curve
        if curve["front"] is not None:
            if curve["front"] != front:
                return "conflicting_junction"
            # An angular contour vote and a fit to these same three
            # branches count only once, even if their signs agree.
            if not supporting and not any(p["source"] == "contour" for p in proof):
                supporting = [
                    {
                        "source": "contour",
                        "cue": "fitted_junction",
                        "front": front,
                        "weight": curve["confidence"],
                    }
                ]
    split = entry["split"]
    if not supporting:
        cue = _attachment_support(split, vote, closest, front)
        if not cue:
            return "no_independent_support"
        supporting = [{"source": "attachment", "cue": cue, "front": front, "weight": 1.1}]
    test = deepcopy(closest)
    if not any(r["front"] == front for r in proof):
        test["evidence"].extend(supporting)
    if any(r["source"] in ("vision", "semantic") for r in test["evidence"]):
        return "review_already_present"
    test["evidence"].append(
        {"source": "semantic", "cue": "visual_" + vote["cue"], "front": front, "weight": 1.31}
    )
    layer_order.decide(test)
    if test["front"] != front:
        return "insufficient_margin"
    test.update(review=True, visual_case=entry["id"])
    closest.update(test)
    return "resolved"


def _tally(answers, changes):
    return {
        "questions": len(answers),
        "new_pixels": sum(c["pixels"] for c in changes),
        "optical_pixels": sum(c["optical_pixels"] for c in answers),
        "glint_anchors": sum(int(item["glint"]) for c in answers for item in c["glints"]),
        "junction_checks": dict(Counter(c["junction_fit"]["reason"] for c in answers if "junction_fit" in c)),
        "split": dict(Counter(i["split"]["state"] for i in answers)),
        "order": dict(Counter(i["order"] for i in answers)),
    }


class Semantics:
    def __init__(self, mask, changes, answers, meta, observed):
        self.mask = mask
        self.observed = observed
        self.changes = changes
        self.answers = answers
        self.meta = meta

    def save(self, folder):
        data = {"meta": self.meta, "cases": self.answers, "changes": self.changes}
        save(folder / FILES[0], self.mask)
        save(folder / FILES[2], self.observed)
        write(folder / FILES[1], data)
        return self.meta

    @classmethod
    def load(cls, scene):
        data = read(scene.path / FILES[1])
        mask = plane(scene.path / FILES[0])
        observed = plane(scene.path / FILES[2])
        meta = data["meta"]
        if (
            mask.shape != scene.owners.shape
            or observed.shape != mask.shape
            or observed.dtype != np.uint8
            or np.any((mask != 0) & (observed != mask))
            or mask.dtype != np.uint16
            or meta != scene.report.get("semantics")
            or meta.get("authorizes_edit") is not False
            or meta.get("mode") not in ("focus", "automatic", "surface")
            or meta["previous_sha256"] != scene.boundaries.stamp
            or meta["reviewer"] not in ("codex", "local")
            or meta["counts"] != _tally(data["cases"], data["changes"])
        ):
            raise ValueError("Inconsistent semantic review")
        entries = data["cases"]
        areas = np.bincount(observed.ravel(), minlength=len(entries) + 1)
        if areas[1:].tolist() != [e["optical_pixels"] for e in entries]:
            raise ValueError("Visual support and native counts differ")
        if len(entries) > 8 or [n["id"] for n in entries] != list(range(1, len(entries) + 1)):
            raise ValueError("Invalid semantic question order")
        ids = set(np.unique(mask).tolist()) - {0}
        checks = {r["id"]: r for r in data["changes"]}
        if ids != set(checks) or len(ids) != len(data["changes"]):
            raise ValueError("Unaccounted semantic changes")
        table = {r["id"]: r for r in scene.rows}
        for entry in entries:
            cards.check_response(entry["decision"])
            if entry.get("authorizes_edit") is not False or entry.get("review") is not True:
                raise ValueError("Semantic results are read-only")
            if entry.get("order") == "resolved":
                seam = table.get(entry.get("contact"))
                if (
                    not seam
                    or seam.get("visual_case") != entry["id"]
                    or not seam["review"]
                    or seam["front"] is None
                ):
                    raise ValueError("No physical support for a semantic order")
            if (entry["split"]["state"] == "applied") != (entry["id"] in ids):
                raise ValueError("A visual decision lost its component")
        if not ids.issubset({e["id"] for e in entries}):
            raise ValueError("No matching visual question")
        for i in ids:
            d = checks[i]
            part = scene.nodes.get(d["surface"])
            m = mask == i
            if (
                not part
                or int(m.sum()) != d["pixels"]
                or not np.all(scene.owners[m] == d["surface"])
                or not np.all(scene.material[m] == d["material"])
                or not scene.veto[m].all()
            ):
                raise ValueError("Invalid semantic pixel assignment")
        if not set(np.flatnonzero(areas[1:]) + 1).issubset(ids):
            raise ValueError("Unbound optical support")
        return cls(mask, data["changes"], entries, meta, observed)

    def point(self, x, y):
        idx = int(self.observed[y, x])
        if not idx:
            for row in self.answers:
                if [x, y] in row["anchors"]:
                    return {
                        "case": row["id"],
                        "reader": self.meta["reviewer"],
                        "decision": row["decision"],
                        "split_status": row["split"]["state"],
                        "order_status": row["order"],
                        "reassigned": False,
                        "review": True,
                        "authorizes_edit": False,
                    }
            return None
        row = self.answers[idx - 1]
        return {
            "case": idx,
            "reader": self.meta["reviewer"],
            "old_surface": row["split"]["source"],
            "decision": row["decision"],
            "split_status": row["split"]["state"],
            "order_status": row["order"],
            "reassigned": bool(self.mask[y, x]),
            "review": True,
            "authorizes_edit": False,
        }


def validate(before, after):
    if (
        before.report["version"] != boundary_review.VERSION
        or after.report["version"] != VERSION
        or after.semantic.meta["previous_sha256"] != before.stamp
        or before.view.stamp != after.view.stamp
        or before.view.source_hash != after.view.source_hash
        or not np.array_equal(before.veto, after.boundaries.prior)
    ):
        raise ValueError("Wrong semantic parent")
    for rec in after.semantic.changes:
        left, top, right, bottom = rec["box"]
        sl = np.s_[top:bottom, left:right]
        support = after.semantic.observed[sl] == rec["id"]
        if int(support.sum()) != after.semantic.answers[rec["id"] - 1]["optical_pixels"] or not np.all(
            before.owners[sl][support] == rec["source"]
        ):
            raise ValueError("Optical support crossed its source surface or window")
    check = semantic_guard.validate_update(
        before.owners,
        before.material,
        before.veto,
        after.owners,
        after.material,
        after.veto,
        after.semantic.mask,
        semantic_split.protected(after.view, before),
        after.semantic.changes,
    )
    check["contacts"] = semantic_order_guard.validate_orders(
        before.rows, after.rows, before.owners, after.owners
    )
    return check


def evaluate(view, scene, marks, folder, answers):
    if scene.report["version"] != boundary_review.VERSION:
        raise ValueError("Provide a verified local-surfaces-3 scene")
    deck, stamp = cards.load(folder, view, scene)
    ballot = read(answers)
    votes = cards.ordered_answers(deck["questions"], stamp, ballot)
    observed = np.zeros(scene.owners.shape, "u1")
    owners, family, flags, ownership, mask, records, observations = semantic_split.revise(
        view, scene, deck["questions"], votes, observed=observed
    )
    prev = read(scene.path / "surfaces.json")
    splits = prev["new_surfaces"] + [
        {
            "id": r["surface"],
            "source_part": r["source"],
            "material": vp.FAMILIES[r["material"]],
            "pixels": r["pixels"],
        }
        for r in records
    ]
    bones = prev["skeleton"]
    shape = ownership.work_shape
    _, _, limbs, _ = layer_anatomy.supports(
        shape, np.asarray(shape[::-1]) / view.size, marks.get("joints", {})
    )
    nodes = layer_anatomy.inventory(view, family, owners, splits, bones, _project(limbs, view.size[::-1]))
    if records:
        rows = adaptive_order.refine(view, owners, family, scene.rows, nodes, marks, scene.arcs)
    else:
        rows = deepcopy(scene.rows)
    for row in rows:
        row.pop("vision_card", None)
        row.pop("vision_state", None)
    ink = view["paint"] == paint.LINE
    for entry in observations:
        entry["order"] = _order(view, owners, family, rows, entry, ink=ink)
    layer_order.local_dag(rows)
    linked = {r["id"]: r for r in rows}
    for entry in observations:
        if entry["order"] == "resolved" and linked[entry["contact"]]["front"] is None:
            entry["order"] = "cycle"
    meta = {
        "previous_sha256": scene.stamp,
        "deck_sha256": stamp,
        "answers_sha256": digest(Path(answers)),
        "question_hash": cards.QUESTION_HASH,
        "mode": deck["mode"],
        "priority": deck.get("priority", "balanced"),
        "reviewer": ballot["reviewer"],
        "counts": _tally(observations, records),
        "authorizes_edit": False,
    }
    if ballot["reviewer"] == "local":
        meta.update(model=ballot["model"], model_sha256=ballot["model_sha256"])
    obj = Semantics(mask, records, observations, meta, observed)
    boundary = boundary_review.Review(scene.boundaries.signals, scene.veto, scene.stamp)
    return family, owners, flags, splits, bones, nodes, scene.arcs, rows, ownership, boundary, obj
