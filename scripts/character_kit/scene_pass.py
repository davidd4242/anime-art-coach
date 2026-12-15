"""Whole-image recognition, then a separate, monotonic editing policy."""

from __future__ import annotations

import re
from copy import copy, deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from . import (
    boundary_review,
    hidden_curves,
    layer_anatomy,
    scene_challenge,
    scene_consensus,
    scene_contract,
    scene_feedback,
    scene_fields,
    scene_links,
    scene_regions,
    scene_vision,
    semantic_pass,
)
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp
from .observe import digest, read, save, write
from .reading_review import _project, plane

VERSION = "local-surfaces-5"
OCCLUSION = "local-surfaces-6"
VERSIONS = (VERSION, OCCLUSION)
FILES = ("recognition.json", "class_changes.png", "edit_lock.png", "scene_profile.json")


@dataclass(frozen=True)
class Settings:
    answer: dict
    models: Path | None = None
    verifier: str | None = None
    port: int = 11434
    feedback: Path | None = None
    lock: Path | None = None


@dataclass(frozen=True)
class OcclusionSettings:
    """A single review of the saved fifth pass. No new vision call or ballot."""

    models: Path | None = None
    lock: Path | None = None


def _locks(path, shape):
    if path is None:
        return np.zeros(shape, bool)
    with Image.open(path) as im:
        if im.size != shape[::-1] or im.mode not in ("1", "L") or getattr(im, "n_frames", 1) != 1:
            raise ValueError("Expected an original-size single-channel editing lock")
        return np.array(im.convert("L")) > 0


def _lift(obs, f, chosen, claims, *, edge_review=False):
    """Match native centres to their parent. No lock or permission is an argument."""
    shape = obs.owners.shape
    height, width = shape
    owners = obs.owners.copy()
    material = obs.material.copy()
    changed = np.zeros(shape, "u2")
    top = int(owners.max())
    updates = []
    xs = ((2 * np.arange(width) + 1) * f.shape[1]) // (2 * width)
    ys = ((2 * np.arange(height) + 1) * f.shape[0]) // (2 * height)
    for seq, c in enumerate(claims, 1):
        if not (chosen[c.sl] == seq).any():
            continue
        x, y, r, b = c.rect
        l, right = map(int, np.searchsorted(xs, [x, r]))
        t, bottom = map(int, np.searchsorted(ys, [y, b]))
        panel = edge_review and c.kind in ("arm_at_opening", "sleeve_panel")
        if panel:
            # A label covering one native panel must reach its own border.
            # Never dilate into a neighbour, or cross to a disconnected island.
            dx, dy = np.ceil(1.0 / f.scale).astype(int)
            l, right = max(0, l - int(dx)), min(width, right + int(dx))
            t, bottom = max(0, t - int(dy)), min(height, bottom + int(dy))
        sl = np.s_[t:bottom, l:right]
        indices = np.ix_(ys[t:bottom], xs[l:right])
        pixels = (chosen[indices] == seq) & (obs.owners[sl] == c.source) & (obs.material[sl] == c.current)
        pixels &= obs.rgba[sl][..., 3] >= 190
        if panel and pixels.any():
            from .occlusion_roles import complete_panel

            support = (obs.owners[sl] == c.source) & (obs.rgba[sl][..., 3] >= 190)
            occupied = chosen[indices]
            pixels = complete_panel(support, pixels, (occupied != 0) & (occupied != seq))
        if c.kind in ("shared_paint", "exposed_skin") or (
            edge_review and c.kind in ("edge_role", "foreground_hair")
        ):
            # Keep a contour sample on its own side of an optical boundary.
            # This tests source colour, not the editing policy.
            pixels &= ~obs.ink[sl] & (obs.tone[sl] != paint.HIGHLIGHT)
            ref = f.raw[indices][..., :3].astype("i2")
            pixels &= np.max(np.abs(obs.rgba[sl][..., :3].astype("i2") - ref), axis=2) < 32
        count = int(pixels.sum())
        if count < 4:
            continue
        top += 1
        if top > 65534:
            raise ValueError("Too many distinct native surfaces")
        code = len(updates) + 1
        owners[sl][pixels] = top
        material[sl][pixels] = c.target
        changed[sl][pixels] = code
        updates.append(
            {
                "id": code,
                "claim": seq,
                "source": c.source,
                "surface": top,
                "material": c.target,
                "pixels": count,
                "box": [l, t, right, bottom],
            }
        )
    return owners, material, changed, updates


def _refresh_evidence(view, old, material, mask):
    # Project decisions back into the common read-layers provenance format.
    # A successful rollback to a native class still stays locked separately.
    ownership = copy(old)
    for key in ("alt", "cues", "look"):
        setattr(ownership, key, getattr(old, key).copy())
    revised = mask > 0
    restored = revised & (material == view["material"])
    ownership.alt[revised] = material[revised]
    ownership.alt[restored] = 0
    ownership.look[revised] = ev.LOOKUP[material[revised]]
    ownership.cues[revised] = ev.APPLIED | ev.REVIEW
    ownership.cues[restored] = ev.CONFLICT | ev.REVIEW
    return ownership


def _bridges(previous, owners):
    """Retire a hidden continuation if its real banks are no longer the same."""
    out = []
    visible = set(np.unique(owners))
    for arc in previous:
        x, y = hidden_curves.raster_points(arc["hidden_cubic"]).T
        if not np.all(owners[y, x] == arc["front"]) or not set(arc.get("behind", [])) <= visible:
            continue
        out.append(deepcopy(arc))
    return out


def _projection(scene, view, marks, f, owners, material, mask, changes, *, crossings=False):
    info = read(scene.path / "surfaces.json")
    present = np.bincount(owners.ravel())
    splits = [s for s in info["new_surfaces"] if s["id"] < len(present) and present[s["id"]]]
    for c in changes:
        splits.append(
            {
                "id": c["surface"],
                "source_part": scene.nodes[c["source"]]["source_part"],
                "material": vp.FAMILIES[c["material"]],
                "pixels": c["pixels"],
            }
        )
    for s in splits:
        s["pixels"] = int(present[s["id"]])
    bones = f.bones
    nodes = layer_anatomy.inventory(view, material, owners, splits, bones, _project(f.limbs, owners.shape))
    arcs = _bridges(scene.arcs, owners)
    update = scene_links.update
    if crossings:
        from . import occlusion_pass

        update = occlusion_pass.update
    rows, relationships = update(view, f, scene.rows, owners, material, nodes, marks, arcs, bool(changes))
    return splits, bones, nodes, arcs, rows, relationships


def recognise(obs, settings):
    f = scene_fields.Fields(obs, settings.models)
    claims = scene_regions.propose(f)
    answers, review = scene_feedback.review(
        f, claims, settings.answer, reader=settings.verifier, port=settings.port, replay=settings.feedback
    )
    # Keep the reader's original question ordering frozen. Challenges
    # generated in response to that reading never reuse an unrelated vote.
    claims.extend(scene_challenge.alternatives(f))
    chosen, explanations, steps = scene_consensus.settle(f, claims, answers)
    owners, material, mask, changes = _lift(obs, f, chosen, claims)
    return f, owners, material, mask, changes, explanations, steps, review


def evaluate(view, scene, marks, settings):
    crossings = isinstance(settings, OcclusionSettings)
    if crossings:
        if scene.report["version"] != VERSION or scene.world is None:
            raise ValueError("Occlusion review requires the original fifth version scene")
        answer = scene.world.answer
    else:
        if scene.report["version"] not in (boundary_review.VERSION, semantic_pass.VERSION):
            raise ValueError("Whole-scene analysis requires an original third or fourth version scene")
        answer = settings.answer
    profile = scene_vision.verify(answer, view.source_hash, view.size)
    obs = scene_fields.Observations(
        view.raw,
        scene.owners,
        scene.material,
        view["paint"] == paint.LINE,
        view["inverse_depth"],
        scene.ownership.parser,
        view["paint"],
        marks,
        view.width,
        profile,
        scene.boundaries.signals,
        frozenset(
            n for n, item in scene.nodes.items() if item.get("attached_to") or item.get("attachment_type")
        ),
        frozenset(n for n, item in scene.nodes.items() if item.get("attachment_type") == "pleated_panel"),
    )
    if crossings:
        from . import occlusion_pass

        f = scene_fields.Fields(obs, settings.models)
        proposals, counts = occlusion_pass.roles(f)
        chosen, claims, steps = scene_consensus.settle(f, proposals, {})
        steps["edge_roles"] = counts
        owners, material, mask, changes = _lift(obs, f, chosen, proposals, edge_review=True)
        replay_stamp = feedback = None
    else:
        replay_stamp = digest(settings.feedback) if settings.feedback else None
        f, owners, material, mask, changes, claims, steps, feedback = recognise(obs, settings)
        if settings.feedback and replay_stamp != digest(settings.feedback):
            raise ValueError("Feedback changed while reading")
    splits, bones, nodes, arcs, rows, relations = _projection(
        scene, view, marks, f, owners, material, mask, changes, crossings=crossings
    )
    # The interpretation and all changes above are complete before any
    # editing permission or supplementary mask is read.
    lock = _locks(settings.lock, mask.shape)
    boundaries = boundary_review.Review(scene.boundaries.signals, scene.veto, scene.stamp)
    ownership = _refresh_evidence(view, scene.ownership, material, mask)
    flags = scene.flags.copy()
    flags &= np.uint8(255 ^ (layer_anatomy.CHANGED | layer_anatomy.HIDDEN))
    flags[material != view["material"]] |= layer_anatomy.CHANGED
    meta = {
        "version": OCCLUSION if crossings else VERSION,
        "previous_sha256": scene.stamp,
        "model_sha256": f.parser_hash,
        "work_size": list(f.shape[::-1]),
        "reviewer": answer["reviewer"],
        "feedback_mode": "replay" if replay_stamp else ("live" if feedback else "none"),
        "feedback_source_sha256": replay_stamp,
        "cells": int(f.cells.max()),
        "candidates": len(claims),
        "rounds": steps,
        "changed_pixels": sum(d["pixels"] for d in changes),
        "new_surfaces": len(changes),
        "observed_contacts": relations["measured"],
        "locked_pixels": int(lock.sum()),
        "changed_on_old_protection": int(np.count_nonzero((mask > 0) & scene.veto)),
        "authorizes_edit": False,
    }
    data = {"meta": meta, "claims": claims, "changes": changes, "contacts": relations, "feedback": feedback}
    if crossings:
        meta["occlusion"] = relations["summary"]
    return (
        material,
        owners,
        flags,
        splits,
        bones,
        nodes,
        arcs,
        rows,
        ownership,
        boundaries,
        World(mask, lock, data, answer),
    )


@dataclass
class World:
    mask: np.ndarray
    locked: np.ndarray
    data: dict
    answer: dict

    @property
    def veto(self):
        return self.locked | (self.mask != 0)

    def save(self, path):
        write(path / FILES[0], self.data)
        save(path / FILES[1], self.mask)
        save(path / FILES[2], np.uint8(self.locked) * 255)
        write(path / FILES[3], self.answer)
        return self.data["meta"]

    def point(self, x, y):
        i = int(self.mask[y, x])
        if not i:
            return None
        row = self.data["changes"][i - 1]
        claim = self.data["claims"][row["claim"] - 1]
        return {
            "correction": i,
            "previous_surface": row["source"],
            "previous_class": claim["before"],
            "new_class": claim["candidate"],
            "evidence": claim["evidence"],
            "reason": claim["kind"],
            "feedback": claim["feedback"],
            "authorizes_edit": False,
        }

    @classmethod
    def load(cls, scene):
        path = scene.path
        data = read(path / FILES[0])
        changes, claims, meta = data["changes"], data["claims"], data["meta"]
        answer = read(path / FILES[3])
        scene_vision.verify(answer, scene.view.source_hash, scene.view.size)
        mode = meta.get("feedback_mode")
        stamp = meta.get("feedback_source_sha256")
        if (
            mode not in ("live", "replay", "none")
            or (mode == "none") != (data.get("feedback") is None)
            or (mode == "replay" and (not isinstance(stamp, str) or not re.fullmatch("[0-9a-f]{64}", stamp)))
            or (mode != "replay" and stamp is not None)
        ):
            raise ValueError("Invalid secondary observation receipt")
        mask = plane(path / FILES[1])
        lock = plane(path / FILES[2])
        if (
            mask.shape != scene.owners.shape
            or mask.dtype != np.uint16
            or lock.dtype != np.uint8
            or lock.shape != mask.shape
            or np.any((lock != 0) & (lock != 255))
            or meta != scene.report.get("world")
            or meta.get("authorizes_edit") is not False
            or meta["version"] not in VERSIONS
            or meta["version"] != scene.report["version"]
            or meta["previous_sha256"] != scene.boundaries.stamp
            or meta["reviewer"] != answer["reviewer"]
            or meta["candidates"] != len(claims)
            or meta["locked_pixels"] != np.count_nonzero(lock)
            or meta["new_surfaces"] != len(changes)
            or meta["changed_pixels"] != np.count_nonzero(mask)
            or meta["changed_on_old_protection"] != np.count_nonzero((mask > 0) & scene.boundaries.prior)
        ):
            raise ValueError("Inconsistent scene reading or editing lock")
        counts = np.bincount(mask.ravel())
        if len(counts) != len(changes) + 1 or any(i["id"] != n for n, i in enumerate(claims, 1)):
            raise ValueError("Mismatched scene correction IDs")
        for n, d in enumerate(changes, 1):
            if n != d["id"] or not 0 < d["claim"] <= len(claims) or d["pixels"] != counts[n] or not counts[n]:
                raise ValueError("Unrecorded change of material")
            item = claims[d["claim"] - 1]
            x, y, r, b = d["box"]
            sl = np.s_[y:b, x:r]
            selected = mask[sl] == n
            if (
                item["source"] != d["source"]
                or item["candidate"] != vp.FAMILIES[d["material"]]
                or item["status"] not in ("retained", "adopted")
                or selected.sum() != counts[n]
                or not np.all(scene.material[sl][selected] == d["material"])
                or not np.all(scene.owners[sl][selected] == d["surface"])
            ):
                raise ValueError("No native evidence for the scene decision")
        if meta["version"] == OCCLUSION:
            from . import occlusion_pass

            occlusion_pass.check(scene, data)
        elif "occlusion" in meta:
            raise ValueError("Missing occlusion receipt")
        return cls(mask, lock != 0, data, answer)


def validate(before, after):
    if (
        before.stamp != after.boundaries.stamp
        or before.view.source_hash != after.view.source_hash
        or before.view.stamp != after.view.stamp
        or not np.array_equal(before.veto, after.boundaries.prior)
    ):
        raise ValueError("The original layer map or its editing policy changed")
    world = after.world
    if after.report["version"] == OCCLUSION and (
        before.report["version"] != VERSION or before.world.answer != world.answer
    ):
        raise ValueError("Occlusion review did not reuse the original whole-image observation")
    if after.report["version"] == OCCLUSION:
        from .occlusion_pass import validate_parent

        validate_parent(before, after)
    audit = scene_contract.validate_projection(
        before.owners,
        before.material,
        before.veto,
        after.owners,
        after.material,
        after.veto,
        world.mask,
        world.locked,
        world.data["changes"],
    )
    audit["visual_evidence_sha256"] = digest(after.path / FILES[3])
    return audit
