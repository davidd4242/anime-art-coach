"""Functional controls for a whole-image judgment independent of edit masks."""

from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import (
    inspection,
    layer_vision,
    observe,
    reading_review,
    scene_consensus,
    scene_feedback,
    scene_links,
    scene_pass,
    scene_regions,
    scene_vision,
    virtual_layers,
)
from character_kit import visible_parts as vp
from test_inspection_roundtrip import observations

PROFILE = {
    "framing": "full",
    "hair_length": "long",
    "hair_colour": "red",
    "clothing_colour": "white",
    "shoulders": "bare",
    "legs": "mixed",
    "objects": [{"kind": "bow", "cell": "B3", "tone": "red", "host": "cloth"}],
    "layers": [{"front": "trim", "back": "cloth", "strength": "clear"}],
}


def proposal(source=1, target=vp.TRIM, score=0.82):
    return scene_regions.Claim(
        source,
        vp.CLOTH,
        target,
        (52, 40, 60, 51),
        np.ones((11, 8), bool),
        (56, 45),
        "test",
        score,
        {"independent": 1.0},
    )


class Decisions(unittest.TestCase):
    def setUp(self):
        shape = (110, 80)
        self.f = SimpleNamespace(
            family=np.full(shape, vp.CLOTH, "u1"),
            ids=np.ones(shape, "u2"),
            visible=np.ones(shape, bool),
            shape=shape,
            pen=1.0,
            height=100,
            raw=np.full((*shape, 4), 255, "u1"),
        )

    def test_visual_recheck_can_confirm_revoke_or_abstain(self):
        for score, vote, status, kept in [
            (0.82, "cloth", "revoked", False),
            (0.68, "trim", "adopted", True),
            (0.60, "unknown", "withheld", False),
            (0.85, "unknown", "retained", True),
        ]:
            answer = {0: {"visible": vote, "certainty": "clear"}}
            mask, rows, info = scene_consensus.settle(self.f, [proposal(score=score)], answer)
            self.assertEqual(rows[0]["status"], status)
            self.assertEqual(mask.any(), kept)
            self.assertEqual(info["rounds"], 2)
            self.assertTrue(np.all(self.f.family == vp.CLOTH))

    def test_conflicting_regions_abstain_in_any_order(self):
        rows = [proposal(target=vp.LEG, score=0.80), proposal(target=vp.ARM, score=0.82)]
        for claims in (rows, rows[::-1]):
            winner, _, info = scene_consensus.settle(self.f, claims, {})
            self.assertFalse(winner.any())
            self.assertEqual(info["unsettled"], 88)

    def test_empty_claims_do_not_invoke_a_verifier(self):
        with patch.object(layer_vision, "_local", side_effect=AssertionError("unexpected call")):
            self.assertEqual(scene_feedback.review(self.f, [], {}, reader="local"), ({}, None))
        self.assertFalse(scene_consensus.settle(self.f, [], {})[0].any())

    def test_one_recheck_per_batch_and_evidence_binding(self):
        bind = {"source_sha256": "f" * 64, "model": "local:1", "model_sha256": "0" * 64}
        answer = {"A": {"visible": "trim", "certainty": "clear"}}
        result = {"done": True, "message": {"content": json.dumps(answer)}}
        model = {"digest": bind["model_sha256"], "name": "local:1"}
        with (
            patch.object(layer_vision, "local_model", return_value=model),
            patch.object(layer_vision, "_local", return_value=result) as send,
            TemporaryDirectory() as tmp,
        ):
            current, receipt = scene_feedback.review(self.f, [proposal()], bind, reader=model["name"])
            self.assertEqual(current[0], answer["A"])
            self.assertEqual(send.call_count, 1)
            path = Path(tmp) / "recognition.json"
            observe.write(path, {"feedback": receipt, "meta": {"feedback_mode": "live"}})
            observe.write(
                path.parent / "scene.json",
                {
                    "version": scene_pass.VERSION,
                    "source_sha256": bind["source_sha256"],
                    "files": {path.name: observe.digest(path)},
                    "authorizes_edit": False,
                    "world": {"feedback_mode": "live"},
                },
            )
            self.assertEqual(scene_feedback.review(self.f, [proposal()], bind, replay=path)[0], current)
            self.assertEqual(send.call_count, 1)
            moved = proposal()
            moved.centre = (57, 45)
            with self.assertRaises(ValueError):
                scene_feedback.review(self.f, [moved], bind, replay=path)
            tampered = observe.read(path)
            tampered["feedback"]["answers"]["A"]["visible"] = "hair"
            observe.write(path, tampered)
            with self.assertRaises(ValueError):
                scene_feedback.review(self.f, [proposal()], bind, replay=path)

    def test_inherited_curve_and_global_prior_alone_do_not_set_order(self):
        row = {"front": None, "cue": "unresolved", "parts": [1, 2], "evidence": []}
        measurement = {"ink": 0.9, "delta_e": 13, "evidence": {"host_source": "reference"}}
        for cue in ("curve", "host"):
            verdict = {"front": 1, "sources": [cue, "prior"], "confidence": 0.95, "reason": "local_and_prior"}
            self.assertFalse(scene_links._admit(row, verdict, measurement))
            self.assertIsNone(row["front"])

    def test_whole_image_classes_cannot_contain_hidden_instructions(self):
        for change in [
            {"framing": "bad"},
            {"objects": []},
            {"hair_colour": "blue", "code": 1},
            {"layers": [{"front": "hair", "back": "hair", "strength": "clear"}]},
        ]:
            with self.assertRaises(ValueError):
                scene_vision.validate(dict(PROFILE, **change))


class RoundTrip(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src, self.atlas, self.base, self.guide = [
            self.root / n for n in ("origin.png", "atlas", "base", "guide")
        ]
        pixels = np.full((110, 80, 4), [199, 48, 62, 255], "u1")
        pixels[:, 40:, :3] = [238, 236, 248]
        pixels[:5, :, 3] = 0
        observe.save(self.src, pixels)
        self.stamp = observe.digest(self.src)
        with (
            patch.object(observe, "models_at", return_value={}),
            patch.object(observe, "observe_master", observations),
        ):
            inspection.run(self.src, self.atlas, None)
        virtual_layers.build(self.src, self.atlas, self.base, refine=True, budget=0)
        scene_vision.prepare(self.src, self.guide)
        answer = observe.read(self.guide / "template.json")
        answer["profile"] = deepcopy(PROFILE)
        observe.write(self.root / "answer.json", answer)
        self.reply = scene_vision.observe(self.src, answer=self.root / "answer.json")

    def build(self, path, lock=None):
        view = reading_review.Reading(self.src, self.atlas)
        scene = virtual_layers.LayerMap(view, self.base)
        prop = proposal(int(scene.owners[45, 56]))
        prop.current = int(scene.material[45, 56])
        prop.target = vp.TRIM if prop.current != vp.TRIM else vp.CLOTH
        with (
            patch.object(scene_regions, "propose", return_value=[prop]),
            patch.object(layer_vision, "_local", side_effect=AssertionError("no network on replay")),
        ):
            virtual_layers.build(
                self.src,
                self.atlas,
                path,
                budget=0,
                previous=self.base,
                ora=True,
                scene_settings=scene_pass.Settings(self.reply, lock=lock),
            )
        return virtual_layers.LayerMap(view, path)

    def test_identical_recognition_with_empty_and_total_editing_lock(self):
        a = self.build(self.root / "unlocked")
        lock = self.root / "block.png"
        observe.save(lock, np.full((110, 80), 255, "u1"))
        b = self.build(self.root / "locked", lock)
        for name in ("material", "owners", "flags"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertEqual(a.rows, b.rows)
        self.assertTrue(b.veto.all())
        self.assertFalse(a.veto.all())
        self.assertTrue(b.point(56, 45)["recognition"])
        self.assertEqual(observe.digest(self.src), self.stamp)
        verified = virtual_layers.verify(self.src, self.atlas, b.path, previous=self.base)
        self.assertEqual(verified["upgrade"]["recognized_on_locked"], 88)
        self.assertGreater(verified["verified_ora_layers"], 0)
        self.assertFalse(verified["authorizes_edit"])
        self.assertEqual(verified["upgrade"]["lost_veto_pixels"], 0)
        observe.save(b.path / "edit_lock.png", np.zeros((110, 80), "u1"))
        with self.assertRaises(ValueError):
            virtual_layers.LayerMap(b.view, b.path)

    def test_wrong_answer_cannot_rebind_or_replace_a_prior(self):
        target = self.root / "changed.json"
        observe.write(target, dict(self.reply, source_sha256="a" * 64))
        with self.assertRaises(ValueError):
            scene_vision.observe(self.src, answer=target)
        with self.assertRaises(FileExistsError):
            scene_vision.prepare(self.src, self.guide)
        with self.assertRaises(FileExistsError):
            self.build(self.base)
        with self.assertRaises(ValueError):
            scene_pass._locks(self.src, (110, 80))

    def test_an_unusable_local_model_does_not_fall_back(self):
        with (
            patch.object(layer_vision, "_local", side_effect=AssertionError("untrusted model")),
            self.assertRaises(ValueError),
        ):
            scene_vision.observe(self.src, model="remote:cloud")
