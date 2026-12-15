"""Read-only contact evidence, independent of requests and scoring coordinates."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_scene_reading as fixture
from character_kit import (
    contact_advice,
    contact_examples,
    contact_sheet,
    layer_vision,
    observe,
    scene_pass,
    virtual_layers,
)


def example():
    owners = np.full((130, 110), 11, "u2")
    owners[:, :55] = 1
    raw = np.full((*owners.shape, 4), 255, "u1")
    raw[:, 55:, :3] = [140, 75, 173]
    view = SimpleNamespace(size=(110, 130), width=1.2, source_hash="a" * 64, raw=raw)
    source = {
        "id": 8,
        "parts": [1, 11],
        "families": ["trim", "cloth"],
        "banks": [[54, 60], [55, 60]],
        "samples": 65,
        "paired": 44,
        "front": None,
        "back": None,
        "evidence": [],
        "grid": "A1",
    }
    scene = SimpleNamespace(view=view, owners=owners, stamp="1" * 64, rows=[source])
    return scene, {8: dict(source, decision={"front": 1}, accepted=False)}


class AdviceTests(unittest.TestCase):
    def test_script_cannot_create_an_edge_or_replace_a_known_one(self):
        scene, items = example()
        candidate = contact_advice._overlay(scene, items)
        self.assertEqual(candidate.rows[0]["front"], 1)
        self.assertIsNone(scene.rows[0]["front"])
        self.assertEqual(items[8]["accepted"], True)
        self.assertIs(scene.owners, candidate.owners)
        scene.rows[0]["front"] = 11
        with self.assertRaises(ValueError):
            contact_advice._overlay(scene, items)
        scene.rows[0]["front"] = None
        scene.owners[60, 54] = 0
        with self.assertRaises(ValueError):
            contact_advice._overlay(scene, items)

    def test_conflicting_materials_or_repeated_shape_evidence_cannot_decide(self):
        hint = {"front": 1, "confidence": 0.92, "reason": "enclosed_wedge"}
        card = {
            "parts": [1, 2],
            "extent": hint,
            "local": dict(hint, reason="stroke"),
            "peers": None,
            "profile": None,
        }
        self.assertIsNone(contact_advice.decide(card, None)["front"])
        self.assertEqual(contact_advice.decide(card, {"disagreement": True})["reason"], "review_material")
        self.assertEqual(contact_advice.decide(dict(card, profile=hint), None)["front"], 1)
        card["local"]["front"] = 2
        self.assertTrue(contact_advice.decide(card, None)["conflict"])

    def test_local_sheet_is_bound_to_the_exact_scene_and_has_no_model_labels(self):
        scene, items = example()
        engine = {"name": "local:test", "digest": "2" * 64}
        response = {"answers": [{"tag": "A", "first": "trim", "second": "cloth", "front": 1, "clear": True}]}
        output = {"done": True, "message": {"content": json.dumps(response)}}
        with (
            patch.object(layer_vision, "local_model", return_value=engine),
            patch.object(layer_vision, "_local", return_value=output) as send,
        ):
            votes, pic, evidence = contact_sheet.review(scene, items, [8], model="local:test")
        self.assertEqual(votes[8]["front"], 1)
        self.assertTrue(pic.startswith(b"\x89PNG"))
        self.assertEqual(send.call_count, 1)
        self.assertEqual(len(send.call_args.args[3]["messages"][0]["images"]), 1)
        self.assertNotIn('"parts"', json.dumps(send.call_args.args[3]))
        with (
            TemporaryDirectory() as tmp,
            patch.object(layer_vision, "_local", side_effect=AssertionError("unexpected local call")),
        ):
            path = Path(tmp) / "vision.json"
            observe.write(path, evidence)
            (path.parent / "review.png").write_bytes(pic)
            self.assertEqual(contact_sheet.review(scene, items, [8], replay=path)[0], votes)
            scene.stamp = "d" * 64
            with self.assertRaises(ValueError):
                contact_sheet.review(scene, items, [8], replay=path)
            scene.stamp = "1" * 64
            items[8]["families"] = ["hair", "cloth"]
            with self.assertRaises(ValueError):
                contact_sheet.review(scene, items, [8], replay=path)

    def test_visual_failure_does_not_write_untrusted_text_into_a_receipt(self):
        scene, items = example()
        response = {"done": True, "message": {"content": '{"unexpected":"other content"}'}}
        with (
            patch.object(layer_vision, "local_model", return_value={"name": "m", "digest": "d"}),
            patch.object(layer_vision, "_local", return_value=response),
        ):
            votes, _, evidence = contact_sheet.review(scene, items, [8], model="m")
        self.assertIsNone(votes[8]["front"])
        self.assertNotIn("other content", json.dumps(evidence))

    def test_empty_batch_never_sends_an_image(self):
        source, _ = example()
        with patch.object(layer_vision, "local_model", side_effect=AssertionError("no available cards")):
            votes, payload, _ = contact_sheet.review(source, {}, [], model="test")
        self.assertFalse(votes)
        self.assertFalse(payload)

    def test_malformed_old_evidence_never_contributes(self):
        example_row = {
            "parts": [2, 3],
            "front": 2,
            "grid": "A2",
            "families": ["hair", "cloth"],
            "samples": 30,
            "id": 1,
            "cue": "depth_consensus",
            "scores": [2.5, 0.0],
            "original_front": 2,
        }
        for issues in [
            {"scores": [None, 0]},
            {"margin": "?"},
            {"evidence": [{"source": "depth", "front": 2, "weight": "X"}]},
        ]:
            self.assertEqual(contact_examples.select([dict(example_row, **issues)]), [])


class AdviceRoundtrip(unittest.TestCase):
    def test_no_reader_no_mutation_no_overwrite(self):
        setup = fixture.RoundTrip("test_wrong_answer_cannot_rebind_or_replace_a_prior")
        setup.setUp()
        self.addCleanup(setup.doCleanups)
        fifth = setup.build(setup.root / "fifth")
        sixth = setup.root / "sixth"
        virtual_layers.build(
            setup.src,
            setup.atlas,
            sixth,
            previous=fifth.path,
            budget=0,
            scene_settings=scene_pass.OcclusionSettings(),
        )
        before = {p: observe.digest(p) for p in sixth.rglob("*") if p.is_file()}
        res = setup.root / "suggestion"
        with patch.object(layer_vision, "_local", side_effect=AssertionError("unrequested vision")):
            payload = contact_advice.run(setup.src, setup.atlas, sixth, res, pairs=[(28, 40, 55, 44)])
        self.assertEqual(before, {p: observe.digest(p) for p in sixth.rglob("*") if p.is_file()})
        self.assertFalse(payload["authorizes_edit"])
        self.assertFalse(payload["queries"][0]["advice"]["authorizes_edit"])
        self.assertFalse((res / "review.png").exists())
        self.assertTrue((res / "advice.json").exists())
        repeated = contact_advice.run(
            setup.src, setup.atlas, sixth, setup.root / "again", replay=res / "vision.json"
        )
        self.assertEqual(repeated["summary"], payload["summary"])
        (res / "vision.json").write_text("{}")
        with self.assertRaises(ValueError):
            contact_advice.run(
                setup.src, setup.atlas, sixth, setup.root / "tampered", replay=res / "vision.json"
            )
        with self.assertRaises(FileExistsError):
            contact_advice.run(setup.src, setup.atlas, sixth, res)
        with self.assertRaises(ValueError):
            contact_advice.run(setup.src, setup.atlas, fifth.path, setup.root / "wrong")
