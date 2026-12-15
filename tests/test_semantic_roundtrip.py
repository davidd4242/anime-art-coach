"""Causal and safety controls for the two vision adapters and visible material splits."""

from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_semantics
from character_kit import (
    inspection,
    layer_vision,
    observe,
    reading_review,
    virtual_layers,
)
from character_kit import reading_paint as paint
from character_kit import semantic_cards as cards
from character_kit import semantic_pass as semantic
from character_kit import semantic_proposals as proposals
from character_kit import semantic_split as split
from character_kit import visible_parts as vp
from studio_grid import Grid
from test_inspection_roundtrip import observations
from test_material_ownership import Frame


def response(**changes):
    return {"A": "trim", "B": "cloth", "front": "A", "cue": "attachment", "confidence": "clear", **changes}


class Visibility(unittest.TestCase):
    def setUp(self):
        v = self.v = Frame((204, 210))
        v.width = 1
        v.grid = Grid(*v.size)
        self.under = np.s_[57:67, 62:85]
        v.raw[:, :, :3] = [241, 235, 242]
        v.raw[25:85, 25:85, :3] = [215, 32, 66]
        v.raw[self.under][:, :, :3] = [241, 235, 242]
        v["part_id"][:] = 2
        v["part_id"][25:85, 25:85] = 1
        v["material"][25:85, 25:85] = vp.TRIM
        owners = v["part_id"]
        self.s = SimpleNamespace(
            owners=owners,
            flags=np.zeros_like(v["material"]),
            material=v["material"],
            veto=owners == 0,
            carrier=np.zeros_like(owners),
            ownership=SimpleNamespace(
                alt=np.zeros_like(v["material"]),
                look=np.zeros_like(v["material"]),
                cues=np.zeros_like(owners),
                parser=np.zeros_like(owners),
            ),
            boundaries=SimpleNamespace(signals=np.zeros_like(owners)),
            nodes={
                1: {"material": "trim", "pixels": 3600, "box": [25, 25, 85, 85], "supports": []},
                2: {
                    "material": "cloth",
                    "pixels": owners.size - 3600,
                    "box": [0, 0, 210, 204],
                    "supports": [],
                },
            },
            rows=[],
        )
        self.row = {
            "id": 1,
            "kind": "shared_label",
            "owners": [1, 1],
            "anchors": [[49, 53], [71, 61]],
            "crop": [9, 9, 102, 102],
            "sha256": "synthetic",
        }

    def test_unprompted_detection_and_response_actually_change_ownership(self):
        auto = proposals.select(self.v, self.s, 3)
        self.assertTrue(auto)
        self.assertEqual(auto[0].kind, "shared_label")
        before = self.v.raw.copy()
        own, material, _, _, case, records, notes = split.revise(self.v, self.s, [self.row], [response()])
        self.assertEqual(notes[0]["split"]["state"], "applied")
        self.assertEqual(material[61, 71], vp.CLOTH)
        self.assertNotEqual(own[61, 71], own[53, 49])
        truth = np.zeros_like(case)
        truth[self.under] = 1
        np.testing.assert_array_equal(truth, case)
        self.assertEqual(records[0]["pixels"], 230)
        for answer in (
            response(cue="print"),
            response(confidence="tentative"),
            response(front="same"),
            response(A="arm", B="leg"),
            response(B="unknown"),
            response(B="trim"),
        ):
            other = split.revise(self.v, self.s, [self.row], [answer])
            self.assertFalse(other[4].any())
            np.testing.assert_array_equal(other[1], self.s.material)
        np.testing.assert_array_equal(self.v.raw, before)

    def test_no_bridge_through_keyline_or_initial_veto(self):
        self.v["paint"][self.under][:, 11] = paint.LINE
        self.s.veto[61, 68] = True
        self.v["motif_id"][60, 68] = 1
        self.v["feature_id"][61, 69] = 1
        self.v["lock_id"][63, 71] = 9
        m = split.revise(self.v, self.s, [self.row], [response()])[4]
        self.assertFalse(m[:, 73:].any())
        self.assertFalse(m[61, 68] or m[60, 68] or m[61, 69] or m[63, 71])
        self.s.veto[61, 71] = True
        self.assertFalse(split.revise(self.v, self.s, [self.row], [response()])[4].any())

    def test_an_enclosed_white_glint_cannot_be_assigned_to_the_garment(self):
        self.v.raw[57:67, 76:85, :3] = [215, 32, 66]
        result = split.revise(self.v, self.s, [self.row], [response()])
        self.assertFalse(result[4].any())
        self.assertEqual(result[-1][0]["split"]["state"], "no_visible_continuation")

    def test_protected_detail_may_have_a_host_but_no_edit_permission(self):
        self.s.view = self.v
        self.v.raw[25:85, 25:85, :3] = [241, 235, 242]
        self.s.veto[52, 81] = True
        row = {
            "id": 1,
            "decision": response(A="cloth", front="same", cue="continuation"),
            "split": {"state": "protected_seed", "bank": "A", "window": [12, 12, 108, 108]},
            "anchors": [[81, 52], [88, 52]],
            "glints": [{"glint": False}] * 2,
        }
        self.assertFalse(split.group_hints(self.s, [row]))
        for node in self.s.nodes.values():
            node["supports"] = [{"bone": "left_calf", "direct": True}]
        self.v["paint"][:, 78] = paint.LINE
        regions = {}
        link = split.group_hints(self.s, [row], regions=regions)[1]
        (ys, xs), island = regions[1]
        self.assertTrue(island[52 - ys.start, 81 - xs.start])
        self.assertFalse(island[52 - ys.start, 76 - xs.start])
        self.assertEqual(link["host_class"], "cloth")
        self.assertFalse(link["authorizes_edit"])
        self.assertTrue(self.s.veto[52, 81])
        self.assertEqual(int(self.s.owners[52, 81]), 1)
        row["glints"] = [{"glint": True}, {"glint": False}]
        self.assertFalse(split.group_hints(self.s, [row]))

    def test_diagnostic_extent_is_distinct_from_relabelled_core(self):
        self.s.veto[57:67, 62:67] = True
        self.v["paint"][57:67, 63] = paint.LINE
        self.v["paint"][59, 66] = paint.HIGHLIGHT
        self.v["lock_id"][60, 65] = 1
        observed = np.zeros(self.s.owners.shape, "u1")
        owners, _, _, _, mask, records, answers = split.revise(
            self.v, self.s, [self.row], [response()], observed=observed
        )
        self.assertEqual(observed[61, 66], 1)
        self.assertEqual(mask[61, 66], 0)
        self.assertEqual(owners[61, 66], 1)
        self.assertFalse(observed[59, 66] or observed[60, 65] or observed[:, :64].any())
        self.assertTrue(np.all(observed[mask > 0] == 1))
        self.assertGreater(answers[0]["optical_pixels"], records[0]["pixels"])
        self.assertEqual(answers[0]["optical_pixels"], int(observed.sum()))
        answers[0]["order"] = semantic._order(self.v, owners, self.s.material, [], answers[0])
        obj = semantic.Semantics(mask, records, answers, {"reviewer": "codex"}, observed)
        self.assertFalse(obj.point(66, 61)["reassigned"])
        self.assertTrue(obj.point(71, 61)["reassigned"])
        self.assertFalse(obj.point(71, 61)["authorizes_edit"])

    def test_diagnostic_selector_cannot_be_combined_or_retargeted(self):
        choices = proposals.select(self.v, self.s, 2, surface=1)
        self.assertTrue(choices)
        self.assertTrue(all(row.owners == (1, 1) for row in choices))
        for kwargs in [{"surface": 1, "focus": (36, 32, 72, 61)}, {"surface": 100}, {"surface": True}]:
            with self.assertRaises(ValueError):
                proposals.select(self.v, self.s, **kwargs)
        with TemporaryDirectory() as d:
            path = Path(d) / "card.png"
            cards.card(self.v, self.row["crop"], self.row["anchors"], path, magnify=True)
            rgb = reading_review.plane(path)
            for k, (x, y) in enumerate(self.row["anchors"]):
                np.testing.assert_array_equal(rgb[579, 116 + 191 * k], self.v.raw[y, x, :3])

    def test_conflict_priority_keeps_the_same_budget_and_prior_veto(self):
        from character_kit import boundary_fields

        self.s.boundaries.signals[43:65, 65:83] = boundary_fields.LAYERED
        self.s.veto[43:65, 65:83] = True
        veto = self.s.veto.copy()
        items = proposals.select(self.v, self.s, 1, priority="conflicts")
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].kind, "conflict")
        self.assertEqual(items[0].owners, (1, 2))
        for (x, y), key in zip(items[0].anchors, items[0].owners, strict=True):
            self.assertEqual(self.s.owners[y, x], key)
        np.testing.assert_array_equal(self.s.veto, veto)
        with self.assertRaises(ValueError):
            proposals.select(self.v, self.s, 1, surface=1, priority="conflicts")
        self.s.boundaries.signals[:] = boundary_fields.AMBIGUOUS
        self.assertFalse(list(proposals._disagreements(self.v, self.s)))

    def test_exposure_distinguishes_a_crop_from_the_question_being_asked(self):
        cards = [{"crop": [0, 0, 1000, 1000], "anchors": [[490, 500], [510, 500]], "owners": [1, 2]}]
        self.assertEqual(score_semantics.exposure([[450, 500]], [1], cards), "same_surface_in_window")
        self.assertEqual(
            score_semantics.exposure([[450, 500], [551, 500]], [2, 1], cards), "same_surface_in_window"
        )
        self.assertEqual(
            score_semantics.exposure([[450, 500], [551, 500]], [1, 1], cards), "other_surface_in_window"
        )
        self.assertEqual(score_semantics.exposure([[100, 500]], [1], cards), "crop_only")
        self.assertEqual(score_semantics.exposure([[1000, 500]], [1], cards), "outside_crop")

    def test_attachment_needs_measured_continuity_not_nearby_similar_colour(self):
        row = {"samples": 8, "parts": [1, 3], "families": ["trim", "cloth"]}
        stats = {
            "state": "applied",
            "source": 1,
            "surface": 3,
            "continuation_surface": 2,
            "exterior_continuity": False,
        }
        self.assertIsNone(semantic._attachment_support(stats, response(), row, 1))
        stats["exterior_continuity"] = True
        self.assertEqual(semantic._attachment_support(stats, response(), row, 1), "exterior_host_continuity")
        self.assertIsNone(semantic._attachment_support(stats, response(), row, 3))
        row["families"] = ["leg", "trim"]
        stats.update(exterior_continuity=False, compact_attachment=True)
        self.assertEqual(
            semantic._attachment_support(stats, response(front="B"), row, 3), "observed_limb_patch"
        )
        row["samples"] = 2
        self.assertIsNone(semantic._attachment_support(stats, response(front="B"), row, 3))

    def test_disagreement_between_overlapping_cases_withholds_both(self):
        questions = [self.row, dict(self.row, id=2)]
        r = split.revise(self.v, self.s, questions, [response(), response()])
        self.assertFalse(r[4].any())
        self.assertEqual([a["split"]["state"] for a in r[-1]], ["competing_claims"] * 2)

    def test_order_requires_direct_matching_evidence(self):
        entry = {
            "anchors": [[40, 60], [17, 60]],
            "decision": response(),
            "id": 1,
            "split": {"state": "agrees_with_banks"},
        }
        r = {
            "id": 4,
            "parts": [1, 2],
            "families": ["trim", "cloth"],
            "banks": [[25, 60], [24, 60]],
            "front": None,
            "original_front": None,
            "original_cue": "none",
            "original_state": "unknown",
            "cue": "insufficient_support",
            "evidence": [],
        }
        self.assertEqual(
            semantic._order(self.v, self.s.owners, self.s.material, [r], entry), "no_independent_support"
        )
        r["evidence"] = [{"front": 1, "source": "depth", "weight": 0.85, "cue": "interior_depth"}]
        self.assertEqual(semantic._order(self.v, self.s.owners, self.s.material, [r], entry), "resolved")
        self.assertEqual(r["front"], 1)
        self.assertTrue(r["review"])
        self.assertEqual(
            semantic._order(self.v, self.s.owners, self.s.material, [], entry), "no_direct_contact"
        )

    def test_response_bound_to_card_and_swapped_slots(self):
        item = {"id": 1, "sha256": "crop", "swap": True}
        ballot = {"deck_sha256": "set", "reviewer": "codex", "answers": [dict(item, decision=response())]}
        vote = cards.ordered_answers([item], "set", ballot)[0]
        self.assertEqual([vote[k] for k in ("A", "B", "front")], ["cloth", "trim", "B"])
        for field, bad in [
            ("id", 2),
            ("sha256", "other"),
            ("decision", response(extra="unsafe")),
            ("decision", response(A="")),
        ]:
            altered = deepcopy(ballot)
            altered["answers"][0][field] = bad
            with self.assertRaises(ValueError):
                cards.ordered_answers([item], "set", altered)
        with self.assertRaises(ValueError):
            cards.ordered_answers([item], "another", ballot)


class OfflinePreservation(unittest.TestCase):
    def test_actual_export_and_stale_cards(self):
        with (
            TemporaryDirectory() as d,
            patch.object(observe, "models_at", lambda _: {}),
            patch.object(observe, "observe_master", observations),
        ):
            root = Path(d)
            src, atlas, old, deck, answers, out = [
                root / name for name in ("a.png", "atlas", "base", "cards", "decisions.json", "out")
            ]
            img = np.full((126, 100, 4), [190, 38, 48, 255], "u1")
            img[:, 50:, :3] = [99, 111, 222]
            img[:12, :, 3] = 0
            observe.save(src, img)
            inspection.run(src, atlas, None)
            virtual_layers.build(src, atlas, old, refine=True, budget=0)
            cards.prepare(src, atlas, old, deck, focus=(45, 70, 55, 70))
            with self.assertRaises(FileExistsError):
                cards.prepare(src, atlas, old, deck, magnify=True)
            ballot = observe.read(deck / "answer-template.json")
            ballot["answers"][0]["decision"] = response(A="hair", B="cloth", front="unclear", cue="ambiguous")
            observe.write(answers, ballot)
            with patch.object(layer_vision, "_local", side_effect=AssertionError("Unexpected network")):
                result = virtual_layers.build(
                    src, atlas, out, previous=old, semantic_deck=deck, ballot=answers, budget=0, ora=True
                )
            self.assertEqual(result["version"], semantic.VERSION)
            check = virtual_layers.verify(src, atlas, out, previous=old)
            self.assertEqual(check["upgrade"]["lost_veto_pixels"], 0)
            self.assertGreater(check["verified_ora_layers"], 0)
            self.assertFalse(check["authorizes_edit"])
            self.assertEqual(check["upgrade"]["changed_pixels"], 0)
            snap = reading_review.Reading(src, atlas)
            with self.assertRaises(ValueError):
                cards.load(deck, snap, virtual_layers.LayerMap(snap, out))
            (deck / "view-01.png").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                virtual_layers.build(
                    src,
                    atlas,
                    root / "unpublished",
                    previous=old,
                    semantic_deck=deck,
                    ballot=answers,
                    budget=0,
                )
            self.assertFalse((root / "unpublished").exists())
