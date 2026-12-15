"""Native-bank contracts and end-to-end checks for the read-only sixth scene."""

from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_scene_reading as fixture
from character_kit import (
    layer_vision,
    observe,
    occlusion_banks,
    occlusion_pass,
    occlusion_shape,
    scene_pass,
    virtual_layers,
)


class NativeBankTests(unittest.TestCase):
    def test_opaque_intermediate_blocks_direct_pair(self):
        own = np.tile(np.uint16([1, 1, 1, 3, 2, 2]), (24, 1))
        alpha = np.full_like(own, 255, dtype="u1")
        found = occlusion_banks.collect(own, alpha)
        self.assertEqual(set(found), {(1, 3), (2, 3)})
        for pair, edges in found.items():
            x, y, u, v = edges.T
            self.assertTrue(np.all((abs(x - u) + abs(y - v)) == 1))
            self.assertTrue(np.all(own[y, x] == pair[0]))
            self.assertTrue(np.all(own[v, u] == pair[1]))
        alpha[:, 3] = 0
        self.assertFalse(occlusion_banks.collect(own, alpha))
        self.assertFalse(occlusion_banks.collect(own * 0, alpha))

    def test_distinct_contacts_never_combined_by_matching_ids(self):
        own = np.zeros((60, 40), "u2")
        for t in [0, 30]:
            own[t : t + 22, :20] = 1
            own[t : t + 22, 20:] = 2
        links = occlusion_banks.collect(own, np.full_like(own, 255, dtype="u1"))
        old = [{"banks": [[19, 17], [20, 17]], "front": 1}, {"banks": [[19, 35], [20, 35]], "front": 2}]
        swings = list(occlusion_banks.windows((1, 2), links[(1, 2)], old, 40, 1.5, 32))
        self.assertEqual(len(swings), 2)
        self.assertEqual([r.row["front"] for r in swings], [1, 2])
        self.assertTrue(all(np.ptp(r.edges[:, 1]) < 25 for r in swings))

    def test_an_edge_lost_on_the_small_grid_stays_reachable(self):
        owners = np.full((40, 24), 2, "u2")
        owners[:, 1::2] = 1
        half = owners[:, ::2]
        self.assertFalse(occlusion_banks.collect(half, np.full_like(half, 255, dtype="u1")))
        self.assertIn((1, 2), occlusion_banks.collect(owners, np.full_like(owners, 255, dtype="u1")))

    def test_rotation_preserves_the_cuff_but_not_a_longitudinal_stripe(self):
        for turn in (0, 1, 2, 3):
            own = np.ones((50, 50), "u2")
            own[25:] = 2
            xy = {
                0: ([24, 7], [24, 40]),
                1: ([7, 25], [40, 25]),
                2: ([25, 42], [25, 9]),
                3: ([42, 24], [9, 24]),
            }
            own = np.rot90(own, turn)
            bone = {
                "bone": "left_calf",
                "start": xy[turn][0],
                "end": xy[turn][1],
                "direct": True,
                "radius": 14,
            }
            f = SimpleNamespace(
                bones=[bone], original=SimpleNamespace(pen=1.5), scale=np.ones(2), context=lambda *a, **k: 0.1
            )
            points = occlusion_banks.collect(own, np.full(own.shape, 255, "u1"))[(1, 2)]
            win = occlusion_banks.Window((1, 2), points, None)
            r = {
                "banks": points[25].reshape(2, 2),
                "samples": 50,
                "ink": 0.8,
                "delta_e": 30,
                "same": 0.05,
                "paired": 32,
            }
            table = {
                1: {"material": "leg", "supports": [{"direct": True, "bone": "left_calf"}]},
                2: {"material": "shoe"},
            }
            label = occlusion_shape.infer(f, win, r, own, np.arange(3), table)
            self.assertEqual(label["front"], 2)
            self.assertEqual(label["reason"], "boot_opening")
            bone["start"], bone["end"] = xy[(turn + 1) % 4]
            self.assertIsNone(occlusion_shape.infer(f, win, r, own, np.arange(3), table))
            bone["direct"] = False
            self.assertIsNone(occlusion_shape.infer(f, win, r, own, np.arange(3), table))

    def test_face_frame_has_to_be_observed_and_local(self):
        eyes = [{"box": [20, 30, 30, 40]}, {"box": [50, 30, 60, 40]}]
        f = SimpleNamespace(original=SimpleNamespace(pen=1.3, landmarks={"face": {"eyes": eyes}}))
        table = {1: {"box": [10, 10, 70, 90]}, 2: {"box": [5, 0, 80, 100]}}
        ids = {"face": 1, "hair": 2}
        self.assertTrue(occlusion_shape._faces(f, np.array([42, 25]), table, ids))
        self.assertFalse(occlusion_shape._faces(f, np.array([42, 83]), table, ids))
        eyes.pop()
        self.assertFalse(occlusion_shape._faces(f, np.array([42, 25]), table, ids))

    def test_no_overrule_from_prior_or_one_depth_jump(self):
        row = {
            "cue": "depth_consensus",
            "front": 1,
            "evidence": [{"source": "native", "weight": 2, "front": 1}],
        }
        m = {"samples": 18, "paired": 12, "ink": 0.8, "delta_e": 20}
        vote = {"front": None, "confidence": 0, "reason": "reverted_unknown", "sources": ["depth"]}
        self.assertIsNone(occlusion_pass._decision(m, vote, None, row, None))
        self.assertIsNone(occlusion_pass._decision(m, vote, None, None, 2))
        geom = {"reason": "sleeve_opening", "front": 2, "along": 0.95, "offset": 0.5, "far": 0.99}
        self.assertEqual(occlusion_pass._decision(m, vote, geom, row, None)[0], 2)
        row["evidence"].append({"source": "bridge", "weight": 2.0, "front": 1})
        self.assertIsNone(occlusion_pass._decision(m, vote, geom, row, None))

    def test_optical_conflict_does_not_appear_as_a_new_order(self):
        m = {"samples": 16, "paired": 14, "ink": 1, "delta_e": 30}
        prior = {
            "front": None,
            "confidence": 0,
            "reason": "measurement_conflict",
            "sources": ["cue", "depth"],
        }
        self.assertIsNone(
            occlusion_pass._decision(m, prior, {"reason": "fringe_over_face", "front": 1}, None, None)
        )

    def test_absent_native_banks_cannot_be_planted_in_a_receipt(self):
        own = np.uint16([[1, 3, 2]])
        scene = SimpleNamespace(
            owners=own,
            nodes={1: {"material": "leg"}, 2: {"material": "shoe"}, 3: {"material": "trim"}},
            rows=[{"parts": [1, 2], "occlusion": {"parts": [1, 2], "banks": [[0, 0], [2, 0]]}}],
        )
        data = {"contacts": {"summary": {}, "groups": []}, "meta": {"occlusion": {}}, "feedback": None}
        with self.assertRaises(ValueError):
            occlusion_pass.check(scene, data)


class Reopening(unittest.TestCase):
    def setUp(self):
        self.base = fixture.RoundTrip("test_wrong_answer_cannot_rebind_or_replace_a_prior")
        self.base.setUp()
        self.addCleanup(self.base.doCleanups)
        self.initial = self.base.build(self.base.root / "fifth")

    def make(self, name, lock=None, parent=None):
        output = self.base.root / name
        with patch.object(layer_vision, "_local", side_effect=AssertionError("No visual replay")):
            virtual_layers.build(
                self.base.src,
                self.base.atlas,
                output,
                previous=parent or self.initial.path,
                budget=0,
                scene_settings=scene_pass.OcclusionSettings(lock=lock),
            )
        return virtual_layers.LayerMap(self.initial.view, output)

    def test_reuses_profile_and_is_independent_of_lock(self):
        lock = self.base.root / "only.png"
        observe.save(lock, np.full(self.initial.owners.shape, 255, "u1"))
        a, b = self.make("unlocked"), self.make("locked", lock)
        self.assertEqual(a.report["version"], scene_pass.OCCLUSION)
        self.assertEqual(a.world.answer, self.initial.world.answer)
        self.assertEqual(a.rows, b.rows)
        self.assertEqual(a.world.data["contacts"], b.world.data["contacts"])
        np.testing.assert_array_equal(a.material, b.material)
        np.testing.assert_array_equal(a.owners, b.owners)
        self.assertTrue(np.all(a.veto[self.initial.veto]))
        self.assertTrue(np.all(b.veto))
        self.assertEqual(scene_pass.validate(self.initial, b)["lost_veto_pixels"], 0)
        self.assertFalse(b.pair(10, 48, 52, 52)["authorizes_edit"])
        self.assertEqual(observe.digest(self.base.src), self.base.stamp)
        with self.assertRaises(ValueError):
            self.make("second", parent=b.path)
        with self.assertRaises(ValueError):
            self.make("skipped", parent=self.base.base)
        with self.assertRaises(FileExistsError):
            self.make("unlocked")

    def test_mismatched_input_profile_rejected(self):
        a = self.make("base6")
        original = deepcopy(a.world.answer)
        a.world.answer["profile"]["hair_length"] = "short"
        self.assertNotEqual(original, a.world.answer)
        with self.assertRaisesRegex(ValueError, "whole-image observation"):
            scene_pass.validate(self.initial, a)


class EvidenceTests(unittest.TestCase):
    def test_hair_extension_stops_at_ink_eye_and_brow(self):
        from character_kit import occlusion_roles
        from character_kit import visible_parts as vp
        from test_role_review import HAIR, SKIN, Stub

        ids = np.ones((128, 128), "u2")
        ids[30:] = 2
        lab = np.zeros((128, 128, 3), "f")
        lab[:] = SKIN
        lab[:30] = HAIR
        # Same pigment in a tuft and a brow. Only the former can extend.
        lab[30:37, 10:25] = HAIR
        lab[30:37, 40:55] = HAIR
        masks = np.zeros((128, 128), bool)
        eyeline = ([38, 38, 60, 48], [70, 38, 90, 48])
        f = Stub(
            ids,
            {1: vp.HAIR, 2: vp.FACE},
            lab,
            masks,
            masks.astype("u1"),
            eyes=eyeline,
            head=(64, 55),
            cranium=~masks,
        )
        f.face_width = 78
        f.near_hair = np.maximum(np.indices(ids.shape)[0] - 29, 0)
        f.skin_tone = f.skin_gap < 5
        f.owner_size = np.bincount(ids.ravel())
        claims = list(occlusion_roles.fringe(f))
        self.assertEqual([c.rect for c in claims], [(10, 30, 25, 37)])
        f.interior[29] = False
        self.assertFalse(list(occlusion_roles.fringe(f)))
        f.interior[29] = True
        f.original.landmarks["face"]["eyes"] = []
        self.assertFalse(list(occlusion_roles.fringe(f)))

    def test_unknown_path_reports_intervening_objects_without_an_order(self):
        from character_kit import occlusion_trace

        data = np.uint16([[1, 1, 3, 2, 2]])

        class View:
            width = 1
            raw = np.full((1, 5, 4), 255, "u1")

            def __getitem__(self, key):
                return np.zeros(data.shape, "u1")

        scene = SimpleNamespace(
            view=View(),
            rows=[],
            owners=data,
            nodes={1: {"material": "leg"}, 2: {"material": "shoe"}, 3: {"material": "trim"}},
            fragments={},
        )

        def assess():
            result = occlusion_trace.describe(scene, (0, 0), (4, 0))
            self.assertFalse(result["authorizes_edit"])
            self.assertNotIn("front", result)
            return result["assessment"]

        self.assertEqual(assess(), "intervening_surface")
        scene.view.raw[:, 2, 3] = 0
        self.assertEqual(assess(), "interrupted_by_transparency")
        data[0, 0] = 0
        self.assertEqual(assess(), "unassigned_endpoint")
        data[0, 0] = 2
        self.assertEqual(assess(), "disconnected_on_transect")

    def test_tiny_mount_at_silhouette_is_not_an_attachment_vote(self):
        ids = np.zeros((80, 80), "u2")
        ids[10:25, 10:25] = 1
        ids[25:75, 4:70] = 2
        alpha = np.full(ids.shape, 255, "u1")
        table = {1: {"pixels": 225}, 2: {"pixels": 3300}}
        names = {1: "trim", 2: "cloth"}

        def hosts():
            return occlusion_pass._hosts(occlusion_banks.collect(ids, alpha), names, table, ids)

        self.assertFalse(hosts())
        ids[ids == 0] = 2
        self.assertEqual(hosts(), {(1, 2): 2})


class OpticalTests(unittest.TestCase):
    def setUp(self):
        self.ids = np.ones((64, 64), "u2")
        self.ids[:, 32:] = 2
        self.lab = np.zeros((64, 64, 3), "f")
        self.lab[:] = [75, 4, 16]
        self.lab[:, 32:] = [36, 16, -26]
        self.ink = np.zeros((64, 64), bool)
        self.edges = occlusion_banks.collect(self.ids, np.full_like(self.ids, 255, dtype="u1"))[(1, 2)]

    def test_shading_cannot_reverse_ownership_without_paint_evidence(self):
        from character_kit import occlusion_shadow
        from character_kit import reading_paint as paints

        tones = np.full(self.ids.shape, paints.BASE, "u1")
        self.lab[:, 26:32, 0] -= 16

        def witness():
            return occlusion_shadow.measure(self.ids, tones, self.lab, (1, 2), self.edges, 2)

        self.assertIsNone(witness())
        tones[:, 26:32] = paints.SHADOW
        self.assertEqual(witness()["front"], 2)
        # At an intervening opaque stripe the retained samples cease to be a continuous edge.
        self.ids[:, 25] = 3
        self.assertIsNone(witness())

    def test_two_scale_pigment_edge_abstains_at_an_x_or_a_gradient(self):
        from character_kit import occlusion_pigment

        def cue():
            return occlusion_pigment.measure(self.ids, self.lab, self.ink, (1, 2), self.edges, 2)

        self.assertIsNone(cue())
        self.lab[32:, :32, 0] -= 25
        self.assertEqual(cue()["front"], 2)
        self.lab[32:, 32:, 0] -= 25
        self.assertIsNone(cue())
        self.lab[:, :, 0] = np.arange(64)[:, None]
        self.assertIsNone(cue())

    def test_two_optical_sources_only_count_once_and_opposites_cancel(self):
        a = {"front": 1, "support": 8, "scales": 2, "confidence": 0.82}
        b = dict(a, front=2)
        self.assertEqual(occlusion_banks._combine(a, a), a)
        self.assertIsNone(occlusion_banks._combine(a, b)["front"])
        self.assertIsNone(occlusion_banks._combine(None, dict(a, scales=1)))


class GraphTests(unittest.TestCase):
    @staticmethod
    def edge(i, a, b, known=True):
        return {
            "id": i,
            "parts": [a, b],
            "front": a if known else None,
            "back": b if known else None,
            "grid": "one",
            "evidence": [],
        }

    def test_proposal_cannot_displace_other_confirmed_edges(self):
        rows = [self.edge(1, 1, 2), self.edge(2, 2, 3), self.edge(3, 3, 1, False)]
        verdict = occlusion_pass._commit(rows, [(rows[-1], (3, "test"), {})])
        self.assertFalse(verdict[0]["accepted"])
        self.assertEqual([r["front"] for r in rows], [1, 2, None])

    def test_duplicate_edges_can_only_reverse_together(self):
        rows = [self.edge(i, 1, 2) for i in (1, 2)]
        edits = [(r, (2, "test"), {}) for r in rows]
        self.assertFalse(occlusion_pass._commit(rows, edits[:1])[0]["accepted"])
        result = occlusion_pass._commit(rows, edits)
        self.assertTrue(all(d["accepted"] for d in result))
        self.assertEqual([r["front"] for r in rows], [2, 2])


class ReferenceGeometry(unittest.TestCase):
    def test_fill_gaps_only_in_supported_panel_component(self):
        from character_kit import occlusion_roles

        own = np.zeros((40, 40), bool)
        own[1:21, 1:21] = True
        own[25:30, 7:15] = True
        measured = own.copy()
        measured[25:] = False
        measured[1] = False
        rivals = np.zeros_like(own)
        recovered = occlusion_roles.complete_panel(own, measured, rivals)
        self.assertTrue(recovered[1, 10])
        self.assertFalse(recovered[26, 10])
        self.assertFalse(recovered[22, 10])
        rivals[1, 1] = True
        self.assertTrue(np.array_equal(occlusion_roles.complete_panel(own, measured, rivals), measured))

    def test_isolated_bracelet_and_attached_sleeve(self):
        from character_kit import occlusion_roles
        from character_kit import visible_parts as vp
        from scipy.ndimage import find_objects
        from test_role_review import BLUE, Stub

        ids = np.ones((128, 128), "u2")
        ids[:54, :] = 2
        ids[54:69, 61:73] = 3
        lab = np.broadcast_to(np.float32(BLUE), (*ids.shape, 3)).copy()
        f = Stub(
            ids,
            {1: vp.ARM, 2: vp.CLOTH, 3: vp.TRIM},
            lab,
            np.zeros_like(ids, bool),
            np.full_like(ids, vp.CLOTH),
            arm=np.zeros(ids.shape),
        )
        f.skin_tone = np.zeros_like(ids, bool)
        f.owner_size = np.bincount(ids.ravel())
        f.boxes = find_objects(ids)
        f.original.attached = {3}
        f.vote = lambda key: np.full(f.shape, float(key == "cloth"), "f")
        self.assertTrue(any(c.target == vp.CLOTH for c in occlusion_roles.panels(f)))
        f.family[f.ids == 2] = vp.HAIR
        self.assertFalse(list(occlusion_roles.panels(f)))

    def test_temples_and_central_face_use_different_limits(self):
        eyes = [{"box": [20, 30, 30, 40]}, {"box": [50, 30, 60, 40]}]
        f = SimpleNamespace(original=SimpleNamespace(pen=1, landmarks={"face": {"eyes": eyes}}))
        table = {1: {"box": [3, 5, 82, 90]}, 2: {"box": [3, 0, 83, 96]}}
        parts = {"face": 1, "hair": 2}
        temple = occlusion_shape._faces(f, np.array([60, 49]), table, parts)
        self.assertTrue(temple["temple"])
        self.assertIsNone(occlusion_shape._faces(f, np.array([40, 49]), table, parts))


class JointEvidence(unittest.TestCase):
    def test_unrelated_fourth_object_is_not_an_obstruction_at_the_cuff(self):
        ids = np.zeros((70, 80), "u2")
        ids[:35] = 3
        ids[35:] = 4
        ids[:35, :7] = 5
        ids[35:, :7] = 6
        self.assertFalse(occlusion_banks.obstructed(ids, [3, 4], [[37, 34], [37, 35]], 2))
        self.assertTrue(occlusion_banks.obstructed(ids, [3, 4], [[7, 34], [7, 35]], 2))

    def test_a_fold_ending_on_its_own_border_cannot_put_the_other_material_in_front(self):
        from character_kit import occlusion_cues, occlusion_vote
        from test_occlusion_cues import _internal_scene

        ids, lab, ink, banks = _internal_scene(angle=0.0, pw=3.0, with_ink=True, flat_lab=True)
        hint = occlusion_cues.measure(ids, lab, ink, [4, 11], banks, 3.0)
        self.assertIsNotNone(hint["front"])
        row = {"samples": 20, "parts": [4, 11], "paired": 18, "ink": 1.0, "delta_e": 12.0}
        for cue in [
            hint,
            dict(hint, reason="colour_step_ends", confidence=0.9),
            dict(hint, reason="ink_branch_continuity", confidence=0.98),
        ]:
            self.assertIsNone(occlusion_vote.adjudicate([4, 11], None, [row], cue, [])["front"])

    def test_witness_on_a_new_owner_does_not_reuse_attachment_semantics(self):
        owners = np.ones((30, 40), "u2")
        owners[:, 20:] = 7
        prior = [
            {
                "id": 1,
                "parts": [1, 2],
                "banks": [[19, 15], [20, 15]],
                "front": 2,
                "evidence": [{"front": 2, "source": "attachment", "weight": 2.2}],
            }
        ]
        self.assertFalse(occlusion_pass._remeasure(owners, prior, 1.5))

    def test_veto_on_a_nearby_contact_does_not_depend_on_the_graph_order(self):
        rows = [GraphTests.edge(1, 1, 2, False), GraphTests.edge(2, 2, 1, False)]
        for ordering in (rows, rows[::-1]):
            edits = [(r, (r["parts"][0], "test"), {}) for r in ordering]
            self.assertFalse(any(d["accepted"] for d in occlusion_pass._commit(rows, edits)))
            self.assertTrue(all(r["front"] is None for r in rows))
