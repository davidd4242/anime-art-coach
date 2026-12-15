"""Whole-image failure modes that should be caught before a picture is edited."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import scene_challenge, scene_consensus, scene_links, scene_spans
from character_kit import visible_parts as vp
from character_kit.scene_regions import Claim


class Corrections(unittest.TestCase):
    def test_follow_only_the_same_connected_boundary(self):
        before = np.full((260, 180), 5, "u2")
        before[:, 90:] = 9
        after = before.copy()
        after[99:102, 89:91] = 12
        row = {"parts": [5, 9], "front": 5, "banks": [[89, 100], [90, 100]], "box": [88, 90, 93, 120]}
        moved = scene_links._follow_seam(before, after, row, 1.0)
        self.assertEqual(moved["previous_banks"], row["banks"])
        for (x, y), key in zip(moved["banks"], row["parts"], strict=True):
            self.assertEqual(before[y, x], key)
            self.assertEqual(after[y, x], key)
        self.assertEqual(row["banks"], [[89, 100], [90, 100]])
        before[[98, 102], :] = 0
        after[[98, 102], :] = 0
        self.assertIs(scene_links._follow_seam(before, after, row, 1.0), row)

    def test_bright_independent_trim_can_overrule_both_coarse_parsers(self):
        shape = (100, 90)
        ids = np.ones(shape, "u2")
        ids[36:58, 30:52] = 2
        family = np.where(ids == 2, vp.TRIM, vp.CLOTH).astype("u1")
        f = SimpleNamespace(ids=ids, shape=shape, family=family, visible=ids > 0, pen=1.0)
        c = Claim(
            2,
            vp.TRIM,
            vp.CLOTH,
            (30, 36, 52, 58),
            np.ones((22, 22), bool),
            (41, 47),
            "carrier_continuity",
            0.99,
            {"colour_overlap": 0.92},
        )
        answer = {0: {"visible": "cloth", "certainty": "clear"}}
        witness = {
            "crossing": {"coverage": 1.0, "continuity": 0.35},
            "shape": {},
            "independent": True,
            "same_material": False,
            "reason": "closed_outline",
        }
        with patch.object(scene_challenge, "_measure", return_value=witness):
            m, details, _ = scene_consensus.settle(f, [c], answer)
        self.assertFalse(m.any())
        self.assertEqual(details[0]["objection"], "closed_outline")
        self.assertEqual(details[0]["status"], "revoked")

    def test_long_hem_is_measured_at_distinct_native_positions(self):
        ids = np.zeros((180, 180), "u2")
        ids[:110, 18:160] = 8
        ids[110:, 18:160] = 4
        fields = SimpleNamespace(
            profile={"layers": []},
            scale=np.ones(2),
            height=180,
            hips=(80, 75),
            pen=1.0,
            lab=np.repeat((ids * 15).astype("f")[..., None], 3, axis=2),
            ink=np.zeros_like(ids, bool),
        )
        nodes = [{"id": 8, "box": [18, 0, 160, 110]}, {"id": 4, "box": [18, 110, 160, 180]}]
        rows = list(scene_spans.measure(fields, ids, {8: "cloth", 4: "leg"}, nodes))
        self.assertGreater(len(rows), 3)
        self.assertGreater(np.ptp([r["banks"][0][0] for r in rows]), 90)
        for r in rows:
            self.assertEqual(r["front"], 8)
            (x, y), (u, v) = r["banks"]
            self.assertEqual(abs(x - u) + abs(y - v), 1)
            self.assertEqual([ids[y, x], ids[v, u]], r["parts"])
        ids[109:111, :] = 0
        self.assertFalse(list(scene_spans.measure(fields, ids, {8: "cloth", 4: "leg"}, nodes)))

    def test_downsampled_contact_is_not_a_visible_crossing(self):
        ids = np.ones((64, 64), "u2")
        ids[:, 32:] = 2
        ids[:, 31] = 3
        raw = np.full((64, 64, 4), 255, "u1")
        view = SimpleNamespace(size=(64, 64), raw=raw)
        row = {"parts": [1, 2], "banks": [[15, 16], [16, 16]]}
        self.assertIsNone(scene_links._native_bank(view, ids, row, np.array([0.5, 0.5])))

    def test_contact_elsewhere_on_a_span_requires_real_banks(self):
        ids = np.ones((400, 400), "u2")
        ids[:, 200:] = 2
        ids[195:214, 199] = 3
        raw = np.full((*ids.shape, 4), 255, "u1")
        raw[:, :200, :3] = [124, 18, 60]
        view = SimpleNamespace(size=ids.shape[::-1], raw=raw, width=2.0)
        section = {
            "parts": [1, 2],
            "banks": [[199, 200], [200, 200]],
            "box": [198, 189, 202, 212],
            "evidence": {},
            "delta_e": 32,
        }
        self.assertIsNone(scene_links._native_bank(view, ids, section, np.ones(2)))
        pair = scene_links._surviving_contact(view, ids, section, np.ones(2))
        self.assertTrue(pair)
        self.assertLess(pair[0][1], 195)
        self.assertEqual([ids[y, x] for x, y in pair], [1, 2])
        raw[:, :, :3] = 140
        self.assertIsNone(scene_links._surviving_contact(view, ids, section, np.ones(2)))
        raw[:, :200, :3] = [124, 18, 60]
        ids[:, 199] = 3
        self.assertIsNone(scene_links._surviving_contact(view, ids, section, np.ones(2)))

    def test_short_real_hem_requires_shared_limb_and_direction(self):
        f = SimpleNamespace(pen=1.0, height=160, hips=(70, 60), scale=np.ones(2))
        ids = np.zeros((160, 140), "u2")
        ids[:100] = 7
        ids[100:] = 12
        supports = [{"bone": "left_thigh", "direct": True}]
        objects = [
            {"id": 7, "box": [0, 0, 140, 100], "supports": supports},
            {"id": 12, "box": [0, 100, 140, 160], "supports": supports},
        ]
        measure = {
            "parts": [7, 12],
            "samples": 7,
            "paired": 6,
            "box": [42, 99, 50, 101],
            "banks": [[46, 99], [46, 100]],
            "delta_e": 18.0,
            "ink": 0.6,
            "same": 0.0,
        }

        def decisions():
            return list(scene_spans.constrained(f, ids, {7: "cloth", 12: "leg"}, objects, [measure]))

        self.assertEqual(decisions()[0]["front"], 7)
        ids[:, :] = ids[::-1].copy()
        self.assertFalse(decisions())
        ids[:, :] = ids[::-1].copy()
        objects[1]["supports"] = []
        self.assertFalse(decisions())

    def test_pleats_are_not_a_separate_jewel(self):
        f = SimpleNamespace(original=SimpleNamespace(pleats={3}))
        item = SimpleNamespace(kind="framed_relief", source=3)
        self.assertEqual(scene_challenge.objection(f, item), "pleated_fabric")

    def test_pose_alone_cannot_relabel_the_other_limb(self):
        s = (160, 160)
        own = np.zeros(s, bool)
        own[5:32, 19:25] = True
        f = SimpleNamespace(
            arm=np.zeros(s),
            leg=np.full(s, 5.0),
            limbs=np.ones(s, "u1"),
            bones=[{"bone": "left_forearm", "direct": True}],
            skin_tone=np.zeros(s, bool),
            other=np.zeros(s, "u1"),
            vote=lambda _k: np.zeros(s),
            ids=np.ones(s, "u2"),
            family=np.full(s, vp.LEG, "u1"),
            visible=own,
        )
        args = (f, np.s_[0:160, 0:160], own, own, vp.LEG)
        self.assertFalse(list(scene_challenge._body(*args)))
        f.skin_tone[:] = True
        self.assertEqual(next(iter(scene_challenge._body(*args))).target, vp.ARM)
