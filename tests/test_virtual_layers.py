"""Small analytic controls for occlusion and the non-writing preview handoff."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import (
    colourspace,
    inspection,
    layer_anatomy,
    layer_order,
    layer_vision,
    locate,
    observe,
    reading_review,
    virtual_layers,
)
from character_kit import hidden_curves as curves
from character_kit import reading_paint as paint
from character_kit import visible_parts as vp
from test_inspection_roundtrip import observations


def seam(i, a, b, grid="B2.a2", margin=2):
    return {
        "id": i,
        "parts": [a, b],
        "families": ["cloth", "hair"],
        "front": a,
        "back": b,
        "grid": grid,
        "box": [3, 5, 45, 36],
        "margin": margin,
        "review": False,
        "samples": 22,
        "cue": "depth_consensus",
        "state": "hypothesis",
        "original_state": "unknown",
        "original_front": None,
        "evidence": [],
    }


class LocalRelations(unittest.TestCase):
    def test_disjoint_reversals_and_local_cycles(self):
        rows = [seam(1, 1, 2), seam(2, 2, 3), seam(3, 3, 1, margin=0.7), seam(4, 2, 1, grid="C3.d2")]
        layer_order.local_dag(rows)
        self.assertEqual([r["front"] for r in rows], [1, 2, None, 2])
        self.assertEqual(rows[2]["cue"], "local_cycle")
        virtual_layers._check_cycles(rows)
        with self.assertRaises(ValueError):
            virtual_layers._check_cycles([seam(1, 1, 2), seam(2, 2, 1)])

    def test_visual_vote_needs_optical_support(self):
        row = seam(1, 1, 2)
        layer_order.decide(row)
        answer = {"A": "cloth", "B": "hair", "order": "B_front", "cue": "covered_end"}
        self.assertEqual(layer_vision.consider(row, answer), "no_independent_support")
        self.assertIsNone(row["front"])
        row["evidence"].append({"source": "depth", "front": 2, "cue": "depth", "weight": 0.9})
        self.assertEqual(layer_vision.consider(row, answer), "corroborated")
        self.assertEqual(row["front"], 2)
        self.assertTrue(row["review"])
        self.assertEqual(layer_vision.consider(row, dict(answer, A="leg")), "different_materials")
        with self.assertRaises(ValueError):
            layer_vision.consider(row, dict(answer, notes="not part of the contract"))

    def test_same_cue_cannot_outvote_conflicting_independent_evidence(self):
        r = seam(1, 1, 2)
        r["evidence"] = [{"source": "cast", "cue": "casting", "front": 1, "weight": 2.25}] * 5
        r["evidence"].append({"source": "terminal", "cue": "hem", "front": 2, "weight": 2.25})
        layer_order.decide(r)
        self.assertIsNone(r["front"])
        self.assertEqual(r["cue"], "conflicting_order")

    def test_no_cloud_fallback_or_untrusted_redirect(self):
        with patch.object(layer_vision, "_local") as call:
            for name in ["https://remote", "x:cloud", "model:latest/remote"]:
                with self.assertRaises(ValueError):
                    layer_vision.local_model(name, 11434)
            call.assert_not_called()
            call.side_effect = [
                {"models": [{"name": "test:1", "digest": "ok", "size": 123}]},
                {"capabilities": ["vision"], "remote_host": "somewhere"},
            ]
            with self.assertRaises(ValueError):
                layer_vision.local_model("test:1", 11434)

    def test_terminal_does_not_cross_empty_space(self):
        left = curves.terminal([[4, 20], [10, 20], [16, 20]], 10)
        right = curves.terminal([[73, 20], [68, 20], [64, 20]], 10)
        cubic, _ = curves.cubic(left, right)
        owners = np.ones((50, 90), "u2")
        family = np.full_like(owners, vp.HAIR, "u1")
        owners[:, 23:50] = 2
        family[:, 23:50] = vp.CLOTH
        r = curves.hidden_span(cubic, owners, family, vp.HAIR)
        self.assertEqual(r["front"], 2)
        pts = curves.raster_points(r["hidden_cubic"])
        self.assertTrue(np.all((pts[:, 0] >= 23) & (pts[:, 0] < 50)))
        owners[:, 35:37] = 3
        self.assertIsNone(curves.hidden_span(cubic, owners, family, vp.HAIR))
        owners[:, 35:37] = 0
        self.assertIsNone(curves.hidden_span(cubic, owners, family, vp.HAIR))
        self.assertIsNone(curves.cubic(left, (right[0], -right[1], 0)))

    def test_shaded_carrier_keeps_the_highlight_separate(self):
        class Dummy(dict):
            width = 1.5
            raw = np.full((72, 56, 4), 255, "u1")

        owners = np.ones((72, 56), "u2")
        view = Dummy(
            paint=np.full(owners.shape, paint.SHADOW, "u1"),
            paint_evidence=np.zeros_like(owners),
            lock_id=owners.copy(),
        )
        view["paint"][30:33, 24:27] = paint.HIGHLIGHT
        observed = view["paint"].copy()
        self.assertEqual(layer_anatomy.light_carriers(view, owners)[31, 25], paint.SHADOW)
        self.assertTrue(np.array_equal(observed, view["paint"]))
        owners[30:33, 24:27] = 2
        self.assertFalse(layer_anatomy.light_carriers(view, owners).any())

    def test_inferred_pose_is_not_a_reassignment(self):
        hints = {
            "left_elbow": {"xy": [18, 20], "state": "occluded", "grid": "B1"},
            "left_wrist": {"xy": [18, 53], "state": "projected", "grid": "B3"},
        }
        arm, _, _, rows = layer_anatomy.supports((100, 80), np.ones(2), hints)
        self.assertFalse(rows[0]["direct"])
        self.assertGreaterEqual(float(arm.min()), 0.79)


class ArchiveAndQuery(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.src = self.root / "source.png"
        self.atlas = self.root / "atlas"
        self.scene = self.root / "layers"
        for name, fn in (("models_at", lambda _: {}), ("observe_master", observations)):
            p = patch.object(observe, name, fn)
            p.start()
            self.addCleanup(p.stop)
        raw = np.full((126, 100, 4), [187, 37, 70, 255], "u1")
        raw[:, 50:, :3] = [90, 116, 180]
        raw[0:12, :, 3] = 0
        raw[14:18, :, 3] = 117
        self.raw = raw

    def _run(self, array):
        colourspace.save_srgb(self.src, array)
        stamp = observe.digest(self.src)
        inspection.run(self.src, self.atlas, None)
        report = virtual_layers.build(self.src, self.atlas, self.scene, ora=True, budget=0)
        checked = virtual_layers.verify(self.src, self.atlas, self.scene, [(19, 42)], [(17, 50, 26, 50)])
        self.assertFalse(checked["authorizes_edit"])
        self.assertEqual(checked["verified_ora_layers"], report["counts"]["colour_layers"])
        self.assertGreater(checked["verified_ora_layers"], 0)
        self.assertEqual(observe.digest(self.src), stamp)
        return checked["points"][0]["surface"]["id"]

    def test_native_precision_visible_layers(self):
        self._run(self.raw.astype("u2") * 256 + np.uint16(0))

    def test_target_may_only_narrow_and_stale_output_is_rejected(self):
        key = self._run(self.raw)
        picker = locate.Locator(self.src, self.atlas, layer_map=self.scene)
        verdict, picks, scope = picker.plan(locate.options("头发", surface=key))
        self.assertTrue(picks)
        self.assertTrue(np.all(picker.layers.owners[scope] == key))
        self.assertFalse(verdict["authorizes_edit"])
        observe.save(self.scene / "protect.png", np.full(self.raw.shape[:2], 255, "u1"))
        with self.assertRaisesRegex(ValueError, "Changed layer evidence"):
            virtual_layers.LayerMap(picker.view, self.scene)
        with self.assertRaises(FileExistsError):
            virtual_layers.build(self.src, self.atlas, self.scene)

    def test_missing_layer_evidence_will_not_select_a_surface(self):
        self._run(self.raw)
        picker = locate.Locator(self.src, self.atlas)
        with self.assertRaises(ValueError):
            picker.plan(locate.options("头发", surface=1))
        reading = virtual_layers.LayerMap(reading_review.Reading(self.src, self.atlas), self.scene)
        reading.rows = [dict(seam(4, 1, 2), front=None, back=None)]
        scope = np.ones(self.raw.shape[:2], bool)
        self.assertEqual(reading.restrict(scope, None, ["4", "front"]), "unverified_order")


if __name__ == "__main__":
    unittest.main()
