"""Controlled negative cases for boundary ownership and local order."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import adaptive_order as order
from character_kit import boundary_fields as bf
from character_kit import (
    boundary_limbs,
    inspection,
    layer_anatomy,
    observe,
    reading_review,
    virtual_layers,
)
from character_kit import boundary_review as br
from character_kit import material_regions as ev
from character_kit import reading_paint as paint
from character_kit import visible_parts as vp
from studio_grid import Grid
from test_inspection_roundtrip import observations
from test_material_ownership import Frame


def bank(k, a, b, x):
    return {
        "id": k,
        "parts": [a, b],
        "box": [x - 2, 25, x + 3, 78],
        "banks": [[x - 1, 50], [x, 50]],
        "grid": "B3.b2",
        "families": ["cloth", "hair"],
        "samples": 14,
        "front": a,
        "back": b,
        "state": "hypothesis",
        "evidence": [],
        "original_front": None,
        "original_state": "unknown",
        "original_cue": "none",
        "margin": 2.5,
        "review": True,
        "cue": "observed",
    }


class BoundaryControl(unittest.TestCase):
    def setUp(self):
        self.v = Frame((160, 128))
        self.v.width = 1.1
        self.v.grid = Grid(*self.v.size)
        self.v["inverse_depth"][:, :60] = 45000
        self.v["inverse_depth"][:, 60:] = 20000
        self.ids = self.v["part_id"]
        self.ids[:, 60:] = 2
        self.v["material"][:, 60:] = vp.HAIR

    def test_depth_needs_independent_corroboration_and_no_taper(self):
        row = bank(5, 1, 2, 60)
        row.update(front=None, back=None, state="unknown")
        sample = order.observe(self.v, self.ids, row)
        self.assertEqual(sample["depth_front"], 1)
        row["evidence"] = [{"source": "depth", "front": 1, "weight": 1.5, "cue": "low_step"}]
        order.reinforce(row, sample)
        self.assertIsNone(row["front"])
        row["evidence"].append({"source": "contour", "front": 1, "weight": 1.45, "cue": "two_radii"})
        order.reinforce(row, dict(sample, taper=True))
        self.assertIsNone(row["front"])
        order.reinforce(row, sample)
        self.assertEqual(row["front"], 1)
        self.assertTrue(row["review"])

    def test_tie_must_be_on_the_observed_ankle(self):
        v = self.v
        y, x = np.indices(v["material"].shape)
        s, u = (y - 36) / 100, (x - 57) / 20
        skin = (x >= 51) & (x <= 62) & (y >= 65) & (y < 153)
        tail = ((y >= 76) & (y < 108) & (x >= 67) & (x < 72)) | ((y >= 76) & (y < 86) & (x >= 63) & (x < 76))
        v["material"][:] = vp.OUT
        v["material"][skin] = vp.LEG
        v["material"][tail] = vp.SHOE
        scene = SimpleNamespace(
            owners=self.ids,
            material=v["material"],
            veto=self.ids == 0,
            ownership=SimpleNamespace(parser=np.zeros_like(self.ids)),
        )
        f = bf.Fields(v, scene, {})
        f.leg[:] = np.abs(u)
        f.skin = skin
        f.chroma[tail] = 34
        f.l[tail] = np.where(y[tail] < 84, 110, 209)
        f.ink[:] = tail
        boundary_limbs._hanging(f, np.s_[:, :], s, u, 20, skin)
        self.assertFalse(f.risk.any())
        boundary_limbs._hanging(f, np.s_[:, :], s, u, 20, skin | tail)
        self.assertTrue(f.risk[85, 68] & bf.TETHER)

    def test_head_guard_is_local_even_when_crop_has_nonzero_origin(self):
        frame = self.v
        frame["material"][:, 113:] = vp.OUT
        frame["part_id"][:, 113:] = 0
        frame.raw[:, 113:, 3] = 0
        # Leave a separate neutral rim around the warm inner ear.
        frame["material"][47:62, 99:110] = vp.TRIM
        frame["paint"][48:61, 99] = paint.LINE
        frame.raw[48:61, 100:109, :3] = [241, 153, 149]
        scene = SimpleNamespace(
            owners=self.ids,
            material=frame["material"],
            veto=self.ids == 0,
            ownership=SimpleNamespace(parser=np.zeros_like(self.ids)),
        )
        f = bf.Fields(frame, scene, {})
        f.eyes = [np.array([53, 103]), np.array([85, 103])]
        bf.head_edges(f)
        self.assertTrue(f.risk[54, 96] & bf.APPENDAGE)
        self.assertFalse(f.risk[:32].any())
        self.assertFalse(f.offer.any())

    def test_unknown_on_thin_or_transparent_bank(self):
        self.ids[:, 62:] = 3
        row = bank(1, 1, 2, 60)
        self.assertEqual(order.observe(self.v, self.ids, row)["decision"], "narrow_or_interrupted")
        self.ids[:, 62:] = 2
        self.v.raw[:, 62, 3] = 0
        self.assertEqual(order.observe(self.v, self.ids, row)["paired"], 0)
        self.v.raw[:, 62, 3] = 255
        self.v["inverse_depth"][:] = np.arange(128, dtype="u2") * 436
        self.assertIsNone(order.observe(self.v, self.ids, row)["depth_front"])

    def test_short_neutral_rim_cannot_override_slope_or_reverse_depth(self):
        self.v.raw[:, :60, :3] = [68, 67, 68]
        self.v.raw[:, 60:, :3] = [214, 196, 193]
        self.v.raw[:, 59:61, :3] = [39, 37, 39]
        self.v["paint"][:, 59:61] = paint.LINE
        row = bank(1, 1, 2, 60)
        row.update(recovered=True, box=[58, 42, 63, 50], samples=8, front=None, back=None, state="unknown")
        self.assertEqual(order.observe(self.v, self.ids, row)["silhouette_front"], 1)
        self.v["inverse_depth"][:] = np.arange(128, dtype="u2") * 472
        self.assertIsNone(order.observe(self.v, self.ids, row)["silhouette_front"])
        self.v["inverse_depth"][:, :60] = 21000
        self.v["inverse_depth"][:, 60:] = 45000
        self.assertIsNone(order.observe(self.v, self.ids, row)["silhouette_front"])
        self.v["paint"][:] = paint.BASE
        self.assertIsNone(order.observe(self.v, self.ids, row)["silhouette_front"])

    def test_coloured_crease_needs_real_depth_and_rejects_achromatic_line(self):
        self.v.raw[:, :60, :3] = [236, 234, 240]
        self.v.raw[:, 60:, :3] = [194, 68, 84]
        self.v.raw[:, 60:62, :3] = [162, 34, 55]
        self.v["paint"][:, 60:62] = paint.LINE
        row = bank(1, 1, 2, 60)
        self.v["inverse_depth"][:, :60] = 13000
        self.v["inverse_depth"][:, 60:] = 47000
        row.update(front=None, back=None, state="unknown")
        observation = order.observe(self.v, self.ids, row)
        self.assertEqual(observation["ink_front"], 2)
        order.reinforce(row, observation)
        self.assertEqual(row["front"], 2)
        self.v.raw[:, 60:62, :3] = [45, 45, 45]
        self.assertIsNone(order.observe(self.v, self.ids, row)["ink_front"])
        self.v["inverse_depth"][:] = 21000
        self.v.raw[:, 60:62, :3] = [162, 34, 55]
        self.assertIsNone(order.observe(self.v, self.ids, row)["ink_front"])

    def test_local_two_hop_never_counts_as_a_contact(self):
        self.ids[:, 64:] = 3
        pair = [bank(1, 1, 2, 60), bank(2, 2, 3, 64)]
        pair[0]["families"] = ["cloth", "trim"]
        pair[1]["families"] = ["trim", "hair"]
        routes = order.indirect(self.v, self.ids, pair)
        self.assertEqual(len(routes), 1)
        self.assertEqual(len(pair), 2)
        self.assertFalse(routes[0]["authorizes_edit"])
        self.v.raw[:, 62, 3] = 0
        self.assertFalse(order.indirect(self.v, self.ids, pair))
        self.v.raw[:, 62, 3] = 255
        self.ids[:, 62] = 4
        self.assertFalse(order.indirect(self.v, self.ids, pair))
        self.ids[:, 62] = 2
        pair.append(bank(3, 3, 1, 62))
        self.assertFalse(
            any(r["front"] == 1 and r["back"] == 3 for r in order.indirect(self.v, self.ids, pair))
        )

    def test_missing_adjacency_is_physical_and_unique(self):
        extra = list(order._fresh(self.v, self.ids, self.v["material"], [], 6, last_id=30))
        self.assertTrue(extra)
        for row in extra:
            self.assertGreater(row["id"], 30)
            a, b = np.array(row["banks"])
            self.assertEqual(np.abs(a - b).sum(), 1)
        self.assertFalse(list(order._fresh(self.v, self.ids, self.v["material"], extra, 6)))
        self.v.raw[:, 60, 3] = 0
        self.assertFalse(list(order._fresh(self.v, self.ids, self.v["material"], [], 6)))

    def test_projection_preserves_detail_and_all_old_vetoes(self):
        v = self.v
        test = np.zeros(v.size[::-1], bool)
        test[34:65, 20:37] = True
        ids = self.ids.copy()
        old = ids == 2
        old[55, 28] = True
        f = SimpleNamespace(owner=ids, risk=np.uint8(test) * bf.ENCLOSED, offer=np.uint8(test) * vp.TRIM)
        scene = SimpleNamespace(
            owners=ids, material=v["material"], veto=old, carrier=np.zeros_like(v["material"])
        )
        v["motif_id"][41, 30] = 3
        v["feature_id"][43, 30] = 6
        v["paint"][46, 30] = paint.HIGHLIGHT
        v["paint"][48, 30] = paint.LINE
        v["paint"][48, 31] = paint.TRANSITION
        v["lock_id"][49, 30] = 8
        v.raw[52, 30, 3] = 145
        marks = SimpleNamespace(
            alt=np.zeros_like(f.risk), cues=np.zeros_like(ids), look=np.zeros_like(f.risk)
        )
        flags = np.zeros_like(f.risk)
        family, owners, signals, split = br._split(v, scene, f, marks, flags)
        self.assertEqual(len(split), 1)
        change = owners != ids
        self.assertTrue(change[58, 28])
        self.assertFalse(change[old].any())
        self.assertFalse(change[[41, 43, 46, 48, 49, 52], 30].any())
        self.assertFalse(change[48, 31])
        self.assertTrue(np.all(signals[change]))
        self.assertTrue(np.all(family[change] == vp.TRIM))
        self.assertTrue(np.all(flags[change] & layer_anatomy.CHANGED))
        self.assertTrue(np.all(marks.cues[change] & ev.REVIEW))
        f.risk[35, 23] |= bf.AMBIGUOUS
        guarded = br._split(v, scene, f, SimpleNamespace(alt=np.zeros_like(f.risk)), np.zeros_like(flags))
        self.assertFalse(guarded[-1])

    def test_conflicting_candidates_cannot_pick_a_winner(self):
        initial = SimpleNamespace(
            owners=self.ids,
            material=self.v["material"],
            veto=self.ids == 0,
            ownership=SimpleNamespace(parser=np.zeros_like(self.ids)),
        )
        f = bf.Fields(self.v, initial, {})
        sl = np.s_[30:60, 30:40]
        f.note(sl, f.solid[sl], bf.ENCLOSED, vp.TRIM)
        f.note(sl, f.solid[sl], bf.LIMB, vp.ARM)
        self.assertFalse(f.offer.any())
        self.assertTrue(np.all(f.risk[sl] & bf.AMBIGUOUS))

    def test_no_seam_claim_from_pigment_across_ink(self):
        v = self.v
        v["material"][:, :57] = vp.CLOTH
        v["material"][:, 57:60] = vp.ARM
        v["paint"][:, 56] = paint.LINE
        scene = SimpleNamespace(
            owners=self.ids,
            material=v["material"],
            veto=self.ids == 0,
            ownership=SimpleNamespace(parser=np.full_like(self.ids, (4 << 8) + 237)),
        )
        f = bf.Fields(v, scene, {})
        bf.unsupported_edges(f)
        self.assertFalse(f.risk[:, 57:60].any())


class SceneUpgrade(unittest.TestCase):
    def test_reuse_layer_maps_validation_and_no_recursive_review(self):
        with (
            TemporaryDirectory() as root,
            patch.object(observe, "models_at", lambda _: {}),
            patch.object(observe, "observe_master", observations),
        ):
            base = Path(root)
            src, atlas, v2, v3 = [base / k for k in ["raw.png", "atlas", "old", "new"]]
            a = np.full((126, 100, 4), [187, 37, 70, 255], "u1")
            a[:, 50:, :3] = [90, 116, 180]
            a[:12, :, 3] = 0
            observe.save(src, a)
            original = observe.digest(src)
            inspection.run(src, atlas, None)
            first = virtual_layers.build(src, atlas, v2, budget=0)
            with patch.object(ev, "second_view", side_effect=AssertionError("parser ran twice")):
                updated = virtual_layers.build(src, atlas, v3, budget=0, previous=v2, ora=True)
            self.assertEqual(first["version"], "local-surfaces-2")
            self.assertEqual(updated["version"], br.VERSION)
            result = virtual_layers.verify(src, atlas, v3, [(44, 50)], [(46, 50, 61, 50)])
            self.assertGreater(result["verified_ora_layers"], 0)
            self.assertEqual(observe.digest(src), original)
            self.assertFalse(result["authorizes_edit"])
            view = reading_review.Reading(src, atlas)
            old = virtual_layers.LayerMap(view, v2)
            new = virtual_layers.LayerMap(view, v3)
            self.assertFalse((old.veto & ~new.veto).any())
            with self.assertRaisesRegex(ValueError, "once only"):
                virtual_layers.build(src, atlas, base / "again", previous=v3, budget=0)
            observe.save(v3 / "prior_veto.png", np.full(a.shape[:2], 87, "u1"))
            with self.assertRaisesRegex(ValueError, "Changed layer evidence"):
                virtual_layers.LayerMap(view, v3)


if __name__ == "__main__":
    unittest.main()
