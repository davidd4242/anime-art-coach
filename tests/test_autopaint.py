"""Synthetic controls for unannotated illustration passes. Runs without any model or user artwork."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import arm_pose
import figure_parts
import illustration_models
import local_colour
import lock_flow
import paint_automation
import strand_colour
import studio
from colorfix import from_lab
from studio_grid import Grid
from svg_repair import Patch, render


class ParseTests(unittest.TestCase):
    def test_reject_manual_inputs_before_loading_models(self):
        for key in ("part_guide", "form_guide", "eye_boxes", "protect", "references", "fixes", "auto_form"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "untouched source"):
                studio.run("absent.png", "absent", auto_paint=True, **{key: "manual"})

    def test_models_have_distinct_integrity_checks(self):
        with TemporaryDirectory() as tmp:
            for key in ("anime_parts", "anime_pose"):
                self.assertRaises(ValueError, illustration_models.verified, tmp, key)
                (Path(tmp) / f"{key}.onnx").write_bytes(b"incomplete")
                self.assertRaisesRegex(ValueError, "SHA-256", illustration_models.verified, tmp, key)

    def test_views_and_coverage(self):
        mask = np.ones((40, 50), bool)
        mask[:3] = False
        a = np.full(mask.shape, 10, np.uint8)
        b = a.copy()
        b[:, 20:] = 11
        hair = np.full_like(a, 3)
        hair[10:25, 5:18] = 1
        label, counts, _ = figure_parts.fuse([a, b, hair], mask)
        self.assertFalse(np.any(label[:3]))
        self.assertEqual(label[6, 30], 10)
        self.assertEqual(counts[6, 30], 2)
        label, _, _ = figure_parts.fuse([hair, hair, b], mask)
        self.assertEqual(label[11, 8], 1)
        self.assertEqual(label[8, 8], 3)

    def test_ornament_versus_continuing_highlight(self):
        labels = np.full((160, 110), 3, np.uint8)
        colour = np.full((160, 110, 3), [253, 118, 145], np.uint8)
        labels[50:69, 43:49] = 11
        ink = np.zeros_like(labels, np.float32)
        stripe = labels.copy()
        figure_parts._enclosed_colour(colour, stripe, ink)
        self.assertTrue(np.all(stripe == 3))
        colour[labels == 11] = [241, 207, 52]
        figure_parts._enclosed_colour(colour, labels, ink)
        self.assertEqual(labels[54, 47], 11)

    def test_arm_consensus_requires_a_visible_route_and_multiple_crops(self):
        support = np.ones((176, 192), bool)
        votes = np.zeros((18, 12, 3))
        votes[:, 3] = [53.0, 110.0, 0.65]
        votes[:, 5] = [91.0, 45.0, 0.35]
        votes[14:, 5] = [24.0, 157.0, 0.96]
        found = arm_pose.choose_chain(votes, [88, 77], support, 71.0, "right")
        self.assertIsNotNone(found)
        pair, _, indices, _ = found
        self.assertEqual(len(indices), 14)
        self.assertLess(pair[1, 1], pair[0, 1])
        self.assertIsNone(arm_pose.choose_chain(votes[:6], [88, 77], support, 71.0, "right"))
        support[60:106, :] = False
        self.assertIsNone(arm_pose.choose_chain(votes, [88, 77], support, 71.0, "right"))

    def test_detached_sleeve_requires_arm_evidence(self):
        y, x = np.indices((114, 84))
        pts = np.column_stack([x.ravel(), y.ravel()])
        chain = np.float64([[80, 0], [50, 50], [75, 99]])
        self.assertGreater(figure_parts._sleeve_score(pts, chain, 120), 0)
        self.assertEqual(figure_parts._sleeve_score(pts + 150, chain, 120), 0)

    def test_pose_anchors_receive_a_finite_reach(self):
        p = {"left_hip": {"role": "support", "at": [20, 10], "towards": [26, 68], "origin": "pose"}}
        e = {
            "start": [25, 28],
            "end": [27, 66],
            "part": "skirt",
            "part_id": 1,
            "kind": "pull",
            "id": 3,
            "signed_bank_gap": 9,
            "length_px": 38,
            "support": "left_hip",
            "agreement": 0.89,
            "agreement_banks": 0.95,
        }
        shape = (160, 120)
        plane = np.zeros(shape)
        prop = paint_automation.suggest(
            {"schema": "paint-form-1", "source_sha256": "hash"},
            [e],
            [],
            p,
            Grid(120, 160),
            None,
            None,
            {},
            plane,
            plane,
            plane,
            plane,
            {},
        )
        self.assertEqual(len(prop["strokes"]), 1)
        self.assertGreater(next(iter(prop["pins"].values()))["reach"], 0)

    def test_printed_hem_is_distinct_from_long_surface_turn(self):
        pins = {
            "u": {
                "at": [90, 20],
                "towards": [90, 185],
                "role": "hang",
                "origin": "silhouette",
                "part_id": 1,
                "reach": 201,
            }
        }
        grid = Grid(200, 220)
        joints = {
            k: {"status": "projected", "xy": p}
            for k, p in {
                "left_shoulder": [130, 32],
                "right_shoulder": [60, 32],
                "left_hip": [130, 145],
                "right_hip": [60, 145],
            }.items()
        }
        edges = [
            {
                "part": "sleeve",
                "part_id": 1,
                "id": i + 1,
                "start": a,
                "end": b,
                "signed_bank_gap": 18.0,
                "agreement_banks": 1.0,
                "length_px": 45.0,
            }
            for i, (a, b) in enumerate([([72, 170], [113, 168]), ([87, 65], [89, 110])])
        ]
        paint_automation.cloth_supports(edges, pins, np.ones((220, 200), np.int32), {"joints": joints}, grid)
        self.assertEqual([r["kind"] for r in edges], ["overlap", "drape"])


class StrandTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": 1,
            "part": "hair",
            "part_id": 2,
            "axis": [[30, i] for i in range(5, 125, 5)],
            "median_width": 28.0,
        }
        self.labels = np.zeros((130, 64), np.uint16)
        self.labels[:, 12:48] = 1
        self.light = np.zeros(self.labels.shape, np.float32)
        self.lab = np.full((130, 64, 3), [81.0, 2.0, -1.0], np.float32)

    def test_repair_only_an_unsupported_single_row(self):
        m = self.labels.copy()
        m[50, 21] = 0
        m[55, 21] = 0
        ink = self.light.copy()
        ink[55, 21] = 1
        m[66:70, 21] = 0
        n = lock_flow.complete_sections(m, [self.row], self.labels, ink, self.light)
        self.assertEqual(n, 1)
        self.assertEqual(m[50, 21], 1)
        self.assertEqual(m[55, 21], 0)
        self.assertFalse(m[66:70, 21].any())

    def test_no_donors_through_accessory_or_depth_jump(self):
        m = self.labels.copy()
        m[70] = 2
        m[71:] = 1
        self.lab[71:] = [45.0, 48.0, 6.0]
        depth = self.light.copy()
        depth[:51] = 0.7
        pairs = strand_colour.along_segment(self.row, np.array([[30, 60]]), m, m != 0, self.lab, depth, 35)
        pts = np.vstack([item[1] for item in pairs])
        self.assertGreater(int(pts[:, 1].min()), 50)
        self.assertLess(int(pts[:, 1].max()), 70)
        self.assertTrue(np.all(m[pts[:, 1], pts[:, 0]] == 1))

    def test_crossings_stop_a_straight_brush(self):
        weave = np.full((130, 64, 3), 0.9, np.float32)
        self.assertFalse(lock_flow.crossing_guard(weave, self.labels, [self.row]).any())
        for j in range(12, 117, 12):
            line = np.int32([[14, j], [30, j + 8], [46, j]])
            cv2.polylines(weave, [line], False, (0.36, 0.28, 0.31), 1)
        self.assertTrue(lock_flow.crossing_guard(weave, self.labels, [self.row]).any())
        self.assertTrue(self.row["interlaced"])

    def test_real_ridge_needed_for_highlight(self):
        rgb = np.full((*self.labels.shape, 3), 0.68, np.float32)

        def find():
            return list(
                paint_automation._strands(
                    [self.row], rgb, self.labels, self.light, self.light, self.labels == 0, 64
                )
            )

        self.assertFalse(find())
        rgb += 0.14 * np.exp(-((np.arange(64) - 30) ** 2) / 26)[None, :, None]
        self.assertTrue(any(i[5] == "highlight" for i in find()))
        self.row["interlaced"] = True
        self.assertFalse(find())

    def test_width_follows_the_measured_lock(self):
        row = {**self.row, "width_profile": np.linspace(10, 42, len(self.row["axis"]))}
        width, facing = paint_automation.ribbon_profile(row, np.array(row["axis"]), [-1.0, 0.0])
        self.assertGreater(width[-1], width[0])
        self.assertAlmostEqual(abs(facing), 1.0)

    def test_disagreeing_or_missing_rails_require_review(self):
        hit = self.labels == 1
        xy = np.column_stack([np.arange(18, 42), np.full(24, 60)])
        self.lab[60, :, 1] = 39
        self.assertIsNotNone(
            strand_colour.sample(self.row, xy, self.labels, hit, self.lab, self.light, 500, "spill")
        )
        hit[:] = False
        self.assertIsNone(
            strand_colour.sample(self.row, xy, self.labels, hit, self.lab, self.light, 500, "spill")
        )


class ColourTests(unittest.TestCase):
    def test_only_washed_out_lit_skin_is_eligible(self):
        shape = (160, 240)
        lab = np.zeros((*shape, 3), np.float32)
        ids = np.zeros(shape, np.uint16)
        definitions = []
        for i, (role, swatch) in enumerate(
            [("face", (93, 8, 2)), ("leg", (99, 1, 1)), ("arm", (91, 10, 3))], 1
        ):
            x = (i - 1) * 80
            ids[10:145, x + 8 : x + 72] = i
            lab[10:145, x + 8 : x + 72] = swatch
            definitions.append({"id": i, "pixels": 64 * 135, "box": [x + 8, 10, x + 72, 145], "part": role})
        lab[10:38, 88:152] = [76, 14, 3]
        valid = ids > 0
        ink = np.zeros_like(ids, dtype=np.float32)
        ink[72:75] = 1.0
        allowed = valid.copy()
        allowed[105:110] = False
        jobs = []
        stats = local_colour.measure(lab, ids, definitions, ink, valid)
        info = local_colour.complexion(
            jobs, from_lab(lab), lab, ids, definitions, ink, allowed, valid, Grid(240, 160), stats
        )
        self.assertEqual(info["face_part"], 1)
        self.assertEqual(len(jobs), 1)
        g = jobs[0]
        x, y, r, b = g.box
        mask = np.zeros(shape, bool)
        mask[y:b, x:r] = g.mask()
        self.assertTrue(mask.any())
        self.assertFalse(np.any(mask & ((ids != 2) | ~allowed | (ink > 0))))
        self.assertFalse(mask[:38].any())

    def test_no_face_no_skin_correction(self):
        self.assertEqual(
            local_colour.complexion([], None, None, None, [], None, None, None, Grid(48, 58), [])["status"],
            "review",
        )

    @staticmethod
    def spot_fixture(anchor=False):
        sz = 640
        y, x = np.indices((sz, sz))
        lab = np.full((sz, sz, 3), [83.0, 5.0, -4.0], np.float32)
        rgb0 = from_lab(lab)
        lab += np.exp(-((y - 320) ** 2 + (x - 320) ** 2) / 4.5**2)[:, :, None] * np.float32([-9, 7, -4])
        ids = np.ones_like(x, np.uint16)
        plane = np.zeros_like(x, np.float32)
        ink = plane.copy()
        if anchor:
            ink[309:316, 316:325] = 0.8
        jobs = []
        local_colour.spots(
            jobs, lab, ids, [{"id": 1, "part": "dress"}], ink, plane, ids > 0, Grid(sz, sz), 0 * ids
        )
        return jobs, lab, rgb0, ids, ink

    def test_clean_glaze_reduces_known_error_and_replays(self):
        jobs, lab, goal, ids, ink = self.spot_fixture()
        self.assertEqual(len(jobs), 1)
        g = jobs[0]
        x, y, r, b = g.box
        sl = np.s_[y:b, x:r]
        rgb = from_lab(lab)
        material = ids[sl].copy()
        material[:, 0:2] = 2
        valid = material > 0
        valid[-2:] = False
        z = ink[sl]
        patch = Patch(rgb[sl], g.mask(), valid, material, material, z, z, z, z, 3)
        svg, pigment, opacity, _ = local_colour.paint(patch, g, [0, 0, r - x, b - y])
        self.assertIn("<path", svg)
        np.testing.assert_array_equal(render(svg)[..., :3], pigment)
        self.assertFalse(opacity[~valid | (material != 1)].any())
        original = rgb[sl]
        corrected = original + opacity[..., None] * (pigment - original)
        self.assertLess(np.linalg.norm(corrected - goal[sl]), 0.85 * np.linalg.norm(original - goal[sl]))

    def test_crease_touching_ink_is_retained(self):
        jobs, *_ = self.spot_fixture(True)
        self.assertEqual(jobs, [])

    def test_only_same_lock_can_supply_clean_colour(self):
        labels = np.zeros((100, 88), np.uint16)
        labels[:, 10:44] = 1
        labels[:, 44:78] = 2
        lab = np.full((100, 88, 3), [94.0, 5.0, -3.0], np.float32)
        lab[:, 44:] = [56.0, 52.0, 8.0]
        lab[43:51, 34:43] = [80.0, 21.0, 2.0]
        w = np.ones((8, 9), np.float32) * 0.45
        g = local_colour.Glaze(9, "spill", (34, 43, 43, 51), w, np.ones(3), {"material": "hair"}, "B2")
        records = [
            {
                "id": 1,
                "part": "hair",
                "part_id": 9,
                "axis": [[24, y] for y in range(1, 99, 4)],
                "median_width": 34,
            }
        ]
        z = np.zeros_like(labels, np.float32)
        jobs, deferred = local_colour.restrict_hair(
            [g], labels, records, lab, labels * 0 + 9, z, labels > 0, z, Grid(88, 100)
        )
        self.assertFalse(deferred)
        self.assertEqual(len(jobs), 1)
        for witness in jobs[0].info["donors"]:
            x, y = witness["xy"]
            self.assertEqual(labels[y, x], 1)
        self.assertEqual(len(jobs[0].info["donors"]), 2)
        empty, review = local_colour.restrict_hair(
            [g], labels, records, lab, labels * 0 + 9, z, labels == 2, z, Grid(88, 100)
        )
        self.assertFalse(empty)
        self.assertEqual(len(review), 1)


if __name__ == "__main__":
    unittest.main()
