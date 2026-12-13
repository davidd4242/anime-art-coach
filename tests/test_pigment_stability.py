"""Small source-free tests for colour isolation, write vetoes and coarse sampling."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import dye_family
import foreign_pigment as pigments
import hair_flow
import hair_gradient
import hair_islands
import hair_material
import pigment_review
from colorfix import from_lab
from scene import analysis_plate, visible_rgb
from studio_grid import Grid


class TransparencyTests(unittest.TestCase):
    def test_only_fully_transparent_samples_are_neutralised(self):
        rgb = np.random.default_rng(31).random((13, 7, 3), dtype=np.float32)
        alpha = np.tile(np.uint8([0, 1, 20, 130, 245, 254, 255]), (13, 1))
        original = rgb.copy()
        expected = visible_rgb(rgb, alpha)
        np.testing.assert_array_equal(rgb, original)
        np.testing.assert_array_equal(expected[alpha > 0], rgb[alpha > 0])
        self.assertFalse(expected[alpha == 0].any())
        for colour in (0, 1, [0.21, 0.73, 0.87]):
            rgb[alpha == 0] = colour
            actual = visible_rgb(rgb, alpha)
            np.testing.assert_array_equal(expected, actual)
            np.testing.assert_array_equal(analysis_plate(original, alpha), analysis_plate(actual, alpha))
        self.assertIs(rgb, visible_rgb(rgb, None))
        self.assertIs(rgb, visible_rgb(rgb, np.full_like(alpha, 255)))

    def test_a_fork_never_borrows_a_minimum_beyond_a_gap(self):
        grid = Grid(220, 260)
        ids = np.ones((260, 220), np.uint16)
        alpha = np.full_like(ids, 255, np.uint8)
        alpha[130:200, 100:102] = 0
        ids[alpha == 0] = 0
        z = np.full((*ids.shape, 3), [52, 29, -7], np.float32)
        z[127:130, 100:102] = [80, 4, -6]

        def find():
            fields = []
            hair_islands.forks(fields, from_lab(z), z, ids, {1: "hair", 2: "hair"}, alpha, alpha > 150, grid)
            return fields

        self.assertTrue(find())
        # A one-pixel bank does not support a colour estimate.
        alpha[127:130, 99] = 0
        for light in (0, 100):
            z[127:130, 99, 0] = light
            self.assertFalse(find())
        alpha[127:130, 99] = 255
        ids[127:130, 99] = 2
        self.assertFalse(find())


class AnnulusTests(unittest.TestCase):
    def setUp(self):
        self.lab = np.full((144, 180, 3), [78, 6, -5], np.float32)
        self.zero = np.zeros(self.lab.shape[:2], np.float32)
        self.ok = np.ones_like(self.zero, bool)
        self.mark = np.s_[49:54, 78:83]
        self.lab[self.mark] += [0, 9, 0]

    def detect(self):
        return pigments.evidence(from_lab(self.lab), self.lab, self.zero, self.zero, self.ok, Grid(180, 144))

    def test_offset_over_a_gradient_needs_independent_support(self):
        self.lab[:, :, 0] += np.arange(180) * 0.02
        self.lab[:, :, 2] += np.arange(144)[:, None] * 0.01
        (field,) = self.detect()
        self.assertEqual(field.box, (78, 49, 83, 54))
        self.assertEqual(field.info["detector"], "two_rings")
        self.assertFalse(field.info["review_only"])
        self.assertEqual(field.info["weakest_sector"], 1)
        self.assertEqual(len(pigments.analysis_fields([field])), 1)
        self.ok[42, 80] = False
        self.assertFalse(self.detect())

    def test_outer_disagreement_blocks_automatic_use(self):
        island = self.zero.copy()
        island[self.mark] = 1
        d = cv2.distanceTransform(np.uint8(1 - island), cv2.DIST_L2, 5)
        outer = (d > 5) & (d <= 8)
        self.lab[outer, 0] += 3
        (field,) = self.detect()
        self.assertTrue(field.info["review_only"])
        self.assertEqual(field.info["outer_samples"], int(outer.sum()))
        self.assertEqual(pigments.analysis_fields([field]), [])
        self.assertEqual(
            pigment_review.decide("foreign_pigment", field.info, {}, self.lab[51, 80])[0], "review"
        )

    def test_light_or_rim_remains_advisory(self):
        (field,) = self.detect()
        for glint, edge in ((0.41, 0), (0, 0.31), (0, 0)):
            evidence = {"glint_fraction": glint, "edge_fraction": edge}
            decision, _ = pigment_review.decide("foreign_pigment", field.info, evidence, self.lab[51, 80])
            self.assertEqual(decision, "review" if glint or edge else "repair")
        self.lab[self.mark] += [3, 0, 0]
        (bright,) = self.detect()
        self.assertTrue(bright.info["review_only"])
        self.assertFalse(pigments.analysis_fields([bright]))
        self.lab[self.mark] = [97, 0, 0]
        self.assertFalse(self.detect())

    def test_two_like_dots_and_a_dot_beside_a_line_are_different(self):
        self.lab[49:54, 94:99, 1] += 9
        self.assertFalse(self.detect())
        self.lab[49:54, 94:99, 1] -= 9
        self.lab[49:51, 90:102, 1] += 9
        (field,) = self.detect()
        self.assertEqual(field.box, (78, 49, 83, 54))

    def test_strong_mark_and_faint_mark_each_have_one_owner(self):
        self.lab[81:86, 78:83, 1] += 29
        fields = self.detect()
        self.assertEqual([f.info["detector"] for f in fields], ["saturated", "two_rings"])
        self.assertEqual(sum(int(f.mask().sum()) for f in fields), 50)

    def test_verdict_and_actual_write_are_distinct(self):
        ids = np.ones_like(self.ok, np.uint16)
        report = []
        fields = pigments.assign(self.detect(), ids, {1: "leg"}, self.ok, ids, report=report)
        index = fields[0].info["preflight_id"]
        verdict = [{"preflight_id": index, "status": "repair", "reason": "two_ring_agreement"}]
        pigments.finish_checks(report, verdict, [])
        self.assertEqual(report[0]["patch_status"], "not_rendered")
        self.assertEqual(report[0]["changed_pixels"], 0)
        rendered = [{"preflight_id": index, "status": "applied", "changed_pixels": 25}]
        pigments.finish_checks(report, verdict, rendered)
        self.assertEqual(report[0]["changed_pixels"], 25)
        verdict[0]["status"] = "review"
        with self.assertRaises(RuntimeError):
            pigments.finish_checks(report, verdict, rendered)


class SamplingTests(unittest.TestCase):
    def test_only_a_short_opaque_unlabelled_cuff_can_be_bridged(self):
        parts = np.zeros((16, 12), np.uint16)
        parts[9:] = 2
        solid = np.ones_like(parts, bool)

        def contact():
            return hair_flow._cloth_contact(parts, solid, [2], 8)

        self.assertEqual(contact(), 1)
        solid[6] = False
        self.assertLess(contact(), 0.18)
        solid[:] = True
        parts[7] = 4
        self.assertLess(contact(), 0.18)
        parts[:] = 0
        parts[-1] = 2
        self.assertLess(contact(), 0.18)
        parts[:] = 2
        self.assertEqual(contact(), 1)

    def test_aliased_residue_is_split_only_with_two_donors(self):
        light = np.zeros((124, 156), bool)
        light[48:54, 74:80] = True
        _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(light))
        locks = np.ones_like(cc)
        locks[:, 77:] = 2
        self.assertFalse(list(hair_flow._stain_regions(cc, stats, light, locks, {1: True}, 0)))
        regions = list(hair_flow._stain_regions(cc, stats, light, locks, {1: True, 2: True}, 0))
        self.assertEqual([k for k, _, _ in regions], [1, 2])
        for k, (x, y, w, h), region in regions:
            self.assertEqual(int(region.sum()), 18)
            self.assertTrue((locks[y : y + h, x : x + w][region] == k).all())

    def test_gradient_cannot_whiten_a_stronger_shadow(self):
        pale = np.array([94, 4, -1])
        dye = np.array([73, 24, -2])
        self.assertTrue(hair_gradient._matches_ramp(pale, dye, np.array([83, 16, -1])))
        self.assertFalse(hair_gradient._matches_ramp(pale, dye, np.array([64, 34, -1])))
        self.assertFalse(hair_gradient._matches_ramp(pale, pale, pale))

    def test_parallel_light_tints_are_advisory_only_on_the_same_surface(self):
        z = np.full((120, 120, 3), [91, 9, -2], np.float32)
        labels = np.ones(z.shape[:2], np.uint16)
        opaque = labels > 0

        def mark(x):
            return pigments.Field(
                1,
                "pale_stain",
                (x, 50, x + 1, 62),
                "A1",
                np.zeros((12, 1, 3), np.uint8),
                np.ones((12, 1), bool),
                {"core_radius": 1.0, "tone_excess": 7},
            )

        a, b = mark(30), mark(34)
        opaque[:, 32] = False
        hair_flow._parallel_tints([a, b], z, labels, opaque)
        self.assertNotIn("tint_peer", a.info)
        opaque[:] = True
        hair_flow._parallel_tints([a, b], z, labels, opaque)
        self.assertEqual(b.info["tint_peer"], a.box)
        self.assertEqual(pigment_review.decide("pale_stain", a.info, {}, z[50, 30])[0], "review")

    def test_coarse_diagonal_dab_requires_an_independent_group(self):
        img = np.full((68, 94, 3), [251, 109, 133], np.float32) / 255.0
        mask = np.ones(img.shape[:2], bool)
        # The diagonal's measured eigenvalue ratio is below six.
        rows = np.array([0, 0, 1, 1, 2, 2, 3, 3]) + 31
        cols = np.array([0, 1, 0, 1, 0, 1, 1, 2]) + 33
        normal, along = np.linalg.eigvalsh(np.cov([cols, rows]))
        self.assertLess(along, 6 * normal)
        img[rows, cols] = [1, 0.75, 0.79]

        def grouped():
            return hair_material._grouped(img, mask, ~mask, (img[:, :, 1] < 0.56), 1080)

        self.assertFalse(grouped().any())
        for u in (26, 30):
            img[28:39, u] = [1, 0.69, 0.76]
        self.assertFalse(grouped().any())
        img[28:39, 21] = [1, 0.69, 0.76]
        self.assertTrue(grouped()[rows, cols].all())

    def test_near_white_dab_needs_a_peak_both_ways_and_unbroken_dye(self):
        family = dye_family.Dye((0, 1, 2), (239, 121, 145), 0.98, 1000, 1.0)
        high = np.full((40, 40), 248, np.float32)
        low = np.full_like(high, 105)
        body = np.zeros_like(low, bool)
        body[:, :12] = True
        dye = ~body
        band = np.zeros_like(body)
        band[17:24, 17] = True
        anchors = [(np.float64([17, 20]), np.float64([0, 1]))]
        low[body] = 240
        low[:, 12] = 155
        low[19:21, 13] = 134

        def find():
            return hair_material._edge_dabs(high, low, body, dye, band, anchors, 800, family, 27)

        recovered = find()
        self.assertTrue(recovered[19:21, 13].all())
        self.assertFalse(recovered[body].any())
        dye[:, 15] = False
        np.testing.assert_array_equal(find(), band)
        dye[:, 15] = True
        low[:21, 13] = 134
        np.testing.assert_array_equal(find(), band)
        low[:20, 13] = 105
        np.testing.assert_array_equal(find(), band)


if __name__ == "__main__":
    unittest.main()
