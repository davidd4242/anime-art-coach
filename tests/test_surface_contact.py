"""Synthetic unit tests for same-side vs across-ink surface contact cues."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.surface_contact import measure

HOST = np.array([80.0, 8.0, 14.0], dtype=np.float32)
DONOR = np.array([46.0, -24.0, -10.0], dtype=np.float32)
THIRD = np.array([55.0, 32.0, 30.0], dtype=np.float32)
KEYS = {"first_contact", "second_contact", "first_across", "second_across", "support", "reason"}


def _bleed_scene(size: int = 96, with_ink: bool = True):
    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[:, :49] = HOST
    lab[:, 49:] = DONOR
    valid = np.ones((size, size), dtype=bool)
    ink = np.zeros((size, size), dtype=bool)
    if with_ink:
        ink[:, 49:51] = True
    mask = np.zeros((size, size), dtype=bool)
    mask[16:80, 42:49] = True
    lab[mask] = DONOR
    return lab, mask, valid, ink, (30, 48), (66, 48)


class SurfaceContactTest(unittest.TestCase):
    def assertSchema(self, res):
        self.assertEqual(set(res), KEYS, res)
        self.assertEqual(json.loads(json.dumps(res)), res)
        for k in ("first_contact", "second_contact", "first_across", "second_across", "support"):
            self.assertIsInstance(res[k], float)
            self.assertGreaterEqual(res[k], 0.0)
            self.assertLessEqual(res[k], 1.0)
        self.assertIsInstance(res["reason"], str)

    def assertAbstain(self, res, reason=None):
        self.assertSchema(res)
        for k in ("first_contact", "second_contact", "first_across", "second_across", "support"):
            self.assertEqual(res[k], 0.0, res)
        if reason is not None:
            self.assertEqual(res["reason"], reason, res)

    def test_ink_seam_equivariance_and_flip_transpose(self):
        lab, mask, valid, ink, p1, p2 = _bleed_scene(with_ink=True)
        snap = (lab.copy(), mask.copy(), valid.copy(), ink.copy())
        res = measure(lab, mask, valid, ink, 2.0, p1, p2)
        self.assertSchema(res)
        self.assertEqual(res["reason"], "ink_separated_contact")
        self.assertGreater(res["first_contact"], 0.4)
        self.assertEqual(res["second_contact"], 0.0)
        self.assertGreater(res["second_across"], 0.35)
        self.assertEqual(res["first_across"], 0.0)
        self.assertGreater(res["support"], 0.85)

        # Swapping first and second must be strictly equivariant.
        swapped = measure(lab, mask, valid, ink, 2.0, p2, p1)
        self.assertEqual(swapped["first_contact"], res["second_contact"])
        self.assertEqual(swapped["second_contact"], res["first_contact"])
        self.assertEqual(swapped["first_across"], res["second_across"])
        self.assertEqual(swapped["second_across"], res["first_across"])
        self.assertEqual(swapped["support"], res["support"])
        self.assertEqual(swapped["reason"], res["reason"])

        # Reversal (horizontal flip) and transpose invariance.
        h_flip = measure(
            lab[:, ::-1],
            mask[:, ::-1],
            valid[:, ::-1],
            ink[:, ::-1],
            2.0,
            (95 - p1[0], p1[1]),
            (95 - p2[0], p2[1]),
        )
        trans = measure(lab.transpose(1, 0, 2), mask.T, valid.T, ink.T, 2.0, (p1[1], p1[0]), (p2[1], p2[0]))
        for variant in (h_flip, trans):
            self.assertAlmostEqual(variant["first_contact"], res["first_contact"], delta=0.05)
            self.assertAlmostEqual(variant["second_across"], res["second_across"], delta=0.05)
            self.assertEqual(variant["reason"], res["reason"])

        np.testing.assert_array_equal(lab, snap[0])
        np.testing.assert_array_equal(mask, snap[1])
        np.testing.assert_array_equal(valid, snap[2])
        np.testing.assert_array_equal(ink, snap[3])

    def test_no_ink_direct_contact_only(self):
        lab, mask, valid, ink, p1, p2 = _bleed_scene(with_ink=False)
        res = measure(lab, mask, valid, ink, 2.0, p1, p2)
        self.assertSchema(res)
        self.assertEqual(res["reason"], "direct_contact_only")
        self.assertEqual(res["first_across"], 0.0)
        self.assertEqual(res["second_across"], 0.0)
        self.assertGreater(res["first_contact"], res["second_contact"])
        self.assertGreater(res["second_contact"], 0.25)
        swapped = measure(lab, mask, valid, ink, 2.0, p2, p1)
        self.assertEqual(swapped["first_contact"], res["second_contact"])
        self.assertEqual(swapped["second_contact"], res["first_contact"])

    def test_thin_surface_and_transparency_barrier(self):
        # Thin 4px host surface next to mask, bounded by third colour outside.
        lab = np.full((96, 96, 3), THIRD, dtype=np.float32)
        lab[:, 40:44] = HOST
        lab[:, 52:] = DONOR
        valid = np.ones((96, 96), dtype=bool)
        ink = np.zeros((96, 96), dtype=bool)
        ink[:, 50:52] = True
        mask = np.zeros((96, 96), dtype=bool)
        mask[20:76, 44:50] = True
        lab[mask] = DONOR
        res = measure(lab, mask, valid, ink, 2.0, (42, 48), (68, 48))
        self.assertSchema(res)
        self.assertGreater(res["first_contact"], 0.35)
        self.assertEqual(res["second_contact"], 0.0)
        self.assertGreater(res["second_across"], 0.35)
        self.assertEqual(res["first_across"], 0.0)

        # Transparent gap between mask and donor must block rays completely.
        lab_t, mask_t, valid_t, ink_t, p1, p2 = _bleed_scene(with_ink=True)
        valid_t[:, 49:53] = False
        res_t = measure(lab_t, mask_t, valid_t, ink_t, 2.0, p1, p2)
        self.assertSchema(res_t)
        self.assertGreater(res_t["first_contact"], 0.4)
        self.assertEqual(res_t["second_contact"], 0.0)
        self.assertEqual(res_t["second_across"], 0.0)

        # Fully isolated by transparency -> safe abstention.
        valid_iso = valid_t.copy()
        valid_iso[13:83, 39:52] = False
        valid_iso[mask_t] = True
        self.assertAbstain(measure(lab_t, mask_t, valid_iso, ink_t, 2.0, p1, p2), "insufficient_support")

    def test_abstentions_and_validation(self):
        lab, mask, valid, ink, p1, p2 = _bleed_scene(with_ink=True)
        # Same colour on both reference points.
        same = np.full_like(lab, HOST)
        self.assertAbstain(measure(same, mask, valid, ink, 2.0, p1, p2), "same_colour")
        # Empty mask and out-of-bounds sample point.
        self.assertAbstain(measure(lab, np.zeros_like(mask), valid, ink, 2.0, p1, p2), "empty_mask")
        self.assertAbstain(measure(lab, mask, valid, ink, 2.0, (-5, 48), p2), "invalid_sample")
        for bad in (
            lambda: measure(lab[:, :, :2], mask, valid, ink, 2.0, p1, p2),
            lambda: measure(lab, mask.astype(np.uint8), valid, ink, 2.0, p1, p2),
            lambda: measure(lab, mask, valid, ink, 0.0, p1, p2),
            lambda: measure(lab, mask, valid, ink, 2.0, (10,), p2),
        ):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
