"""Synthetic offline tests for shadow_evidence.assess."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import shadow_evidence


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


class ShadowEvidenceTests(unittest.TestCase):
    def assert_points_outside_mask(self, res, mask, valid, ink):
        self.assertGreaterEqual(res["score"], 0.0)
        self.assertLessEqual(res["score"], 1.0)
        for key in ("light_xy", "dark_xy"):
            pt = res[key]
            if pt is not None:
                x, y = pt
                self.assertTrue(valid[y, x] and not mask[y, x] and not ink[y, x])

    def test_hard_and_soft_shadow_regions_detected(self):
        h, w = 80, 96
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)
        mask = np.zeros((h, w), dtype=bool)
        mask[34:46, 56:68] = True

        # Hard cel-shadow: lit left (x<44), shadow right (x>=44), dirty blotch inside mask.
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :44] = (242, 212, 188)
        rgb[:, 44:] = (192, 148, 128)
        rgb[mask] = (130, 126, 138)
        res = shadow_evidence.assess(_to_lab(rgb), mask, valid, ink, pen=2.0)
        self.assertTrue(res["shadow"])
        self.assertEqual(res["reason"], "shadow_hard_edge")
        self.assertGreater(res["score"], 0.65)
        self.assert_points_outside_mask(res, mask, valid, ink)
        self.assertLess(res["light_xy"][0], 44)
        self.assertGreaterEqual(res["dark_xy"][0], 44)

        # Soft painterly gradient shadow across x=28..56.
        t = np.clip((np.arange(w, dtype=np.float32) - 28.0) / 28.0, 0.0, 1.0)[None, :, None]
        soft = np.rint((1.0 - t) * np.float32([242, 212, 188]) + t * np.float32([188, 144, 124])).astype(
            np.uint8
        )
        soft = np.broadcast_to(soft, (h, w, 3)).copy()
        soft[mask] = (128, 130, 140)
        res_s = shadow_evidence.assess(_to_lab(soft), mask, valid, ink, pen=2.0)
        self.assertTrue(res_s["shadow"])
        self.assertEqual(res_s["reason"], "shadow_soft_edge")
        self.assert_points_outside_mask(res_s, mask, valid, ink)

    def test_dark_cloth_candidate_border_ink_and_lit_side_rejected(self):
        h, w = 80, 80
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)
        mask = np.zeros((h, w), dtype=bool)
        mask[34:46, 34:46] = True

        # 1. Plain dark cloth: no light/dark transition.
        dark = np.full((h, w, 3), (42, 48, 86), dtype=np.uint8)
        dark[mask] = (70, 62, 74)
        r1 = shadow_evidence.assess(_to_lab(dark), mask, valid, ink, pen=2.0)
        self.assertFalse(r1["shadow"])
        self.assertIsNone(r1["light_xy"])

        # 2. Dark blotch inside uniformly lit cloth: candidate border must not mimic shadow.
        lit = np.full((h, w, 3), (236, 224, 210), dtype=np.uint8)
        lit[mask] = (120, 112, 108)
        r2 = shadow_evidence.assess(_to_lab(lit), mask, valid, ink, pen=2.0)
        self.assertFalse(r2["shadow"])

        # 3. Thick dark ink line with AA fringe inside uniform lit region must not mimic shadow.
        ink_line = np.full((h, w, 3), (236, 224, 210), dtype=np.uint8)
        ink_line[:, 24:27] = (24, 22, 28)
        ink_blur = cv2.GaussianBlur(ink_line, (3, 3), 0.7)
        ink_m = np.zeros((h, w), dtype=bool)
        ink_m[:, 24:27] = True
        r3 = shadow_evidence.assess(_to_lab(ink_blur), mask, valid, ink_m, pen=3.0)
        self.assertFalse(r3["shadow"])

        # 4. Candidate sitting in the lit side of a real shadow edge must be rejected.
        lit_side = np.zeros((h, w, 3), dtype=np.uint8)
        lit_side[:, :52] = (242, 212, 188)
        lit_side[:, 52:] = (188, 144, 124)
        r4 = shadow_evidence.assess(_to_lab(lit_side), mask, valid, ink, pen=2.0)
        self.assertFalse(r4["shadow"])
        self.assertEqual(r4["reason"], "candidate_in_light")

        # 5. Missing mask returns no-evidence cleanly.
        r5 = shadow_evidence.assess(_to_lab(lit_side), None, valid, ink, pen=2.0)
        self.assertFalse(r5["shadow"])
        self.assertIsNone(r5["light_xy"])
        self.assertIsNone(r5["dark_xy"])


if __name__ == "__main__":
    unittest.main()
