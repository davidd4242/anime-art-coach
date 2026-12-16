"""Local-only repair evidence on thin folded surfaces and soft shadow ramps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import paint_support
from character_kit.pigment_scan import Frame


class Support(unittest.TestCase):
    def test_nearest_continuous_surface_can_be_smaller_than_the_other_face(self):
        raw = np.zeros((48, 56, 3), "f")
        raw[:] = (73, 36, 35)
        raw[:, 16:40] = (35, 13, 16)
        mask = np.zeros(raw.shape[:2], bool)
        mask[10:35, 23:30] = True
        raw[mask] = [54, 24.5, 25.5]
        ok = np.ones(mask.shape, bool)
        frame = Frame(raw, ok, ~ok, np.zeros(mask.shape, "f"), 1.25)
        wrong = np.full_like(raw, (73, 36, 35))
        old = (wrong, None, ~mask, 0.5)
        correct = paint_support.contacted_bank(frame, mask, old)
        self.assertIsNotNone(correct)
        self.assertTrue(paint_support.agree(frame, mask, old, correct, (10, 23), (32, 23)))
        self.assertFalse(paint_support.agree(frame, mask, old, correct, (32, 23), (10, 23)))
        self.assertFalse(paint_support.agree(frame, mask, old, correct, (10, 23), (24, 23)))
        np.testing.assert_allclose(np.median(correct[0][mask], axis=0), [35, 13, 16], atol=0.01)
        self.assertIsNone(paint_support.contacted_bank(frame, mask, correct))
        frame.ink[:] = ~mask
        self.assertIsNone(paint_support.contacted_bank(frame, mask, old))

    def test_two_tone_mixture_refuses_an_unrelated_third_colour(self):
        raw = np.full((60, 55, 3), [42, 5, 27], dtype=np.float32)
        mask = np.zeros(raw.shape[:2], bool)
        mask[12:40, 17:31] = True
        raw[mask] = [70, -26, -18]
        fg = np.ones(mask.shape, bool)
        frame = Frame(raw, fg, ~fg, np.zeros_like(mask, dtype="f"), 1.0)
        other = np.full_like(raw, [75, 30, 10])
        self.assertIsNone(paint_support.contacted_bank(frame, mask, (other, None, ~mask, 0.0)))

    def test_luminance_bias_and_geometry_are_separable(self):
        y, x = np.indices((88, 92), dtype="f")
        m = (x - 43) ** 2 + (y - 45) ** 2 < 18**2
        alpha = m.astype("f")
        trend = 28 + y * 0.21 + x * 0.15
        val = trend - 1.7 * alpha
        slope = paint_support._tint_slope(val, m, ~m, alpha)
        self.assertAlmostEqual(slope, -1.7, places=4)
        self.assertIsNone(paint_support._tint_slope(val, m, m, alpha))
        self.assertIsNone(paint_support._tint_slope(val, m, ~m, np.zeros_like(alpha)))

    def test_tangents_do_not_wrap_and_opposite_banks_cannot_vote(self):
        inside = np.zeros((9, 12), bool)
        inside[:, 0] = True
        outside = np.zeros_like(inside)
        outside[:, -1] = True
        alpha = inside.astype("f")
        darkness = np.full_like(alpha, 0.8)
        self.assertEqual(len(paint_support._tangent_pairs(inside, outside, alpha, alpha, darkness)), 0)
        outside[:, 1] = True
        self.assertGreater(len(paint_support._tangent_pairs(inside, outside, alpha, alpha, darkness)), 0)
        darkness[:, 1] = 0.1
        self.assertEqual(len(paint_support._tangent_pairs(inside, outside, alpha, alpha, darkness)), 0)

    def test_soft_bank_preserves_the_uncontaminated_light_ramp(self):
        y, x = np.indices((100, 80), dtype="f")
        darkness = 1 - y / 100
        original = np.zeros((*y.shape, 3), "f")
        original[..., 0] = 30 + 30 * (1 - darkness)
        original[..., 1:] = [12, 13]
        mask = (x - 36) ** 2 + (y - 14) ** 2 < 10**2
        im = original.copy()
        im[mask] += np.float32([-1.8, 12, 10])
        ok = np.ones(mask.shape, bool)
        frame = Frame(im, ok, ~ok, np.zeros(mask.shape, "f"), 1.5)
        p = {
            "supported": True,
            "reason": "soft_shadow_plane",
            "darkness": darkness,
            "score": 0.9,
            "dark_lab": [30, 12, 13],
            "light_lab": [60, 12, 13],
        }
        fit = (original, None, ~mask, 0.25)
        value, info = paint_support.soft_light(frame, mask, mask, p, fit)
        self.assertAlmostEqual(info["bias"], -1.8, places=4)
        np.testing.assert_allclose(value[mask], original[..., 0][mask], atol=0.04)
        self.assertIsNone(paint_support.soft_light(frame, mask, mask, {**p, "score": 0.15}, fit))
        self.assertIsNone(
            paint_support.soft_light(frame, mask, mask, {**p, "reason": "hard_shadow_plane"}, fit)
        )


if __name__ == "__main__":
    unittest.main()
