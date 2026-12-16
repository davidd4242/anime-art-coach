"""Synthetic unit tests for linear-RGB spill unmixing."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.spill_unmix import solve

REQUIRED_KEYS = {"supported", "score", "alpha", "restored", "fit", "reason"}


def _gradient_scene(h: int = 64, w: int = 80):
    yy, xx = np.indices((h, w), dtype=np.float32)
    clean = np.empty((h, w, 3), dtype=np.float32)
    clean[..., 0] = 0.62 + 0.003 * xx
    clean[..., 1] = 0.42 + 0.002 * yy
    clean[..., 2] = 0.34 + 0.001 * xx - 0.001 * yy
    donor = np.array([0.08, 0.14, 0.62], dtype=np.float32)

    rgb = clean.copy()
    ink = np.zeros((h, w), dtype=bool)
    valid = np.ones((h, w), dtype=bool)
    ink[:, 42:44] = True
    rgb[:, 44:] = donor
    rgb[ink] = (0.01, 0.01, 0.01)

    mask = np.zeros((h, w), dtype=bool)
    mask[14:50, 35:42] = True
    return clean, donor, rgb, mask, valid, ink


class SpillUnmixTests(unittest.TestCase):
    def _assert_contract(
        self, res: dict, rgb: np.ndarray, mask: np.ndarray, valid: np.ndarray, ink: np.ndarray
    ) -> None:
        self.assertEqual(set(res.keys()), REQUIRED_KEYS)
        self.assertIs(type(res["supported"]), bool)
        self.assertIs(type(res["score"]), float)
        self.assertTrue(math.isfinite(res["score"]) and 0.0 <= res["score"] <= 1.0)
        self.assertIs(type(res["reason"]), str)
        self.assertTrue(bool(res["reason"]))

        h, w = mask.shape
        alpha, restored, fit = res["alpha"], res["restored"], res["fit"]
        self.assertEqual((alpha.shape, alpha.dtype), ((h, w), np.float32))
        self.assertEqual((restored.shape, restored.dtype), ((h, w, 3), np.float32))
        self.assertEqual((fit.shape, fit.dtype), ((h, w), np.bool_))
        self.assertTrue(
            np.all(np.isfinite(alpha)) and float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
        )
        self.assertTrue(np.all(np.isfinite(restored)))
        self.assertFalse(np.any(fit & (~mask | ~valid | ink)))
        self.assertTrue(np.all(alpha[~fit] == 0.0))
        np.testing.assert_array_equal(restored[~fit], rgb[~fit])
        if res["supported"]:
            self.assertTrue(fit.any())
            self.assertTrue(float(restored[fit].min()) >= 0.0 and float(restored[fit].max()) <= 1.0)
        else:
            self.assertFalse(fit.any())
            self.assertEqual(res["score"], 0.0)

    def test_weak_and_strong_mixing_on_receiver_gradient(self) -> None:
        for mix_alpha in (0.18, 0.72):
            clean, donor, rgb, mask, valid, ink = _gradient_scene()
            rgb[mask] = (1.0 - mix_alpha) * clean[mask] + mix_alpha * donor
            orig = (rgb.copy(), mask.copy(), valid.copy(), ink.copy())

            res = solve(rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
            self._assert_contract(res, rgb, mask, valid, ink)
            self.assertTrue(np.array_equal(rgb, orig[0]) and np.array_equal(mask, orig[1]))
            self.assertTrue(np.array_equal(valid, orig[2]) and np.array_equal(ink, orig[3]))
            self.assertTrue(res["supported"])
            self.assertEqual(res["reason"], "unmixed")
            self.assertGreater(res["score"], 0.75)
            np.testing.assert_array_equal(res["fit"], mask)
            self.assertLess(float(np.abs(res["alpha"][mask] - mix_alpha).max()), 0.03)
            self.assertLess(float(np.abs(res["restored"][mask] - clean[mask]).max()), 0.02)

    def test_near_full_contamination_is_stable_and_finite(self) -> None:
        clean, donor, rgb_mod, mask, valid, ink = _gradient_scene()
        rgb_mod[mask] = 0.55 * clean[mask] + 0.45 * donor
        res_mod = solve(rgb_mod, mask, valid, ink, 2.0, (58, 32), (20, 32))

        rng = np.random.default_rng(11)
        for level in (0.96, 1.0):
            clean, donor, rgb, mask, valid, ink = _gradient_scene()
            jitter = rng.normal(0.0, 0.004, size=(int(mask.sum()), 3)).astype(np.float32)
            rgb[mask] = np.clip((1.0 - level) * clean[mask] + level * donor + jitter, 0.0, 1.0)
            res = solve(rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
            self._assert_contract(res, rgb, mask, valid, ink)
            self.assertTrue(res["supported"])
            self.assertEqual(res["reason"], "near_full_spill")
            self.assertGreater(res["score"], 0.5)
            self.assertLess(res["score"], res_mod["score"])
            self.assertGreater(float(np.median(res["alpha"][res["fit"]])), 0.92)
            self.assertLess(float(np.abs(res["restored"][res["fit"]] - clean[res["fit"]]).mean()), 0.025)

    def test_protects_ink_invalid_outside_and_clean_subset(self) -> None:
        clean, donor, rgb, _, valid, ink = _gradient_scene()
        mask = np.zeros_like(valid)
        mask[14:50, 30:42] = True
        spill = np.zeros_like(valid)
        spill[14:50, 36:42] = True
        rgb[spill] = 0.50 * clean[spill] + 0.50 * donor
        # Cut ink and invalid strips straight through the selection.
        ink[28:31, 30:42] = True
        rgb[28:31, 30:42] = (0.02, 0.02, 0.02)
        valid[38:41, 30:42] = False

        res = solve(rgb, mask, valid, ink, 2.0, (58, 22), (18, 22))
        self._assert_contract(res, rgb, mask, valid, ink)
        self.assertTrue(res["supported"])
        expected_fit = spill & valid & ~ink
        np.testing.assert_array_equal(res["fit"], expected_fit)
        self.assertFalse(np.any(res["fit"][:, 30:36]))
        self.assertLess(float(np.abs(res["restored"][expected_fit] - clean[expected_fit]).max()), 0.02)

    def test_rejects_same_surface_reverse_off_color_and_bad_witnesses(self) -> None:
        clean, donor, rgb, mask, valid, ink = _gradient_scene()

        # 1) Same surface (donor == receiver).
        same_rgb = clean.copy()
        same_rgb[ink] = (0.01, 0.01, 0.01)
        res_same = solve(same_rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
        self._assert_contract(res_same, same_rgb, mask, valid, ink)
        self.assertFalse(res_same["supported"])
        self.assertEqual(res_same["reason"], "same_surface")

        # 2) Reverse contamination direction (shifts away from donor).
        rev_rgb = rgb.copy()
        rev_rgb[mask] = np.clip(clean[mask] - 0.35 * (donor - clean[mask]), 0.0, 1.0)
        res_rev = solve(rev_rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
        self._assert_contract(res_rev, rev_rgb, mask, valid, ink)
        self.assertFalse(res_rev["supported"])
        self.assertEqual(res_rev["reason"], "reverse_direction")

        # 3) Off-color third pigment (green stain unrelated to blue donor).
        off_rgb = rgb.copy()
        off_rgb[mask] = (0.15, 0.72, 0.18)
        res_off = solve(off_rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
        self._assert_contract(res_off, off_rgb, mask, valid, ink)
        self.assertFalse(res_off["supported"])
        self.assertEqual(res_off["reason"], "off_color")

        # 4) Uncontaminated mask, bad witnesses, and ink-only mask.
        res_clean = solve(rgb, mask, valid, ink, 2.0, (58, 32), (20, 32))
        self._assert_contract(res_clean, rgb, mask, valid, ink)
        self.assertFalse(res_clean["supported"])
        self.assertEqual(res_clean["reason"], "no_contamination")

        spill_rgb = rgb.copy()
        spill_rgb[mask] = 0.5 * clean[mask] + 0.5 * donor
        for d_xy, r_xy, expected_reason in (
            (None, (20, 32), "missing_witness"),
            ((58, 32), (38, 32), "witness_in_mask"),
            ((42, 32), (20, 32), "witness_on_ink"),
            ((20, 32), (20, 32), "invalid_witness"),
        ):
            r_bad = solve(spill_rgb, mask, valid, ink, 2.0, d_xy, r_xy)
            self._assert_contract(r_bad, spill_rgb, mask, valid, ink)
            self.assertFalse(r_bad["supported"])
            self.assertEqual(r_bad["reason"], expected_reason)

        ink_only = np.zeros_like(mask)
        ink_only[14:50, 42:44] = True
        r_ink = solve(spill_rgb, ink_only, valid, ink, 2.0, (58, 32), (20, 32))
        self._assert_contract(r_ink, spill_rgb, ink_only, valid, ink)
        self.assertFalse(r_ink["supported"])
        self.assertEqual(r_ink["reason"], "no_editable_pixels")

        with self.assertRaises(ValueError):
            solve(spill_rgb, mask, valid, ink, 0.0, (58, 32), (20, 32))
        with self.assertRaises(ValueError):
            solve(spill_rgb[:, :, :2], mask, valid, ink, 2.0, (58, 32), (20, 32))


if __name__ == "__main__":
    unittest.main()
