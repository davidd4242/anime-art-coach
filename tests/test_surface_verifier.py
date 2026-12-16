"""Synthetic checks for the truth-free repair self-check. No reference art required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import surface_verifier as verifier


def scene(slope=0.3, texture=3.0, size=64):
    """Shaded, textured surface with a round candidate in the middle."""
    y, x = np.indices((size, size), dtype=np.float32)
    lab = np.zeros((size, size, 3), np.float32)
    lab[..., 0] = 50 + slope * x + texture * np.sin(1.7 * x + 0.9 * y)
    lab[..., 1] = 10
    lab[..., 2] = 20
    mask = (x - 32) ** 2 + (y - 32) ** 2 < 100
    return lab, mask, x


def open_view(shape):
    return np.ones(shape, bool), np.zeros(shape, bool)


def spotted(clean, mask):
    before = clean.copy()
    before[mask, 1] += 18
    before[mask, 2] -= 9
    return before


class Verdicts(unittest.TestCase):
    def test_pigment_variation_does_not_create_a_texture_requirement(self):
        clean, mask, x = scene(slope=0.0, texture=0)
        valid, ink = open_view(mask.shape)
        before = clean.copy()
        spill = np.array([-29.0, 12.0, 22.0], np.float32)
        before[mask] += spill * (0.82 + 0.16 * np.sin(1.2 * x[mask]))[:, None]
        fit = (clean, None, ~mask, 0.1)
        result = verifier.assess(
            before, clean, mask, valid, ink, 1.3, kind="bleed", breakdown=True, receiver_fit=fit
        )
        self.assertGreater(result["unadjusted_damage"]["over_smoothed"], 0.35)
        self.assertLess(result["parts"]["over_smoothed"], 0.05)
        self.assertTrue(result["supported"])

    def test_fabric_structure_independent_of_dye_is_protected(self):
        fabric, mask, _ = scene(slope=0.0, texture=3.6)
        flat, _, _ = scene(slope=0.0, texture=0)
        valid, ink = open_view(mask.shape)
        before = fabric.copy()
        before[mask] += [-10.0, 22.0, -11.0]
        after = fabric.copy()
        after[mask] = flat[mask]
        fit = (flat, None, ~mask, 1.9)
        result = verifier.assess(
            before, after, mask, valid, ink, 1.5, kind="bleed", breakdown=True, receiver_fit=fit
        )
        self.assertGreater(result["parts"]["over_smoothed"], verifier.DAMAGE_LIMIT)
        self.assertFalse(result["supported"])

    def test_good_spot_repair_is_supported_and_inputs_untouched(self):
        clean, mask, _ = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        copies = [a.copy() for a in (before, clean, mask, valid, ink)]
        r = verifier.assess(before, clean, mask, valid, ink, 1.0, kind="spot")
        for original, now in zip(copies, (before, clean, mask, valid, ink), strict=True):
            np.testing.assert_array_equal(original, now)
        self.assertTrue(r["supported"], r)
        self.assertEqual(r["reason"], "supported")
        self.assertLess(r["seam_after"], 0.3 * r["seam_before"])
        self.assertLess(r["damage"], 0.2)
        self.assertGreater(r["score"], 0.6)
        self.assertEqual(set(r), {"supported", "score", "seam_before", "seam_after", "damage", "reason"})

    def test_smoothness_alone_does_not_win(self):
        clean, mask, x = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        flat = clean.copy()
        flat[mask, 0] = 50 + 0.3 * x[mask]
        good = verifier.assess(before, clean, mask, valid, ink, 1.0, kind="spot")
        r = verifier.assess(before, flat, mask, valid, ink, 1.0, kind="spot")
        # The seam is gone, yet the value texture of the surface is lost.
        self.assertLess(r["seam_after"], 0.3 * r["seam_before"])
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "over_smoothed")
        self.assertGreater(r["damage"], 0.5)
        self.assertGreater(good["score"], r["score"] + 0.4)

    def test_scrambled_paint_is_rejected(self):
        clean, mask, _ = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        noisy = before.copy()
        noisy[mask] += np.random.default_rng(5).uniform(-12, 12, (int(mask.sum()), 3)).astype(np.float32)
        r = verifier.assess(before, noisy, mask, valid, ink, 1.0, kind="spot")
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "new_edge")
        self.assertGreater(r["damage"], 0.5)
        self.assertLess(r["score"], 0.2)

    def test_unchanged_trial(self):
        clean, mask, _ = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        r = verifier.assess(before, before.copy(), mask, valid, ink, 1.0, kind="spot")
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "unchanged")
        self.assertEqual(r["score"], 0.0)
        self.assertEqual(r["damage"], 0.0)
        self.assertEqual(r["seam_before"], r["seam_after"])

    def test_writes_outside_or_on_locked_pixels_are_refused(self):
        clean, mask, _ = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        outside = clean.copy()
        outside[2, 3, 0] += 1
        hidden = valid.copy()
        hidden[32, 32] = False
        locked = ink.copy()
        locked[32, 32] = True
        for after, v, k, reason in (
            (outside, valid, ink, "outside_change"),
            (clean, hidden, ink, "invalid_change"),
            (clean, valid, locked, "ink_change"),
        ):
            r = verifier.assess(before, after, mask, v, k, 1.0, kind="spot")
            self.assertEqual(r["reason"], reason)
            self.assertFalse(r["supported"])
            self.assertEqual((r["score"], r["damage"]), (0.0, 1.0))

    def test_darkened_keyline_halo_is_line_loss(self):
        clean, mask, x = scene()
        valid, ink = open_view(mask.shape)
        ink[:, 32] = True
        clean[ink, 0] = 15
        before = clean.copy()
        stain = mask & ~ink
        before[stain, 1] += 18
        before[stain, 2] -= 9
        good = verifier.assess(before, clean, mask, valid, ink, 1.0, kind="spot")
        self.assertTrue(good["supported"], good)
        thick = clean.copy()
        thick[mask & ((x == 31) | (x == 33)), 0] = 25
        r = verifier.assess(before, thick, mask, valid, ink, 1.0, kind="spot")
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "line_loss")

    def test_bleed_back_to_receiver_not_to_donor(self):
        size = 64
        y, x = np.indices((size, size))
        clean = np.zeros((size, size, 3), np.float32)
        clean[..., 0] = 70 + 0.2 * y
        clean[..., 1:] = (5, 15)
        clean[x >= 36] = (45, 40, -10)
        valid, ink = open_view((size, size))
        ink[:, 34:36] = True
        clean[ink] = (12, 0, 0)
        mask = (x >= 24) & (x < 34) & (y >= 16) & (y < 48)
        before = clean.copy()
        before[mask] = (55, 26, 0)
        good = verifier.assess(before, clean, mask, valid, ink, 1.0, kind="bleed")
        self.assertTrue(good["supported"], good)
        donor = before.copy()
        donor[mask] = (45, 40, -10)
        r = verifier.assess(before, donor, mask, valid, ink, 1.0, kind="bleed")
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "new_colour")
        self.assertGreater(r["seam_after"], r["seam_before"])

    def test_shadow_repair_keeps_light_trend(self):
        clean, mask, x = scene(slope=0.6)
        valid, ink = open_view(mask.shape)
        before = clean.copy()
        before[mask, 0] -= 12
        good = verifier.assess(before, clean, mask, valid, ink, 1.0, kind="shadow")
        self.assertTrue(good["supported"], good)
        level = clean.copy()
        level[mask, 0] -= 0.6 * (x[mask] - 32)
        r = verifier.assess(before, level, mask, valid, ink, 1.0, kind="shadow")
        self.assertFalse(r["supported"])
        self.assertEqual(r["reason"], "trend_loss")


class Limits(unittest.TestCase):
    def test_no_context_and_no_seam(self):
        clean, mask, _ = scene(texture=0.0)
        valid, ink = open_view(mask.shape)
        whole = np.ones_like(mask)
        shifted = clean.copy()
        shifted[..., 1] += 2
        r = verifier.assess(clean, shifted, whole, valid, ink, 1.0, kind="spot")
        self.assertEqual(r["reason"], "insufficient_context")
        self.assertTrue(np.isnan(r["seam_before"]))
        tinted = clean.copy()
        tinted[mask, 1] += 1
        r = verifier.assess(clean, tinted, mask, valid, ink, 1.0, kind="spot")
        self.assertEqual(r["reason"], "no_seam")
        self.assertFalse(r["supported"])

    def test_malformed_inputs(self):
        clean, mask, _ = scene()
        valid, ink = open_view(mask.shape)
        before = spotted(clean, mask)
        good = (before, clean, mask, valid, ink, 1.0)
        bad = [
            ((before, clean[:-1], mask, valid, ink, 1.0), "spot"),
            ((before[..., 0], clean[..., 0], mask, valid, ink, 1.0), "spot"),
            ((before, clean, mask.astype(np.uint8), valid, ink, 1.0), "spot"),
            ((before, clean, np.zeros_like(mask), valid, ink, 1.0), "spot"),
            ((before, clean, mask, valid[:, :-1], ink, 1.0), "spot"),
            ((before, clean, mask, valid, ink, 0.0), "spot"),
            ((before, clean, mask, valid, ink, True), "spot"),
            ((before, clean, mask, valid, ink, float("nan")), "spot"),
            (good, "glow"),
        ]
        nan = clean.copy()
        nan[0, 0, 0] = np.nan
        bad.append(((before, nan, mask, valid, ink, 1.0), "spot"))
        for args, kind in bad:
            with self.assertRaises(ValueError):
                verifier.assess(*args, kind=kind)


if __name__ == "__main__":
    unittest.main()
