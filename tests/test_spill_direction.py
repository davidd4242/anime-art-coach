"""Synthetic controls for colour-bleed direction."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.spill_direction import assess

SKIN, HAIR = np.array([80.0, 10.0, 15.0]), np.array([30.0, 20.0, -30.0])


def mix(a, b, f):
    return a + f * (b - a)


def scene(left, right, stain, size=80):
    lab = np.zeros((size, size, 3), np.float32)
    lab[:, : size // 2], lab[:, size // 2 :] = left, right
    mask = np.zeros((size, size), bool)
    mask[30:51, size // 2 - 8 : size // 2] = True  # on the left surface, touching the right one
    lab[mask] = stain
    return lab, mask, np.ones(mask.shape, bool), np.zeros(mask.shape, bool)


class SpillDirection(unittest.TestCase):
    def test_direction_follows_the_surfaces(self):
        for receiver, donor in ((SKIN, HAIR), (HAIR, SKIN)):
            lab, mask, valid, ink = scene(receiver, donor, mix(receiver, donor, 0.6))
            out = assess(lab, mask, valid, ink, 2.0)
            self.assertEqual((out["bleed"], out["reason"]), (True, "bleed"))
            self.assertGreaterEqual(out["score"], 0.5)
            for key, colour in (("donor_xy", donor), ("receiver_xy", receiver)):
                x, y = out[key]
                self.assertFalse(mask[y, x])
                self.assertLess(np.linalg.norm(lab[y, x] - colour), 1.0)

    def test_inputs_are_not_modified(self):
        inputs = scene(SKIN, HAIR, mix(SKIN, HAIR, 0.6))
        copies = [a.copy() for a in inputs]
        assess(*inputs, 2.0)
        for a, b in zip(inputs, copies):
            self.assertTrue(np.array_equal(a, b))

    def test_spot_highlight_and_faint_tint_are_not_bleeds(self):
        for stain, reason in (
            ((50.0, -60.0, 60.0), "off_line_spot"),
            ((98.0, 0.0, 0.0), "highlight"),
            (mix(SKIN, HAIR, 0.05), "outside_span"),
        ):
            out = assess(*scene(SKIN, HAIR, np.array(stain)), 2.0)
            self.assertEqual((out["bleed"], out["reason"], out["donor_xy"]), (False, reason, None))

    def test_no_basis_is_not_a_finding(self):
        lab, mask, valid, ink = scene(SKIN, SKIN, mix(SKIN, HAIR, 0.6))
        self.assertEqual(assess(lab, mask, valid, ink, 2.0)["reason"], "single_surface")
        self.assertEqual(assess(lab, None, valid, ink, 2.0)["reason"], "no_mask")
        self.assertEqual(assess(lab, mask, ~valid, ink, 2.0)["reason"], "insufficient_context")
        with self.assertRaises(ValueError):
            assess(lab, mask, valid, ink, 0.0)


if __name__ == "__main__":
    unittest.main()
