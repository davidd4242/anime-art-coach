"""Synthetic crops through the real surface_crossing.compare and ornament_shape.describe."""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.attachment_review import assess

S, PEN = 64, 2.0
YY, XX = np.mgrid[:S, :S]
R = np.hypot(YY - 32, XX - 32)
NO_INK = np.zeros((S, S), bool)


def flat(colour):
    lab = np.empty((S, S, 3), np.float32)
    lab[:] = colour
    return lab


def square(t, l, size):
    m = np.zeros((S, S), bool)
    m[t : t + size, l : l + size] = True
    return m


def near_colour():
    lab = flat((62, 12, 18))
    lab[..., 0] += 0.2 * XX
    piece = square(26, 26, 12)
    lab[piece] += (0, 2, 1.5)
    return lab, NO_INK, piece, ~piece


def outlined_brooch():
    lab = flat((75, 22, 6))
    piece = R <= 10
    lab[piece] = (72, 26, 9)
    lab[R <= 4] = (48, 62, 38)
    ink = (R > 8.5) & (R <= 10.5)
    lab[ink] = (18, 4, 2)
    return lab, ink, piece, ~piece


def unlined_brooch():
    lab = flat((80, -6, -18))
    piece = R <= 8
    lab[piece] = (46, 58, 34)
    return lab, NO_INK, piece, ~piece


def stripes():
    lab = np.where(((XX // 4) % 2 == 0)[..., None], np.float32([55, 45, 25]), np.float32([92, 0, 3]))
    piece = square(24, 24, 16)
    return lab.astype(np.float32), NO_INK, piece, ~piece


def plaid():
    red, blue = (XX // 6) % 3 == 0, (YY // 6) % 3 == 0
    lab = flat((92, 0, 3))
    lab[red] = (55, 45, 25)
    lab[blue] = (50, 10, -40)
    lab[red & blue] = (42, 35, -10)
    piece = square(22, 22, 16)
    return lab, NO_INK, piece, ~piece


def shade():
    lab = flat((70, 18, 12))
    piece = square(20, 24, 16)
    lab[piece] = (54, 18, 12)
    return lab, NO_INK, piece, ~piece


def short_contact():
    lab = flat((70, 18, 12))
    return lab, NO_INK, square(24, 24, 12), np.pad(np.ones((3, 10), bool), ((24, S - 27), (14, S - 24)))


SCENES = (near_colour, outlined_brooch, unlined_brooch, stripes, plaid, shade, short_contact)


class AssessTest(unittest.TestCase):
    def run_scene(self, scene, transpose=False):
        lab, ink, piece, host = scene()
        if transpose:
            lab, ink, piece, host = lab.transpose(1, 0, 2), ink.T, piece.T, host.T
        return assess(lab, ink, piece, host, PEN)

    def test_near_colour_continuous_cloth_joins_host(self):
        out = self.run_scene(near_colour)
        self.assertTrue(out["same_material"], out)
        self.assertFalse(out["independent"])
        self.assertEqual(out["reason"], "continuous_material")

    def test_outlined_coloured_brooch_is_independent(self):
        for transpose in (False, True):
            out = self.run_scene(outlined_brooch, transpose)
            self.assertTrue(out["independent"], out)
            self.assertFalse(out["same_material"])
            self.assertEqual(out["reason"], "closed_outline")

    def test_unlined_colour_block_is_independent(self):
        out = self.run_scene(unlined_brooch)
        self.assertTrue(out["independent"], out)
        self.assertEqual(out["reason"], "colour_break")

    def test_stripes_are_not_an_ornament(self):
        for transpose in (False, True):
            out = self.run_scene(stripes, transpose)
            self.assertFalse(out["independent"], out)
            self.assertTrue(out["same_material"], out)

    def test_plaid_is_not_an_ornament(self):
        out = self.run_scene(plaid)
        self.assertFalse(out["independent"], out)

    def test_unlined_darker_patch_is_only_possible_shading(self):
        out = self.run_scene(shade)
        self.assertFalse(out["independent"], out)
        self.assertFalse(out["same_material"])
        self.assertEqual(out["reason"], "possible_shading")

    def test_short_same_colour_contact_is_not_enough(self):
        out = self.run_scene(short_contact)
        self.assertFalse(out["independent"], out)
        self.assertFalse(out["same_material"])
        self.assertEqual(out["reason"], "insufficient_contact")

    def test_contract_exclusive_json_and_inputs_untouched(self):
        for scene in SCENES:
            lab, ink, piece, host = scene()
            before = [a.copy() for a in (lab, ink, piece, host)]
            out = assess(lab, ink, piece, host, PEN)
            for a, b in zip(before, (lab, ink, piece, host)):
                np.testing.assert_array_equal(a, b)
            self.assertFalse(out["same_material"] and out["independent"], scene.__name__)
            self.assertIsInstance(out["reason"], str)
            self.assertEqual(set(out["shape"]), {"radial", "fold", "enclosed", "structure"})
            self.assertTrue(
                {"samples", "continuity", "barrier", "median_delta", "coverage"} <= set(out["crossing"])
            )
            json.dumps(out)

    def test_bad_input(self):
        lab, ink, piece, host = near_colour()
        with self.assertRaises(ValueError):
            assess(lab, ink.astype(np.uint8), piece, host, PEN)
        with self.assertRaises(ValueError):
            assess(lab, ink, piece, host, 0)
        with self.assertRaises(ValueError):
            assess(lab[:-1], ink, piece, host, PEN)
        out = assess(lab, ink, np.zeros_like(piece), host, PEN)
        self.assertEqual(
            (out["same_material"], out["independent"], out["reason"]), (False, False, "empty_mask")
        )


if __name__ == "__main__":
    unittest.main()
