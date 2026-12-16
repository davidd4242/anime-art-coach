"""Synthetic checks for pigment_light.assess with hand-made shade planes."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.pigment_light import assess

S = 64
DARK = (55.0, 25.0, 15.0)
LIGHT = (78.0, 18.0, 22.0)
ALL = np.ones((S, S), bool)
NONE = np.zeros((S, S), bool)
Y, X = np.indices((S, S))


def scene():
    lab = np.empty((S, S, 3), np.float32)
    lab[:] = LIGHT
    lab[:, :32] = DARK
    return lab


def planes(supported=True):
    d = np.zeros((S, S), np.float32)
    d[:, :32] = 1
    return {
        "supported": supported,
        "score": 0.9,
        "dark_lab": list(DARK),
        "light_lab": list(LIGHT),
        "darkness": d,
        "normal": [1.0, 0.0],
        "width": 2.0,
        "reason": "synthetic",
    }


def disc(x, y, r):
    return (X - x) ** 2 + (Y - y) ** 2 <= r * r


STRIP = (X >= 22) & (X <= 31) & (Y >= 10) & (Y <= 54)


class PigmentLightTest(unittest.TestCase):
    def run_case(self, lab, mask, ink=NONE, p=None):
        p = planes() if p is None else p
        keep = lab.copy(), mask.copy(), p["darkness"].copy()
        result = assess(lab, mask, ALL, ink, 2.0, p)
        np.testing.assert_array_equal(lab, keep[0])
        np.testing.assert_array_equal(mask, keep[1])
        np.testing.assert_array_equal(p["darkness"], keep[2])
        self.assertEqual(set(result), {"kind", "score", "anomaly", "alignment", "reason"})
        for key in ("score", "anomaly", "alignment"):
            self.assertTrue(0 <= result[key] <= 1)
        return result

    def test_spot_inside_ordinary_shadow_is_a_spot(self):
        lab, mask = scene(), disc(14, 32, 5)
        lab[mask, 1:] = (-5.0, -20.0)
        result = self.run_case(lab, mask)
        self.assertEqual(result["kind"], "spot")
        self.assertLessEqual(result["alignment"], 0.3)

    def test_pollution_along_the_dark_face_is_shadow(self):
        lab = scene()
        lab[STRIP, 1:] = (5.0, -5.0)
        result = self.run_case(lab, STRIP)
        self.assertEqual(result["kind"], "shadow")
        self.assertGreaterEqual(result["alignment"], 0.5)

    def test_clean_shadow_is_intent(self):
        result = self.run_case(scene(), STRIP)
        self.assertEqual((result["kind"], result["reason"]), ("intent", "follows_light"))

    def test_highlight_and_contact_shadow_are_intent(self):
        lab, spark = scene(), disc(48, 32, 4)
        lab[spark] = (92.0, 9.0, 11.0)
        self.assertEqual(self.run_case(lab, spark)["reason"], "highlight")
        lab, ink = scene(), NONE.copy()
        ink[:, 4:6] = True
        contact = (X >= 6) & (X <= 9) & (Y >= 10) & (Y <= 54)
        lab[contact] = (40.0, 20.0, 12.0)
        self.assertEqual(self.run_case(lab, contact, ink)["reason"], "contact_shadow")

    def test_without_planes_a_tonal_change_stays_uncertain(self):
        lab = np.empty((S, S, 3), np.float32)
        lab[:] = LIGHT
        mask = disc(32, 32, 6)
        lab[mask] = (55.0, 5.0, -5.0)
        result = self.run_case(lab, mask, p=planes(False))
        self.assertEqual((result["kind"], result["reason"]), ("uncertain", "unsupported_planes"))

    def test_bad_input(self):
        lab, p = scene(), planes()
        bad = [
            (lab.astype(np.float64), STRIP, ALL, NONE, 2.0, p),
            (lab, STRIP, ALL, NONE, 0, p),
            (lab, STRIP, ALL, NONE, True, p),
            (lab, STRIP, ALL, NONE, 2.0, {"supported": True}),
            (lab, STRIP, ALL, NONE, 2.0, {**p, "darkness": p["darkness"][:8]}),
            (lab, STRIP, ALL, NONE, 2.0, {**p, "dark_lab": None}),
        ]
        for args in bad:
            with self.assertRaises(ValueError):
                assess(*args)


if __name__ == "__main__":
    unittest.main()
