import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.paint_intent import assess


def _scene(size=100):
    rng = np.random.default_rng(7)
    lab = np.empty((size, size, 3), np.float32)
    lab[...] = (50.0, 10.0, 10.0)
    lab += rng.normal(0.0, 0.3, lab.shape).astype(np.float32)
    return lab, np.ones((size, size), bool), np.zeros((size, size), bool)


def _box(shape, rows, cols):
    m = np.zeros(shape, bool)
    m[rows[0] : rows[1], cols[0] : cols[1]] = True
    return m


class PaintIntentTest(unittest.TestCase):
    def test_isolated_bright_spot_is_not_protected(self):
        lab, ok, ink = _scene()
        spot = _box(ok.shape, (47, 53), (47, 53))
        lab[spot, 0] = 95.0
        for mask in (spot, None):
            r = assess(lab, mask, ok, ink, 2.0)
            self.assertEqual((r["protect"], r["reason"]), (False, "isolated_spot"))

    def test_gradient_fit_and_spot_on_gradient(self):
        lab, ok, ink = _scene()
        lab[..., 0] += np.linspace(-20.0, 20.0, 100, dtype=np.float32)[None, :]
        spot = _box(ok.shape, (47, 53), (47, 53))
        self.assertEqual(assess(lab, spot, ok, ink, 2.0)["reason"], "smooth_gradient")
        lab[spot, 0] += 25.0
        self.assertFalse(assess(lab, spot, ok, ink, 2.0)["protect"])

    def test_strand_rim_group_and_texture_are_kept(self):
        lab, ok, ink = _scene()
        lab[38:42, 5:95, 0] = 80.0
        r = assess(lab, _box(ok.shape, (38, 42), (45, 55)), ok, ink, 2.0)
        self.assertEqual((r["protect"], r["reason"]), (True, "continuous_strand"))
        lab, ok, ink = _scene()
        ink[:, 50:52] = True
        lab[10:90, 52:54, 0] = 85.0
        r = assess(lab, _box(ok.shape, (45, 55), (52, 54)), ok, ink, 2.0)
        self.assertEqual((r["protect"], r["reason"]), (True, "ink_rim"))
        lab, ok, ink = _scene()
        for c in (39, 49, 59):
            lab[44:56, c : c + 3, 0] = 85.0
        r = assess(lab, _box(ok.shape, (44, 56), (49, 52)), ok, ink, 2.0)
        self.assertEqual((r["protect"], r["reason"]), (True, "aligned_highlight_group"))
        lab, ok, ink = _scene()
        for y in range(10, 90, 8):
            for x in range(10, 90, 8):
                lab[y : y + 3, x : x + 3, 0] = 75.0
        r = assess(lab, _box(ok.shape, (50, 53), (50, 53)), ok, ink, 1.0)
        self.assertEqual((r["protect"], r["reason"]), (True, "repeated_texture"))

    def test_missing_evidence_scores_low(self):
        lab, ok, ink = _scene()
        r = assess(lab, np.zeros_like(ok), ok, ink, 2.0)
        self.assertEqual((r["protect"], r["reason"]), (False, "no_candidate"))
        spot = _box(ok.shape, (48, 52), (48, 52))
        r = assess(lab, spot, _box(ok.shape, (46, 54), (46, 54)), ink, 2.0)
        self.assertEqual(r["reason"], "insufficient_context")
        self.assertLessEqual(r["confidence"], 0.15)

    def test_inputs_checked_and_untouched(self):
        lab, ok, ink = _scene()
        spot = _box(ok.shape, (47, 53), (47, 53))
        copies = [a.copy() for a in (lab, spot, ok, ink)]
        assess(lab, spot, ok, ink, 2.0)
        for a, b in zip((lab, spot, ok, ink), copies):
            np.testing.assert_array_equal(a, b)
        for bad in (
            (lab.astype(np.int16), spot, 2.0),
            (lab, spot.astype(np.uint8), 2.0),
            (lab, spot, 0.0),
            (lab, spot, True),
        ):
            with self.assertRaises(ValueError):
                assess(bad[0], bad[1], ok, ink, bad[2])


if __name__ == "__main__":
    unittest.main()
