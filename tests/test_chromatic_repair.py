"""Synthetic checks for the chroma-only estimate. No reference art required."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.chromatic_repair import estimate

SHAPE = (60, 80)
YY, XX = np.indices(SHAPE).astype(np.float32)
ALL = np.ones(SHAPE, bool)
NONE = np.zeros(SHAPE, bool)


def shade(darkness=None, supported=True):
    dark = np.zeros(SHAPE, np.float32) if darkness is None else darkness.astype(np.float32)
    return {
        "supported": supported,
        "score": 0.8,
        "dark_lab": None,
        "light_lab": None,
        "darkness": dark,
        "normal": None,
        "width": 3.0,
        "reason": "synthetic",
    }


FLAT = shade(supported=False)


def ramp():
    L = 45 + 0.4 * XX + 0.2 * YY
    return np.stack([L, 5 + 0.25 * (L - 60) + 0.05 * XX, 20 - 0.15 * (L - 60) + 0.04 * YY], -1).astype(
        np.float32
    )


def box(t, b, l, r):
    m = NONE.copy()
    m[t:b, l:r] = True
    return m


def stain(lab, mask, da=18.0, db=-14.0):
    out = lab.copy()
    out[mask, 1] += da
    out[mask, 2] += db
    return out


def error(out, truth, sel):
    return np.sqrt(np.sum((out[sel, 1:].astype(float) - truth[sel, 1:]) ** 2, axis=1))


class ChromaticRepair(unittest.TestCase):
    def test_tone_ramp_keeps_lightness_bit_exact(self):
        truth, mask = ramp(), box(20, 40, 30, 50)
        lab = stain(truth, mask)
        before = lab.copy()
        got = estimate(lab, mask, ALL, NONE, 2.0, FLAT)
        out = got["restored"]
        self.assertEqual((got["supported"], got["reason"]), (True, "restored"))
        self.assertEqual((out.dtype, out.shape), (np.float32, lab.shape))
        self.assertTrue(0 < got["score"] <= 1)
        np.testing.assert_array_equal(lab, before)
        np.testing.assert_array_equal(out[..., 0], lab[..., 0])
        np.testing.assert_array_equal(out[~mask], lab[~mask])
        self.assertLess(error(out, truth, mask).mean(), 0.5)
        self.assertLess(error(out, truth, mask).max(), 1.2)

    def test_each_shade_step_uses_only_its_own_samples(self):
        light, dark = (72, 12, 18), (48, 22, 6)
        truth = np.empty(SHAPE + (3,), np.float32)
        truth[:] = light
        step = XX >= 40
        truth[step] = dark
        mask = box(20, 40, 30, 50)
        out = estimate(stain(truth, mask), mask, ALL, NONE, 2.0, shade(step))["restored"]
        self.assertLess(error(out, truth, mask).max(), 0.3)
        # A whole dark step inside the candidate has no own evidence: keep it.
        truth[:] = light
        step = box(25, 35, 40, 50)
        truth[step] = dark
        mask = box(20, 40, 30, 55)
        lab = stain(truth, mask)
        got = estimate(lab, mask, ALL, NONE, 2.0, shade(step))
        self.assertEqual((got["supported"], got["reason"]), (True, "partial"))
        np.testing.assert_array_equal(got["restored"][step], lab[step])
        self.assertLess(error(got["restored"], truth, mask & ~step).max(), 0.3)

    def test_ink_is_locked_and_separates_materials(self):
        truth = np.empty(SHAPE + (3,), np.float32)
        truth[:] = (65, 10, 10)
        truth[:, 42:] = (65, -20, -15)
        ink = box(0, 60, 40, 42)
        truth[ink] = (10, 0, 0)
        mask = box(20, 40, 32, 42)
        lab = stain(truth, mask & ~ink, -30.0, -25.0)
        got = estimate(lab, mask, ALL, ink, 2.0, FLAT)
        self.assertTrue(got["supported"])
        np.testing.assert_array_equal(got["restored"][ink], lab[ink])
        self.assertLess(error(got["restored"], truth, mask & ~ink).max(), 0.3)

    def test_narrow_line(self):
        truth, mask = ramp(), box(30, 31, 20, 50)
        got = estimate(stain(truth, mask), mask, ALL, NONE, 1.5, FLAT)
        self.assertTrue(got["supported"])
        self.assertLess(error(got["restored"], truth, mask).mean(), 0.5)

    def test_pigment_grain_is_carried_over(self):
        truth = np.stack([65 + 3 * (XX % 2), 10 + 2 * ((XX + YY) % 2 * 2 - 1), 15 + 0 * XX], -1).astype(
            np.float32
        )
        mask = (XX - 40) ** 2 + (YY - 30) ** 2 <= 64
        out = estimate(stain(truth, mask), mask, ALL, NONE, 2.0, FLAT)["restored"]
        self.assertLess(error(out, truth, mask).mean(), 0.6)
        self.assertGreater(float(np.std(out[mask, 1])), 1.5)

    def test_without_evidence_or_defect_nothing_changes(self):
        truth, mask = ramp(), box(20, 40, 30, 50)
        lab = stain(truth, mask)
        cases = [
            ("no_clean_samples", lab, mask, mask.copy(), NONE),
            ("chroma_consistent", truth, mask, ALL, NONE),
            ("empty_mask", lab, NONE, ALL, NONE),
            ("nothing_writable", lab, mask, ALL, mask.copy()),
        ]
        for reason, image, m, valid, ink in cases:
            with self.subTest(reason):
                got = estimate(image, m, valid, ink, 2.0, FLAT)
                self.assertEqual((got["supported"], got["reason"], got["score"]), (False, reason, 0.0))
                np.testing.assert_array_equal(got["restored"], image)

    def test_invalid_inputs(self):
        lab = ramp()
        bad = [
            (lab.astype(np.int32), NONE, ALL, NONE, 2.0, FLAT),
            (lab, NONE.astype(np.uint8), ALL, NONE, 2.0, FLAT),
            (lab, NONE, ALL[:, :10], NONE, 2.0, FLAT),
            (lab, NONE, ALL, NONE, 0.0, FLAT),
            (lab, NONE, ALL, NONE, True, FLAT),
            (lab, NONE, ALL, NONE, 2.0, {}),
            (lab, NONE, ALL, NONE, 2.0, dict(shade(), darkness=np.zeros((5, 5), np.float32))),
        ]
        for i, args in enumerate(bad):
            with self.subTest(i), self.assertRaises(ValueError):
                estimate(*args)


if __name__ == "__main__":
    unittest.main()
