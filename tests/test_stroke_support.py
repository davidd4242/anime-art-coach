"""Synthetic offline tests for stroke_support.follow."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import stroke_support


def _base_lab(h: int, w: int, color=(76.0, 8.0, 14.0)) -> np.ndarray:
    lab = np.empty((h, w, 3), dtype=np.float32)
    lab[...] = color
    return lab


class StrokeSupportTests(unittest.TestCase):
    def assert_contract(self, res, mask, valid, ink):
        extra = res["extra"]
        self.assertEqual(extra.shape, mask.shape)
        self.assertEqual(extra.dtype, np.bool_)
        self.assertFalse(np.any(extra & mask))
        self.assertFalse(np.any(extra & ink))
        self.assertFalse(np.any(extra & ~valid))
        self.assertGreaterEqual(res["score"], 0.0)
        self.assertLessEqual(res["score"], 1.0)
        h, w = mask.shape
        for pt in res["axis"]:
            self.assertEqual(len(pt), 2)
            self.assertIsInstance(pt[0], int)
            self.assertIsInstance(pt[1], int)
            self.assertTrue(0 <= pt[0] < w and 0 <= pt[1] < h)

    def test_curved_ribbon_extends_both_faint_tails(self):
        h, w = 120, 140
        yy, xx = np.indices((h, w), dtype=np.float32)
        lab = _base_lab(h, w)
        lab[:, :, 0] += 0.04 * xx  # Gentle host lighting gradient.
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        cx, cy, rad = 70.0, 96.0, 48.0
        dist = np.abs(np.hypot(xx - cx, yy - cy) - rad)
        ang = np.degrees(np.arctan2(xx - cx, cy - yy))  # 0 at top, -left, +right.
        in_band = dist <= 2.4
        mask = in_band & (np.abs(ang) <= 22.0)

        shift = np.array([-14.0, -26.0, -12.0], dtype=np.float32)
        lab[mask] += shift
        left_tail = in_band & (ang < -22.0) & (ang >= -42.0)
        right_tail = in_band & (ang > 22.0) & (ang <= 42.0)
        for side in (left_tail, right_tail):
            frac = np.clip(1.0 - (np.abs(ang[side]) - 22.0) / 24.0, 0.25, 0.60)
            lab[side] += frac[:, None] * shift

        before = lab.copy()
        res = stroke_support.follow(lab, mask, valid, ink, pen=2.0)
        np.testing.assert_array_equal(lab, before)
        self.assert_contract(res, mask, valid, ink)

        extra = res["extra"]
        self.assertEqual(res["reason"], "tail_extended")
        self.assertGreater(res["score"], 0.45)
        self.assertGreater(int((extra & left_tail).sum()), 12)
        self.assertGreater(int((extra & right_tail).sum()), 12)
        self.assertFalse(np.any(extra & (dist > 4.5)))

    def test_diagonal_line_extends_without_jumping_parallel_or_crossing_line(self):
        h, w = 120, 120
        yy, xx = np.indices((h, w), dtype=np.float32)
        lab = _base_lab(h, w, (78.0, 6.0, 12.0))
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        # Main diagonal streak along y = x.
        d_main = np.abs(yy - xx) / np.sqrt(2.0)
        s_main = (xx + yy) * 0.5
        band = d_main <= 2.1
        mask = band & (s_main >= 44.0) & (s_main <= 70.0)
        tail_lo = band & (s_main >= 30.0) & (s_main < 44.0)
        tail_hi = band & (s_main > 70.0) & (s_main <= 82.0)
        shift = np.array([-12.0, 24.0, -18.0], dtype=np.float32)
        lab[mask] += shift
        lab[tail_lo] += 0.40 * shift
        lab[tail_hi] += 0.40 * shift

        # Separate parallel line (same color, 11 px away) and perpendicular crossing line (other color).
        parallel = (np.abs((yy - xx) + 15.0) / np.sqrt(2.0) <= 2.0) & (s_main >= 30.0) & (s_main <= 85.0)
        crossing = (np.abs((xx + yy) - 168.0) / np.sqrt(2.0) <= 2.0) & (np.abs(yy - xx) <= 28.0)
        lab[parallel] += shift
        lab[crossing] += np.array([-10.0, -24.0, 20.0], dtype=np.float32)

        res = stroke_support.follow(lab, mask, valid, ink, pen=2.0)
        self.assert_contract(res, mask, valid, ink)

        extra = res["extra"]
        self.assertGreater(int((extra & tail_lo).sum()), 8)
        self.assertGreater(int((extra & tail_hi).sum()), 8)
        self.assertFalse(np.any(extra & parallel))
        self.assertFalse(np.any(extra & crossing))

    def test_ink_barrier_blocks_extension_strictly(self):
        h, w = 96, 120
        lab = _base_lab(h, w, (78.0, 6.0, 12.0))
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        shift = np.array([-12.0, -25.0, -10.0], dtype=np.float32)
        mask = np.zeros((h, w), dtype=bool)
        mask[46:51, 36:70] = True
        lab[mask] += shift
        # Faint tail continues past both ends, but ink blocks immediately on left and at x=77 on right.
        lab[46:51, 20:36] += 0.45 * shift
        lab[46:51, 70:94] += 0.45 * shift
        ink[:, 35] = True
        ink[:, 77] = True
        lab[ink] = (10.0, 0.0, 0.0)

        res = stroke_support.follow(lab, mask, valid, ink, pen=2.0)
        self.assert_contract(res, mask, valid, ink)

        extra = res["extra"]
        self.assertFalse(np.any(extra[:, :36]))
        self.assertGreater(int(extra[46:51, 70:77].sum()), 12)
        self.assertFalse(np.any(extra[:, 77:]))

    def test_monochrome_and_invalid_inputs(self):
        h, w = 80, 80
        lab = _base_lab(h, w, (64.0, 0.0, 0.0))
        valid = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)
        mask = np.zeros((h, w), dtype=bool)
        mask[38:42, 20:60] = True

        res = stroke_support.follow(lab, mask, valid, ink, pen=2.0)
        self.assert_contract(res, mask, valid, ink)
        self.assertFalse(res["extra"].any())
        self.assertEqual(res["score"], 0.0)
        self.assertEqual(res["reason"], "no_stain_contrast")

        with self.assertRaises(ValueError):
            stroke_support.follow(lab, mask, valid, ink, pen=0.0)
        with self.assertRaises(ValueError):
            stroke_support.follow(lab, mask[:-1, :], valid, ink, pen=2.0)


if __name__ == "__main__":
    unittest.main()
