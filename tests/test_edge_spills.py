"""Synthetic unit tests for single-sided edge spill candidate detection."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.edge_spills import MAX_CANDIDATES, find

DONOR = np.array([35.0, 50.0, 30.0], dtype=np.float32)
RECIP = np.array([82.0, 10.0, 14.0], dtype=np.float32)


def _blank(h: int = 64, w: int = 64):
    lab = np.zeros((h, w, 3), dtype=np.float32)
    valid = np.ones((h, w), dtype=bool)
    ink = np.zeros((h, w), dtype=bool)
    return lab, valid, ink


class EdgeSpillsTests(unittest.TestCase):
    def _assert_schema(self, rows: list[dict], valid: np.ndarray, ink: np.ndarray) -> np.ndarray:
        h, w = valid.shape
        self.assertLessEqual(len(rows), MAX_CANDIDATES)
        union = np.zeros((h, w), dtype=bool)
        for row in rows:
            self.assertEqual(set(row.keys()), {"x", "y", "mask", "score"})
            x, y, mask, score = row["x"], row["y"], row["mask"], row["score"]
            self.assertIs(type(x), int)
            self.assertIs(type(y), int)
            self.assertIs(type(score), float)
            self.assertTrue(math.isfinite(score) and 0.0 <= score <= 1.0)
            self.assertIsInstance(mask, np.ndarray)
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.ndim, 2)
            bh, bw = mask.shape
            self.assertTrue(0 <= x and x + bw <= w and 0 <= y and y + bh <= h)
            self.assertTrue(mask[0, :].any() and mask[-1, :].any() and mask[:, 0].any() and mask[:, -1].any())
            union[y : y + bh, x : x + bw] |= mask
        self.assertFalse(np.any(union & (~valid | ink)))
        return union

    def test_detects_single_sided_spill_and_across_ink_bleed(self) -> None:
        # 1) Single-sided 4px tinted bleed band on recipient side without ink.
        lab, valid, ink = _blank()
        lab[:, :28] = DONOR
        lab[:, 28:] = RECIP
        gt = np.zeros((64, 64), dtype=bool)
        gt[14:50, 28:32] = True
        lab[gt] = 0.40 * DONOR + 0.60 * RECIP

        orig = (lab.copy(), valid.copy(), ink.copy())
        rows = find(lab, valid, ink, pen=2.0)
        self.assertTrue(
            np.array_equal(lab, orig[0]) and np.array_equal(valid, orig[1]) and np.array_equal(ink, orig[2])
        )
        self.assertEqual(len(rows), 1)
        pred = self._assert_schema(rows, valid, ink)
        self.assertFalse(np.any(pred & ~gt))
        self.assertGreaterEqual(int((pred & gt).sum()), 100)
        self.assertGreater(rows[0]["score"], 0.4)

        # 2) Solid across-the-ink bleed chip on recipient side.
        lab2, valid2, ink2 = _blank()
        lab2[:, :28] = DONOR
        lab2[:, 30:] = RECIP
        ink2[:, 28:30] = True
        lab2[ink2] = (5.0, 0.0, 0.0)
        gt2 = np.zeros((64, 64), dtype=bool)
        gt2[16:48, 30:34] = True
        lab2[gt2] = DONOR

        rows2 = find(lab2, valid2, ink2, pen=2.0)
        self.assertEqual(len(rows2), 1)
        pred2 = self._assert_schema(rows2, valid2, ink2)
        self.assertFalse(np.any(pred2 & ~gt2))
        self.assertGreaterEqual(int((pred2 & gt2).sum()), 90)

    def test_excludes_aa_gradient_ink_and_enclosed_stripe(self) -> None:
        # 1px and 2px symmetric AA edges.
        lab, valid, ink = _blank()
        lab[:, :30] = DONOR
        lab[:, 30] = 0.5 * (DONOR + RECIP)
        lab[:, 31:] = RECIP
        self.assertEqual(find(lab, valid, ink, pen=2.0), [])

        lab_aa2, valid, ink = _blank()
        lab_aa2[:, :29] = DONOR
        lab_aa2[:, 29] = 0.78 * DONOR + 0.22 * RECIP
        lab_aa2[:, 30] = 0.22 * DONOR + 0.78 * RECIP
        lab_aa2[:, 31:] = RECIP
        self.assertEqual(find(lab_aa2, valid, ink, pen=2.0), [])

        # Steep smooth linear gradient.
        lab_g, valid, ink = _blank()
        xs = np.arange(64, dtype=np.float32)[None, :]
        lab_g[..., 0] = 10.0 + 1.3 * xs
        lab_g[..., 1] = 40.0 - 0.7 * xs
        lab_g[..., 2] = 10.0
        self.assertEqual(find(lab_g, valid, ink, pen=2.0), [])

        # Ink-outlined narrow stripe (ink on both sides -> independent strip).
        lab_s, valid, ink_s = _blank()
        lab_s[:, :26] = DONOR
        lab_s[:, 28:32] = DONOR
        lab_s[:, 34:] = RECIP
        ink_s[:, 26:28] = True
        ink_s[:, 32:34] = True
        lab_s[ink_s] = (5.0, 0.0, 0.0)
        self.assertEqual(find(lab_s, valid, ink_s, pen=2.0), [])

    def test_no_evidence_invalid_border_and_validation(self) -> None:
        lab, valid, ink = _blank()
        lab[:] = RECIP
        self.assertEqual(find(lab, valid, ink, pen=2.0), [])

        # Thin 2px valid strip has no interior reference.
        valid_thin = np.zeros((64, 64), dtype=bool)
        valid_thin[:, 30:32] = True
        lab[:, :31] = DONOR
        lab[:, 31:] = RECIP
        self.assertEqual(find(lab, valid_thin, ink, pen=2.0), [])

        with self.assertRaises(ValueError):
            find(lab, valid, ink, pen=0.0)
        with self.assertRaises(ValueError):
            find(lab, valid, ink, pen=float("nan"))
        with self.assertRaises(ValueError):
            find(lab[:, :, :2], valid, ink, pen=1.0)
        with self.assertRaises(ValueError):
            find(lab, valid[:16, :16], ink, pen=1.0)


if __name__ == "__main__":
    unittest.main()
