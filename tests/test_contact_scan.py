"""Unit tests for whole-image visible contact scanning."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_scan import MAX_SAMPLES, scan_edges

REQUIRED_KEYS = {
    "parts",
    "banks",
    "box",
    "samples",
    "paired",
    "delta_e",
    "same",
    "ink",
    "step",
    "consensus",
    "noise",
}


def _blank(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    owners = np.zeros((h, w), dtype=np.uint16)
    lab = np.zeros((h, w, 3), dtype=np.float32)
    depth = np.full((h, w), 0.5, dtype=np.float32)
    ink = np.zeros((h, w), dtype=bool)
    return owners, lab, depth, ink


class ContactScanTests(unittest.TestCase):
    def _assert_valid_record(self, row: dict, owners: np.ndarray) -> None:
        self.assertEqual(set(row.keys()), REQUIRED_KEYS)
        a, b = row["parts"]
        self.assertIs(type(a), int)
        self.assertIs(type(b), int)
        self.assertGreater(a, 0)
        self.assertLess(a, b)

        (x1, y1), (x2, y2) = row["banks"]
        for v in (x1, y1, x2, y2):
            self.assertIs(type(v), int)
        self.assertEqual(int(owners[y1, x1]), a)
        self.assertEqual(int(owners[y2, x2]), b)
        self.assertEqual(abs(x1 - x2) + abs(y1 - y2), 1)

        l, t, r, bot = row["box"]
        for v in (l, t, r, bot):
            self.assertIs(type(v), int)
        self.assertTrue(l <= x1 < r and t <= y1 < bot)
        self.assertTrue(l <= x2 < r and t <= y2 < bot)

        self.assertIs(type(row["samples"]), int)
        self.assertIs(type(row["paired"]), int)
        self.assertGreater(row["samples"], 0)
        self.assertGreaterEqual(row["paired"], 0)
        self.assertLessEqual(row["paired"], min(row["samples"], MAX_SAMPLES))

        for k in ("delta_e", "same", "ink", "step", "consensus", "noise"):
            self.assertIs(type(row[k]), float)
            self.assertTrue(math.isfinite(row[k]))
        for k in ("same", "ink", "consensus"):
            self.assertGreaterEqual(row[k], 0.0)
            self.assertLessEqual(row[k], 1.0)
        self.assertGreaterEqual(row["delta_e"], 0.0)
        self.assertGreaterEqual(row["noise"], 0.0)

    def test_regular_boundary_colour_ink_and_json(self) -> None:
        owners, lab, depth, ink = _blank(48, 60)
        owners[4:44, 4:30] = 2
        owners[4:44, 30:56] = 5
        lab[owners == 2] = (70.0, 20.0, 10.0)
        lab[owners == 5] = (40.0, -10.0, 10.0)
        ink[4:44, 29:31] = True
        lab[ink] = (0.0, 0.0, 0.0)
        depth[ink] = 0.0

        rows = scan_edges(owners, lab, depth, ink, pen=2.0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self._assert_valid_record(row, owners)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertEqual(row["parts"], [2, 5])
        self.assertEqual(row["box"], [29, 4, 31, 44])
        self.assertEqual(row["samples"], 40)
        self.assertEqual(row["paired"], 40)
        self.assertAlmostEqual(row["delta_e"], math.hypot(30.0, 30.0), places=3)
        self.assertEqual(row["same"], 0.0)
        self.assertEqual(row["ink"], 1.0)
        self.assertAlmostEqual(row["step"], 0.0, places=5)

        lab[owners == 2] = (70.0, 20.0, 10.0)
        lab[owners == 5] = (73.0, 22.0, 11.0)
        depth[:] = 0.5
        ink[:] = False
        ink[4:24, 29:31] = True
        lab[ink] = (0.0, 0.0, 0.0)
        row2 = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self.assertAlmostEqual(row2["delta_e"], math.sqrt(14.0), places=3)
        self.assertEqual(row2["same"], 1.0)
        self.assertAlmostEqual(row2["ink"], 0.5, places=3)

    def test_multiple_contacts_same_pair_not_merged(self) -> None:
        owners, lab, depth, ink = _blank(80, 60)
        owners[4:76, 4:30] = 1
        owners[4:76, 30:56] = 2
        owners[34:46, 4:56] = 3

        depth[4:34, 4:30] = 0.80
        depth[4:34, 30:56] = 0.30
        depth[46:76, 4:30] = 0.25
        depth[46:76, 30:56] = 0.75

        rows = scan_edges(owners, lab, depth, ink, pen=1.5)
        for row in rows:
            self._assert_valid_record(row, owners)
        pair12 = [r for r in rows if r["parts"] == [1, 2]]
        self.assertEqual(len(pair12), 2)

        top_row, bot_row = pair12
        self.assertEqual(top_row["box"], [29, 4, 31, 34])
        self.assertEqual(bot_row["box"], [29, 46, 31, 76])
        self.assertEqual(top_row["samples"], 30)
        self.assertEqual(bot_row["samples"], 30)
        self.assertAlmostEqual(top_row["step"], 0.50, places=3)
        self.assertAlmostEqual(bot_row["step"], -0.50, places=3)
        self.assertEqual(top_row["consensus"], 1.0)
        self.assertEqual(bot_row["consensus"], 1.0)

    def test_background_gap_blocks_and_splits_contacts(self) -> None:
        owners, lab, depth, ink = _blank(48, 60)
        owners[8:40, 8:25] = 1
        owners[8:40, 26:44] = 2
        self.assertEqual(scan_edges(owners, lab, depth, ink, pen=1.5), [])

        owners2, lab2, depth2, ink2 = _blank(50, 60)
        owners2[4:24, 4:30] = 1
        owners2[4:24, 30:56] = 2
        owners2[25:45, 4:30] = 1
        owners2[25:45, 30:56] = 2
        rows = scan_edges(owners2, lab2, depth2, ink2, pen=1.5)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self._assert_valid_record(row, owners2)
            self.assertEqual(row["parts"], [1, 2])
            self.assertEqual(row["samples"], 20)
        self.assertEqual([r["box"] for r in rows], [[29, 4, 31, 24], [29, 25, 31, 45]])

    def test_smooth_depth_ramp_cancelled_axis_and_diagonal(self) -> None:
        owners, lab, depth, ink = _blank(48, 60)
        owners[:, :30] = 1
        owners[:, 30:] = 2
        ramp_x = np.linspace(0.05, 0.95, 60, dtype=np.float32)
        depth[:] = ramp_x[None, :]

        row = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self._assert_valid_record(row, owners)
        self.assertGreater(row["paired"], 0)
        self.assertAlmostEqual(row["step"], 0.0, places=4)
        self.assertAlmostEqual(row["noise"], 0.0, places=4)
        self.assertEqual(row["consensus"], 0.0)

        owners_d, lab_d, depth_d, ink_d = _blank(64, 64)
        yy, xx = np.indices((64, 64))
        owners_d[:] = np.where(xx + yy < 64, 1, 2).astype(np.uint16)
        depth_d[:] = (0.05 + 0.85 * (xx + yy) / 126.0).astype(np.float32)

        row_d = scan_edges(owners_d, lab_d, depth_d, ink_d, pen=2.0)[0]
        self._assert_valid_record(row_d, owners_d)
        self.assertGreater(row_d["paired"], 10)
        self.assertLess(abs(row_d["step"]), 1e-3)
        self.assertLess(row_d["noise"], 1e-3)

    def test_true_depth_step_alone_on_opposing_ramp_and_with_noise(self) -> None:
        owners, lab, depth, ink = _blank(48, 60)
        owners[:, :30] = 1
        owners[:, 30:] = 2

        depth[:, :30] = 0.75
        depth[:, 30:] = 0.35
        pos = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self.assertAlmostEqual(pos["step"], 0.40, places=4)
        self.assertEqual(pos["consensus"], 1.0)
        self.assertAlmostEqual(pos["noise"], 0.0, places=4)

        depth[:, :30] = 0.30
        depth[:, 30:] = 0.70
        neg = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self.assertAlmostEqual(neg["step"], -0.40, places=4)
        self.assertEqual(neg["consensus"], 1.0)
        self.assertAlmostEqual(neg["noise"], 0.0, places=4)

        # Opposing ramp where naive far comparison has the opposite sign.
        ramp = np.linspace(0.05, 0.80, 60, dtype=np.float32)[None, :]
        depth[:] = ramp + np.where(owners == 1, 0.20, 0.0).astype(np.float32)
        combo = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self.assertAlmostEqual(combo["step"], 0.20, places=3)
        self.assertEqual(combo["consensus"], 1.0)
        self.assertLess(combo["noise"], 1e-3)

        jitter = np.where((np.arange(48) % 2) == 0, 0.03, -0.03).astype(np.float32)[:, None]
        depth[:, :30] = 0.65 + jitter
        depth[:, 30:] = 0.40
        noisy = scan_edges(owners, lab, depth, ink, pen=2.0)[0]
        self.assertAlmostEqual(noisy["step"], 0.25, delta=0.04)
        self.assertEqual(noisy["consensus"], 1.0)
        self.assertGreater(noisy["noise"], 0.02)

    def test_third_object_stops_ray_and_short_thin_edges_do_not_fabricate(self) -> None:
        owners, lab, depth, ink = _blank(40, 60)
        owners[:, :20] = 1
        owners[:, 20:25] = 2
        owners[:, 25:] = 3
        lab[owners == 1] = (60.0, 0.0, 0.0)
        lab[owners == 2] = (60.0, 0.0, 0.0)
        lab[owners == 3] = (10.0, 90.0, -80.0)
        depth[owners == 1] = 0.50
        depth[owners == 2] = 0.50
        depth[owners == 3] = 0.99

        rows = scan_edges(owners, lab, depth, ink, pen=2.0)
        r12 = next(r for r in rows if r["parts"] == [1, 2])
        self._assert_valid_record(r12, owners)
        self.assertGreater(r12["paired"], 0)
        self.assertLess(r12["delta_e"], 1e-3)
        self.assertEqual(r12["same"], 1.0)
        self.assertAlmostEqual(r12["step"], 0.0, places=4)

        # 1-pixel wide strip has no interior pixels -> paired=0, zeroed metrics.
        owners_t, lab_t, depth_t, ink_t = _blank(30, 40)
        owners_t[10:20, 5:20] = 1
        owners_t[10:20, 20:21] = 2
        owners_t[10:20, 21:35] = 3
        lab_t[owners_t == 1] = (80.0, 0.0, 0.0)
        lab_t[owners_t == 2] = (20.0, 40.0, 40.0)
        depth_t[owners_t == 1] = 0.90
        depth_t[owners_t == 2] = 0.10
        r_thin = next(r for r in scan_edges(owners_t, lab_t, depth_t, ink_t, pen=1.5) if r["parts"] == [1, 2])
        self._assert_valid_record(r_thin, owners_t)
        self.assertEqual(r_thin["samples"], 10)
        self.assertEqual(r_thin["paired"], 0)
        self.assertEqual(r_thin["delta_e"], 0.0)
        self.assertEqual(r_thin["same"], 0.0)
        self.assertEqual(r_thin["step"], 0.0)
        self.assertEqual(r_thin["consensus"], 0.0)
        self.assertEqual(r_thin["noise"], 0.0)

        # Short 2-pixel seam between wide regions is returned honestly.
        owners_s, lab_s, depth_s, ink_s = _blank(30, 40)
        owners_s[5:25, 5:20] = 1
        owners_s[5:25, 21:35] = 2
        owners_s[14:16, 20] = 1
        depth_s[owners_s == 1] = 0.70
        depth_s[owners_s == 2] = 0.30
        r_short = scan_edges(owners_s, lab_s, depth_s, ink_s, pen=1.0)[0]
        self._assert_valid_record(r_short, owners_s)
        self.assertEqual(r_short["samples"], 2)
        self.assertEqual(r_short["paired"], 2)
        self.assertAlmostEqual(r_short["step"], 0.40, places=3)

    def test_determinism_bounded_sampling_and_validation(self) -> None:
        owners, lab, depth, ink = _blank(320, 60)
        owners[10:310, 4:30] = 1
        owners[10:310, 30:56] = 2
        depth[owners == 1] = 0.65
        depth[owners == 2] = 0.35

        first = scan_edges(owners, lab, depth, ink, pen=2.0)
        second = scan_edges(owners, lab, depth, ink, pen=2.0)
        self.assertEqual(first, second)
        self.assertEqual(first[0]["samples"], 300)
        self.assertEqual(first[0]["paired"], MAX_SAMPLES)

        with self.assertRaises(ValueError):
            scan_edges(owners, lab, depth, ink, pen=0.0)
        with self.assertRaises(ValueError):
            scan_edges(owners, lab[:, :, :2], depth, ink, pen=1.0)


if __name__ == "__main__":
    unittest.main()
