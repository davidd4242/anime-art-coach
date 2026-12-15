"""Synthetic unit tests for multi-radius morphological contact extent cues."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_extent import estimate

SIZE, C, PW = 128, 64.0, 3.0


def _rot(angle_deg: float):
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=float)
    ys, xs = np.mgrid[0:SIZE, 0:SIZE]
    can = np.stack([xs - C, ys - C], axis=-1).astype(float) @ rot
    return can[..., 0], can[..., 1], rot


def _banks(can_pts, rot):
    return (C + np.asarray(can_pts, dtype=float) @ rot.T).tolist()


class ContactExtentTest(unittest.TestCase):
    def assertValid(self, res, front=None, reason=None):
        self.assertEqual(set(res), {"front", "confidence", "reason", "support"})
        self.assertEqual(json.loads(json.dumps(res)), res)
        self.assertEqual(res["front"], front, res)
        self.assertGreaterEqual(res["support"], 0)
        if front is None:
            self.assertEqual(res["confidence"], 0.0)
            self.assertEqual(res["support"], 0)
        else:
            self.assertGreater(res["confidence"], 0.5)
            self.assertLessEqual(res["confidence"], 1.0)
        if reason is not None:
            self.assertEqual(res["reason"], reason, res)

    def test_enclosed_island_swap_and_rot90(self):
        cx, cy, _ = _rot(0.0)
        r = np.hypot(cx, cy)
        owners = np.where(r <= 8.0, 4, 11).astype(np.uint16)
        ink = np.abs(r - 8.0) <= 1.5
        banks = [[72, 64], [73, 64]]
        base = estimate(owners, ink, [4, 11], banks, PW)
        self.assertValid(base, front=4, reason="enclosed_island")
        self.assertEqual(base, estimate(owners, ink, [11, 4], [banks[1], banks[0]], PW))
        for k, rot_b in ((1, [[64, 55], [64, 54]]), (2, [[55, 63], [54, 63]]), (3, [[63, 72], [63, 73]])):
            self.assertValid(estimate(np.rot90(owners, k), np.rot90(ink, k), [4, 11], rot_b, PW), front=4)
        self.assertValid(
            estimate(owners, np.zeros_like(ink), [4, 11], banks, PW), front=None, reason="no_visible_edge"
        )

    def test_enclosed_wedge_rotations_and_swap(self):
        for ang in (0.0, 35.0, 90.0):
            cx, cy, rot = _rot(ang)
            owners = np.where((cx <= 0.0) & (np.abs(cy) <= -0.5 * cx), 4, 11).astype(np.uint16)
            edge_d = np.abs(np.abs(cy) + 0.5 * cx) / math.hypot(1.0, 0.5)
            ink = (cx <= 1.5) & (edge_d <= 1.5)
            banks = _banks([[0.0, 0.0], [1.0, 0.0]], rot)
            res = estimate(owners, ink, [4, 11], banks, PW)
            self.assertValid(res, front=4, reason="enclosed_wedge")
            self.assertEqual(res, estimate(owners, ink, [11, 4], banks, PW))

    def test_crossing_strip_rotations_and_swap(self):
        for ang in (0.0, 30.0, 90.0):
            cx, _cy, rot = _rot(ang)
            owners = np.where(np.abs(cx) <= 5.0, 4, 11).astype(np.uint16)
            ink = np.abs(np.abs(cx) - 5.0) <= 1.5
            banks = _banks([[5.0, 0.0], [6.0, 0.0]], rot)
            res = estimate(owners, ink, [4, 11], banks, PW)
            self.assertValid(res, front=4, reason="crossing_strip")
            self.assertEqual(res, estimate(owners, ink, [11, 4], [banks[1], banks[0]], PW))

    def test_abstentions_and_validation(self):
        cx, cy, _ = _rot(0.0)
        # Flat straight boundary.
        flat = np.where(cy < 0.0, 4, 11).astype(np.uint16)
        ink_h = np.abs(cy) <= 1.5
        self.assertValid(estimate(flat, ink_h, [4, 11], [[64, 63], [64, 64]], PW), front=None)
        # Symmetric X checkerboard.
        chk = np.where((cx < 0.0) ^ (cy < 0.0), 4, 11).astype(np.uint16)
        self.assertValid(
            estimate(chk, ink_h | (np.abs(cx) <= 1.5), [4, 11], [[64, 63], [64, 64]], PW), front=None
        )
        # Single T-junction must abstain here.
        t_own = np.where(cy < 0.0, 4, np.where(cx < 0.0, 11, 17)).astype(np.uint16)
        t_ink = ink_h | ((np.abs(cx) <= 1.5) & (cy >= 0.0))
        self.assertValid(estimate(t_own, t_ink, [4, 11], [[58, 63], [58, 64]], PW), front=None)
        # Paper edge touching local contact.
        paper = flat.copy()
        paper[cx >= 4.0] = 0
        self.assertValid(
            estimate(paper, ink_h, [4, 11], [[64, 63], [64, 64]], PW), front=None, reason="paper_edge"
        )
        # Third object separating a and b.
        gap = np.where(cy < -3.0, 4, np.where(cy <= 3.0, 9, 11)).astype(np.uint16)
        self.assertValid(
            estimate(gap, ink_h, [4, 11], [[64, 60], [64, 68]], PW), front=None, reason="third_object_gap"
        )
        # Validation errors.
        with self.assertRaises(ValueError):
            estimate(flat.astype(np.int32), ink_h, [4, 11], [[64, 63], [64, 64]], PW)
        with self.assertRaises(ValueError):
            estimate(flat, ink_h, [4, 4], [[64, 63], [64, 64]], PW)
        with self.assertRaises(ValueError):
            estimate(flat, ink_h, [4, 11], [[64, 63], [64, 64]], 0.0)


if __name__ == "__main__":
    unittest.main()
