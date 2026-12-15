"""Synthetic unit tests for scripts.character_kit.pigment_witness."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

from character_kit.pigment_witness import inspect_glint


def _assert_contract(tc: unittest.TestCase, result: dict) -> None:
    tc.assertIsInstance(result, dict)
    tc.assertIs(type(result["glint"]), bool)
    tc.assertIs(type(result["confidence"]), float)
    tc.assertGreaterEqual(result["confidence"], 0.0)
    tc.assertLessEqual(result["confidence"], 1.0)
    tc.assertIsInstance(result["reason"], str)
    tc.assertTrue(len(result["reason"]) > 0)
    encoded = json.dumps(result, allow_nan=False)
    tc.assertIsInstance(encoded, str)


class TestPigmentWitness(unittest.TestCase):
    def test_slanted_thin_white_glint_across_diverse_hues(self) -> None:
        base_colors = [
            (195, 45, 55),  # red ribbon
            (45, 95, 195),  # blue hair
            (48, 155, 82),  # green sleeve
            (240, 205, 65),  # yellow hair
            (238, 172, 192),  # pastel pink hair
        ]
        for color in base_colors:
            with self.subTest(color=color):
                rgb = np.full((64, 64, 3), color, dtype=np.uint8)
                cv2.line(rgb, (12, 18), (52, 44), (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
                owner = np.ones((64, 64), dtype=bool)
                ink = np.zeros((64, 64), dtype=bool)

                res = inspect_glint(rgb, owner, ink, (32, 31), pen_width=2.0)
                _assert_contract(self, res)
                self.assertTrue(res["glint"], msg=f"failed for base color {color}: {res}")
                self.assertEqual(res["reason"], "glint_detected")
                self.assertGreaterEqual(res["confidence"], 0.6)

    def test_slanted_crisp_1px_glint_on_shaded_hair(self) -> None:
        rgb = np.zeros((64, 64, 3), dtype=np.uint8)
        for y in range(64):
            t = y / 63.0
            rgb[y, :] = (
                round(95 - 25 * t),
                round(55 - 15 * t),
                round(155 - 30 * t),
            )
        cv2.line(rgb, (44, 14), (20, 50), (252, 250, 255), thickness=1, lineType=cv2.LINE_8)
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        res = inspect_glint(rgb, owner, ink, (32, 32), pen_width=1.5)
        _assert_contract(self, res)
        self.assertTrue(res["glint"], msg=str(res))
        self.assertEqual(res["reason"], "glint_detected")

    def test_off_center_near_tip_and_readonly_arrays(self) -> None:
        rgb = np.full((64, 64, 3), (35, 145, 150), dtype=np.uint8)
        cv2.line(rgb, (14, 22), (46, 38), (255, 255, 255), thickness=2, lineType=cv2.LINE_AA)
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        rgb.setflags(write=False)
        owner.setflags(write=False)
        ink.setflags(write=False)

        res = inspect_glint(rgb, owner, ink, (18, 24), pen_width=2.0)
        _assert_contract(self, res)
        self.assertTrue(res["glint"], msg=str(res))
        self.assertEqual(res["reason"], "glint_detected")

    def test_large_white_cloth_and_gray_shaded_white_cloth_rejected(self) -> None:
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        plain_white = np.full((64, 64, 3), (248, 248, 250), dtype=np.uint8)
        res_plain = inspect_glint(plain_white, owner, ink, (32, 32), pen_width=2.0)
        _assert_contract(self, res_plain)
        self.assertFalse(res_plain["glint"])
        self.assertEqual(res_plain["confidence"], 0.0)
        self.assertEqual(res_plain["reason"], "no_colored_flanks")

        shaded_white = np.full((64, 64, 3), (205, 212, 224), dtype=np.uint8)
        cv2.line(shaded_white, (12, 18), (52, 44), (252, 252, 255), thickness=2, lineType=cv2.LINE_AA)
        res_shaded = inspect_glint(shaded_white, owner, ink, (32, 31), pen_width=2.0)
        _assert_contract(self, res_shaded)
        self.assertFalse(res_shaded["glint"])
        self.assertEqual(res_shaded["confidence"], 0.0)
        self.assertEqual(res_shaded["reason"], "no_colored_flanks")

    def test_wide_white_hair_rejected(self) -> None:
        rgb = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        cv2.line(rgb, (10, 16), (54, 48), (255, 255, 255), thickness=14, lineType=cv2.LINE_8)
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        res = inspect_glint(rgb, owner, ink, (32, 32), pen_width=2.0)
        _assert_contract(self, res)
        self.assertFalse(res["glint"])
        self.assertEqual(res["confidence"], 0.0)
        self.assertIn(res["reason"], {"stroke_too_wide", "no_colored_flanks"})

    def test_ink_and_owner_barriers_block_adjacent_white_cloth(self) -> None:
        # 1) White cloth right next to ink line bordering red ribbon.
        rgb = np.full((64, 64, 3), (248, 248, 250), dtype=np.uint8)
        rgb[:, :30] = (195, 45, 55)
        rgb[:, 30] = (20, 20, 20)
        owner = np.zeros((64, 64), dtype=bool)
        owner[:, 31:] = True
        ink = np.zeros((64, 64), dtype=bool)
        ink[:, 30] = True

        res_adj = inspect_glint(rgb, owner, ink, (32, 32), pen_width=2.0)
        _assert_contract(self, res_adj)
        self.assertFalse(res_adj["glint"])
        self.assertEqual(res_adj["confidence"], 0.0)

        # 2) Narrow diagonal white strip sandwiched by 1px diagonal ink lines (no diagonal tunneling).
        rgb_diag = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        cv2.line(rgb_diag, (10, 10), (54, 54), (255, 255, 255), thickness=3, lineType=cv2.LINE_8)
        ink_u8 = np.zeros((64, 64), dtype=np.uint8)
        cv2.line(ink_u8, (12, 10), (54, 52), 1, thickness=1, lineType=cv2.LINE_8)
        cv2.line(ink_u8, (10, 12), (52, 54), 1, thickness=1, lineType=cv2.LINE_8)
        ink_diag = ink_u8 > 0
        owner_all = np.ones((64, 64), dtype=bool)

        res_diag = inspect_glint(rgb_diag, owner_all, ink_diag, (32, 32), pen_width=2.0)
        _assert_contract(self, res_diag)
        self.assertFalse(res_diag["glint"])
        self.assertEqual(res_diag["confidence"], 0.0)

        # 3) Narrow white strip inside owner, red outside owner (no ink).
        rgb_strip = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        rgb_strip[:, 31:33] = (255, 255, 255)
        owner_strip = np.zeros((64, 64), dtype=bool)
        owner_strip[:, 31:33] = True
        ink_none = np.zeros((64, 64), dtype=bool)

        res_owner = inspect_glint(rgb_strip, owner_strip, ink_none, (31, 32), pen_width=2.0)
        _assert_contract(self, res_owner)
        self.assertFalse(res_owner["glint"])
        self.assertEqual(res_owner["confidence"], 0.0)

    def test_isolated_dot_mismatched_flanks_and_seed_gates(self) -> None:
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        # Isolated 3x3 white dot on red base.
        rgb_dot = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        rgb_dot[31:34, 31:34] = (255, 255, 255)
        res_dot = inspect_glint(rgb_dot, owner, ink, (32, 32), pen_width=2.0)
        _assert_contract(self, res_dot)
        self.assertFalse(res_dot["glint"])
        self.assertEqual(res_dot["reason"], "weak_tangent_continuity")

        # Thin white line separating red and blue.
        rgb_split = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        rgb_split[:, 31:33] = (255, 255, 255)
        rgb_split[:, 33:] = (45, 95, 195)
        res_split = inspect_glint(rgb_split, owner, ink, (31, 32), pen_width=2.0)
        _assert_contract(self, res_split)
        self.assertFalse(res_split["glint"])
        self.assertEqual(res_split["reason"], "flank_color_mismatch")

        # Non-near-white seed, outside owner, on ink.
        res_red = inspect_glint(rgb_dot, owner, ink, (10, 10), pen_width=2.0)
        _assert_contract(self, res_red)
        self.assertEqual(res_red["reason"], "not_near_white")

        owner_hole = owner.copy()
        owner_hole[32, 32] = False
        res_out = inspect_glint(rgb_dot, owner_hole, ink, (32, 32), pen_width=2.0)
        _assert_contract(self, res_out)
        self.assertEqual(res_out["reason"], "outside_owner")

        ink_dot = ink.copy()
        ink_dot[32, 32] = True
        res_ink = inspect_glint(rgb_dot, owner, ink_dot, (32, 32), pen_width=2.0)
        _assert_contract(self, res_ink)
        self.assertEqual(res_ink["reason"], "on_ink")

    def test_corners_borders_and_tiny_crops(self) -> None:
        rgb = np.full((64, 64, 3), (195, 45, 55), dtype=np.uint8)
        rgb[:3, :3] = (255, 255, 255)
        rgb[-3:, -3:] = (255, 255, 255)
        rgb[:, :2] = (255, 255, 255)
        owner = np.ones((64, 64), dtype=bool)
        ink = np.zeros((64, 64), dtype=bool)

        for pt in ((0, 0), (63, 63), (0, 32)):
            with self.subTest(point=pt):
                res = inspect_glint(rgb, owner, ink, pt, pen_width=2.0)
                _assert_contract(self, res)
                self.assertFalse(res["glint"])
                self.assertEqual(res["confidence"], 0.0)

        for size in (1, 3):
            tiny_rgb = np.full((size, size, 3), 255, dtype=np.uint8)
            tiny_owner = np.ones((size, size), dtype=bool)
            tiny_ink = np.zeros((size, size), dtype=bool)
            res = inspect_glint(tiny_rgb, tiny_owner, tiny_ink, (size // 2, size // 2), pen_width=2.0)
            _assert_contract(self, res)
            self.assertFalse(res["glint"])
            self.assertEqual(res["reason"], "barrier_blocked")

    def test_invalid_parameters(self) -> None:
        rgb = np.full((16, 16, 3), 255, dtype=np.uint8)
        owner = np.ones((16, 16), dtype=bool)
        ink = np.zeros((16, 16), dtype=bool)

        bad_cases = [
            (None, owner, ink, (8, 8), 2.0, "invalid_rgb"),
            (np.zeros((16, 16), dtype=np.uint8), owner, ink, (8, 8), 2.0, "invalid_rgb"),
            (np.zeros((16, 16, 4), dtype=np.uint8), owner, ink, (8, 8), 2.0, "invalid_rgb"),
            (np.zeros((16, 16, 3), dtype=np.float32), owner, ink, (8, 8), 2.0, "invalid_rgb"),
            (np.zeros((0, 16, 3), dtype=np.uint8), owner, ink, (8, 8), 2.0, "invalid_rgb"),
            (rgb, np.ones((16, 16), dtype=np.uint8), ink, (8, 8), 2.0, "invalid_owner"),
            (rgb, np.ones((8, 8), dtype=bool), ink, (8, 8), 2.0, "invalid_owner"),
            (rgb, owner, np.zeros((16, 16), dtype=np.uint8), (8, 8), 2.0, "invalid_ink"),
            (rgb, owner, np.zeros((8, 8), dtype=bool), (8, 8), 2.0, "invalid_ink"),
            (rgb, owner, ink, None, 2.0, "invalid_point"),
            (rgb, owner, ink, (8,), 2.0, "invalid_point"),
            (rgb, owner, ink, (8.5, 8), 2.0, "invalid_point"),
            (rgb, owner, ink, (True, 8), 2.0, "invalid_point"),
            (rgb, owner, ink, (-1, 8), 2.0, "point_out_of_bounds"),
            (rgb, owner, ink, (16, 8), 2.0, "point_out_of_bounds"),
            (rgb, owner, ink, (8, 16), 2.0, "point_out_of_bounds"),
            (rgb, owner, ink, (8, 8), 0.0, "invalid_pen_width"),
            (rgb, owner, ink, (8, 8), -2.0, "invalid_pen_width"),
            (rgb, owner, ink, (8, 8), float("nan"), "invalid_pen_width"),
            (rgb, owner, ink, (8, 8), float("inf"), "invalid_pen_width"),
            (rgb, owner, ink, (8, 8), True, "invalid_pen_width"),
            (rgb, owner, ink, (8, 8), "2.0", "invalid_pen_width"),
        ]

        for c_rgb, c_owner, c_ink, c_pt, c_pw, expected_reason in bad_cases:
            with self.subTest(expected=expected_reason, pt=c_pt, pw=c_pw):
                res = inspect_glint(c_rgb, c_owner, c_ink, c_pt, c_pw)
                _assert_contract(self, res)
                self.assertFalse(res["glint"])
                self.assertEqual(res["confidence"], 0.0)
                self.assertEqual(res["reason"], expected_reason)


if __name__ == "__main__":
    unittest.main()
