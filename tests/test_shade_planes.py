"""Synthetic unit tests for same-material light/shadow plane inference."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.shade_planes import analyse

DARK_SKIN = np.array([56.0, 17.0, 20.0], dtype=np.float32)
LIGHT_SKIN = np.array([78.0, 11.0, 16.0], dtype=np.float32)
EXPECTED_KEYS = {"supported", "score", "dark_lab", "light_lab", "darkness", "normal", "width", "reason"}


def _plane_scene(size: int = 128, angle_deg: float = 0.0, tau: float = 0.0, dark=DARK_SKIN, light=LIGHT_SKIN):
    """Build a dark->light plane rotated by angle_deg; tau=0 gives a hard cel step."""
    rad = math.radians(angle_deg)
    nx, ny = math.cos(rad), math.sin(rad)
    c = size / 2.0
    yy, xx = np.indices((size, size), dtype=np.float32)
    s = nx * (xx - c) + ny * (yy - c)
    if tau <= 0.0:
        t = (s >= 0.0).astype(np.float32)
    else:
        t = (1.0 / (1.0 + np.exp(np.clip(-s / tau, -30.0, 30.0)))).astype(np.float32)
    lab = ((1.0 - t[..., None]) * dark + t[..., None] * light).astype(np.float32)
    mask = ((xx - c) ** 2 + (yy - c) ** 2) <= 10.0**2
    valid = np.ones((size, size), dtype=bool)
    ink = np.zeros((size, size), dtype=bool)
    return lab, mask, valid, ink, t, (nx, ny)


class ShadePlanesTest(unittest.TestCase):
    def assertSchema(self, res, shape):
        self.assertEqual(set(res), EXPECTED_KEYS, res)
        self.assertIsInstance(res["supported"], bool)
        self.assertIsInstance(res["score"], float)
        self.assertGreaterEqual(res["score"], 0.0)
        self.assertLessEqual(res["score"], 1.0)
        self.assertIsInstance(res["width"], float)
        self.assertGreaterEqual(res["width"], 0.0)
        self.assertIsInstance(res["reason"], str)
        d = res["darkness"]
        self.assertIsInstance(d, np.ndarray)
        self.assertEqual(d.shape, shape)
        self.assertEqual(d.dtype, np.float32)
        self.assertTrue(np.isfinite(d).all())
        self.assertGreaterEqual(float(d.min()), 0.0)
        self.assertLessEqual(float(d.max()), 1.0)
        meta = {k: v for k, v in res.items() if k != "darkness"}
        self.assertEqual(json.loads(json.dumps(meta)), meta)
        if res["supported"]:
            self.assertEqual(len(res["dark_lab"]), 3)
            self.assertEqual(len(res["light_lab"]), 3)
            self.assertEqual(len(res["normal"]), 2)
            self.assertAlmostEqual(math.hypot(*res["normal"]), 1.0, places=4)
            self.assertGreater(res["score"], 0.5)
        else:
            self.assertEqual(res["score"], 0.0)
            self.assertIsNone(res["dark_lab"])
            self.assertIsNone(res["light_lab"])
            self.assertIsNone(res["normal"])
            self.assertEqual(res["width"], 0.0)
            self.assertEqual(float(d.max()), 0.0)

    def test_hard_edge_axis_and_rotated(self):
        for angle in (0.0, 35.0, 125.0):
            with self.subTest(angle=angle):
                lab, mask, valid, ink, t_true, (nx, ny) = _plane_scene(angle_deg=angle, tau=0.0)
                snap = (lab.copy(), mask.copy(), valid.copy(), ink.copy())
                res = analyse(lab, mask, valid, ink, 2.0)
                self.assertSchema(res, mask.shape)
                self.assertTrue(res["supported"], res)
                self.assertEqual(res["reason"], "hard_shadow_plane")
                self.assertLessEqual(res["width"], 3.5)
                self.assertGreater(res["normal"][0] * nx + res["normal"][1] * ny, 0.98)
                self.assertLess(float(np.sqrt(np.sum((np.array(res["dark_lab"]) - DARK_SKIN) ** 2))), 1.5)
                self.assertLess(float(np.sqrt(np.sum((np.array(res["light_lab"]) - LIGHT_SKIN) ** 2))), 1.5)
                self.assertGreater(float(np.median(res["darkness"][t_true < 0.1])), 0.9)
                self.assertLess(float(np.median(res["darkness"][t_true > 0.9])), 0.1)
                np.testing.assert_array_equal(lab, snap[0])
                np.testing.assert_array_equal(mask, snap[1])
                np.testing.assert_array_equal(valid, snap[2])
                np.testing.assert_array_equal(ink, snap[3])

    def test_soft_edge_width_and_darkness_profile(self):
        lab, mask, valid, ink, t_true, (nx, ny) = _plane_scene(angle_deg=22.0, tau=4.5)
        res = analyse(lab, mask, valid, ink, 2.0)
        self.assertSchema(res, mask.shape)
        self.assertTrue(res["supported"], res)
        self.assertEqual(res["reason"], "soft_shadow_plane")
        self.assertGreater(res["width"], 10.0)
        self.assertGreater(res["normal"][0] * nx + res["normal"][1] * ny, 0.97)
        mae_in_mask = float(np.mean(np.abs(res["darkness"][mask] - (1.0 - t_true[mask]))))
        self.assertLess(mae_in_mask, 0.10)

    def test_mask_interior_colour_invariance(self):
        for tau in (0.0, 4.5):
            lab, mask, valid, ink, _, _ = _plane_scene(angle_deg=18.0, tau=tau)
            base = analyse(lab, mask, valid, ink, 2.0)
            self.assertTrue(base["supported"], base)
            for fill in (
                np.array([80.0, -70.0, 70.0], dtype=np.float32),
                np.array([0.0, 0.0, 0.0], dtype=np.float32),
                np.array([np.nan, np.nan, np.nan], dtype=np.float32),
            ):
                mutated = lab.copy()
                mutated[mask] = fill
                got = analyse(mutated, mask, valid, ink, 2.0)
                for key in ("supported", "score", "dark_lab", "light_lab", "normal", "width", "reason"):
                    self.assertEqual(got[key], base[key], (tau, key))
                np.testing.assert_array_equal(got["darkness"], base["darkness"])

    def test_occlusions_and_ink_barriers_abstain(self):
        # Full ink line dividing dark and light across mask.
        lab, mask, valid, ink, _, _ = _plane_scene(angle_deg=0.0, tau=0.0)
        ink[:, 63:66] = True
        res = analyse(lab, mask, valid, ink, 2.0)
        self.assertSchema(res, mask.shape)
        self.assertFalse(res["supported"])
        self.assertEqual(res["reason"], "ink_barrier")

        # Ink line with a small corner gap still blocks the transition corridor.
        ink_gap = ink.copy()
        ink_gap[:5, :] = False
        res_gap = analyse(lab, mask, valid, ink_gap, 2.0)
        self.assertSchema(res_gap, mask.shape)
        self.assertFalse(res_gap["supported"])
        self.assertEqual(res_gap["reason"], "ink_barrier")

        # Un-inked foreign colour strip occluding the transition.
        lab_occ, mask_o, valid_o, ink_o, _, _ = _plane_scene(angle_deg=0.0, tau=0.0)
        lab_occ[:, 59:69] = np.array([50.0, -35.0, 30.0], dtype=np.float32)
        res_occ = analyse(lab_occ, mask_o, valid_o, ink_o, 2.0)
        self.assertSchema(res_occ, mask_o.shape)
        self.assertFalse(res_occ["supported"])
        self.assertEqual(res_occ["reason"], "occluded_transition")

        # Closed ink ring completely enclosing mask.
        lab_r, mask_r, valid_r, ink_r, _, _ = _plane_scene(angle_deg=0.0, tau=0.0)
        yy, xx = np.indices(mask_r.shape)
        r = np.hypot(xx - 64.0, yy - 64.0)
        ink_r[(r >= 9.5) & (r <= 12.5)] = True
        res_r = analyse(lab_r, mask_r, valid_r, ink_r, 2.0)
        self.assertSchema(res_r, mask_r.shape)
        self.assertFalse(res_r["supported"])
        self.assertEqual(res_r["reason"], "occluded_mask")

    def test_uniform_foreign_white_edge_and_radial_spot_abstain(self):
        # Uniform single-colour surface.
        lab, mask, valid, ink, _, _ = _plane_scene(dark=LIGHT_SKIN, light=LIGHT_SKIN)
        res_u = analyse(lab, mask, valid, ink, 2.0)
        self.assertSchema(res_u, mask.shape)
        self.assertFalse(res_u["supported"])
        self.assertEqual(res_u["reason"], "uniform_surface")

        # Foreign hue (dark blue next to peach skin, no ink).
        blue = np.array([45.0, -10.0, -35.0], dtype=np.float32)
        lab_f, mask_f, valid_f, ink_f, _, _ = _plane_scene(dark=blue, light=LIGHT_SKIN)
        res_f = analyse(lab_f, mask_f, valid_f, ink_f, 2.0)
        self.assertSchema(res_f, mask_f.shape)
        self.assertFalse(res_f["supported"])
        self.assertIn(res_f["reason"], ("foreign_hue", "foreign_material"))

        # Unmasked white paper background edge.
        paper = np.array([99.0, 0.0, 0.0], dtype=np.float32)
        lab_w, mask_w, valid_w, ink_w, _, _ = _plane_scene(dark=DARK_SKIN, light=paper)
        res_w = analyse(lab_w, mask_w, valid_w, ink_w, 2.0)
        self.assertSchema(res_w, mask_w.shape)
        self.assertFalse(res_w["supported"])
        self.assertEqual(res_w["reason"], "background_white_edge")

        # Bright alpha-matte halo hugging ~valid boundary.
        lab_h = np.full((128, 128, 3), DARK_SKIN, dtype=np.float32)
        lab_h[:, 74:78] = np.array([91.0, 2.0, 2.0], dtype=np.float32)
        valid_h = np.ones((128, 128), dtype=bool)
        valid_h[:, :52] = False
        valid_h[:, 78:] = False
        mask_h = np.zeros((128, 128), dtype=bool)
        mask_h[54:74, 56:68] = True
        res_h = analyse(lab_h, mask_h, valid_h, np.zeros_like(valid_h), 2.0)
        self.assertSchema(res_h, mask_h.shape)
        self.assertFalse(res_h["supported"])
        self.assertEqual(res_h["reason"], "background_white_edge")

        # Isolated circular dark spot surrounded 360 deg by light (no single plane normal).
        yy, xx = np.indices((128, 128))
        r = np.hypot(xx - 64.0, yy - 64.0)
        lab_s = np.where((r <= 24.0)[..., None], DARK_SKIN, LIGHT_SKIN).astype(np.float32)
        mask_s = r <= 10.0
        res_s = analyse(lab_s, mask_s, np.ones((128, 128), dtype=bool), np.zeros((128, 128), dtype=bool), 2.0)
        self.assertSchema(res_s, mask_s.shape)
        self.assertFalse(res_s["supported"])

    def test_empty_mask_and_invalid_inputs(self):
        lab, mask, valid, ink, _, _ = _plane_scene()
        self.assertFalse(analyse(lab, np.zeros_like(mask), valid, ink, 2.0)["supported"])
        for bad in (
            lambda: analyse(lab[:, :, :2], mask, valid, ink, 2.0),
            lambda: analyse(lab, mask.astype(np.uint8), valid, ink, 2.0),
            lambda: analyse(lab, mask, valid[:, :-1], ink, 2.0),
            lambda: analyse(lab, mask, valid, ink, 0.0),
            lambda: analyse(lab, mask, valid, ink, True),
        ):
            with self.assertRaises(ValueError):
                bad()


if __name__ == "__main__":
    unittest.main()
