"""Synthetic unit tests for multi-scale cross-style occlusion cues."""

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.occlusion_cues import measure

LAB_A = np.array([80.0, 12.0, 18.0], dtype=np.float32)
LAB_B = np.array([45.0, -6.0, -34.0], dtype=np.float32)
LAB_C = np.array([72.0, 26.0, 42.0], dtype=np.float32)
LAB_FLAT = np.array([62.0, 0.0, 0.0], dtype=np.float32)
EXPECTED_KEYS = {"front", "confidence", "support", "scales", "reason"}


def _rot_grid(size: int, angle_deg: float):
    c = size / 2.0
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=float)
    ys, xs = np.mgrid[0:size, 0:size]
    can = np.stack([xs - c, ys - c], axis=-1).astype(float) @ rot
    return can[..., 0], can[..., 1], rot, c


def _rot_banks(can_banks, rot, c):
    return (c + np.asarray(can_banks, dtype=float) @ rot.T).tolist()


def _tripoint_scene(
    size: int = 140,
    pw: float = 3.0,
    angle: float = 0.0,
    front: int = 4,
    left: int = 11,
    right: int = 17,
    with_ink: bool = True,
    flat_lab: bool = False,
):
    """Canonical T: through contour along cy = 0 over front (cy < 0); stem cx = 0, cy >= 0."""
    cx, cy, rot, c = _rot_grid(size, angle)
    owners = np.where(cy < 0.0, front, np.where(cx < 0.0, left, right)).astype(np.uint16)
    lab = np.empty((size, size, 3), dtype=np.float32)
    if flat_lab:
        lab[:] = LAB_FLAT
    else:
        lab[owners == front] = LAB_A
        lab[owners == left] = LAB_B
        lab[owners == right] = LAB_C
    if with_ink:
        ink = (np.abs(cy) <= pw / 2.0) | ((np.abs(cx) <= pw / 2.0) & (cy >= 0.0))
    else:
        ink = np.zeros((size, size), dtype=bool)
    banks = _rot_banks([[-12.0, -4.0], [-12.0, 4.0]], rot, c)
    return owners, lab, ink, banks


def _internal_scene(
    size: int = 140,
    pw: float = 3.0,
    angle: float = 0.0,
    front: int = 4,
    back: int = 11,
    with_ink: bool = True,
    with_material_stem: bool = False,
    flat_lab: bool = False,
):
    """Two-owner scene: smooth (front, back) seam at cy = 0, internal stem in back (cy >= 0, cx = 0)."""
    cx, cy, rot, c = _rot_grid(size, angle)
    owners = np.where(cy < 0.0, front, back).astype(np.uint16)
    lab = np.empty((size, size, 3), dtype=np.float32)
    if flat_lab:
        lab[:] = LAB_FLAT
    else:
        lab[cy < 0.0] = LAB_A
        if with_material_stem:
            lab[(cy >= 0.0) & (cx < 0.0)] = LAB_B
            lab[(cy >= 0.0) & (cx >= 0.0)] = LAB_C
        else:
            lab[cy >= 0.0] = LAB_B
    if with_ink:
        ink = (np.abs(cy) <= pw / 2.0) | ((np.abs(cx) <= pw / 2.0) & (cy >= 0.0))
    else:
        ink = np.zeros((size, size), dtype=bool)
    banks = _rot_banks([[-12.0, -4.0], [-12.0, 4.0]], rot, c)
    return owners, lab, ink, banks


class OcclusionCuesTest(unittest.TestCase):
    def assertSchema(self, result):
        self.assertEqual(set(result.keys()), EXPECTED_KEYS, result)
        self.assertTrue(result["front"] is None or type(result["front"]) is int, result)
        self.assertIsInstance(result["confidence"], float, result)
        self.assertGreaterEqual(result["confidence"], 0.0, result)
        self.assertLessEqual(result["confidence"], 1.0, result)
        self.assertIs(type(result["support"]), int, result)
        self.assertGreaterEqual(result["support"], 0, result)
        self.assertIs(type(result["scales"]), int, result)
        self.assertGreaterEqual(result["scales"], 0, result)
        self.assertIsInstance(result["reason"], str, result)
        self.assertTrue(result["reason"], result)
        self.assertEqual(json.loads(json.dumps(result)), result)

    def assertFront(self, result, expected_front):
        self.assertSchema(result)
        self.assertEqual(result["front"], expected_front, result)
        self.assertGreater(result["confidence"], 0.0, result)
        self.assertGreater(result["support"], 0, result)
        self.assertGreaterEqual(result["scales"], 2, result)

    def assertAbstain(self, result, expected_reasons=None):
        self.assertSchema(result)
        self.assertIsNone(result["front"], result)
        self.assertEqual(result["confidence"], 0.0, result)
        self.assertEqual(result["support"], 0, result)
        self.assertEqual(result["scales"], 0, result)
        if expected_reasons is not None:
            self.assertIn(result["reason"], expected_reasons, result)

    def test_inked_tripoint_rotations_and_swap_invariance(self):
        pw = 3.0
        for angle in (0.0, 33.0, 90.0, 145.0, 220.0, 270.0):
            with self.subTest(angle=angle):
                owners, lab, ink, banks = _tripoint_scene(angle=angle, pw=pw, with_ink=True, flat_lab=True)
                snap = (owners.copy(), lab.copy(), ink.copy())
                res = measure(owners, lab, ink, [4, 11], banks, pw)
                self.assertFront(res, 4)
                swapped = measure(owners, lab, ink, [11, 4], [banks[1], banks[0]], pw)
                self.assertEqual(res, swapped)
                np.testing.assert_array_equal(owners, snap[0])
                np.testing.assert_array_equal(lab, snap[1])
                np.testing.assert_array_equal(ink, snap[2])

    def test_rot90_non_contiguous_views(self):
        pw = 4.0
        owners, lab, ink, _ = _tripoint_scene(size=144, pw=pw, angle=0.0, with_ink=True, flat_lab=False)
        centre = [[72.0, 72.0], [72.0, 72.0]]
        for turn in range(4):
            with self.subTest(turn=turn):
                res = measure(
                    np.rot90(owners, turn), np.rot90(lab, turn), np.rot90(ink, turn), [4, 11], centre, pw
                )
                self.assertFront(res, 4)

    def test_internal_ink_crease_rotations_and_swap(self):
        pw = 3.0
        for angle in (0.0, 37.0, 90.0, 215.0):
            with self.subTest(angle=angle):
                owners, lab, ink, banks = _internal_scene(angle=angle, pw=pw, with_ink=True, flat_lab=True)
                res = measure(owners, lab, ink, [4, 11], banks, pw)
                self.assertFront(res, 4)
                self.assertEqual(res, measure(owners, lab, ink, [11, 4], banks, pw))

    def test_curved_through_contour_with_oblique_stem(self):
        size, pw = 160, 3.0
        ys, xs = np.mgrid[0:size, 0:size]
        dist = np.hypot(xs - 80.0, ys - 155.0)
        ang = math.radians(-60.0)
        u = (xs - 80.0) * math.cos(ang) + (ys - 65.0) * math.sin(ang)
        v = -(xs - 80.0) * math.sin(ang) + (ys - 65.0) * math.cos(ang)
        owners = np.where(dist < 90.0, 4, np.where(v < 0.0, 11, 17)).astype(np.uint16)
        lab = np.empty((size, size, 3), dtype=np.float32)
        lab[owners == 4] = LAB_A
        lab[owners == 11] = LAB_B
        lab[owners == 17] = LAB_C
        ink = (np.abs(dist - 90.0) <= pw / 2.0) | ((np.abs(v) <= pw / 2.0) & (dist >= 89.5) & (u >= 0.0))
        banks = [[68.0, 62.0], [68.0, 70.0]]
        res = measure(owners, lab, ink, [4, 11], banks, pw)
        self.assertFront(res, 4)
        self.assertEqual(res, measure(owners, lab, ink, [11, 4], banks, pw))

    def test_lineless_material_termination_tripoint_and_internal(self):
        pw = 3.0
        for angle in (0.0, 35.0, 90.0):
            with self.subTest(kind="tripoint", angle=angle):
                owners, lab, ink, banks = _tripoint_scene(angle=angle, pw=pw, with_ink=False, flat_lab=False)
                res = measure(owners, lab, ink, [4, 11], banks, pw)
                self.assertFront(res, 4)
                self.assertEqual(res["reason"], "material_t_termination")
                self.assertEqual(res, measure(owners, lab, ink, [11, 4], banks, pw))

            with self.subTest(kind="internal_material", angle=angle):
                owners, lab, ink, banks = _internal_scene(
                    angle=angle, pw=pw, with_ink=False, with_material_stem=True, flat_lab=False
                )
                res = measure(owners, lab, ink, [4, 11], banks, pw)
                self.assertFront(res, 4)
                self.assertEqual(res["reason"], "material_t_termination")
                self.assertEqual(res, measure(owners, lab, ink, [11, 4], banks, pw))

    def test_no_ink_degradation_abstains_without_material_edge(self):
        pw = 3.0
        owners, lab, ink, banks = _tripoint_scene(pw=pw, with_ink=False, flat_lab=True)
        self.assertAbstain(measure(owners, lab, ink, [4, 11], banks, pw))

        # Smooth shading ramp without a localized material edge must also abstain.
        size = 140
        ys, xs = np.mgrid[0:size, 0:size]
        owners2 = np.where(ys < 70, 4, 11).astype(np.uint16)
        lab2 = np.empty((size, size, 3), dtype=np.float32)
        lab2[ys < 70] = LAB_A
        lab2[ys >= 70, 0] = 35.0 + 40.0 * (xs[ys >= 70] / float(size - 1))
        lab2[ys >= 70, 1] = -4.0
        lab2[ys >= 70, 2] = -20.0
        ink2 = np.zeros((size, size), dtype=bool)
        self.assertAbstain(measure(owners2, lab2, ink2, [4, 11], [[60.0, 66.0], [60.0, 74.0]], pw))

    def test_plain_straight_and_smooth_curved_boundaries_abstain(self):
        size, pw = 140, 3.0
        ys, xs = np.mgrid[0:size, 0:size]
        # Straight two-way boundary (both inked and lineless).
        owners = np.where(ys < 70, 4, 11).astype(np.uint16)
        lab = np.where((ys < 70)[..., None], LAB_A, LAB_B).astype(np.float32)
        ink_line = np.abs(ys - 69.5) <= pw / 2.0
        banks = [[65.0, 66.0], [65.0, 74.0]]
        self.assertAbstain(measure(owners, lab, ink_line, [4, 11], banks, pw))
        self.assertAbstain(measure(owners, lab, np.zeros_like(ink_line), [4, 11], banks, pw))

        # Smoothly curved two-way boundary (no terminating line).
        dist = np.hypot(xs - 70.0, ys - 135.0)
        owners_c = np.where(dist < 65.0, 4, 11).astype(np.uint16)
        lab_c = np.where((dist < 65.0)[..., None], LAB_A, LAB_B).astype(np.float32)
        ink_c = np.abs(dist - 65.0) <= pw / 2.0
        self.assertAbstain(measure(owners_c, lab_c, ink_c, [4, 11], [[70.0, 66.0], [70.0, 74.0]], pw))

    def test_x_crossings_abstain(self):
        pw = 3.0
        # Inked X-crossing across two owners.
        owners, lab, ink, banks = _internal_scene(pw=pw, with_ink=True, flat_lab=False)
        cx, cy, _, _ = _rot_grid(140, 0.0)
        ink_x = ink | (np.abs(cx) <= pw / 2.0)
        self.assertAbstain(measure(owners, lab, ink_x, [4, 11], banks, pw), {"x_crossing"})

        # Lineless material stripe crossing straight across both owners.
        owners_m, lab_m, ink_m, banks_m = _internal_scene(
            pw=pw, with_ink=False, with_material_stem=True, flat_lab=False
        )
        lab_m[(cy < 0.0) & (cx >= 0.0)] = np.array([55.0, -25.0, 35.0], dtype=np.float32)
        self.assertAbstain(measure(owners_m, lab_m, ink_m, [4, 11], banks_m, pw), {"x_crossing"})

        # 4-owner checkerboard X-crossing.
        owners_4 = np.where(
            cy < 0.0,
            np.where(cx < 0.0, 4, 17),
            np.where(cx < 0.0, 11, 23),
        ).astype(np.uint16)
        self.assertAbstain(measure(owners_4, lab, ink_x, [4, 11], banks, pw), {"x_crossing"})

    def test_broken_terminations_abstain(self):
        pw = 3.0
        # Inked stem with a 2-pixel gap before the contour.
        owners, lab, ink, banks = _internal_scene(pw=pw, with_ink=True, flat_lab=True)
        ink[72:74, :] = False
        self.assertAbstain(measure(owners, lab, ink, [4, 11], banks, pw), {"broken_termination"})

        # Lineless material stripe that stops before reaching the (4, 11) seam.
        owners_m, lab_m, ink_m, banks_m = _internal_scene(
            pw=pw, with_ink=False, with_material_stem=True, flat_lab=False
        )
        lab_m[70:74, :] = LAB_B
        self.assertAbstain(measure(owners_m, lab_m, ink_m, [4, 11], banks_m, pw), {"broken_termination"})

    def test_third_object_gap_and_third_object_in_front(self):
        size, pw = 140, 3.0
        ys, _ = np.mgrid[0:size, 0:size]
        # Third object (9) separates 4 and 11.
        owners = np.where(ys < 66, 4, np.where(ys < 74, 9, 11)).astype(np.uint16)
        lab = np.empty((size, size, 3), dtype=np.float32)
        lab[owners == 4] = LAB_A
        lab[owners == 9] = LAB_C
        lab[owners == 11] = LAB_B
        ink = (np.abs(ys - 65.5) <= pw / 2.0) | (np.abs(ys - 73.5) <= pw / 2.0)
        self.assertAbstain(
            measure(owners, lab, ink, [4, 11], [[70.0, 62.0], [70.0, 78.0]], pw),
            {"third_object_gap"},
        )

        # Third object (4) is in front of the queried pair [11, 17].
        owners_t, lab_t, ink_t, _ = _tripoint_scene(pw=pw, with_ink=True)
        self.assertAbstain(
            measure(owners_t, lab_t, ink_t, [11, 17], [[66.0, 82.0], [74.0, 82.0]], pw),
            {"third_object_front"},
        )

        # Paper background (0) on the far/front side of the through contour must abstain.
        owners_bg = owners_t.copy()
        owners_bg[owners_bg == 4] = 0
        self.assertAbstain(measure(owners_bg, lab_t, ink_t, [11, 17], [[66.0, 82.0], [74.0, 82.0]], pw))

    def test_tapered_stroke_symmetric_y_single_scale_and_competing_ts_abstain(self):
        # 1. Naturally tapered ink stem narrows from 5px to 1px toward contour.
        size, pw = 150, 5.0
        ys, _ = np.mgrid[0:size, 0:size]
        owners = np.where(ys < 55, 4, 11).astype(np.uint16)
        lab = np.full((size, size, 3), LAB_FLAT, dtype=np.float32)
        ink = np.zeros((size, size), dtype=bool)
        ink[53:58, 10:140] = True
        ink[55:73, 75:76] = True
        ink[73:81, 74:77] = True
        ink[81:140, 73:78] = True
        self.assertAbstain(
            measure(owners, lab, ink, [4, 11], [[60.0, 51.0], [60.0, 59.0]], pw),
            {"tapered_stroke"},
        )

        # 2. Symmetric 120-degree Y junction.
        cx, cy, _, c = _rot_grid(140, 0.0)
        ang = np.degrees(np.arctan2(cy, cx)) % 360.0
        owners_y = np.where(ang < 120.0, 4, np.where(ang < 240.0, 11, 17)).astype(np.uint16)
        lab_y = np.empty((140, 140, 3), dtype=np.float32)
        lab_y[owners_y == 4] = LAB_A
        lab_y[owners_y == 11] = LAB_B
        lab_y[owners_y == 17] = LAB_C
        ink_y = np.zeros((140, 140), dtype=bool)
        for deg in (0.0, 120.0, 240.0):
            r_ang = math.radians(deg)
            proj = cx * math.cos(r_ang) + cy * math.sin(r_ang)
            perp = np.abs(-cx * math.sin(r_ang) + cy * math.cos(r_ang))
            ink_y |= (proj >= 0.0) & (perp <= 1.5)
        self.assertAbstain(
            measure(owners_y, lab_y, ink_y, [4, 11], [[c - 10.0, c + 10.0], [c - 4.0, c + 14.0]], 3.0)
        )

        # 3. Short single-scale stub fails multi-scale agreement.
        owners_s, lab_s, ink_s, banks_s = _internal_scene(pw=3.0, with_ink=True, flat_lab=True)
        ink_s[85:, :] = False
        self.assertAbstain(measure(owners_s, lab_s, ink_s, [4, 11], banks_s, 3.0))

        # 4. Competing opposite T-junctions along the same local contact.
        size_c, pw_c = 160, 3.0
        ys_c, _ = np.mgrid[0:size_c, 0:size_c]
        owners_c = np.where(ys_c < 80, 4, 11).astype(np.uint16)
        lab_c = np.full((size_c, size_c, 3), LAB_FLAT, dtype=np.float32)
        ink_c = np.zeros((size_c, size_c), dtype=bool)
        ink_c[79:82, 10:150] = True
        ink_c[80:145, 49:52] = True
        ink_c[15:81, 109:112] = True
        self.assertAbstain(
            measure(owners_c, lab_c, ink_c, [4, 11], [[80.0, 76.0], [80.0, 84.0]], pw_c),
            {"competing_evidence"},
        )

    def test_invalid_inputs_and_non_finite_lab(self):
        owners, lab, ink, banks = _tripoint_scene()
        bad_lab = lab.copy()
        bad_lab[10, 10, 0] = np.nan
        self.assertAbstain(measure(owners, bad_lab, ink, [4, 11], banks, 3.0), {"non_finite_lab"})

        invalid = {
            "owners_dtype": lambda: measure(owners.astype(np.int32), lab, ink, [4, 11], banks, 3.0),
            "lab_shape": lambda: measure(owners, lab[:, :, :2], ink, [4, 11], banks, 3.0),
            "lab_dtype": lambda: measure(owners, lab.astype(np.uint8), ink, [4, 11], banks, 3.0),
            "ink_dtype": lambda: measure(owners, lab, ink.astype(np.uint8), [4, 11], banks, 3.0),
            "ink_shape": lambda: measure(owners, lab, ink[:, :-1], [4, 11], banks, 3.0),
            "parts_dup": lambda: measure(owners, lab, ink, [4, 4], banks, 3.0),
            "parts_zero": lambda: measure(owners, lab, ink, [0, 4], banks, 3.0),
            "parts_bool": lambda: measure(owners, lab, ink, [True, 4], banks, 3.0),
            "banks_shape": lambda: measure(owners, lab, ink, [4, 11], [[10.0, 10.0]], 3.0),
            "banks_nan": lambda: measure(owners, lab, ink, [4, 11], [[np.nan, 10.0], [10.0, 10.0]], 3.0),
            "pen_zero": lambda: measure(owners, lab, ink, [4, 11], banks, 0.0),
            "pen_bool": lambda: measure(owners, lab, ink, [4, 11], banks, True),
        }
        for name, fn in invalid.items():
            with self.subTest(name), self.assertRaises(ValueError):
                fn()


if __name__ == "__main__":
    unittest.main()
