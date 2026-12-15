import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.ink_branches import branches
from character_kit.junction_fit import fit_junction


def _canvas(size=128):
    return np.zeros((size, size), dtype=np.uint8)


def _seg(img, p0, p1, thickness):
    a = (round(p0[0]), round(p0[1]))
    b = (round(p1[0]), round(p1[1]))
    cv2.line(img, a, b, 1, thickness=thickness, lineType=cv2.LINE_8)


def _ray(img, origin, angle_deg, length, thickness, start=0.0):
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    _seg(
        img,
        (origin[0] + start * c, origin[1] + start * s),
        (origin[0] + length * c, origin[1] + length * s),
        thickness,
    )


def _arm_by_angle(arms, angle_deg):
    u = np.array([math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))])
    scores = [float((a[-1, :2] / np.linalg.norm(a[-1, :2])) @ u) for a in arms]
    return int(np.argmax(scores))


class InkBranchesTest(unittest.TestCase):
    def assertValidArms(self, arms, pw, min_far_pw=7.5):
        self.assertEqual(len(arms), 3)
        for arm in arms:
            self.assertEqual(arm.ndim, 2)
            self.assertEqual(arm.shape[1], 3)
            self.assertGreaterEqual(len(arm), 6)
            self.assertTrue(np.isfinite(arm).all())
            r = np.hypot(arm[:, 0], arm[:, 1])
            self.assertTrue(np.all(np.diff(r) > 0), "arm samples must be ordered near to far")
            self.assertGreaterEqual(float(r[0]), 1.2 * pw)
            self.assertLessEqual(float(r[0]), 2.2 * pw)
            self.assertGreaterEqual(float(r[-1]), min_far_pw * pw)
            self.assertLessEqual(float(r[-1]), 10.5 * pw)
            self.assertTrue(np.all(arm[:, 2] >= 1.0))

    def test_straight_t_junction_and_fit_integration(self):
        pw = 3.0
        img = _canvas(128)
        # A thickness argument of 3 can yield five occupied raster rows.
        # Construct a measured three-pixel line with no rounded end caps.
        img[63:66, 20:109] = 1
        img[64:109, 63:66] = 1
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        pos, arms = found[0]
        self.assertLessEqual(math.hypot(pos[0] - 64.0, pos[1] - 64.0), pw)
        self.assertValidArms(arms, pw, min_far_pw=9.0)
        for arm in arms:
            self.assertGreater(float(np.median(arm[:, 2])), 0.6 * pw)
            self.assertLess(float(np.median(arm[:, 2])), 1.5 * pw)
        stem = _arm_by_angle(arms, 90.0)
        fit = fit_junction(arms, pw)
        self.assertEqual(fit["through"], sorted(i for i in range(3) if i != stem))
        self.assertEqual(fit["stem"], stem)
        self.assertEqual(fit["reason"], "continuous pair")
        self.assertGreater(fit["confidence"], 0.6)

    def test_rotated_t_junction_suppresses_staircase_jitter(self):
        pw = 3.0
        for base_deg in (23.0, 57.0):
            with self.subTest(base_deg=base_deg):
                img = _canvas(128)
                origin = (64.0, 64.0)
                _ray(img, origin, base_deg, 42.0, 3)
                _ray(img, origin, base_deg + 180.0, 42.0, 3)
                _ray(img, origin, base_deg + 90.0, 42.0, 3)
                found = branches(img > 0, pw)
                self.assertEqual(len(found), 1)
                pos, arms = found[0]
                self.assertLessEqual(math.hypot(pos[0] - 64.0, pos[1] - 64.0), 1.5 * pw)
                self.assertValidArms(arms, pw, min_far_pw=8.5)
                for arm in arms:
                    xy = arm[:, :2]
                    d = xy - xy.mean(axis=0)
                    eigvals = np.linalg.eigh(d.T @ d)[0]
                    transverse_rms = math.sqrt(max(float(eigvals[0]) / len(xy), 0.0))
                    self.assertLess(transverse_rms, 0.2 * pw)
                stem = _arm_by_angle(arms, base_deg + 90.0)
                fit = fit_junction(arms, pw)
                self.assertEqual(fit["stem"], stem)
                self.assertEqual(fit["reason"], "continuous pair")
                self.assertGreater(fit["confidence"], 0.5)

    def test_curved_through_with_oblique_stem(self):
        pw = 3.0
        img = _canvas(140)
        thetas = np.linspace(math.radians(-35.0), math.radians(35.0), 80)
        pts = np.column_stack([70.0 + 90.0 * np.sin(thetas), 145.0 - 90.0 * np.cos(thetas)])
        cv2.polylines(img, [np.round(pts).astype(np.int32)], False, 1, thickness=3, lineType=cv2.LINE_8)
        _ray(img, (70.0, 55.0), -60.0, 45.0, 3)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        pos, arms = found[0]
        self.assertLessEqual(math.hypot(pos[0] - 70.0, pos[1] - 55.0), 2.0 * pw)
        self.assertValidArms(arms, pw, min_far_pw=8.0)
        stem = _arm_by_angle(arms, -60.0)
        fit = fit_junction(arms, pw)
        self.assertEqual(fit["stem"], stem)
        self.assertEqual(fit["reason"], "continuous pair")

    def test_symmetric_y_extracted_and_fit_abstains(self):
        pw = 3.0
        img = _canvas(128)
        for angle in (90.0, 210.0, 330.0):
            _ray(img, (64.0, 64.0), angle, 42.0, 3)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        _, arms = found[0]
        self.assertValidArms(arms, pw, min_far_pw=8.5)
        fit = fit_junction(arms, pw)
        self.assertIsNone(fit["through"])
        self.assertEqual(fit["reason"], "symmetric Y")

    def test_tapering_stem_preserves_width_profile(self):
        pw = 5.0
        img = _canvas(140)
        _seg(img, (10, 50), (130, 50), 5)
        _seg(img, (70, 50), (70, 68), 1)
        _seg(img, (70, 68), (70, 76), 3)
        _seg(img, (70, 76), (70, 125), 5)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        _, arms = found[0]
        self.assertValidArms(arms, pw, min_far_pw=8.5)
        stem = _arm_by_angle(arms, 90.0)
        self.assertLess(float(np.median(arms[stem][:3, 2])), 0.55 * float(np.median(arms[stem][:, 2])))
        fit = fit_junction(arms, pw)
        self.assertIsNone(fit["through"])
        self.assertEqual(fit["reason"], "stem tapers")

    def test_rejects_x_junctions(self):
        pw = 3.0
        for cross_deg in (90.0, 45.0, 35.0):
            with self.subTest(cross_deg=cross_deg):
                img = _canvas(128)
                origin = (64.0, 64.0)
                for angle in (0.0, 180.0, cross_deg, cross_deg + 180.0):
                    _ray(img, origin, angle, 45.0, 3)
                self.assertEqual(branches(img > 0, pw), [])

    def test_rejects_parallel_lines(self):
        pw = 3.0
        for gap in (20, 6):
            with self.subTest(gap=gap):
                img = _canvas(128)
                _seg(img, (16, 64 - gap // 2), (112, 64 - gap // 2), 3)
                _seg(img, (16, 64 + gap // 2), (112, 64 + gap // 2), 3)
                self.assertEqual(branches(img > 0, pw), [])

    def test_rejects_short_spurs(self):
        pw = 3.0
        for spur_len in (4.0, 7.0):
            with self.subTest(spur_len=spur_len):
                img = _canvas(128)
                _seg(img, (20, 64), (108, 64), 3)
                _ray(img, (64.0, 64.0), 90.0, spur_len, 3)
                self.assertEqual(branches(img > 0, pw), [])

    def test_does_not_bridge_broken_lines(self):
        pw = 3.0
        img = _canvas(128)
        _seg(img, (20, 64), (108, 64), 3)
        _seg(img, (64, 69), (64, 110), 3)
        # Rounded caps can touch even though the centre lines are apart.
        # Guarantee a one-pixel break and verify the input topology.
        img[67, :] = 0
        self.assertEqual(cv2.connectedComponents(img, connectivity=8)[0] - 1, 2)
        self.assertEqual(branches(img > 0, pw), [])

        img_short = _canvas(128)
        _seg(img_short, (20, 40), (108, 40), 3)
        _seg(img_short, (64, 40), (64, 46), 3)
        _seg(img_short, (64, 54), (64, 100), 3)
        self.assertEqual(branches(img_short > 0, pw), [])

        img_mid = _canvas(128)
        _seg(img_mid, (20, 40), (108, 40), 3)
        _seg(img_mid, (64, 40), (64, 58), 3)
        _seg(img_mid, (64, 66), (64, 100), 3)
        found = branches(img_mid > 0, pw)
        self.assertEqual(len(found), 1)
        pos, arms = found[0]
        stem = _arm_by_angle(arms, 90.0)
        self.assertLess(float(pos[1] + arms[stem][-1, 1]), 61.0)

    def test_ignores_tiny_corner_burr_on_real_t(self):
        pw = 3.0
        img = _canvas(128)
        _seg(img, (20, 64), (108, 64), 3)
        _seg(img, (64, 64), (64, 108), 3)
        _seg(img, (64, 64), (64, 61), 1)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        _, arms = found[0]
        stem = _arm_by_angle(arms, 90.0)
        self.assertEqual(fit_junction(arms, pw)["stem"], stem)

    def test_multiple_junctions_in_one_patch(self):
        pw = 3.0
        img = _canvas(140)
        _seg(img, (50, 20), (50, 120), 3)
        _seg(img, (80, 20), (80, 120), 3)
        _seg(img, (50, 70), (80, 70), 3)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 2)
        found.sort(key=lambda item: item[0][0])
        (lx, _), l_arms = found[0]
        (rx, _), r_arms = found[1]
        self.assertLessEqual(abs(lx - 50.0), pw)
        self.assertLessEqual(abs(rx - 80.0), pw)
        l_stem = _arm_by_angle(l_arms, 0.0)
        r_stem = _arm_by_angle(r_arms, 180.0)
        self.assertLess(float(lx + l_arms[l_stem][-1, 0]), rx - pw)
        self.assertGreater(float(rx + r_arms[r_stem][-1, 0]), lx + pw)
        self.assertEqual(fit_junction(l_arms, pw)["stem"], l_stem)
        self.assertEqual(fit_junction(r_arms, pw)["stem"], r_stem)

    def test_closed_loop_with_stem(self):
        pw = 3.0
        img = _canvas(140)
        cv2.circle(img, (55, 70), 30, 1, thickness=3, lineType=cv2.LINE_8)
        _seg(img, (85, 70), (125, 70), 3)
        found = branches(img > 0, pw)
        self.assertEqual(len(found), 1)
        _, arms = found[0]
        self.assertValidArms(arms, pw, min_far_pw=8.0)
        stem = _arm_by_angle(arms, 0.0)
        self.assertEqual(fit_junction(arms, pw)["stem"], stem)

        small = _canvas(128)
        cv2.circle(small, (50, 64), 9, 1, thickness=3, lineType=cv2.LINE_8)
        _seg(small, (59, 64), (100, 64), 3)
        small_found = branches(small > 0, pw)
        self.assertEqual(len(small_found), 1)
        _, s_arms = small_found[0]
        self.assertEqual(len(s_arms), 3)
        for arm in s_arms:
            self.assertGreaterEqual(len(arm), 6)

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(branches(np.zeros((40, 40), dtype=bool), 2.0), [])
        self.assertEqual(branches(np.ones((40, 40), dtype=bool), 2.0), [])
        bad_cases = [
            (np.zeros(20, dtype=bool), 2.0),
            (np.zeros((10, 10, 3), dtype=bool), 2.0),
            (np.zeros((20, 20), dtype=bool), 0.0),
            (np.zeros((20, 20), dtype=bool), -1.5),
            (np.zeros((20, 20), dtype=bool), float("nan")),
            (np.zeros((20, 20), dtype=bool), float("inf")),
            (np.zeros((20, 20), dtype=bool), True),
        ]
        for ink, pw in bad_cases:
            with self.subTest(shape=ink.shape, pw=pw), self.assertRaises(ValueError):
                branches(ink, pw)


if __name__ == "__main__":
    unittest.main()
