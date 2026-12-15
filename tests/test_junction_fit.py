import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.junction_fit import fit_junction

PW = 2.0  # pen width in pixels; geometry below is written in pen widths


def _arc_arm(sign, curvature, n=12, near=1.5, far=10.0, width=1.0):
    """One side of a stroke through the origin with tangent +x and constant curvature (1/pen)."""
    s = sign * np.linspace(near, far, n) * PW
    k = curvature / PW
    if abs(k) < 1e-12:
        x, y = s, np.zeros_like(s)
    else:
        x, y = np.sin(k * s) / k, (1.0 - np.cos(k * s)) / k
    return np.column_stack([x, y, np.full(n, width * PW)])


def _ray_arm(angle_deg, n=10, near=1.5, far=8.0, widths=None):
    r = np.linspace(near, far, n) * PW
    a = math.radians(angle_deg)
    w = np.full(n, PW) if widths is None else np.asarray(widths, dtype=float) * PW
    return np.column_stack([r * math.cos(a), r * math.sin(a), w])


def _t_junction(curvature=0.0, stem_angle=90.0):
    return [_arc_arm(+1, curvature), _arc_arm(-1, curvature), _ray_arm(stem_angle)]


def _transform(arms, angle_deg, shift, scale, perm):
    """Similarity transform of positions and widths; new arm i is old arm perm[i]."""
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    out = []
    for k in perm:
        arm = arms[k].copy()
        arm[:, :2] = scale * arm[:, :2] @ rot.T + shift
        arm[:, 2] *= scale
        out.append(arm)
    return out


class FitJunctionTest(unittest.TestCase):
    def assertResolved(self, result, through, stem):
        self.assertEqual(result["through"], through, result)
        self.assertEqual(result["stem"], stem, result)
        self.assertEqual(result["reason"], "continuous pair", result)

    def assertAbstains(self, result, reason):
        self.assertIsNone(result["through"], result)
        self.assertIsNone(result["stem"], result)
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(result["reason"], reason, result)

    def test_straight_t_and_json_shape(self):
        result = fit_junction(_t_junction(), PW)
        self.assertResolved(result, [0, 1], 2)
        self.assertGreater(result["confidence"], 0.5)
        self.assertLessEqual(result["confidence"], 1.0)
        self.assertEqual(set(result), {"through", "stem", "confidence", "reason"})
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_curved_through_with_oblique_stem(self):
        self.assertResolved(fit_junction(_t_junction(curvature=0.06, stem_angle=60.0), PW), [0, 1], 2)

    def test_invariant_to_similarity_and_order(self):
        arms = _t_junction(curvature=0.05, stem_angle=75.0)
        base = fit_junction(arms, PW)
        self.assertResolved(base, [0, 1], 2)
        for perm in ([2, 0, 1], [1, 2, 0], [0, 2, 1]):
            with self.subTest(perm=perm):
                moved = fit_junction(_transform(arms, 37.0, np.array([13.2, -7.9]), 2.5, perm), PW * 2.5)
                inv = {old: new for new, old in enumerate(perm)}
                self.assertEqual(moved["through"], sorted(inv[i] for i in base["through"]))
                self.assertEqual(moved["stem"], inv[base["stem"]])
                self.assertAlmostEqual(moved["confidence"], base["confidence"], delta=1e-3)

    def test_abstention_is_invariant_too(self):
        arms = [_ray_arm(a) for a in (90.0, 210.0, 330.0)]
        moved = _transform(arms, -71.0, np.array([-4.0, 9.5]), 0.4, [1, 2, 0])
        self.assertAbstains(fit_junction(moved, PW * 0.4), "symmetric Y")

    def test_noisy_samples_and_offset_origin_still_resolve(self):
        rng = np.random.default_rng(7)
        arms = [a.copy() for a in _t_junction(curvature=0.04, stem_angle=100.0)]
        for a in arms:
            a[:, :2] += np.array([0.5, -0.4]) * PW + rng.normal(0.0, 0.05 * PW, a[:, :2].shape)
            a[:, 2] *= rng.uniform(0.9, 1.1, len(a))
        self.assertResolved(fit_junction(arms, PW), [0, 1], 2)

    def test_symmetric_y_abstains(self):
        self.assertAbstains(fit_junction([_ray_arm(a) for a in (90.0, 210.0, 330.0)], PW), "symmetric Y")

    def test_near_collinear_stem_is_ambiguous(self):
        arms = [_arc_arm(+1, 0.0), _arc_arm(-1, 0.0), _ray_arm(17.0)]
        self.assertAbstains(fit_junction(arms, PW), "ambiguous continuation")

    def test_stem_tapering_into_junction_abstains(self):
        r = np.linspace(1.5, 8.0, 10)
        widths = np.minimum(1.0, 0.1 + 0.25 * (r - 1.5))
        arms = [_arc_arm(+1, 0.0), _arc_arm(-1, 0.0), _ray_arm(90.0, widths=widths)]
        self.assertAbstains(fit_junction(arms, PW), "stem tapers")

    def test_heavy_noise_abstains(self):
        rng = np.random.default_rng(3)
        arms = [a.copy() for a in _t_junction()]
        for a in arms:
            a[:, :2] += rng.normal(0.0, 0.8 * PW, a[:, :2].shape)
        self.assertAbstains(fit_junction(arms, PW), "noisy samples")

    def test_degenerate_inputs_abstain(self):
        base = _t_junction()
        bad = base[2].copy()
        bad[3, 0] = np.nan
        cases = {
            "too few points": [base[0][:3], base[1], base[2]],
            "non-finite samples": [base[0], base[1], bad],
            "degenerate arm": [base[0], base[1], np.tile(base[2][:1], (8, 1))],
            "overlapping arms": [base[0], base[1], _ray_arm(8.0)],
        }
        for reason, arms in cases.items():
            with self.subTest(reason):
                self.assertAbstains(fit_junction(arms, PW), reason)

    def test_invalid_inputs_raise(self):
        base = _t_junction()
        cases = [
            (base[:2], PW),
            ([base[0], base[1], base[2][:, :2]], PW),
            (base, 0.0),
            (base, float("nan")),
            (base, True),
        ]
        for arms, pen in cases:
            with self.subTest(pen=pen, n=len(arms)), self.assertRaises(ValueError):
                fit_junction(arms, pen)


if __name__ == "__main__":
    unittest.main()
