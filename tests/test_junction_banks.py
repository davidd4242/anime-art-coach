import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.junction_banks import infer_banks

S, C, PW = 96, 48.0, 3.0
FIT = {"through": [0, 1], "stem": 2, "confidence": 0.9, "reason": "continuous pair"}


def _scene(angle=0.0, front=5, left=7, right=9, far_right=None, extra_line=False):
    """Canonical T: through line along x (cy = 0), stem going +y, front above (cy < 0).

    Pixels are labelled from their canonical coordinates, so any rotation is exact up to rounding.
    """
    a = math.radians(angle)
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    ys, xs = np.mgrid[0:S, 0:S]
    can = np.stack([xs - C, ys - C], axis=-1).astype(float) @ rot  # row-wise R^T (p - c)
    cx, cy = can[..., 0], can[..., 1]
    above = front if far_right is None else np.where(cx < 0, front, far_right)
    owners = np.where(cy < 0, above, np.where(cx < 0, left, right)).astype(np.uint16)
    ink = (np.abs(cy) <= 1.5) | ((np.abs(cx) <= 1.5) & (cy > 0))
    if extra_line:
        ink |= np.abs(cy + 3.5) <= 0.5
    r = np.linspace(5.0, 20.0, 12)
    zero = np.zeros_like(r)
    canon = [np.column_stack([r, zero]), np.column_stack([-r, zero]), np.column_stack([zero, r])]
    arms = [np.column_stack([p @ rot.T, np.full(len(r), PW)]) for p in canon]
    return owners, ink, arms


def _run(owners, ink, arms, parts=(7, 5), fit=FIT):
    return infer_banks(owners, ink, (C, C), arms, fit, parts, PW)


class InferBanksTest(unittest.TestCase):
    def assertFront(self, result, front):
        self.assertEqual(result["front"], front, result)
        self.assertGreater(result["confidence"], 0.0)
        self.assertLessEqual(result["confidence"], 1.0)

    def assertAbstains(self, result, reason):
        self.assertIsNone(result["front"], result)
        self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(result["reason"], reason, result)

    def test_third_object_beside_back_part(self):
        owners, ink, arms = _scene()
        snapshot = (owners.copy(), ink.copy(), [a.copy() for a in arms])
        for parts in ((7, 5), (5, 7), (5, 9)):
            with self.subTest(parts=parts):
                result = _run(owners, ink, arms, parts)
                self.assertFront(result, 5)
                self.assertEqual(result["reason"], "back part beside third object")
        np.testing.assert_array_equal(owners, snapshot[0])
        np.testing.assert_array_equal(ink, snapshot[1])
        for a, b in zip(arms, snapshot[2]):
            np.testing.assert_array_equal(a, b)

    def test_only_two_parts_back_line_ends(self):
        result = _run(*_scene(right=7))
        self.assertFront(result, 5)
        self.assertEqual(result["reason"], "back line ends at contour")

    def test_rotation_and_arm_order(self):
        for angle in (30.0, 90.0, 205.0):
            owners, ink, arms = _scene(angle=angle)
            for perm in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
                with self.subTest(angle=angle, perm=perm):
                    inv = {old: new for new, old in enumerate(perm)}
                    fit = dict(FIT, through=sorted([inv[0], inv[1]]), stem=inv[2])
                    self.assertFront(_run(owners, ink, [arms[k] for k in perm], fit=fit), 5)

    def test_abstentions(self):
        owners, ink, arms = _scene()
        same = np.full_like(owners, 5)
        cases = {
            "too few visible samples": _run(*_scene(front=0)),
            "front on both sides": _run(same, ink, arms),
            "far side split": _run(*_scene(far_right=6)),
            "far side not a contact part": _run(owners, ink, arms, parts=(7, 9)),
            "back part not seen": _run(owners, ink, arms, parts=(5, 8)),
            "no through pair": _run(
                owners,
                ink,
                arms,
                fit={"through": None, "stem": None, "confidence": 0.0, "reason": "symmetric Y"},
            ),
        }
        for reason, result in cases.items():
            with self.subTest(reason):
                self.assertAbstains(result, reason)

    def test_second_ink_line_blocks_far_side(self):
        result = _run(*_scene(extra_line=True))
        self.assertAbstains(result, "too few visible samples")
        self.assertEqual(result["far_votes"], 0)

    def test_conflicting_far_side(self):
        owners, ink, arms = _scene()
        striped = owners.copy()
        ys, xs = np.nonzero(striped == 5)
        striped[ys, xs] = np.where((xs // 3) % 2 == 0, 5, 6).astype(np.uint16)
        self.assertAbstains(_run(striped, ink, arms), "conflicting samples")

    def test_stem_along_through_line(self):
        owners, ink, arms = _scene()
        arms = [arms[0], arms[1], arms[0].copy()]
        self.assertAbstains(_run(owners, ink, arms), "stem along through line")

    def test_invalid_inputs_raise(self):
        owners, ink, arms = _scene()
        bad = {
            "dtype": lambda: _run(owners.astype(np.int32), ink, arms),
            "ink shape": lambda: _run(owners, ink[:, :-1], arms),
            "parts dup": lambda: _run(owners, ink, arms, parts=(5, 5)),
            "parts zero": lambda: _run(owners, ink, arms, parts=(0, 5)),
            "fit stem": lambda: _run(owners, ink, arms, fit=dict(FIT, stem=1)),
            "arm cols": lambda: _run(owners, ink, [arms[0][:, :2], arms[1], arms[2]]),
            "pen": lambda: infer_banks(owners, ink, (C, C), arms, FIT, (7, 5), 0.0),
        }
        for name, call in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
