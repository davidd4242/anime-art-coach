import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from character_kit.shadow_restore import restore

DARK = np.array([60.0, 22.0, 18.0])
LIT = np.array([80.0, 15.0, 20.0])
SIZE = 64


def boundary(soft):
    x = np.arange(SIZE)
    t = np.clip((x - 26) / 8, 0, 1) if soft else (x >= 30).astype(float)
    row = DARK + t[:, None] * (LIT - DARK)
    return np.broadcast_to(row, (SIZE, SIZE, 3)).astype(np.float32).copy()


def pollute(clean, mask):
    bad = clean.copy()
    bad[mask, 1:] = (-10.0, -30.0)
    return bad


def block(y0, y1, x0, x1):
    m = np.zeros((SIZE, SIZE), bool)
    m[y0:y1, x0:x1] = True
    return m


ALL = np.ones((SIZE, SIZE), bool)
NONE = np.zeros((SIZE, SIZE), bool)


class ShadowRestoreTest(unittest.TestCase):
    def check_edge(self, soft):
        clean, mask = boundary(soft), block(20, 31, 22, 39)
        bad = pollute(clean, mask)
        keep = bad.copy()
        out = restore(bad, mask, ALL, NONE, 2.0)
        np.testing.assert_array_equal(bad, keep)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_array_equal(out[~mask], bad[~mask])
        error = np.linalg.norm(out[mask] - clean[mask], axis=1)
        self.assertLess(float(error.max()), 2.5)
        self.assertGreater(float(np.linalg.norm(bad[mask] - clean[mask], axis=1).min()), 30)

    def test_hard_edge_keeps_its_step(self):
        self.check_edge(False)

    def test_soft_edge_keeps_its_ramp(self):
        self.check_edge(True)

    def test_whole_cast_shadow_is_not_erased(self):
        clean = np.broadcast_to(LIT, (SIZE, SIZE, 3)).astype(np.float32).copy()
        mask = block(10, 50, 10, 30)
        clean[mask] = DARK
        bad = pollute(clean, mask)
        np.testing.assert_array_equal(restore(bad, mask, ALL, NONE, 2.0), bad)

    def test_noisy_context_is_no_evidence(self):
        rng = np.random.default_rng(3)
        clean = np.broadcast_to(LIT, (SIZE, SIZE, 3)).astype(np.float32).copy()
        clean[..., 1:] += rng.normal(0, 15, (SIZE, SIZE, 2)).astype(np.float32)
        mask = block(25, 35, 25, 35)
        bad = pollute(clean, mask)
        np.testing.assert_array_equal(restore(bad, mask, ALL, NONE, 2.0), bad)

    def test_ink_blocks_the_far_bank(self):
        clean = np.broadcast_to(LIT, (SIZE, SIZE, 3)).astype(np.float32).copy()
        clean[:, :30] = (80.0, -5.0, -25.0)
        ink = NONE.copy()
        ink[:, 30:32] = True
        mask = block(20, 30, 32, 40)
        out = restore(pollute(clean, mask), mask, ALL, ink, 2.0)
        self.assertLess(float(np.linalg.norm(out[mask] - clean[mask], axis=1).max()), 1.0)

    def test_contract(self):
        lab = boundary(False)
        np.testing.assert_array_equal(restore(lab, None, ALL, NONE, 1), lab)
        for args in (
            (lab.astype(np.float64), NONE, ALL, NONE, 1),
            (lab, NONE, ALL, NONE, 0),
            (lab, NONE, ALL, NONE, True),
            (lab, NONE.astype(np.uint8), ALL, NONE, 1),
        ):
            with self.assertRaises(ValueError):
                restore(*args)


if __name__ == "__main__":
    unittest.main()
