"""Interface checks for spill_batch.combine with synthetic RGBA only."""

import itertools
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.spill_batch import combine

X, Y, Z = (200, 10, 10), (10, 200, 10), (10, 10, 200)


def base(h=12, w=16):
    y, x = np.indices((h, w))
    src = np.zeros((h, w, 4), np.uint8)
    src[..., 0], src[..., 1], src[..., 2], src[..., 3] = 40 + 5 * x, 60 + 7 * y, 90, 255
    return src


def edit(src, key, box, colour, where=None, allow=None):
    l, t, r, b = box
    paint = src[t:b, l:r].copy()
    region = np.ones((b - t, r - l), bool) if where is None else where
    paint[region, :3] = colour
    return key, box, paint, np.ones_like(region) if allow is None else allow


def brief(report):
    return report["accepted"], report["conflicts"], report["changed"]


class SpillBatchTest(unittest.TestCase):
    def test_empty_and_single(self):
        src = base()
        result, report = combine(src, [])
        np.testing.assert_array_equal(result, src)
        self.assertEqual(brief(report), ([], [], 0))
        result, report = combine(src, [edit(src, "a", (2, 3, 6, 7), X)])
        self.assertEqual(brief(report), (["a"], [], 16))
        self.assertIsInstance(report["changed"], int)
        expected = src.copy()
        expected[3:7, 2:6, :3] = X
        np.testing.assert_array_equal(result, expected)

    def test_overlaps_chain_and_order(self):
        src = base()
        edits = [
            edit(src, "a", (0, 0, 4, 4), X),
            edit(src, "b", (2, 2, 6, 6), X),  # identical where it meets "a": shared
            edit(src, "c", (10, 0, 14, 4), X),
            edit(src, "d", (12, 2, 16, 6), Y),  # differs from "c"
            edit(src, "e", (14, 4, 16, 8), Z),  # differs from "d": the chain fails as a whole
        ]
        expected = src.copy()
        expected[0:4, 0:4, :3] = expected[2:6, 2:6, :3] = X
        for order in itertools.permutations(edits):
            result, report = combine(src, list(order))
            np.testing.assert_array_equal(result, expected)
            self.assertEqual(brief(report), (["a", "b"], ["c", "d", "e"], 28))

    def test_only_actual_changes_can_collide(self):
        src = base()
        left, right = np.zeros((4, 6), bool), np.zeros((4, 5), bool)
        left[:, :3], right[:, 1:] = True, True
        a, b = edit(src, "a", (0, 0, 6, 4), X, left), edit(src, "b", (3, 0, 8, 4), Y, right)
        result, report = combine(src, [a, b])  # boxes overlap, real changes do not
        self.assertEqual(brief(report), (["a", "b"], [], 28))
        np.testing.assert_array_equal(result[0, 2:6, :3], [X, src[0, 3, :3], Y, Y])

    def test_locked_pixels_may_be_allowed_but_not_changed(self):
        src = base()
        locked = np.zeros(src.shape[:2], bool)
        locked[5, 5] = True
        where = np.ones((4, 4), bool)
        where[1, 1] = False
        _, report = combine(src, [edit(src, "a", (4, 4, 8, 8), X, where)], locked=locked)
        self.assertEqual(brief(report), (["a"], [], 15))
        with self.assertRaises(ValueError):
            combine(src, [edit(src, "a", (4, 4, 8, 8), X)], locked=locked)

    def test_invalid_batches_are_refused(self):
        src, frozen = base(), base()
        good = edit(src, "a", (0, 0, 4, 4), X)
        narrow = ~np.eye(4, dtype=bool)  # forbids pixels that the paint changes
        alpha = edit(src, "a", (0, 0, 4, 4), X)
        alpha[2][..., 3] = 200
        block, full = np.zeros((4, 4, 4), np.uint8), np.ones((4, 4), bool)
        bad = [
            [("a", (14, 0, 18, 4), block, full)],  # past the right edge
            [("a", (-1, 0, 3, 4), block, full)],
            [edit(src, "a", (0, 0, 4, 4), X, allow=narrow)],
            [alpha],
            [good, edit(src, "a", (8, 8, 12, 12), Y)],
            [("a", (0, 0, 4, 4), good[2][:3], good[3])],
        ]
        for edits in bad:
            with self.subTest(n=len(edits)), self.assertRaises(ValueError):
                combine(src, edits)
        kept = good[2].copy()
        result, _ = combine(src, [good])
        np.testing.assert_array_equal(src, frozen)
        np.testing.assert_array_equal(good[2], kept)
        self.assertFalse(np.shares_memory(result, src))


if __name__ == "__main__":
    unittest.main()
