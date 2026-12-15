"""ink_votes end to end: real ink_branches extractor + junction_fit + junction_banks."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.junction_evidence import ink_votes

SIZE, PEN = 128, 4.0
ROW = {"id": 1, "parts": [4, 11], "banks": [[64, 64], [64, 64]], "box": [0, 0, SIZE, SIZE]}


def _scene(third=True, stem=True):
    """Through line y = 0 over front 4; stem goes +y between 11 (left) and 17 or 11 (right)."""
    y, x = np.mgrid[:SIZE, :SIZE]
    x = x + 0.5 - SIZE // 2
    y = y + 0.5 - SIZE // 2
    ids = np.where(y < 0, 4, np.where(x < 0, 11, 17 if third else 11)).astype(np.uint16)
    ink = np.abs(y) < PEN / 2
    if stem:
        ink |= (np.abs(x) < PEN / 2) & (y >= 0)
    return ids, ink


class InkVotesTest(unittest.TestCase):
    def assertFront(self, votes, front):
        self.assertTrue(votes, "expected at least one vote")
        for vote in votes:
            self.assertEqual(set(vote), {"point", "front", "reason", "confidence", "samples"})
            self.assertEqual(vote["front"], front, vote)
            self.assertEqual(vote["reason"], "ink_branch_continuity")
            self.assertGreaterEqual(vote["confidence"], 0.75)
            self.assertLessEqual(vote["confidence"], 1.0)
            self.assertGreaterEqual(min(vote["samples"]), 6)
            self.assertLess(np.hypot(*(np.asarray(vote["point"]) - 63.5)), 3 * PEN, vote)

    def test_two_part_t_in_every_rotation(self):
        ids, ink = _scene(third=False)
        for turn in range(4):
            with self.subTest(turn=turn):
                self.assertFront(ink_votes(np.rot90(ids, turn).copy(), np.rot90(ink, turn), ROW, PEN), 4)

    def test_third_object_beside_back_part(self):
        ids, ink = _scene()
        self.assertFront(ink_votes(ids, ink, ROW, PEN), 4)
        self.assertFront(ink_votes(ids, ink, dict(ROW, parts=[17, 4]), PEN), 4)
        self.assertEqual(ink_votes(ids, ink, dict(ROW, parts=[11, 17]), PEN), [])

    def test_paper_beyond_the_contour_does_not_vote(self):
        ids, ink = _scene()
        ids[ids == 4] = 0
        self.assertEqual(ink_votes(ids, ink, ROW, PEN), [])

    def test_owner_partition_without_ink_branch(self):
        ids, ink = _scene()
        no_stem = _scene(stem=False)[1]
        short_stem = ink & (np.indices(ink.shape)[0] < 68)
        for name, mask in {"none": np.zeros_like(ink), "no stem": no_stem, "short stem": short_stem}.items():
            with self.subTest(name):
                self.assertEqual(ink_votes(ids, mask, ROW, PEN), [])

    def test_crossing_lines_abstain(self):
        ids, ink = _scene(third=False)
        crossed = ink.copy()
        crossed[:, 62:66] = True
        self.assertEqual(ink_votes(ids, crossed, ROW, PEN), [])

    def test_window_edges_and_inputs(self):
        ids, ink = _scene()
        before = (ids.copy(), ink.copy())
        self.assertEqual(ink_votes(ids, ink, dict(ROW, banks=[[2, 2], [2, 2]]), PEN), [])
        self.assertEqual(ink_votes(ids, ink, dict(ROW, banks=[[-500, 9], [-500, 9]]), PEN), [])
        self.assertEqual(ink_votes(ids[:10, :10].copy(), ink[:10, :10], dict(ROW, banks=[[5, 5]]), PEN), [])
        np.testing.assert_array_equal(ids, before[0])
        np.testing.assert_array_equal(ink, before[1])
        bad = {
            "shape": lambda: ink_votes(ids, ink[:, :-1], ROW, PEN),
            "dtype": lambda: ink_votes(ids.astype(np.int32), ink, ROW, PEN),
            "banks": lambda: ink_votes(ids, ink, dict(ROW, banks=[[np.nan, 3]]), PEN),
        }
        for name, call in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                call()


if __name__ == "__main__":
    unittest.main()
