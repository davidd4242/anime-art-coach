"""Synthetic controls for the leave-pair-out contact prior."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_prior import estimate

Q, F = [1, 2], ["hair", "face"]


def ex(i, x, y, front, grid, w=0.9, fam=("hair", "face")):
    return {"id": i, "parts": [x, y], "families": list(fam), "front": front, "weight": w, "grid": grid}


AGREE = [ex(1, 3, 4, 3, "A1"), ex(2, 5, 6, 5, "B2"), ex(3, 8, 7, 7, "C3", fam=("face", "hair"))]


class Prior(unittest.TestCase):
    def test_consensus_and_permutation(self):
        out = estimate(Q, F, AGREE)
        self.assertEqual((out["front"], out["reason"], out["pairs"]), (1, "consensus", 3))
        self.assertAlmostEqual(out["confidence"], 0.6 * 0.9 * 0.875, places=4)
        rows = list(AGREE)
        for seed in range(10):
            random.Random(seed).shuffle(rows)
            self.assertEqual(estimate(Q, F, rows), out)
        flipped = estimate([2, 1], ["face", "hair"], AGREE)
        self.assertEqual((flipped["front"], flipped["confidence"]), (1, out["confidence"]))

    def test_repeats_do_not_add_weight(self):
        one = estimate(Q, F, AGREE[:1])
        self.assertEqual((one["reason"], one["pairs"]), ("single_pair", 1))
        self.assertEqual(estimate(Q, F, AGREE[:1] * 6), one)
        spread = [ex(k, 3, 4, 3, f"G{k}") for k in range(6)]
        self.assertEqual(estimate(Q, F, spread)["confidence"], one["confidence"])
        crowded = [ex(k, 10 + 2 * k, 11 + 2 * k, 10 + 2 * k, "A1") for k in range(6)]
        self.assertEqual(estimate(Q, F, crowded)["pairs"], 1)

    def test_query_pair_and_its_fragments_are_excluded(self):
        rows = [ex(1, 1, 4, 1, "A1"), ex(2, 3, 2, 3, "B2"), ex(3, 11, 6, 11, "C3"), ex(4, 3, 12, 3, "D4")]
        out = estimate(Q, F, rows, groups={11: 1, 12: 2})
        self.assertEqual((out["front"], out["reason"], out["pairs"]), (None, "no_examples", 0))
        self.assertEqual(estimate(Q, F, rows[2:])["pairs"], 2)  # without groups they count

    def test_contradiction_lowers_or_abstains(self):
        opposed = AGREE + [ex(9, 20, 21, 21, "D4")]
        weaker = estimate(Q, F, opposed)
        self.assertEqual((weaker["front"], weaker["reason"]), (1, "opposed"))
        self.assertLess(weaker["confidence"], 0.5 * estimate(Q, F, AGREE)["confidence"])
        tied = AGREE[:2] + [ex(9, 20, 21, 21, "D4", w=1.0)]  # minority 1/2.8 > 1/3
        self.assertEqual(estimate(Q, F, tied)["front"], None)
        self.assertEqual(estimate(Q, F, AGREE[:1] + [ex(5, 4, 3, 4, "Z9")])["reason"], "conflict")
        opposite = ex(5, 4, 3, 4, "Z9", fam=("face", "hair"))
        self.assertEqual(estimate(Q, F, [opposite, *AGREE[:1]])["reason"], "conflict")
        consistent = ex(5, 4, 3, 3, "Z9", fam=("face", "hair"))
        self.assertEqual(estimate(Q, F, [consistent, *AGREE[:1]]), estimate(Q, F, AGREE[:1]))

    def test_other_materials_and_same_family(self):
        self.assertEqual(
            estimate(Q, F, [ex(1, 3, 4, 3, "A1", fam=("cloth", "face"))])["reason"], "no_examples"
        )
        self.assertEqual(estimate(Q, ["hair", "hair"], AGREE)["front"], None)


if __name__ == "__main__":
    unittest.main()
