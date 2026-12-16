"""R24-D defect_matching 单测：贪心反例、重复检出、方向颠倒、边界、无缺陷、非法输入。"""

from __future__ import annotations

import json
import random
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from defect_matching import DefectInputError, match

SHAPE = (10, 200)


def band(c0, c1, shape=SHAPE):
    mask = np.zeros(shape, dtype=bool)
    mask[:, c0:c1] = True
    return mask


def spot(ident, c0, c1, kind="spot"):
    return {"id": ident, "kind": kind, "mask": band(c0, c1)}


def bleed(ident, c0, c1, donor="hair", receiver="skin"):
    return {"id": ident, "kind": "bleed", "mask": band(c0, c1), "donor": donor, "receiver": receiver}


def pairs(result):
    return {(m["truth"], m["prediction"]) for m in result["matches"]}


class MatchTests(unittest.TestCase):
    def test_greedy_counterexample_keeps_max_matches(self):
        # 按 IoU 贪心会先取 (t1,p1)=1.0，t2 便无合法预测；最优解是两对
        truth = [spot("t1", 0, 100), spot("t2", 15, 100)]
        preds = [spot("p1", 0, 100), spot("p2", 0, 80)]
        result = match(truth, preds)
        self.assertEqual(pairs(result), {("t1", "p2"), ("t2", "p1")})
        self.assertEqual(result["missed"], [])
        self.assertEqual(result["extra"], [])

    def test_duplicate_boxes_cannot_inflate_score(self):
        truth = [spot("t", 0, 100)]
        preds = [
            spot("a", 0, 100),
            spot("b", 1, 100),
            spot("c", 2, 100),
            spot("d", 0, 100),
            bleed("x", 0, 100),
            spot("y", 0, 100, "shadow"),
        ]
        result = match(truth, preds)
        self.assertEqual(len(result["matches"]), 1)
        chosen = result["matches"][0]
        self.assertIn(chosen["prediction"], {"a", "d"})
        self.assertAlmostEqual(chosen["iou"], 1.0)
        expected_extra = sorted({"a", "b", "c", "d", "x", "y"} - {chosen["prediction"]})
        self.assertEqual(result["extra"], expected_extra)
        self.assertEqual(result["missed"], [])

    def test_prefers_higher_iou_at_equal_count(self):
        result = match([spot("t", 0, 100)], [spot("lo", 0, 90), spot("hi", 0, 98)])
        self.assertEqual(pairs(result), {("t", "hi")})
        self.assertEqual(result["extra"], ["lo"])

    def test_shuffled_inputs_give_identical_result(self):
        truth = [
            spot("t1", 0, 100),
            spot("t2", 15, 100),
            bleed("b1", 120, 200),
            spot("s1", 120, 160, "shadow"),
        ]
        preds = [
            spot("p1", 0, 100),
            spot("p2", 0, 80),
            spot("p3", 0, 100),
            bleed("q1", 120, 200),
            bleed("q2", 120, 200),
            bleed("q3", 120, 200, "skin", "hair"),
            spot("r1", 120, 160, "shadow"),
        ]
        baseline = match(truth, preds)
        self.assertEqual(len(baseline["matches"]), 4)
        rng = random.Random(24)
        for _ in range(25):
            shuffled_truth, shuffled_preds = truth[:], preds[:]
            rng.shuffle(shuffled_truth)
            rng.shuffle(shuffled_preds)
            self.assertEqual(match(shuffled_truth, shuffled_preds), baseline)

    def test_reversed_bleed_is_one_miss_and_one_extra(self):
        result = match([bleed("t", 0, 100)], [bleed("p", 0, 100, "skin", "hair")])
        self.assertEqual(result, {"matches": [], "missed": ["t"], "extra": ["p"]})

    def test_bleed_faces_must_both_match(self):
        truth = [bleed("t", 0, 100)]
        self.assertEqual(match(truth, [bleed("p", 0, 100, "hair", "cloth")])["missed"], ["t"])
        self.assertEqual(match(truth, [bleed("p", 0, 100, "eye", "skin")])["missed"], ["t"])
        self.assertEqual(pairs(match(truth, [bleed("p", 0, 100)])), {("t", "p")})

    def test_donor_mask_blocks_predictions_touching_donor_face(self):
        # 100 像素受染目标 + 20 像素供色面；框入供色面后纯度 100/120 仍过阈值，必须靠 donor_mask 拒掉
        target = dict(bleed("t", 0, 10), donor_mask=band(10, 12))
        self.assertEqual((int(target["mask"].sum()), int(target["donor_mask"].sum())), (100, 20))
        framed = bleed("p", 0, 12)
        touch = bleed("p", 0, 10)
        touch["mask"][0, 10] = True
        self.assertEqual(match([target], [framed]), {"matches": [], "missed": ["t"], "extra": ["p"]})
        self.assertEqual(match([target], [touch])["missed"], ["t"])
        self.assertEqual(pairs(match([target], [bleed("p", 0, 10)])), {("t", "p")})
        self.assertEqual(pairs(match([bleed("t", 0, 10)], [framed])), {("t", "p")})  # 无 donor_mask 的老行为

    def test_threshold_boundaries(self):
        cases = [
            ("spot coverage 80%", [spot("t", 0, 100)], [spot("p", 0, 80)], True),
            ("spot coverage 79%", [spot("t", 0, 100)], [spot("p", 0, 79)], False),
            ("shadow coverage 80%", [spot("t", 0, 100, "shadow")], [spot("p", 0, 80, "shadow")], True),
            ("bleed coverage 90%", [bleed("t", 0, 100)], [bleed("p", 0, 90)], True),
            ("bleed coverage 89%", [bleed("t", 0, 100)], [bleed("p", 0, 89)], False),
            ("purity 80%", [spot("t", 0, 80)], [spot("p", 0, 100)], True),
            ("purity 79%", [spot("t", 0, 79)], [spot("p", 0, 100)], False),
            ("kind mismatch", [spot("t", 0, 100)], [spot("p", 0, 100, "shadow")], False),
            ("disjoint", [spot("t", 0, 50)], [spot("p", 100, 150)], False),
        ]
        for name, truth, preds, ok in cases:
            with self.subTest(name):
                result = match(truth, preds)
                self.assertEqual(len(result["matches"]), int(ok))
                self.assertEqual(result["missed"], [] if ok else ["t"])
                self.assertEqual(result["extra"], [] if ok else ["p"])

    def test_metrics_and_json_native_output(self):
        result = match([spot("t", 0, 100)], [spot("p", 20, 110)])
        pair = result["matches"][0]
        self.assertEqual(set(pair), {"truth", "prediction", "coverage", "purity", "iou"})
        self.assertAlmostEqual(pair["coverage"], 0.8)
        self.assertAlmostEqual(pair["purity"], 80 / 90)
        self.assertAlmostEqual(pair["iou"], 80 / 110)
        self.assertTrue(all(type(pair[k]) is float for k in ("coverage", "purity", "iou")))
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_same_id_allowed_across_lists(self):
        self.assertEqual(pairs(match([spot("a", 0, 100)], [spot("a", 0, 100)])), {("a", "a")})

    def test_no_defects_and_empty_sides(self):
        self.assertEqual(match([], []), {"matches": [], "missed": [], "extra": []})
        self.assertEqual(match([], [spot("p", 0, 10)]), {"matches": [], "missed": [], "extra": ["p"]})
        self.assertEqual(match([spot("t", 0, 10)], []), {"matches": [], "missed": ["t"], "extra": []})


class InvalidInputTests(unittest.TestCase):
    def test_bad_inputs_raise_clear_errors(self):
        good = spot("ok", 0, 10)
        bad_masks = {
            "mask list": band(0, 10).tolist(),
            "mask uint8": band(0, 10).astype(np.uint8),
            "mask 3d": np.ones((2, 2, 2), dtype=bool),
            "mask empty": np.zeros(SHAPE, dtype=bool),
            "mask zero size": np.zeros((0, 5), dtype=bool),
            "mask other shape": band(0, 10, shape=(10, 100)),
        }
        cases = [
            ("truth None", None, []),
            ("truth dict", good, []),
            ("preds tuple", [], (good,)),
            ("item str", ["spot"], []),
            ("missing mask", [{"id": "a", "kind": "spot"}], []),
            ("empty id", [dict(good, id="")], []),
            ("blank id", [dict(good, id="  ")], []),
            ("int id", [dict(good, id=1)], []),
            ("duplicate id", [], [good, dict(good)]),
            ("bad kind", [dict(good, kind="blur")], []),
            ("bleed no donor", [{"id": "b", "kind": "bleed", "mask": band(0, 10), "receiver": "skin"}], []),
            ("bleed same faces", [bleed("b", 0, 10, "skin", "skin")], []),
            ("bleed blank face", [bleed("b", 0, 10, "hair", " ")], []),
            ("bleed non-str face", [bleed("b", 0, 10, "hair", None)], []),
            ("donor_mask overlaps", [dict(bleed("b", 0, 10), donor_mask=band(5, 15))], []),
            ("donor_mask empty", [dict(bleed("b", 0, 10), donor_mask=np.zeros(SHAPE, dtype=bool))], []),
            ("donor_mask shape", [dict(bleed("b", 0, 10), donor_mask=band(10, 12, shape=(10, 100)))], []),
            ("donor_mask uint8", [dict(bleed("b", 0, 10), donor_mask=band(10, 12).astype(np.uint8))], []),
        ]
        cases += [(name, [good], [dict(good, id="p", mask=mask)]) for name, mask in bad_masks.items()]
        for name, truth, preds in cases:
            with self.subTest(name):
                with self.assertRaises(DefectInputError) as ctx:
                    match(truth, preds)
                self.assertTrue(str(ctx.exception))
        self.assertTrue(issubclass(DefectInputError, ValueError))


if __name__ == "__main__":
    unittest.main()
