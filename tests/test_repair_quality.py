"""R24-E 局修评分的小型合成测试。"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repair_quality import measure

BG = (128, 128, 128, 255)
BAD = (170, 80, 80, 255)
CLEAN = (200, 60, 60, 255)
WRONG = (0, 255, 0, 255)
MAIN = ((2, 2, 6, 7),)  # 4 x 5 = 20 像素
ARGS = ("before", "after", "clean", "target", "allowed", "protected")


def scene(boxes=MAIN, size=10):
    clean = np.empty((size, size, 4), np.uint8)
    clean[:] = BG
    target = np.zeros((size, size), bool)
    allowed = np.zeros_like(target)
    for r0, c0, r1, c1 in boxes:
        target[r0:r1, c0:c1] = True
        allowed[max(r0 - 1, 0) : r1 + 1, max(c0 - 1, 0) : c1 + 1] = True
    clean[target] = CLEAN
    before = clean.copy()
    before[target] = BAD
    protected = np.zeros_like(target)
    return before, clean, target, allowed, protected


def fixed(before, clean, target):
    after = before.copy()
    after[target] = clean[target]
    return after


def poke(arr, idx, value):
    out = arr.copy()
    out[idx] = value
    return out


class MeasureTest(unittest.TestCase):
    def test_full_fix_passes(self):
        before, clean, target, allowed, protected = scene()
        r = measure(before, fixed(before, clean, target), clean, target, allowed, protected)
        self.assertTrue(r["passed"])
        self.assertEqual(r["changed_pixels"], 20)
        self.assertEqual([c["pixels"] for c in r["components"]], [20])
        comp = r["components"][0]
        self.assertEqual(comp["median_after"], 0.0)
        self.assertEqual(comp["improved_fraction"], 1.0)
        self.assertTrue(comp["passed"])

    def test_no_change_fails(self):
        before, clean, target, allowed, protected = scene()
        r = measure(before, before.copy(), clean, target, allowed, protected)
        self.assertFalse(r["passed"])
        self.assertEqual(r["changed_pixels"], 0)
        comp = r["components"][0]
        self.assertAlmostEqual(comp["median_after"], comp["median_before"])
        self.assertEqual(comp["improved_fraction"], 0.0)
        self.assertFalse(comp["passed"])

    def test_half_fix_fails_on_fraction(self):
        before, clean, target, allowed, protected = scene()
        after = poke(before, tuple(np.argwhere(target)[:10].T), CLEAN)
        comp = measure(before, after, clean, target, allowed, protected)["components"][0]
        # 中位数恰好减半，仍因只有 50% 像素改善而不通过
        self.assertAlmostEqual(comp["median_after"], comp["median_before"] / 2)
        self.assertEqual(comp["improved_fraction"], 0.5)
        self.assertFalse(comp["passed"])

    def test_each_component_judged_separately(self):
        before, clean, target, allowed, protected = scene(((1, 1, 5, 5), (7, 7, 9, 9)))
        after = poke(before, (slice(1, 5), slice(1, 5)), CLEAN)
        # 全图统算：中位数 0、改善 80%、p95 不升，会蒙混通过
        r = measure(before, after, clean, target, allowed, protected)
        self.assertEqual([c["pixels"] for c in r["components"]], [16, 4])
        self.assertEqual([c["passed"] for c in r["components"]], [True, False])
        self.assertFalse(r["passed"])

    def test_nested_and_diagonal_blocks_stay_separate(self):
        # C 形块的包围框里嵌着一个断开单点；另有一对仅对角相接的单点
        target = np.zeros((12, 12), bool)
        target[2:8, 2:8] = True
        target[3:7, 3:7] = target[2, 4:6] = False
        target[[5, 9, 10], [5, 9, 10]] = True
        before, clean, _, _, protected = scene((), 12)
        clean[target] = CLEAN
        before[target] = BAD
        allowed = target.copy()  # 正式命令 allowed 与 target 相同
        after = poke(fixed(before, clean, target), ([5, 9], [5, 9]), BAD)
        r = measure(before, after, clean, target, allowed, protected)
        self.assertEqual([c["pixels"] for c in r["components"]], [18, 1, 1, 1])
        self.assertEqual([c["passed"] for c in r["components"]], [True, False, False, True])
        self.assertEqual((r["outside_pixels"], r["changed_pixels"]), (0, 19))
        self.assertFalse(r["passed"])
        r = measure(before, fixed(before, clean, target), clean, target, allowed, protected)
        self.assertTrue(r["passed"])

    def test_allowed_non_target_change_ok(self):
        before, clean, target, allowed, protected = scene()
        after = poke(fixed(before, clean, target), (1, 1), (10, 10, 10, 255))
        r = measure(before, after, clean, target, allowed, protected)
        self.assertTrue(r["passed"])
        self.assertEqual(r["changed_pixels"], 21)
        self.assertEqual(r["outside_pixels"], 0)

    def test_audit_violations_fail(self):
        cases = {  # 名称: (改动位置, 新值, 期望 outside / protected / alpha)
            "outside_pixel": ((0, 0, 0), 129, (1, 0, 0)),
            "transparent_rgb": ((9, 9, slice(None, 3)), 200, (1, 0, 0)),
            "protected": ((1, 2), WRONG, (0, 1, 0)),
            "alpha": ((1, 1, 3), 128, (0, 0, 1)),
        }
        for name, (idx, value, expect) in cases.items():
            with self.subTest(name):
                before, clean, target, allowed, protected = scene()
                before[9, 9] = clean[9, 9] = (5, 5, 5, 0)
                protected[1, 2] = True  # 与 allowed 重叠、不与 target 相交
                after = poke(fixed(before, clean, target), idx, value)
                r = measure(before, after, clean, target, allowed, protected)
                got = (r["outside_pixels"], r["protected_pixels"], r["alpha_pixels"])
                self.assertEqual(got, expect)
                self.assertTrue(all(c["passed"] for c in r["components"]))
                self.assertFalse(r["passed"])

    def test_tail_worsening_fails(self):
        before, clean, target, allowed, protected = scene()
        after = poke(fixed(before, clean, target), (2, [2, 3]), WRONG)
        comp = measure(before, after, clean, target, allowed, protected)["components"][0]
        self.assertEqual(comp["median_after"], 0.0)
        self.assertAlmostEqual(comp["improved_fraction"], 0.9)
        self.assertGreater(comp["p95_after"], comp["p95_before"])
        self.assertFalse(comp["passed"])

    def test_result_is_json_native(self):
        before, clean, target, allowed, protected = scene()
        r = measure(before, fixed(before, clean, target), clean, target, allowed, protected)
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertIs(type(r["passed"]), bool)
        for key in ("outside_pixels", "protected_pixels", "alpha_pixels", "changed_pixels"):
            self.assertIs(type(r[key]), int)
        comp = r["components"][0]
        self.assertEqual((type(comp["pixels"]), type(comp["passed"])), (int, bool))
        for key in ("median_before", "median_after", "p95_before", "p95_after", "improved_fraction"):
            self.assertIs(type(comp[key]), float)

    def test_invalid_inputs(self):
        before, clean, target, allowed, protected = scene()
        after = fixed(before, clean, target)
        base = dict(zip(ARGS, (before, after, clean, target, allowed, protected)))
        cases = {
            "float_image": {"before": before.astype(np.float64)},
            "rgb_only": {"after": after[..., :3].copy()},
            "image_shape": {"clean": clean[:-1]},
            "not_ndarray": {"before": before.tolist()},
            "mask_dtype": {"target": target.astype(np.uint8)},
            "mask_shape": {"allowed": allowed[:, :-1]},
            "empty_target": {"target": np.zeros_like(target)},
            "target_outside_allowed": {"allowed": poke(allowed, (2, 2), False)},
            "target_hits_protected": {"protected": poke(protected, (2, 2), True)},
            "zero_error_sample": {"before": poke(before, (2, 2), clean[2, 2])},
            "invisible_sample": {"clean": poke(clean, (2, 2, 3), 0)},
        }
        for name, override in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                measure(**{**base, **override})


if __name__ == "__main__":
    unittest.main()
