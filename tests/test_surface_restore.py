"""R24 surface_restore 合成单测：弯曲渐变+孔洞+多岛、描线跨界、非真缺陷、无依据、非法输入。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.surface_restore import restore

H, W = 64, 80
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)


def curved():
    return np.stack([40 + 0.006 * (XX - 40) ** 2 + 0.15 * YY, 8 + 0.08 * XX, -6 + 0.05 * YY], -1).astype(
        np.float32
    )


def de(a, b):
    return np.linalg.norm(a.astype(np.float64) - b, axis=-1)


class SurfaceRestoreTests(unittest.TestCase):
    def test_curved_gradient_with_hole_and_islands(self):
        truth = curved()
        blob = ((XX - 36) / 9) ** 2 + ((YY - 30) / 6) ** 2 <= 1
        mask = (blob | (((XX - 45) ** 2 + (YY - 24) ** 2) <= 9)) & ~(((XX - 36) ** 2 + (YY - 30) ** 2) <= 4)
        mask |= ((XX - 62) ** 2 + (YY - 50) ** 2) <= 4
        lab = truth.copy()
        lab[mask] = (85, 45, 30)
        before = lab.copy()
        ok, ink = np.ones((H, W), bool), np.zeros((H, W), bool)
        out = restore(lab, mask, ok, ink, 2.0)
        self.assertEqual((out.dtype, out.shape), (np.float32, lab.shape))
        np.testing.assert_array_equal(lab, before)
        np.testing.assert_array_equal(out[~mask], lab[~mask])
        err = de(out, truth)[mask].mean()
        flat = de(np.broadcast_to(truth[~mask].mean(0), truth.shape), truth)[mask].mean()
        self.assertLess(err, 1.0)
        self.assertLess(err, 0.5 * flat)  # 不是简单均色

    def test_ink_separates_surfaces_and_outliers_rejected(self):
        left = np.stack([60 + 0.1 * YY, 20 + 0 * YY, 10 + 0.05 * XX], -1)
        lab = np.where((XX < 50)[..., None], left, np.array([30.0, -20, -30])).astype(np.float32)
        ink = np.abs(XX - 50) <= 1
        lab[ink] = (10, 0, 0)
        truth = lab.copy()
        mask = ((XX - 44) ** 2 + (YY - 30) ** 2) <= 16
        lab[mask] = (30, -20, -30)
        lab[25:27, 38] = (30, -20, -30)  # 同色面内混入的跨界异常样本
        lab[34, 40:43] = (10, 0, 0)
        out = restore(lab, mask, np.ones((H, W), bool), ink, 3.0)
        errs = de(out, truth)[mask & ~ink]
        self.assertLess(errs.mean(), 1.0)
        self.assertLess(errs.max(), 3.0)

    def test_clean_area_is_not_a_defect(self):
        lab, mask = curved(), ((XX - 20) ** 2 + (YY - 20) ** 2) <= 9
        out = restore(lab, mask, np.ones((H, W), bool), np.zeros((H, W), bool), 2.0)
        np.testing.assert_array_equal(out, lab)

    def test_no_trusted_samples_means_no_change(self):
        lab, mask = curved(), ((XX - 20) ** 2 + (YY - 20) ** 2) <= 9
        lab[mask] = (90, 50, 50)
        out = restore(lab, mask, mask.copy(), np.zeros((H, W), bool), 2.0)
        np.testing.assert_array_equal(out, lab)

    def test_invalid_inputs(self):
        lab, b = curved(), np.zeros((H, W), bool)
        for args in [
            (lab, b, b, b, 0),
            (lab, b.astype(np.uint8), b, b, 2),
            (lab[..., :2], b, b, b, 2),
            (lab.astype(np.int32), b, b, b, 2),
            (lab, b, b[:, :10], b, 2),
            (lab, b, b, b, True),
        ]:
            with (
                self.subTest(args=[getattr(a, "shape", a) for a in args]),
                self.assertRaises(ValueError),
            ):
                restore(*args)
        np.testing.assert_array_equal(restore(lab, None, b, b, 2), lab)


if __name__ == "__main__":
    unittest.main()
