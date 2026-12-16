"""spill_restore 的小型合成测试：左侧受染面带竖向渐变，右侧供色面，中间墨线。"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.spill_restore import restore

H, W, PEN = 40, 60, 2
DON, INK, THIRD = (70.0, -20.0, 40.0), (5.0, 0.0, 0.0), (50.0, 0.0, -40.0)
DONOR, RECEIVER = (45, 20), (10, 20)


def scene():
    lab = np.empty((H, W, 3), np.float32)
    lab[..., 0] = 40.0 + 0.5 * np.arange(H, dtype=np.float32)[:, None]  # 沿接缝渐变
    lab[..., 1], lab[..., 2] = 30.0, 10.0
    lab[:, 32:] = DON
    ink = np.zeros((H, W), bool)
    ink[:, 30:32] = True
    lab[ink] = INK
    truth = lab.copy()
    mask = np.zeros((H, W), bool)
    mask[10:26, 20:29] = True
    lab[mask] = 0.5 * truth[mask] + 0.5 * np.array(DON, np.float32)  # 串色
    return lab, truth, mask, np.ones((H, W), bool), ink


class SpillRestoreTest(unittest.TestCase):
    def test_spill_restored_keeps_gradient(self):
        lab, truth, mask, valid, ink = scene()
        copies = [a.copy() for a in (lab, mask, valid, ink)]
        out = restore(lab, mask, valid, ink, PEN, DONOR, RECEIVER)
        self.assertEqual((out.dtype, out.shape), (np.float32, lab.shape))
        self.assertTrue(np.array_equal(out[~mask], lab[~mask]))
        self.assertLess(np.abs(out[mask] - truth[mask]).max(), 1.0)
        np.testing.assert_allclose(out[10:26, 24, 0], truth[10:26, 24, 0], atol=0.5)
        for arr, copy in zip((lab, mask, valid, ink), copies):
            self.assertTrue(np.array_equal(arr, copy))

    def test_excluded_sources_and_details_kept(self):
        lab, truth, mask, valid, ink = scene()
        lab[18:26, 14:19] = truth[18:26, 14:19] = THIRD  # 贴着 mask 的第三件表面
        lab[10:18, 15:19] = (100.0, -60.0, -60.0)  # 透明区里的垃圾色
        valid[10:18, 15:19] = False
        ink[12, 22] = True
        lab[12, 22] = INK  # mask 内的墨线
        lab[15, 24] = (95.0, 0.0, 0.0)  # mask 内的高光：不是串色，应保留
        out = restore(lab, mask, valid, ink, PEN, DONOR, RECEIVER)
        repair = mask.copy()
        repair[12, 22] = repair[15, 24] = False
        self.assertLess(np.abs(out[repair] - truth[repair]).max(), 1.0)
        self.assertTrue(np.array_equal(out[~repair], lab[~repair]))

    def test_no_evidence_keeps_input(self):
        lab, _, mask, valid, ink = scene()
        lab[:, 32:] = lab[:, :1]  # 供色面与受染面同色：无从分辨
        same = restore(lab, mask, valid, ink, PEN, DONOR, RECEIVER)
        untouched = restore(lab, None, valid, ink, PEN, DONOR, RECEIVER)
        self.assertTrue(np.array_equal(same, lab) and np.array_equal(untouched, lab))
        self.assertIsNot(untouched, lab)

    def test_invalid_inputs(self):
        lab, _, mask, valid, ink = scene()
        base = {
            "lab": lab,
            "mask": mask,
            "valid": valid,
            "ink": ink,
            "pen": PEN,
            "donor_xy": DONOR,
            "receiver_xy": RECEIVER,
        }
        cases = {
            "lab_dtype": {"lab": lab.astype(np.float64)},
            "mask_dtype": {"mask": mask.astype(np.uint8)},
            "ink_shape": {"ink": ink[:-1]},
            "pen_zero": {"pen": 0},
            "pen_bool": {"pen": True},
            "donor_in_mask": {"donor_xy": (24, 15)},
            "receiver_outside": {"receiver_xy": (W, 0)},
            "float_point": {"receiver_xy": (10.0, 20)},
            "same_points": {"donor_xy": RECEIVER},
        }
        for name, override in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                restore(**{**base, **override})


if __name__ == "__main__":
    unittest.main()
