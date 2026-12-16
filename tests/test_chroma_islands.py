"""Synthetic unit tests for multi-scale chromatic blotch detection."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.chroma_islands import find


def _base_tile(size: int = 128, base=(52.0, -14.0, -22.0)):
    ys, xs = np.mgrid[0:size, 0:size]
    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[..., 0] = base[0] + 24.0 * (xs / float(size - 1)) - 8.0 * (ys / float(size - 1))
    lab[..., 1] = base[1]
    lab[..., 2] = base[2]
    return (
        lab,
        np.ones((size, size), dtype=bool),
        np.zeros((size, size), dtype=bool),
        xs,
        ys,
    )


class ChromaIslandsTest(unittest.TestCase):
    def assertValidItems(self, items, shape):
        h, w = shape
        self.assertLessEqual(len(items), 64)
        for item in items:
            self.assertEqual(set(item), {"x", "y", "mask", "score"})
            m = item["mask"]
            self.assertIsInstance(m, np.ndarray)
            self.assertEqual(m.dtype, np.bool_)
            self.assertEqual(m.ndim, 2)
            self.assertTrue(m[0].any() and m[-1].any() and m[:, 0].any() and m[:, -1].any())
            self.assertGreaterEqual(item["x"], 0)
            self.assertGreaterEqual(item["y"], 0)
            self.assertLessEqual(item["x"] + m.shape[1], w)
            self.assertLessEqual(item["y"] + m.shape[0], h)
            self.assertGreater(item["score"], 0.0)
            self.assertLessEqual(item["score"], 1.0)

    def test_low_contrast_and_obvious_blotches_under_luminance_gradient(self):
        lab, valid, ink, xs, ys = _base_tile()
        low = ((xs - 40.0) / 7.0) ** 2 + ((ys - 44.0) / 5.0) ** 2 <= 1.0
        high = ((xs - 86.0) / 6.0) ** 2 + ((ys - 82.0) / 8.0) ** 2 <= 1.0
        lab[low, 1] += 5.5
        lab[low, 2] += 3.5
        lab[high, 1] += 22.0
        lab[high, 2] += 18.0
        snap = (lab.copy(), valid.copy(), ink.copy())
        res = find(lab, valid, ink, 3.0)
        self.assertValidItems(res, valid.shape)
        self.assertEqual(len(res), 2, res)
        self.assertGreater(res[0]["score"], res[1]["score"])
        full = np.zeros_like(valid)
        for item in res:
            m = item["mask"]
            full[item["y"] : item["y"] + m.shape[0], item["x"] : item["x"] + m.shape[1]] |= m
        self.assertGreater((full & low).sum() / low.sum(), 0.7)
        self.assertGreater((full & high).sum() / high.sum(), 0.8)
        np.testing.assert_array_equal(lab, snap[0])
        np.testing.assert_array_equal(valid, snap[1])
        np.testing.assert_array_equal(ink, snap[2])

    def test_negatives_gradients_split_highlight_inked_stripe_and_border(self):
        # Lawful luminance + chromatic ombre gradient.
        lab, valid, ink, xs, ys = _base_tile()
        lab[..., 1] = -20.0 + 45.0 * (xs / 127.0)
        lab[..., 2] = 25.0 - 45.0 * (ys / 127.0)
        self.assertEqual(find(lab, valid, ink, 3.0), [])
        # Two-region flat colour split.
        lab2, valid2, ink2, xs2, _ = _base_tile()
        lab2[xs2 >= 64, 1:] = np.array([20.0, 18.0], dtype=np.float32)
        self.assertEqual(find(lab2, valid2, ink2, 3.0), [])
        # Bright specular highlight on saturated hair.
        lab3, valid3, ink3, xs3, ys3 = _base_tile(base=(40.0, 45.0, 25.0))
        hi = np.hypot(xs3 - 64.0, ys3 - 64.0) <= 7.0
        lab3[hi] = np.array([86.0, 8.0, 5.0], dtype=np.float32)
        self.assertEqual(find(lab3, valid3, ink3, 3.0), [])
        # Ink-outlined separate small patch.
        lab4, valid4, ink4, xs4, ys4 = _base_tile()
        r = np.hypot(xs4 - 64.0, ys4 - 64.0)
        lab4[r <= 7.0, 1] += 30.0
        ink4[(r >= 6.5) & (r <= 9.0)] = True
        self.assertEqual(find(lab4, valid4, ink4, 3.0), [])
        # Open chromatic stripe across tile and tile-border patch.
        lab5, valid5, ink5, _xs5, ys5 = _base_tile()
        lab5[np.abs(ys5 - 64.0) <= 4.0, 1] += 25.0
        self.assertEqual(find(lab5, valid5, ink5, 3.0), [])
        lab6, valid6, ink6, xs6, ys6 = _base_tile()
        lab6[np.hypot(xs6 - 3.0, ys6 - 64.0) <= 6.0, 1] += 25.0
        self.assertEqual(find(lab6, valid6, ink6, 3.0), [])

    def test_nan_outside_valid_max_cap_and_validation(self):
        lab, valid, ink, xs, ys = _base_tile()
        lab[0:4, 0:4, 0] = np.nan
        valid[0:4, 0:4] = False
        lab[np.hypot(xs - 64.0, ys - 64.0) <= 6.0, 1] += 20.0
        self.assertEqual(len(find(lab, valid, ink, 3.0)), 1)
        # Cap at 64 candidates.
        lab_g, valid_g, ink_g, _, _ = _base_tile(size=160)
        for cy in range(20, 140, 14):
            for cx in range(20, 140, 14):
                lab_g[cy - 1 : cy + 2, cx - 1 : cx + 2, 1] += 24.0
        capped = find(lab_g, valid_g, ink_g, 2.0)
        self.assertValidItems(capped, valid_g.shape)
        self.assertEqual(len(capped), 64)
        with self.assertRaises(ValueError):
            find(lab[:, :, :2], valid, ink, 3.0)
        with self.assertRaises(ValueError):
            find(lab, valid.astype(np.uint8), ink, 3.0)
        with self.assertRaises(ValueError):
            find(lab, valid, ink, 0.0)


if __name__ == "__main__":
    unittest.main()
