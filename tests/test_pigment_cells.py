"""Synthetic unit tests for scripts.character_kit.pigment_cells."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "scripts"))

from character_kit.pigment_cells import pigment_cells


def _rgb_to_lab_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to OpenCV float32 CIELAB (L in [0,100], a/b in [-127,127])."""
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def _rgb_to_lab_u8_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to OpenCV 8-bit CIELAB cast to float32 (0..255 scale)."""
    return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2Lab).astype(np.float32)


def _assert_invariants(labels: np.ndarray, visible: np.ndarray, ink: np.ndarray) -> list[int]:
    assert isinstance(labels, np.ndarray)
    assert labels.dtype == np.int32
    assert labels.shape == visible.shape
    assert np.all(labels[~visible] == 0)
    assert np.all(labels[ink] == 0)

    uniq = np.unique(labels)
    pos = [int(v) for v in uniq if v > 0]
    assert pos == list(range(1, len(pos) + 1))

    for k in pos:
        n_cc, _ = cv2.connectedComponents((labels == k).astype(np.uint8), connectivity=4)
        assert n_cc == 2, f"Label {k} is not a single 4-connected component (found {n_cc - 1})"
    return pos


class PigmentCellTests(unittest.TestCase):
    def test_uniform_flat_region(self) -> None:
        h, w = 96, 96
        rgb = np.full((h, w, 3), (235, 195, 170), dtype=np.uint8)
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        for lab in (_rgb_to_lab_f32(rgb), _rgb_to_lab_u8_f32(rgb)):
            labels = pigment_cells(lab, visible, ink, pen=2.0)
            pos = _assert_invariants(labels, visible, ink)
            assert pos == [1]
            assert np.all(labels == 1)

    def test_smooth_gradient_stays_connected(self) -> None:
        h, w = 100, 160
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        c0 = np.array([240.0, 195.0, 165.0], dtype=np.float32)
        c1 = np.array([95.0, 85.0, 160.0], dtype=np.float32)
        rgb = np.broadcast_to(c0 * (1.0 - t) + c1 * t, (h, w, 3)).astype(np.uint8)
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        labels = pigment_cells(_rgb_to_lab_f32(rgb), visible, ink, pen=2.0)
        pos = _assert_invariants(labels, visible, ink)
        assert pos == [1]
        assert np.all(labels == 1)

        # Radial gradient directly in CIE Lab float32
        yy, xx = np.mgrid[0:100, 0:100].astype(np.float32)
        r = np.clip(np.hypot(yy - 50.0, xx - 50.0) / 55.0, 0.0, 1.0)[..., None]
        lab_rad = (1.0 - r) * np.array([85.0, 10.0, 20.0], np.float32) + r * np.array(
            [35.0, -15.0, -25.0], np.float32
        )
        vis_r = np.ones((100, 100), dtype=bool)
        ink_r = np.zeros((100, 100), dtype=bool)
        labels_r = pigment_cells(lab_rad, vis_r, ink_r, pen=1.5)
        assert _assert_invariants(labels_r, vis_r, ink_r) == [1]
        assert np.all(labels_r == 1)

    def test_thin_ink_lines_split_uniform_and_gradient(self) -> None:
        h, w = 96, 96
        lab = np.broadcast_to(np.array([75.0, 12.0, 18.0], dtype=np.float32), (h, w, 3)).copy()
        visible = np.ones((h, w), dtype=bool)

        # 1px vertical ink line
        ink_v = np.zeros((h, w), dtype=bool)
        ink_v[:, 48] = True
        lbl_v = pigment_cells(lab, visible, ink_v, pen=1.0)
        assert _assert_invariants(lbl_v, visible, ink_v) == [1, 2]
        assert lbl_v[48, 20] != lbl_v[48, 75]

        # 1px horizontal ink line
        ink_h = np.zeros((h, w), dtype=bool)
        ink_h[48, :] = True
        lbl_h = pigment_cells(lab, visible, ink_h, pen=1.0)
        assert _assert_invariants(lbl_h, visible, ink_h) == [1, 2]
        assert lbl_h[20, 48] != lbl_h[75, 48]

        # 1px diagonal ink line (must not leak diagonally under 4-connectivity)
        ink_d = np.eye(h, w, dtype=bool)
        lbl_d = pigment_cells(lab, visible, ink_d, pen=1.0)
        assert _assert_invariants(lbl_d, visible, ink_d) == [1, 2]
        assert lbl_d[15, 80] > 0 and lbl_d[80, 15] > 0
        assert lbl_d[15, 80] != lbl_d[80, 15]

        # 1px vertical ink line cutting across a smooth gradient
        t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        lab_g = np.broadcast_to(
            (1.0 - t) * np.array([85.0, 5.0, 25.0], np.float32)
            + t * np.array([30.0, 15.0, -35.0], np.float32),
            (h, w, 3),
        ).copy()
        lbl_g = pigment_cells(lab_g, visible, ink_v, pen=1.5)
        assert _assert_invariants(lbl_g, visible, ink_v) == [1, 2]
        assert lbl_g[48, 10] == lbl_g[48, 40]
        assert lbl_g[48, 55] == lbl_g[48, 85]
        assert lbl_g[48, 20] != lbl_g[48, 75]

    def test_color_steps_without_ink(self) -> None:
        h, w = 96, 150
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        # 5 crisp color steps (delta E = 8 per step, no ink lines)
        lab = np.zeros((h, w, 3), dtype=np.float32)
        levels = [30.0, 38.0, 46.0, 54.0, 62.0]
        for idx, lv in enumerate(levels):
            lab[:, idx * 30 : (idx + 1) * 30, 0] = lv
        labels = pigment_cells(lab, visible, ink, pen=2.0)
        pos = _assert_invariants(labels, visible, ink)
        assert len(pos) == 5
        band_ids = [int(labels[48, idx * 30 + 15]) for idx in range(5)]
        assert len(set(band_ids)) == 5 and all(b > 0 for b in band_ids)

        # 1px anti-aliased boundary between two color steps (40 -> 46 -> 52)
        lab_aa = np.zeros((96, 100, 3), dtype=np.float32)
        lab_aa[:, :49, 0] = 40.0
        lab_aa[:, 49, 0] = 46.0
        lab_aa[:, 50:, 0] = 52.0
        vis_aa = np.ones((96, 100), dtype=bool)
        ink_aa = np.zeros((96, 100), dtype=bool)
        lbl_aa = pigment_cells(lab_aa, vis_aa, ink_aa, pen=1.5)
        assert _assert_invariants(lbl_aa, vis_aa, ink_aa) == [1, 2]
        assert lbl_aa[48, 20] > 0 and lbl_aa[48, 80] > 0
        assert lbl_aa[48, 20] != lbl_aa[48, 80]

    def test_transparent_holes_and_split(self) -> None:
        h, w = 100, 100
        lab = np.broadcast_to(np.array([68.0, -18.0, 22.0], dtype=np.float32), (h, w, 3)).copy()
        ink = np.zeros((h, w), dtype=bool)

        # Interior transparent hole keeps surrounding region as 1 connected cell
        vis_hole = np.ones((h, w), dtype=bool)
        vis_hole[42:58, 42:58] = False
        lbl_hole = pigment_cells(lab, vis_hole, ink, pen=2.0)
        assert _assert_invariants(lbl_hole, vis_hole, ink) == [1]
        assert np.all(lbl_hole[vis_hole] == 1)
        assert np.all(lbl_hole[~vis_hole] == 0)

        # Transparent channel cutting all the way across splits into 2 cells
        vis_split = np.ones((h, w), dtype=bool)
        vis_split[:, 49:51] = False
        lbl_split = pigment_cells(lab, vis_split, ink, pen=2.0)
        assert _assert_invariants(lbl_split, vis_split, ink) == [1, 2]
        assert lbl_split[50, 20] != lbl_split[50, 80]

    def test_tiny_hole_does_not_swallow_contrasting_sides(self) -> None:
        # (a) Pinhole in ink wall with sharp contrasting colors across the hole
        h, w = 100, 100
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[:, :50] = (220, 50, 50)
        rgb[:, 50:] = (35, 75, 210)
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)
        ink[:, 49:51] = True
        ink[48:52, 49:51] = False  # 4px pinhole

        lbl_a = pigment_cells(_rgb_to_lab_f32(rgb), visible, ink, pen=2.0)
        assert _assert_invariants(lbl_a, visible, ink) == [1, 2]
        assert lbl_a[25, 20] > 0 and lbl_a[25, 80] > 0
        assert lbl_a[25, 20] != lbl_a[25, 80]

        # (b) Narrow 4px pinhole tunnel with a gentle smooth bridge between very different colors
        h2, w2 = 100, 120
        lab_b = np.zeros((h2, w2, 3), dtype=np.float32)
        red = np.array([55.0, 60.0, 40.0], dtype=np.float32)
        blue = np.array([40.0, -10.0, -50.0], dtype=np.float32)
        lab_b[:, :45] = red
        lab_b[:, 75:] = blue
        ramp = np.linspace(0.0, 1.0, 30, dtype=np.float32)[None, :, None]
        lab_b[:, 45:75] = (1.0 - ramp) * red + ramp * blue

        vis_b = np.ones((h2, w2), dtype=bool)
        ink_b = np.zeros((h2, w2), dtype=bool)
        ink_b[:, 45:75] = True
        ink_b[48:52, 45:75] = False  # 4px-tall smooth tunnel connecting red & blue

        lbl_b = pigment_cells(lab_b, vis_b, ink_b, pen=2.0)
        _assert_invariants(lbl_b, vis_b, ink_b)
        assert lbl_b[20, 20] > 0 and lbl_b[20, 100] > 0
        assert lbl_b[20, 20] != lbl_b[20, 100]
        # Neither bulk region should bleed into the opposite bulk region
        assert np.all(lbl_b[:, :40] == lbl_b[20, 20])
        assert np.all(lbl_b[:, 80:] == lbl_b[20, 100])

        # (c) Same-color hourglass with 4px opening stays connected as 1 cell
        lab_c = np.broadcast_to(np.array([70.0, 10.0, 15.0], dtype=np.float32), (h, w, 3)).copy()
        lbl_c = pigment_cells(lab_c, visible, ink, pen=2.0)
        assert _assert_invariants(lbl_c, visible, ink) == [1]
        assert lbl_c[25, 20] == lbl_c[25, 80] == 1

    def test_single_pixel_noise_removed(self) -> None:
        h, w = 96, 96
        lab = np.broadcast_to(np.array([75.0, 10.0, 15.0], dtype=np.float32), (h, w, 3)).copy()
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        coords = [(y, x) for y in range(10, 86, 16) for x in range(10, 86, 16)]
        for y, x in coords:
            lab[y, x] = np.array([20.0, -40.0, -40.0], dtype=np.float32)

        labels = pigment_cells(lab, visible, ink, pen=2.0)
        assert _assert_invariants(labels, visible, ink) == [1]
        assert np.all(labels == 1)

    def test_small_regions_tiny_fragments_and_scale_adaptation(self) -> None:
        h, w = 120, 120
        lab = np.broadcast_to(np.array([80.0, 5.0, 10.0], dtype=np.float32), (h, w, 3)).copy()
        visible = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        # Tiny 2x2 fragment and 1x30 thin sliver (no clear interior)
        lab[10:12, 10:12] = np.array([30.0, 50.0, -30.0], dtype=np.float32)
        lab[25:26, 10:40] = np.array([30.0, -40.0, 30.0], dtype=np.float32)
        # Small 7x7 square (clear interior at pen=1.5, filtered at pen=6.0)
        lab[10:17, 70:77] = np.array([35.0, 45.0, 40.0], dtype=np.float32)
        # Large 36x36 square (clear interior at both pen scales)
        lab[60:96, 60:96] = np.array([35.0, -20.0, -45.0], dtype=np.float32)

        lbl_fine = pigment_cells(lab, visible, ink, pen=1.5)
        pos_fine = _assert_invariants(lbl_fine, visible, ink)
        assert len(pos_fine) == 3
        assert np.all(lbl_fine[10:12, 10:12] == 0)
        assert np.all(lbl_fine[25:26, 10:40] == 0)
        fine_ids = {int(lbl_fine[5, 5]), int(lbl_fine[13, 73]), int(lbl_fine[78, 78])}
        assert len(fine_ids) == 3 and 0 not in fine_ids

        lbl_coarse = pigment_cells(lab, visible, ink, pen=6.0)
        pos_coarse = _assert_invariants(lbl_coarse, visible, ink)
        assert len(pos_coarse) == 2
        assert np.all(lbl_coarse[10:17, 70:77] == 0)
        assert lbl_coarse[5, 5] > 0 and lbl_coarse[78, 78] > 0
        assert lbl_coarse[5, 5] != lbl_coarse[78, 78]

    def test_edge_cases_and_opencv_channel_consistency(self) -> None:
        h, w = 64, 64
        rgb = np.full((h, w, 3), (200, 160, 120), dtype=np.uint8)
        rgb[:, 32:] = (80, 140, 210)
        vis = np.ones((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        # All transparent
        out_empty = pigment_cells(_rgb_to_lab_f32(rgb), np.zeros((h, w), dtype=bool), ink, pen=2.0)
        assert _assert_invariants(out_empty, np.zeros((h, w), dtype=bool), ink) == []

        # All ink
        out_ink = pigment_cells(_rgb_to_lab_f32(rgb), vis, np.ones((h, w), dtype=bool), pen=2.0)
        assert _assert_invariants(out_ink, vis, np.ones((h, w), dtype=bool)) == []

        # Invalid pen
        with self.assertRaises(ValueError):
            pigment_cells(_rgb_to_lab_f32(rgb), vis, ink, pen=0.0)

        # OpenCV float32 Lab vs 8-bit Lab cast to float32 produce consistent partition
        lbl_f32 = pigment_cells(_rgb_to_lab_f32(rgb), vis, ink, pen=2.0)
        lbl_u8 = pigment_cells(_rgb_to_lab_u8_f32(rgb), vis, ink, pen=2.0)
        assert _assert_invariants(lbl_f32, vis, ink) == [1, 2]
        assert _assert_invariants(lbl_u8, vis, ink) == [1, 2]
        assert (lbl_f32 == lbl_f32[32, 10]).tolist() == (lbl_u8 == lbl_u8[32, 10]).tolist()
