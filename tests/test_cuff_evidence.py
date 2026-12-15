import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.cuff_evidence import cuff_supported


def _leg_frame(h=120, w=64, radius=16.0, angle_deg=0.0, u_bounds=(-1.0, 1.0), taper=0.0):
    yy, xx = np.mgrid[:h, :w].astype(float)
    dx, dy = xx - w / 2.0, yy - h / 2.0
    th = np.deg2rad(angle_deg)
    rx = dx * np.cos(th) - dy * np.sin(th)
    ry = dx * np.sin(th) + dy * np.cos(th)
    along = 0.5 + ry / 100.0
    across = rx / radius
    scale = 1.0 - taper * np.clip(along, 0.0, 1.0)
    occ = (
        (along >= -0.05) & (along <= 1.05) & (across >= u_bounds[0] * scale) & (across <= u_bounds[1] * scale)
    )
    return along, across, occ


def _side_outlines(occ, across, radius=16.0, width_px=2.0):
    ink = np.zeros_like(occ)
    pad = width_px / radius
    for y in range(occ.shape[0]):
        xs = np.flatnonzero(occ[y])
        if xs.size:
            u_row = across[y, xs]
            edge = (u_row <= u_row.min() + pad) | (u_row >= u_row.max() - pad)
            ink[y, xs[edge]] = True
    return ink


class TestCuffEvidence(unittest.TestCase):
    def test_horizontal_ink_cuff_supported(self):
        along, across, occ = _leg_frame()
        ink = _side_outlines(occ, across)
        ink |= occ & (np.abs(along - 0.45) <= 0.006)
        trim = np.zeros_like(occ)
        self.assertTrue(cuff_supported(ink, trim, along, across, occ, 0.45, 16.0))

    def test_tilted_and_small_gap_cuff_supported(self):
        along, across, occ = _leg_frame()
        ink = _side_outlines(occ, across)
        cuff = occ & (np.abs(along - (0.48 + 0.07 * across)) <= 0.008)
        cuff &= np.abs(across) > 0.07  # ~2px break at center
        ink |= cuff
        trim = np.zeros_like(occ)
        self.assertTrue(cuff_supported(ink, trim, along, across, occ, 0.44, 16.0))

    def test_trim_band_without_ink_supported(self):
        along, across, occ = _leg_frame()
        ink = np.zeros_like(occ)
        trim = occ & (along >= 0.42) & (along <= 0.48)
        self.assertTrue(cuff_supported(ink, trim, along, across, occ, 0.45, 16.0))

    def test_partially_occluded_rotated_curved_cuff_supported(self):
        along, across, occ = _leg_frame(angle_deg=24.0, u_bounds=(-0.25, 1.0))
        ink = _side_outlines(occ, across)
        ink |= occ & (np.abs(along - (0.50 + 0.03 * across**2)) <= 0.008)
        trim = np.zeros_like(occ)
        self.assertTrue(cuff_supported(ink, trim, along, across, occ, 0.50, 16.0))

    def test_cuff_detected_despite_distant_knee_line(self):
        along, across, occ = _leg_frame()
        ink = _side_outlines(occ, across)
        ink |= occ & (np.abs(along - 0.31) <= 0.006)  # distant knee/hem line
        ink |= occ & (np.abs(along - 0.45) <= 0.006) & (np.abs(across) > 0.06)
        trim = np.zeros_like(occ)
        self.assertTrue(cuff_supported(ink, trim, along, across, occ, 0.45, 16.0))

    def test_pure_shadow_rejected(self):
        along, across, occ = _leg_frame()
        empty = np.zeros_like(occ)
        self.assertFalse(cuff_supported(empty, empty, along, across, occ, 0.45, 16.0))

    def test_side_outlines_only_on_tapered_leg_rejected(self):
        along, across, occ = _leg_frame(taper=0.35)
        ink = _side_outlines(occ, across, width_px=2.5)
        trim = np.zeros_like(occ)
        self.assertFalse(cuff_supported(ink, trim, along, across, occ, 0.45, 16.0))

    def test_scattered_small_strokes_rejected(self):
        along, across, occ = _leg_frame()
        ink = _side_outlines(occ, across)
        segments = [
            (-0.75, -0.45, 0.36),
            (-0.42, -0.14, 0.51),
            (-0.10, 0.16, 0.40),
            (0.20, 0.46, 0.54),
            (0.50, 0.76, 0.42),
        ]
        for u0, u1, s0 in segments:
            ink |= occ & (across >= u0) & (across <= u1) & (np.abs(along - s0) <= 0.006)
        trim = np.zeros_like(occ)
        self.assertFalse(cuff_supported(ink, trim, along, across, occ, 0.45, 16.0))

    def test_partial_width_and_large_gap_rejected(self):
        along, across, occ = _leg_frame()
        trim = np.zeros_like(occ)
        # Only left 60% of leg
        partial = _side_outlines(occ, across) | (occ & (across <= 0.12) & (np.abs(along - 0.45) <= 0.006))
        self.assertFalse(cuff_supported(partial, trim, along, across, occ, 0.45, 16.0))
        # Large center gap (~40% width missing)
        gapped = _side_outlines(occ, across) | (
            occ & (np.abs(across) >= 0.38) & (np.abs(along - 0.45) <= 0.006)
        )
        self.assertFalse(cuff_supported(gapped, trim, along, across, occ, 0.45, 16.0))

    def test_distant_line_vertical_stripes_and_dots_rejected(self):
        along, across, occ = _leg_frame()
        trim = np.zeros_like(occ)
        # Complete line too far from start
        far = _side_outlines(occ, across) | (occ & (np.abs(along - 0.31) <= 0.006))
        self.assertFalse(cuff_supported(far, trim, along, across, occ, 0.45, 16.0))
        # Vertical hatching stripes across leg
        stripes = occ & (np.abs((across * 16.0) % 4.0) < 1.0)
        self.assertFalse(cuff_supported(stripes, trim, along, across, occ, 0.45, 16.0))
        # Isolated aligned dots
        dots = occ & (np.abs(along - 0.45) <= 0.005) & ((np.arange(occ.shape[1])[None, :] % 3) == 0)
        self.assertFalse(cuff_supported(dots, trim, along, across, occ, 0.45, 16.0))


if __name__ == "__main__":
    unittest.main()
