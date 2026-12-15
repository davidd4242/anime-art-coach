"""Unit tests for local boundary continuity measurement in surface_crossing."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from character_kit.surface_crossing import MAX_SAMPLES, compare

_EXPECTED_KEYS = {"samples", "continuity", "barrier", "median_delta", "coverage"}


def _assert_valid_result(res: dict[str, int | float]) -> None:
    assert set(res.keys()) == _EXPECTED_KEYS
    assert type(res["samples"]) is int
    assert 0 <= res["samples"] <= MAX_SAMPLES
    for key in ("continuity", "barrier", "median_delta", "coverage"):
        assert type(res[key]) is float
        assert math.isfinite(res[key])
    assert 0.0 <= res["continuity"] <= 1.0
    assert 0.0 <= res["barrier"] <= 1.0
    assert res["continuity"] + res["barrier"] <= 1.0 + 1e-9
    assert res["median_delta"] >= 0.0
    assert 0.0 <= res["coverage"] <= 1.0
    json.dumps(res, allow_nan=False)


class SurfaceCrossingTests(unittest.TestCase):
    def test_same_color_seamless(self) -> None:
        h, w = 64, 64
        lab = np.empty((h, w, 3), dtype=np.float32)
        xs = np.arange(w, dtype=np.float32)[None, :]
        lab[..., 0] = 70.0 + (xs - 32.0) * 0.1
        lab[..., 1] = 15.0
        lab[..., 2] = -10.0

        ink = np.zeros((h, w), dtype=bool)
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        piece[:, :32] = True
        host[:, 32:] = True

        res = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res)
        assert res["samples"] == 64
        assert res["continuity"] == 1.0
        assert res["barrier"] == 0.0
        assert res["median_delta"] < 2.0
        self.assertAlmostEqual(res["coverage"], 64.0 / 192.0)

    def test_same_color_with_ink_line(self) -> None:
        """Same-color bow/brooch touching same-color cloth across an ink seam."""
        h, w = 64, 64
        base_color = np.array([75.0, 20.0, 15.0], dtype=np.float32)
        lab = np.broadcast_to(base_color, (h, w, 3)).copy()

        ink = np.zeros((h, w), dtype=bool)
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        piece[:, :32] = True
        host[:, 32:] = True

        # 2px ink line centered on the seam + 1px anti-aliased fringe on each side.
        ink[:, 31:33] = True
        lab[:, 31:33] = (10.0, 0.0, 0.0)
        lab[:, 30] = (42.5, 10.0, 7.5)
        lab[:, 33] = (42.5, 10.0, 7.5)

        res = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res)
        assert res["samples"] == 64
        assert res["continuity"] == 0.0
        assert res["barrier"] == 1.0
        assert res["median_delta"] < 1.0
        self.assertAlmostEqual(res["coverage"], 64.0 / 192.0)

    def test_locally_reversed_colors_same_global_palette(self) -> None:
        """Identical global palette on both masks, but locally inverted across seam."""
        h, w = 64, 64
        color_a = np.array([55.0, 60.0, 40.0], dtype=np.float32)
        color_b = np.array([45.0, -20.0, -50.0], dtype=np.float32)

        lab = np.empty((h, w, 3), dtype=np.float32)
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        ink = np.zeros((h, w), dtype=bool)

        piece[:, :32] = True
        host[:, 32:] = True

        lab[:32, :32] = color_a
        lab[32:, :32] = color_b
        lab[:32, 32:] = color_b
        lab[32:, 32:] = color_a

        # Sanity check: global color distributions of piece and host match identically.
        assert np.allclose(lab[piece].mean(axis=0), lab[host].mean(axis=0))
        assert np.allclose(lab[piece].std(axis=0), lab[host].std(axis=0))

        res = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res)
        assert res["samples"] == 64
        assert res["continuity"] == 0.0
        assert res["barrier"] == 1.0
        assert res["median_delta"] > 100.0

    def test_blocked_by_third_object(self) -> None:
        """Third object blocks direct adjacency and also prevents inward ray jumps."""
        h, w = 64, 64
        lab = np.full((h, w, 3), (70.0, 10.0, 10.0), dtype=np.float32)
        ink = np.zeros((h, w), dtype=bool)

        # Case A: third object completely separates piece and host.
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        piece[:, :28] = True
        host[:, 32:] = True

        res_sep = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res_sep)
        assert res_sep["samples"] == 0
        assert res_sep["continuity"] == 0.0
        assert res_sep["barrier"] == 0.0
        assert res_sep["median_delta"] == 0.0
        assert res_sep["coverage"] == 0.0

        # Case B: 1px diagonal third-object wall carved immediately behind piece's border.
        yy, xx = np.ogrid[:48, :48]
        lab_d = np.full((48, 48, 3), (70.0, 10.0, 10.0), dtype=np.float32)
        ink_d = np.zeros((48, 48), dtype=bool)
        piece_d = (yy + xx) < 48
        host_d = (yy + xx) >= 48
        piece_d[(yy + xx) == 46] = False  # 1px diagonal third object

        res_wall = compare(lab_d, ink_d, piece_d, host_d, pen=2.0)
        _assert_valid_result(res_wall)
        assert res_wall["coverage"] > 0.0
        assert res_wall["samples"] == 0
        assert res_wall["continuity"] == 0.0

    def test_antialiasing_bleed_avoided_by_inward_step(self) -> None:
        h, w = 64, 64
        lab = np.empty((h, w, 3), dtype=np.float32)
        lab[:, :32] = (50.0, 60.0, 40.0)
        lab[:, 32:] = (50.0, -30.0, -50.0)
        # Identical blended AA pixels across the seam (width 2px on each side).
        lab[:, 30:34] = (50.0, 15.0, -5.0)

        ink = np.zeros((h, w), dtype=bool)
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        piece[:, :32] = True
        host[:, 32:] = True

        res = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res)
        assert res["samples"] == 64
        assert res["continuity"] == 0.0
        assert res["barrier"] == 1.0
        assert res["median_delta"] > 100.0

    def test_diagonal_seam_seamless_and_1px_diagonal_ink(self) -> None:
        h, w = 64, 64
        yy, xx = np.ogrid[:h, :w]
        lab = np.full((h, w, 3), (65.0, 10.0, 10.0), dtype=np.float32)
        piece = (yy + xx) < 64
        host = ~piece

        res_open = compare(lab, np.zeros((h, w), dtype=bool), piece, host, pen=2.0)
        _assert_valid_result(res_open)
        assert res_open["samples"] > 30
        assert res_open["continuity"] == 1.0
        assert res_open["barrier"] == 0.0
        assert res_open["median_delta"] == 0.0

        # 1px 8-connected diagonal ink line shifted 1px inside `piece`.
        ink_diag = (yy + xx) == 62
        res_ink = compare(lab, ink_diag, piece, host, pen=2.0)
        _assert_valid_result(res_ink)
        assert res_ink["samples"] > 30
        assert res_ink["continuity"] == 0.0
        assert res_ink["barrier"] == 1.0
        assert res_ink["median_delta"] == 0.0

    def test_sample_cap_and_exact_coverage(self) -> None:
        h, w = 260, 120
        lab = np.full((h, w, 3), (80.0, 5.0, 5.0), dtype=np.float32)
        ink = np.zeros((h, w), dtype=bool)
        piece = np.zeros((h, w), dtype=bool)
        host = np.zeros((h, w), dtype=bool)
        piece[10:250, 20:60] = True
        host[10:250, 60:100] = True

        res1 = compare(lab, ink, piece, host, pen=2.0)
        res2 = compare(lab, ink, piece, host, pen=2.0)
        _assert_valid_result(res1)
        assert res1 == res2
        assert res1["samples"] == MAX_SAMPLES
        assert res1["continuity"] == 1.0
        assert res1["barrier"] == 0.0
        self.assertAlmostEqual(res1["coverage"], 240.0 / 560.0)

    def test_empty_no_evidence_and_input_validation(self) -> None:
        h, w = 32, 32
        lab = np.full((h, w, 3), (60.0, 0.0, 0.0), dtype=np.float32)
        ink = np.zeros((h, w), dtype=bool)
        empty = np.zeros((h, w), dtype=bool)
        host = np.ones((h, w), dtype=bool)

        res_empty = compare(lab, ink, empty, host, pen=1.5)
        _assert_valid_result(res_empty)
        assert res_empty == {
            "samples": 0,
            "continuity": 0.0,
            "barrier": 0.0,
            "median_delta": 0.0,
            "coverage": 0.0,
        }

        # Piece too thin (1px wide) to step >= pen inward -> no evidence, continuity = 0.
        thin_piece = np.zeros((h, w), dtype=bool)
        thin_piece[:, 15] = True
        right_host = np.zeros((h, w), dtype=bool)
        right_host[:, 16:] = True
        res_thin = compare(lab, ink, thin_piece, right_host, pen=2.0)
        _assert_valid_result(res_thin)
        assert res_thin["samples"] == 0
        assert res_thin["continuity"] == 0.0
        assert res_thin["coverage"] > 0.0

        with self.assertRaises(ValueError):
            compare(lab, ink, empty, host, pen=0.0)
        with self.assertRaises(ValueError):
            compare(lab, ink, empty, host, pen=-1.0)
        with self.assertRaises(ValueError):
            compare(lab, ink, empty, host, pen=float("nan"))
        with self.assertRaises(ValueError):
            compare(lab[..., :2], ink, empty, host, pen=1.0)
        with self.assertRaises(ValueError):
            compare(lab, ink[:16, :16], empty, host, pen=1.0)
