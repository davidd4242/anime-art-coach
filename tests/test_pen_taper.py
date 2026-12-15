"""Unit tests for local pen-taper voting."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.pen_taper import taper_vote


def _edge(n=32, x0=4.0, y=10.0, ny=-1.0):
    xs = np.arange(x0, x0 + n, dtype=np.float64)
    return (xs, np.full(n, y)), (np.zeros(n), np.full(n, ny))


class TestPenTaper(unittest.TestCase):
    def test_taper_bar_parallel_and_immutable(self):
        ink = np.zeros((36, 40), dtype=bool)
        ink[9:12, 2:38] = True
        xs = np.arange(40)
        for y in range(12, 26):
            ink[y, np.abs(xs - 20) <= min(2.2, 0.3 + 0.28 * (y - 12))] = True
        ink[12:26, 25:29] = True
        snap = ink.copy()
        self.assertTrue(taper_vote(ink, *_edge(), span=4.0))
        self.assertTrue(np.array_equal(ink, snap))

    def test_blunt_truncation_and_noise_spur(self):
        ink = np.zeros((36, 40), dtype=bool)
        ink[9:12, 2:38], ink[12:28, 18:23] = True, True
        self.assertFalse(taper_vote(ink, *_edge(), span=4.0))
        spur = np.zeros((36, 40), dtype=bool)
        spur[12:28, 18:23], spur[11, 20] = True, True
        self.assertFalse(taper_vote(spur, *_edge(), span=4.0))

    def test_parallel_and_boundary_clipped(self):
        par = np.zeros((36, 40), dtype=bool)
        par[11:28, 14:18], par[15:28, 19:23] = True, True
        self.assertFalse(taper_vote(par, *_edge(), span=4.0))
        bar = np.zeros((36, 40), dtype=bool)
        bar[15:19, 4:36] = True
        self.assertFalse(taper_vote(bar, *_edge(), span=4.0))
        clip = np.zeros((32, 32), dtype=bool)
        for y in range(11, 28):
            clip[y, max(0, y - 15) : max(0, y - 10)] = True
        self.assertFalse(taper_vote(clip, *_edge(20, 0.0, 10.0, 1.0), span=4.0))

    def test_empty_and_invalid_inputs(self):
        ink = np.zeros((24, 24), dtype=bool)
        self.assertFalse(taper_vote(ink, *_edge(10), span=3.0))
        self.assertFalse(
            taper_vote(ink, (np.array([]), np.array([])), (np.array([]), np.array([])), span=3.0)
        )
        self.assertFalse(taper_vote(ink, *_edge(10), span=0.0))


if __name__ == "__main__":
    unittest.main()
