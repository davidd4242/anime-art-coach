"""Unit tests for character_kit.seed_partition."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
from character_kit.seed_partition import MAX_WINDOW_SIDE, partition


class TestSeedPartition(unittest.TestCase):
    def test_curved_color_boundary_eccentric_seeds(self) -> None:
        h, w = 64, 80
        yy, xx = np.mgrid[0:h, 0:w]
        boundary_x = 46.0 + 9.0 * np.sin(2.0 * np.pi * yy / h)
        region_a = xx < boundary_x
        region_b = ~region_a

        lab = np.zeros((h, w, 3), dtype=np.float32)
        # Region A and Region B with gentle internal shading and clear Lab boundary.
        lab[region_a, 0] = 76.0 + 0.06 * yy[region_a]
        lab[region_a, 1] = 16.0
        lab[region_a, 2] = 24.0
        lab[region_b, 0] = 38.0 + 0.06 * yy[region_b]
        lab[region_b, 1] = -18.0
        lab[region_b, 2] = -22.0

        domain = np.ones((h, w), dtype=bool)
        barrier = np.zeros((h, w), dtype=bool)
        seeds = np.zeros((h, w), dtype=np.uint8)
        # Eccentric placement: seed 1 is far from boundary, seed 2 is right next to it.
        seeds[32, 2] = 1
        seeds[32, 48] = 2

        labels, margin = partition(lab, domain, seeds, barrier)

        self.assertEqual(labels.shape, (h, w))
        self.assertEqual(margin.shape, (h, w))
        self.assertEqual(labels.dtype, np.uint8)
        self.assertEqual(margin.dtype, np.float32)
        self.assertTrue(np.array_equal(labels == 1, region_a))
        self.assertTrue(np.array_equal(labels == 2, region_b))
        self.assertTrue(np.all((margin >= 0.0) & (margin <= 1.0)))
        self.assertEqual(float(margin[32, 2]), 1.0)
        self.assertEqual(float(margin[32, 48]), 1.0)
        # Even near the boundary on A's side, crossing the Lab step keeps margin high.
        self.assertGreater(float(margin[32, 44]), 0.8)

    def test_spatial_cost_and_exact_tie_on_uniform_lab(self) -> None:
        h, w = 9, 11
        lab = np.full((h, w, 3), [55.0, -5.0, 12.0], dtype=np.float32)
        domain = np.ones((h, w), dtype=bool)
        barrier = np.zeros((h, w), dtype=bool)
        seeds = np.zeros((h, w), dtype=np.uint8)
        seeds[4, 1] = 1
        seeds[4, 9] = 2

        labels, margin = partition(lab, domain, seeds, barrier)

        self.assertTrue(np.all(labels[:, :5] == 1))
        self.assertTrue(np.all(labels[:, 6:] == 2))
        self.assertTrue(np.all(labels[:, 5] == 0))
        self.assertTrue(np.all(margin[:, 5] == 0.0))
        self.assertGreater(float(margin[4, 2]), float(margin[4, 4]))

    def test_disconnected_domains_and_single_class_islands(self) -> None:
        h, w = 24, 32
        lab = np.full((h, w, 3), [60.0, 10.0, -10.0], dtype=np.float32)
        # Non-finite outside domain must be tolerated without contaminating valid output.
        domain = np.zeros((h, w), dtype=bool)
        barrier = np.zeros((h, w), dtype=bool)
        seeds = np.zeros((h, w), dtype=np.uint8)

        # Island 1: only class 1 seeds -> keep only the seed pixels, do not fill island.
        domain[1:8, 1:8] = True
        seeds[2, 2] = 1
        seeds[5, 6] = 1

        # Island 2: only class 2 seed -> keep only the seed pixel.
        domain[1:8, 12:19] = True
        seeds[4, 15] = 2

        # Island 3: unseeded -> all 0.
        domain[12:20, 1:8] = True

        # Island 4: both classes -> partitioned normally.
        domain[12:20, 12:25] = True
        seeds[15, 13] = 1
        seeds[15, 23] = 2

        lab[~domain] = np.nan

        labels, margin = partition(lab, domain, seeds, barrier)

        # Outside domain
        self.assertTrue(np.all(labels[~domain] == 0))
        self.assertTrue(np.all(margin[~domain] == 0.0))

        # Island 1: strictly preserves the two seed pixels only.
        island1_expected = np.zeros((7, 7), dtype=np.uint8)
        island1_expected[1, 1] = 1
        island1_expected[4, 5] = 1
        self.assertTrue(np.array_equal(labels[1:8, 1:8], island1_expected))
        self.assertEqual(float(margin[2, 2]), 1.0)
        self.assertEqual(float(margin[5, 6]), 1.0)
        self.assertTrue(np.all(margin[1:8, 1:8][island1_expected == 0] == 0.0))

        # Island 2: strictly preserves the single seed pixel only.
        island2_expected = np.zeros((7, 7), dtype=np.uint8)
        island2_expected[3, 3] = 2
        self.assertTrue(np.array_equal(labels[1:8, 12:19], island2_expected))
        self.assertEqual(float(margin[4, 15]), 1.0)
        self.assertTrue(np.all(margin[1:8, 12:19][island2_expected == 0] == 0.0))

        # Island 3: unreachable -> all 0.
        self.assertTrue(np.all(labels[12:20, 1:8] == 0))
        self.assertTrue(np.all(margin[12:20, 1:8] == 0.0))

        # Island 4: partitioned with tie column at x=18.
        self.assertTrue(np.all(labels[12:20, 12:18] == 1))
        self.assertTrue(np.all(labels[12:20, 18] == 0))
        self.assertTrue(np.all(labels[12:20, 19:25] == 2))

    def test_barrier_blocks_crossing_and_no_diagonal_leak(self) -> None:
        # Diagonal 1px barrier must completely disconnect under 4-connectivity.
        n = 12
        lab = np.full((n, n, 3), [50.0, 0.0, 0.0], dtype=np.float32)
        domain = np.ones((n, n), dtype=bool)
        barrier = np.eye(n, dtype=bool)
        seeds = np.zeros((n, n), dtype=np.uint8)
        seeds[1, 9] = 1
        seeds[9, 1] = 2

        labels, margin = partition(lab, domain, seeds, barrier)

        expected = np.zeros((n, n), dtype=np.uint8)
        expected[1, 9] = 1
        expected[9, 1] = 2
        self.assertTrue(np.array_equal(labels, expected))
        self.assertTrue(np.all(labels[barrier] == 0))
        self.assertTrue(np.all(margin[barrier] == 0.0))

        # Partial vertical barrier with a bottom gap: path must route around, not across.
        h, w = 15, 15
        lab2 = np.full((h, w, 3), [65.0, 5.0, -5.0], dtype=np.float32)
        domain2 = np.ones((h, w), dtype=bool)
        barrier2 = np.zeros((h, w), dtype=bool)
        barrier2[:13, 7] = True
        seeds2 = np.zeros((h, w), dtype=np.uint8)
        seeds2[1, 6] = 1  # Immediately left of the barrier near top
        seeds2[1, 12] = 2  # Further right on the right side of the barrier

        labels2, margin2 = partition(lab2, domain2, seeds2, barrier2)

        self.assertTrue(np.all(labels2[barrier2] == 0))
        self.assertTrue(np.all(margin2[barrier2] == 0.0))
        # (1, 8) is only 2 pixels across the barrier from seed 1, but must be reached
        # around the gap (distance 26) vs distance 4 from seed 2 -> must be class 2.
        self.assertEqual(int(labels2[1, 8]), 2)
        self.assertGreater(float(margin2[1, 8]), 0.5)
        # Pixel just left of the barrier stays class 1.
        self.assertEqual(int(labels2[1, 6]), 1)

    def test_symmetric_seed_swap_and_immutability(self) -> None:
        h, w = 32, 40
        yy, xx = np.mgrid[0:h, 0:w]
        lab = np.stack(
            [
                45.0 + 30.0 * (xx > (20.0 + 4.0 * np.cos(yy / 5.0))),
                12.0 * np.sin(xx / 7.0),
                -10.0 * np.cos(yy / 6.0),
            ],
            axis=-1,
        ).astype(np.float32)
        domain = np.ones((h, w), dtype=bool)
        domain[:, 30] = False  # Separate a single-class island on the right
        barrier = np.zeros((h, w), dtype=bool)
        barrier[6:22, 15] = True

        seeds = np.zeros((h, w), dtype=np.uint8)
        seeds[5, 4] = 1
        seeds[26, 25] = 2
        seeds[10, 35] = 1  # Single-class island seed

        seeds_swapped = np.where(seeds == 1, 2, np.where(seeds == 2, 1, 0)).astype(np.uint8)

        # Ensure read-only inputs work and are never mutated.
        lab_ro = lab.copy()
        domain_ro = domain.copy()
        seeds_ro = seeds.copy()
        barrier_ro = barrier.copy()
        for arr in (lab_ro, domain_ro, seeds_ro, barrier_ro):
            arr.setflags(write=False)

        labels_a, margin_a = partition(lab_ro, domain_ro, seeds_ro, barrier_ro)
        labels_b, margin_b = partition(lab, domain, seeds_swapped, barrier)

        expected_swapped = np.where(labels_a == 1, 2, np.where(labels_a == 2, 1, 0)).astype(np.uint8)
        self.assertTrue(np.array_equal(labels_b, expected_swapped))
        self.assertTrue(np.array_equal(margin_b, margin_a))

    def test_empty_and_max_side_edge_cases(self) -> None:
        # Empty domain (all False) returns zeros cleanly.
        lab = np.zeros((8, 8, 3), dtype=np.float32)
        domain = np.zeros((8, 8), dtype=bool)
        seeds = np.zeros((8, 8), dtype=np.uint8)
        barrier = np.zeros((8, 8), dtype=bool)
        labels, margin = partition(lab, domain, seeds, barrier)
        self.assertTrue(np.all(labels == 0))
        self.assertTrue(np.all(margin == 0.0))

        # Exact max window side (1 x 640) is accepted.
        lab_strip = np.full((1, MAX_WINDOW_SIDE, 3), [50.0, 0.0, 0.0], dtype=np.float32)
        dom_strip = np.ones((1, MAX_WINDOW_SIDE), dtype=bool)
        bar_strip = np.zeros((1, MAX_WINDOW_SIDE), dtype=bool)
        seed_strip = np.zeros((1, MAX_WINDOW_SIDE), dtype=np.uint8)
        seed_strip[0, 0] = 1
        seed_strip[0, MAX_WINDOW_SIDE - 1] = 2
        labels_s, margin_s = partition(lab_strip, dom_strip, seed_strip, bar_strip)
        self.assertEqual(labels_s.shape, (1, MAX_WINDOW_SIDE))
        self.assertTrue(np.all(labels_s[0, : MAX_WINDOW_SIDE // 2] == 1))
        self.assertTrue(np.all(labels_s[0, MAX_WINDOW_SIDE // 2 :] == 2))
        self.assertTrue(np.all(margin_s > 0.0))

    def test_invalid_inputs(self) -> None:
        lab = np.zeros((8, 8, 3), dtype=np.float32)
        domain = np.ones((8, 8), dtype=bool)
        seeds = np.zeros((8, 8), dtype=np.uint8)
        barrier = np.zeros((8, 8), dtype=bool)

        # Wrong lab shape / channels / empty
        with self.assertRaises(ValueError):
            partition(np.zeros((8, 8), dtype=np.float32), domain, seeds, barrier)
        with self.assertRaises(ValueError):
            partition(np.zeros((8, 8, 4), dtype=np.float32), domain, seeds, barrier)
        with self.assertRaises(ValueError):
            partition(
                np.zeros((0, 8, 3), dtype=np.float32),
                np.zeros((0, 8), dtype=bool),
                np.zeros((0, 8), dtype=np.uint8),
                np.zeros((0, 8), dtype=bool),
            )

        # Shape mismatch on masks/seeds
        with self.assertRaises(ValueError):
            partition(lab, np.ones((8, 7), dtype=bool), seeds, barrier)
        with self.assertRaises(ValueError):
            partition(lab, domain, np.zeros((7, 8), dtype=np.uint8), barrier)
        with self.assertRaises(ValueError):
            partition(lab, domain, seeds, np.zeros((8, 8, 1), dtype=bool))

        # Exceeds max window side (640)
        with self.assertRaises(ValueError):
            partition(
                np.zeros((1, MAX_WINDOW_SIDE + 1, 3), dtype=np.float32),
                np.ones((1, MAX_WINDOW_SIDE + 1), dtype=bool),
                np.zeros((1, MAX_WINDOW_SIDE + 1), dtype=np.uint8),
                np.zeros((1, MAX_WINDOW_SIDE + 1), dtype=bool),
            )
        with self.assertRaises(ValueError):
            partition(
                np.zeros((MAX_WINDOW_SIDE + 1, 1, 3), dtype=np.float32),
                np.ones((MAX_WINDOW_SIDE + 1, 1), dtype=bool),
                np.zeros((MAX_WINDOW_SIDE + 1, 1), dtype=np.uint8),
                np.zeros((MAX_WINDOW_SIDE + 1, 1), dtype=bool),
            )

        # Invalid dtypes
        with self.assertRaises(ValueError):
            partition(np.zeros((8, 8, 3), dtype=np.uint8), domain, seeds, barrier)
        with self.assertRaises(ValueError):
            partition(lab, np.ones((8, 8), dtype=np.uint8), seeds, barrier)
        with self.assertRaises(ValueError):
            partition(lab, domain, seeds, np.zeros((8, 8), dtype=np.uint8))
        with self.assertRaises(ValueError):
            partition(lab, domain, np.zeros((8, 8), dtype=np.float32), barrier)

        # Invalid seed values
        bad_seeds = seeds.copy()
        bad_seeds[2, 2] = 3
        with self.assertRaises(ValueError):
            partition(lab, domain, bad_seeds, barrier)

        neg_seeds = np.zeros((8, 8), dtype=np.int8)
        neg_seeds[2, 2] = -1
        with self.assertRaises(ValueError):
            partition(lab, domain, neg_seeds, barrier)

        # Seed outside domain
        dom_hole = domain.copy()
        dom_hole[3, 3] = False
        seed_outside = seeds.copy()
        seed_outside[3, 3] = 1
        with self.assertRaises(ValueError):
            partition(lab, dom_hole, seed_outside, barrier)

        # Seed on barrier
        bar_hit = barrier.copy()
        bar_hit[4, 4] = True
        seed_on_bar = seeds.copy()
        seed_on_bar[4, 4] = 2
        with self.assertRaises(ValueError):
            partition(lab, domain, seed_on_bar, bar_hit)

        # Non-finite Lab inside domain (NaN and Inf)
        lab_nan = lab.copy()
        lab_nan[1, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            partition(lab_nan, domain, seeds, barrier)

        lab_inf = lab.copy()
        lab_inf[2, 2, 1] = np.inf
        with self.assertRaises(ValueError):
            partition(lab_inf, domain, seeds, barrier)


if __name__ == "__main__":
    unittest.main()
