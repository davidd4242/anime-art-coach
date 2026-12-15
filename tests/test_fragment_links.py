"""Unit tests for visible same-material fragment interface measurement."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import visible_parts
from character_kit.fragment_links import (
    MAX_SAMPLES,
    REASONS,
    VALID_MATERIALS,
    measure_links,
)

REQUIRED_KEYS = {
    "parts",
    "material",
    "support",
    "continuity",
    "barrier",
    "gap",
    "confidence",
    "reason",
}


def _blank(h: int, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    owners = np.zeros((h, w), dtype=np.uint16)
    material = np.zeros((h, w), dtype=np.uint8)
    lab = np.zeros((h, w, 3), dtype=np.float32)
    ink = np.zeros((h, w), dtype=bool)
    return owners, material, lab, ink


class FragmentLinksTests(unittest.TestCase):
    def _assert_valid_record(self, row: dict[str, object]) -> None:
        self.assertEqual(set(row.keys()), REQUIRED_KEYS)
        parts = row["parts"]
        self.assertIsInstance(parts, list)
        self.assertEqual(len(parts), 2)
        a, b = parts
        self.assertIs(type(a), int)
        self.assertIs(type(b), int)
        self.assertGreater(a, 0)
        self.assertLess(a, b)

        mat = row["material"]
        self.assertIs(type(mat), int)
        self.assertIn(mat, VALID_MATERIALS)

        support = row["support"]
        self.assertIs(type(support), int)
        self.assertGreaterEqual(support, 0)
        self.assertLessEqual(support, MAX_SAMPLES)

        for key in ("continuity", "barrier", "gap", "confidence"):
            val = row[key]
            self.assertIs(type(val), float)
            self.assertTrue(math.isfinite(val))
        for key in ("continuity", "barrier", "confidence"):
            self.assertGreaterEqual(row[key], 0.0)
            self.assertLessEqual(row[key], 1.0)
        self.assertLessEqual(row["continuity"] + row["barrier"], 1.0 + 1e-9)
        self.assertGreaterEqual(row["gap"], 0.0)

        reason = row["reason"]
        self.assertIs(type(reason), str)
        self.assertIn(reason, REASONS)

    def test_continuous_same_color_gradient(self) -> None:
        # Steep axis-aligned Lab gradient where naive near sampling exceeds DELTA_CLOSE.
        owners, material, lab, ink = _blank(48, 48)
        owners[:, :24] = 1
        owners[:, 24:] = 2
        material[:] = visible_parts.CLOTH
        xs = np.arange(48, dtype=np.float32)[None, :]
        lab[..., 0] = 10.0 + 1.8 * xs
        lab[..., 1] = 15.0 - 0.2 * xs
        lab[..., 2] = -8.0

        rows = measure_links(owners, material, lab, ink, pen=3.0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self._assert_valid_record(row)
        self.assertEqual(json.loads(json.dumps(rows, allow_nan=False)), rows)
        self.assertEqual(row["parts"], [1, 2])
        self.assertEqual(row["material"], visible_parts.CLOTH)
        self.assertEqual(row["support"], 48)
        self.assertEqual(row["continuity"], 1.0)
        self.assertEqual(row["barrier"], 0.0)
        self.assertLess(row["gap"], 0.5)
        self.assertGreaterEqual(row["confidence"], 0.95)
        self.assertEqual(row["reason"], "continuous_surface")

        # Diagonal continuous gradient on hair.
        owners_d, material_d, lab_d, ink_d = _blank(64, 64)
        yy, xx = np.indices((64, 64))
        owners_d[:] = np.where((xx + yy) < 64, 3, 7).astype(np.uint16)
        material_d[:] = visible_parts.HAIR
        lab_d[..., 0] = (35.0 + 0.45 * (xx + yy)).astype(np.float32)
        lab_d[..., 1] = (10.0 + 0.10 * (xx + yy)).astype(np.float32)
        lab_d[..., 2] = -15.0

        rows_d = measure_links(owners_d, material_d, lab_d, ink_d, pen=2.0)
        self.assertEqual(len(rows_d), 1)
        row_d = rows_d[0]
        self._assert_valid_record(row_d)
        self.assertEqual(row_d["parts"], [3, 7])
        self.assertEqual(row_d["material"], visible_parts.HAIR)
        self.assertGreater(row_d["support"], 40)
        self.assertEqual(row_d["continuity"], 1.0)
        self.assertEqual(row_d["barrier"], 0.0)
        self.assertLess(row_d["gap"], 0.5)
        self.assertGreaterEqual(row_d["confidence"], 0.95)
        self.assertEqual(row_d["reason"], "continuous_surface")

    def test_ink_separated_and_crossing_hair_strands(self) -> None:
        # Same-color cloth seam with 2px ink line + 1px anti-aliased fringe on each side.
        owners, material, lab, ink = _blank(64, 64)
        owners[:, :32] = 1
        owners[:, 32:] = 2
        material[:] = visible_parts.CLOTH
        lab[:] = (75.0, 20.0, 15.0)
        ink[:, 31:33] = True
        lab[:, 31:33] = (10.0, 0.0, 0.0)
        lab[:, 30] = (42.5, 10.0, 7.5)
        lab[:, 33] = (42.5, 10.0, 7.5)

        rows = measure_links(owners, material, lab, ink, pen=2.0)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self._assert_valid_record(row)
        self.assertEqual(row["support"], 64)
        self.assertEqual(row["continuity"], 0.0)
        self.assertEqual(row["barrier"], 1.0)
        self.assertLess(row["gap"], 1.0)
        self.assertEqual(row["confidence"], 0.0)
        self.assertEqual(row["reason"], "ink_barrier")

        # Same-color crossing hair locks separated by a 1px diagonal ink line shifted inside lock 1.
        owners_h, material_h, lab_h, ink_h = _blank(64, 64)
        yy, xx = np.indices((64, 64))
        owners_h[:] = np.where((xx + yy) < 64, 1, 2).astype(np.uint16)
        material_h[:] = visible_parts.HAIR
        lab_h[:] = (60.0, 14.0, -12.0)
        ink_h[:] = (xx + yy) == 62
        lab_h[ink_h] = (8.0, 0.0, 0.0)

        row_h = measure_links(owners_h, material_h, lab_h, ink_h, pen=2.0)[0]
        self._assert_valid_record(row_h)
        self.assertGreater(row_h["support"], 40)
        self.assertEqual(row_h["continuity"], 0.0)
        self.assertEqual(row_h["barrier"], 1.0)
        self.assertLess(row_h["gap"], 1.0)
        self.assertEqual(row_h["confidence"], 0.0)
        self.assertEqual(row_h["reason"], "ink_barrier")

        # Partial/broken ink (half of seam inked) still suppresses confidence sharply.
        ink_part = np.zeros((64, 64), dtype=bool)
        ink_part[:32, 31:33] = True
        lab_part = np.full((64, 64, 3), (75.0, 20.0, 15.0), dtype=np.float32)
        lab_part[ink_part] = (10.0, 0.0, 0.0)
        row_part = measure_links(owners, material, lab_part, ink_part, pen=2.0)[0]
        self._assert_valid_record(row_part)
        self.assertAlmostEqual(row_part["barrier"], 0.5, places=3)
        self.assertEqual(row_part["confidence"], 0.0)
        self.assertEqual(row_part["reason"], "ink_barrier")

    def test_separated_regions_and_third_object_blocking(self) -> None:
        # Separated by background / transparent gap.
        owners, material, lab, ink = _blank(48, 60)
        owners[8:40, 8:25] = 1
        owners[8:40, 26:44] = 2
        material[owners > 0] = visible_parts.HAIR
        lab[owners > 0] = (65.0, 10.0, 10.0)
        self.assertEqual(measure_links(owners, material, lab, ink, pen=1.5), [])

        # Separated by a third object of another material.
        owners[8:40, 25:26] = 3
        material[owners == 3] = visible_parts.CLOTH
        self.assertEqual(measure_links(owners, material, lab, ink, pen=1.5), [])

        # Diagonal-only (8-connected, not 4-connected) touch produces no link.
        owners_d, material_d, lab_d, ink_d = _blank(32, 32)
        owners_d[4:16, 4:16] = 1
        owners_d[16:28, 16:28] = 2
        material_d[owners_d > 0] = visible_parts.CLOTH
        lab_d[owners_d > 0] = (70.0, 5.0, 5.0)
        self.assertEqual(measure_links(owners_d, material_d, lab_d, ink_d, pen=1.5), [])

        # 1px thin sliver backed by a third object: no interior sample, never reads object 3.
        owners_t, material_t, lab_t, ink_t = _blank(36, 48)
        owners_t[6:30, 4:20] = 3
        owners_t[6:30, 20:21] = 1
        owners_t[6:30, 21:40] = 2
        material_t[owners_t == 3] = visible_parts.ARM
        material_t[(owners_t == 1) | (owners_t == 2)] = visible_parts.CLOTH
        lab_t[owners_t == 3] = (15.0, 80.0, -70.0)
        lab_t[owners_t == 1] = (70.0, 10.0, 10.0)
        lab_t[owners_t == 2] = (70.0, 10.0, 10.0)

        rows_t = measure_links(owners_t, material_t, lab_t, ink_t, pen=2.0)
        self.assertEqual(len(rows_t), 1)
        row_t = rows_t[0]
        self._assert_valid_record(row_t)
        self.assertEqual(row_t["parts"], [1, 2])
        self.assertEqual(row_t["support"], 0)
        self.assertEqual(row_t["continuity"], 0.0)
        self.assertEqual(row_t["barrier"], 0.0)
        self.assertEqual(row_t["gap"], 0.0)
        self.assertEqual(row_t["confidence"], 0.0)
        self.assertEqual(row_t["reason"], "no_support")

        # OUT and UNKNOWN materials are excluded even when owners are 4-adjacent.
        owners_u, material_u, lab_u, ink_u = _blank(32, 32)
        owners_u[:, :16] = 1
        owners_u[:, 16:] = 2
        material_u[:] = visible_parts.UNKNOWN
        lab_u[:] = (60.0, 0.0, 0.0)
        self.assertEqual(measure_links(owners_u, material_u, lab_u, ink_u, pen=1.5), [])

    def test_independent_same_color_objects(self) -> None:
        # 1) Same-color ornament (TRIM) sitting on same-color dress (CLOTH): different materials.
        owners, material, lab, ink = _blank(64, 64)
        owners[:, :] = 1
        owners[20:44, 20:44] = 2
        material[owners == 1] = visible_parts.CLOTH
        material[owners == 2] = visible_parts.TRIM
        lab[:] = (72.0, 18.0, 12.0)
        self.assertEqual(measure_links(owners, material, lab, ink, pen=2.0), [])

        # 2) Same-color same-material independent object with painterly dark crease (no binary ink).
        owners_c, material_c, lab_c, ink_c = _blank(64, 64)
        owners_c[:, :32] = 1
        owners_c[:, 32:] = 2
        material_c[:] = visible_parts.TRIM
        lab_c[:] = (75.0, 15.0, 10.0)
        lab_c[:, 31:33] = (42.0, 10.0, 8.0)

        row_c = measure_links(owners_c, material_c, lab_c, ink_c, pen=2.0)[0]
        self._assert_valid_record(row_c)
        self.assertEqual(row_c["support"], 64)
        self.assertEqual(row_c["continuity"], 0.0)
        self.assertEqual(row_c["barrier"], 1.0)
        self.assertLess(row_c["gap"], 1.0)
        self.assertEqual(row_c["confidence"], 0.0)
        self.assertEqual(row_c["reason"], "seam_barrier")

        # 3) Same-color independent ornaments grazing at a 2px pinch contact (no ink).
        owners_g, material_g, lab_g, ink_g = _blank(52, 92)
        owners_g[4:44, 4:44] = 1
        owners_g[4:44, 45:85] = 2
        owners_g[22:24, 44] = 1
        material_g[owners_g > 0] = visible_parts.TRIM
        lab_g[owners_g > 0] = (72.0, 18.0, 12.0)

        row_g = measure_links(owners_g, material_g, lab_g, ink_g, pen=2.0)[0]
        self._assert_valid_record(row_g)
        self.assertEqual(row_g["support"], 2)
        self.assertLess(row_g["confidence"], 0.25)
        self.assertEqual(row_g["reason"], "weak_contact")

        # 4) Identical global palette but locally reversed colors across seam -> color barrier.
        owners_r, material_r, lab_r, ink_r = _blank(64, 64)
        owners_r[:, :32] = 1
        owners_r[:, 32:] = 2
        material_r[:] = visible_parts.CLOTH
        lab_r[:32, :32] = (55.0, 60.0, 40.0)
        lab_r[32:, :32] = (45.0, -20.0, -50.0)
        lab_r[:32, 32:] = (45.0, -20.0, -50.0)
        lab_r[32:, 32:] = (55.0, 60.0, 40.0)

        row_r = measure_links(owners_r, material_r, lab_r, ink_r, pen=2.0)[0]
        self._assert_valid_record(row_r)
        self.assertEqual(row_r["continuity"], 0.0)
        self.assertEqual(row_r["barrier"], 1.0)
        self.assertGreater(row_r["gap"], 80.0)
        self.assertEqual(row_r["confidence"], 0.0)
        self.assertEqual(row_r["reason"], "color_barrier")

    def test_determinism_sample_cap_no_mutation_and_validation(self) -> None:
        owners, material, lab, ink = _blank(300, 60)
        owners[10:290, 4:30] = 4
        owners[10:290, 30:56] = 9
        material[owners > 0] = visible_parts.HAIR
        lab[owners > 0] = (68.0, 12.0, -8.0)

        owners_orig = owners.copy()
        material_orig = material.copy()
        lab_orig = lab.copy()
        ink_orig = ink.copy()

        first = measure_links(owners, material, lab, ink, pen=2.0)
        second = measure_links(owners, material, lab, ink, pen=2.0)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)
        self._assert_valid_record(first[0])
        self.assertEqual(first[0]["parts"], [4, 9])
        self.assertEqual(first[0]["support"], MAX_SAMPLES)
        self.assertEqual(first[0]["reason"], "continuous_surface")

        # Never merges or mutates caller arrays.
        self.assertTrue(np.array_equal(owners, owners_orig))
        self.assertTrue(np.array_equal(material, material_orig))
        self.assertTrue(np.array_equal(lab, lab_orig))
        self.assertTrue(np.array_equal(ink, ink_orig))

        with self.assertRaises(ValueError):
            measure_links(owners, material, lab, ink, pen=0.0)
        with self.assertRaises(ValueError):
            measure_links(owners, material, lab, ink, pen=float("nan"))
        with self.assertRaises(ValueError):
            measure_links(owners, material[:10, :10], lab, ink, pen=1.0)
        with self.assertRaises(ValueError):
            measure_links(owners, material, lab[:, :, :2], ink, pen=1.0)
        with self.assertRaises(ValueError):
            measure_links(owners, material, lab, ink[:10, :10], pen=1.0)
        with self.assertRaises(ValueError):
            measure_links(
                np.full((8, 8), -1, dtype=np.int32),
                np.zeros((8, 8), dtype=np.uint8),
                np.zeros((8, 8, 3), dtype=np.float32),
                np.zeros((8, 8), dtype=bool),
                pen=1.0,
            )


if __name__ == "__main__":
    unittest.main()
