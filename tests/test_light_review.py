"""Optical disagreement must never lift a mask or override a protected feature."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import light_review as lights
from character_kit import visible_parts
from test_reading_review import plate


class TestOptics(unittest.TestCase):
    def setUp(self):
        self.raw, self.fields = plate()
        self.audit = {
            "decision": np.full(self.raw.shape[:2], 2, "u1"),
            "stroke_id": np.zeros(self.raw.shape[:2], "u2"),
        }
        self.mask = np.zeros(self.raw.shape[:2], bool)
        self.mask[37:56, 65:68] = True
        self.raw[self.mask] = [248, 239, 236, 255]

    def check(self):
        keep = self.audit["decision"].copy()
        old = self.raw.copy()
        ids, labels = lights.examine(self.raw, self.fields, self.audit, 1.65)
        self.assertTrue(np.array_equal(old, self.raw))
        self.assertTrue(np.array_equal(keep, self.audit["decision"]))
        self.assertFalse(any(row["authorizes_edit"] for row in labels))
        return ids, labels

    def test_optical_signal_is_not_a_semantic_decision(self):
        self.fields["lock_id"][40:42, :] = 0
        ids, rows = self.check()
        self.assertTrue(np.array_equal(ids > 0, self.mask))
        self.assertEqual(rows[0]["previous_decision"], "uncertain")
        self.assertIn(0, rows[0]["tracks"])

    def test_graded_rim(self):
        self.raw[:, :, 1] += np.arange(self.raw.shape[1], dtype="u1")[None, :] // 12
        ids, rows = self.check()
        self.assertTrue(np.array_equal(ids > 0, self.mask))
        self.assertLess(rows[0]["rim_error_p80"], 0.02)

    def test_alpha_and_material_boundary(self):
        for field in ("part_id", "material", "feature_id", "motif_id"):
            old = self.fields[field].copy()
            self.fields[field][40:47, 65:68] = 4
            self.assertFalse(self.check()[0].any())
            self.fields[field] = old
        self.raw[40, 64, 3] = 0
        self.assertFalse(self.check()[0].any())

    def test_neutral_background_and_skin(self):
        self.fields["material"][:] = visible_parts.FACE
        self.assertFalse(self.check()[0].any())
        self.fields["material"][:] = visible_parts.HAIR
        self.raw[~self.mask] = [218, 212, 227, 255]
        self.assertFalse(self.check()[0].any())

    def test_aligned_continuation_after_a_colour_dip(self):
        self.raw[57:78, 65:68] = [247, 231, 226, 255]
        ids, rows = self.check()
        self.assertFalse(ids.any())
        self.assertTrue(all(r["evidence"] == "continuing_stroke" for r in rows))

    def test_cluster_of_light_dabs(self):
        for x in (54, 76):
            self.raw[37:56, x : x + 3] = [248, 239, 236, 255]
        ids, rows = self.check()
        self.assertFalse(ids.any())
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(r["evidence"] == "related_dabs" for r in rows))

    def test_end_width(self):
        for y in range(37, 56):
            if y <= 41 or y >= 51:
                self.raw[y, [65, 67]] = [214, 70, 94, 255]
        ids, rows = self.check()
        self.assertFalse(ids.any())
        self.assertEqual(rows[0]["evidence"], "tapered")


if __name__ == "__main__":
    unittest.main()
