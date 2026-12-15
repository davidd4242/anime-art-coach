"""Optical support is independent of numbering, projection and secondary mechanics."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_reading_review as scoring
from character_kit import structure_review as sr


class StructureReview(unittest.TestCase):
    @patch.object(
        sr,
        "read",
        return_value=[
            {"id": 7, "box": [0, 0, 70, 55], "pixels": 3000},
            {"id": 8, "box": [14, 53, 68, 158], "pixels": 4500},
        ],
    )
    def test_an_attachment_is_a_hypothesis_only_at_the_observed_edge(self, _read):
        contact = {
            "id": 1,
            "front": None,
            "parts": [7, 8],
            "families": ["cloth", "leg"],
            "box": [14, 52, 55, 56],
            "banks": [[40, 52], [40, 53]],
            "junction_votes": [0, 0],
            "depth_differences": [None, None],
            "grid": "A1.d3",
            "cue": "insufficient_support",
        }

        def guess(row, second=None):
            return sr.local_hypotheses(Path("."), {"contacts": [row]}, {}, [{"other_front": second}])

        self.assertEqual(guess(contact)[0]["front_family"], "cloth")
        self.assertIsNone(contact["front"])
        self.assertFalse(guess(contact, "leg"))
        self.assertFalse(guess(dict(contact, front=8)))
        self.assertFalse(guess(dict(contact, banks=[[40, 101], [40, 102]])))
        self.assertFalse(guess(dict(contact, cue="conflicting_cues")))

    def setUp(self):
        self.row = {
            "id": 4,
            "parts": [3, 6],
            "families": ["trim", "hair"],
            "front": 3,
            "banks": [[50, 51], [51, 51]],
            "state": "hypothesis",
        }
        self.other = {
            "id": 75,
            "parts": [4, 98],
            "families": ["hair", "trim"],
            "front": 98,
            "banks": [[24, 25], [25, 25]],
            "state": "hypothesis",
        }

    def review(self, *other):
        return next(sr.contacts([self.row], other, np.array([2, 2]), 3))

    def test_same_family_order_when_numbers_and_array_order_change(self):
        self.assertEqual(self.review(self.other)["status"], "consistent")
        swapped = dict(self.other, front=4)
        self.assertEqual(self.review(swapped)["status"], "order_reversal")
        self.assertEqual(self.review(dict(self.other, state="attachment"))["status"], "attachment_only")

    def test_never_complete_a_missing_order(self):
        self.row["front"] = None
        result = self.review(self.other)
        self.assertIsNone(result["front"])
        self.assertEqual(result["status"], "native_unresolved")

    def test_nearest_seam_and_radius(self):
        far = dict(self.other, banks=[[34, 35], [35, 35]])
        self.assertEqual(self.review(far)["status"], "missing_support")
        self.assertEqual(self.review(far, dict(self.other, front=4))["status"], "order_reversal")
        self.assertEqual(self.review(dict(self.other, families=["arm", "hair"]))["status"], "missing_support")

    def test_nearest_axis_takes_precedence_over_distant_alignment(self):
        primary = [{"id": 1, "axis": [[20, 40], [60, 40]]}]
        secondary = [{"id": 42, "axis": [[10, 24], [32, 24]]}, {"id": 41, "axis": [[20, 0], [20, 40]]}]
        row = next(sr.axes(primary, secondary, 2.0, 15, tracks=True))
        self.assertEqual(row["status"], "different_axis")
        self.assertEqual(next(sr.axes(primary, secondary[:1], 2.0, 15, tracks=True))["status"], "consistent")
        self.assertEqual(next(sr.axes(primary, [], 2.0, 15, tracks=True))["status"], "missing_support")

    def test_undirected_fold(self):
        a = [{"id": 13, "start": [0, 5], "end": [20, 5]}]
        b = [{"id": 87, "start": [10, 2], "end": [0, 2]}]
        self.assertEqual(next(sr.axes(a, b, 2.0, 2, tracks=False))["status"], "consistent")

    def test_independent_error_and_false_positive_denominators(self):
        samples = [
            {"hit": True, "priority": True},
            {"hit": True, "priority": False},
            {"hit": False, "priority": False},
            {"hit": False, "priority": True},
            {"hit": False, "priority": True},
        ]
        row = scoring.summary(samples)
        self.assertEqual((row["wrong"], row["warned_wrong"], row["warned_correct"]), (3, 2, 1))
        self.assertAlmostEqual(row["recall"], 2 / 3, places=5)
        self.assertEqual(row["false_positive_rate"], 0.5)
        self.assertEqual(row["quiet_error_rate"], 0.5)
        self.assertIsNone(scoring.summary(samples[:2])["recall"])
        self.assertIsNone(scoring.summary([])["precision"])


if __name__ == "__main__":
    unittest.main()
