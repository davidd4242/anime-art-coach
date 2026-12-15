"""End-to-end control cases for measured ink at three-surface contacts."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import junction_trace


def junction(size, width, offset=0):
    y, x = np.mgrid[:size, :size]
    x = x + 0.5 - size // 2
    y = y + 0.5 - size // 2
    ids = np.where(y < 0, 4, np.where(x < 0, 11, 17)).astype("u2")
    ink = (np.abs(y - offset) < width / 2) | ((np.abs(x) < width / 2) & (y >= 0))
    return ids, ink


class Samples(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": 1,
            "parts": [4, 11],
            "banks": [[59, 63], [59, 64]],
            "box": [0, 0, 128, 128],
            "grid": "A1.a1",
        }
        self.owners, self.ink = junction(128, 4)

    def test_foreground_is_the_common_surface_of_the_continuous_arms(self):
        for turn in range(4):
            for scale in (1, 2):
                ids, ink = junction(128 * scale, 4 * scale)
                centre = np.array(ids.shape) // 2
                row = dict(self.row, box=[0, 0, *ids.shape], banks=[centre, centre])
                r = junction_trace.trace(np.rot90(ids, turn), np.rot90(ink, turn), row, 4 * scale)
                self.assertEqual(r["front"], 4, r)
                self.assertIn(r["reason"], ("through_contour", "ink_branch_continuity"))
                self.assertGreaterEqual(min(r["samples"]), 6)

    def test_owner_boundaries_are_insufficient_without_ink(self):
        for mask in (np.zeros_like(self.ink), self.ink & (np.indices(self.ink.shape)[0] < 68)):
            self.assertIsNone(junction_trace.trace(self.owners, mask, self.row, 4)["front"])

    def test_third_surface_and_paper_do_not_assert_a_front(self):
        row = dict(self.row, parts=[11, 17])
        self.assertIsNone(junction_trace.trace(self.owners, self.ink, row, 4)["front"])
        self.owners[self.owners == 17] = 0
        self.assertIsNone(junction_trace.trace(self.owners, self.ink, self.row, 4)["front"])

    def test_internal_crease_needs_only_two_owners_but_three_strokes(self):
        self.owners[self.owners == 17] = 11
        original = self.owners.copy()
        fit = junction_trace.trace(self.owners, self.ink, self.row, 4)
        self.assertEqual(fit["front"], 4, fit)
        self.assertEqual(fit["reason"], "ink_branch_continuity")
        np.testing.assert_array_equal(original, self.owners)
        self.ink[:, 62:66] = True
        self.assertIsNone(junction_trace.trace(self.owners, self.ink, self.row, 4)["front"])

    def test_existing_taper_is_an_abstention(self):
        view = {"paint": np.zeros_like(self.owners)}
        scene = SimpleNamespace(owners=self.owners, rows=[dict(self.row, bank_review={"taper": True})])
        result = junction_trace.audit(view, scene)
        self.assertEqual(result["outcomes"], {"pen_taper": 1})
        self.assertFalse(result["authorizes_edit"])
