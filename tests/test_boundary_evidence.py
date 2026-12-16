"""Synthetic checks for boundary_evidence: donor face | ink seam | receiver face."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.boundary_evidence import assess

H, W, PEN = 48, 64, 2
DON = np.array((60, -30, 35), np.float32)
REC = np.array((70, 25, 15), np.float32)
DONOR, RECEIVER = (10, 24), (50, 24)


def base():
    lab = np.empty((H, W, 3), np.float32)
    lab[:] = REC
    lab[:, :24] = DON
    ink = np.zeros((H, W), bool)
    ink[:, 24:26] = True
    lab[ink] = (10, 0, 0)
    return lab, np.zeros((H, W), bool), np.ones((H, W), bool), ink


def spill():
    """A half-ellipse past the seam whose donor share falls towards the receiver."""
    lab, mask, valid, ink = base()
    yy, xx = np.indices((H, W))
    depth = np.rint(10 * np.sqrt(np.clip(1 - ((yy - 24) / 10.0) ** 2, 0, 1)))
    mask[:] = (xx >= 26) & (xx < 26 + depth)
    alpha = 0.85 - 0.7 * (xx - 26) / np.maximum(depth - 1, 1)
    lab[mask] = REC + alpha[mask, None] * (DON - REC)
    return lab, mask, valid, ink


def pattern(name):
    lab, mask, valid, ink = base()
    if name == "detached_from_donor":  # donor-coloured motif far from the seam
        mask[20:28, 40:48] = True
        lab[mask] = DON
    elif name == "closed_outline":  # decoration closed by its own line
        ink[17:31, 26:36] = True
        mask[18:30, 27:35] = True
        ink[mask] = False
        lab[ink & ~base()[3]] = (10, 0, 0)
        lab[mask] = 0.5 * (DON + REC)
    elif name == "parallel_shadow":  # darker band of the receiver along the seam
        mask[10:38, 26:32] = True
        lab[mask] = REC - (15, 0, 0)
    elif name == "antialias_fringe":  # two-pixel blend beside the line
        mask[5:43, 26:28] = True
        lab[mask] = REC + np.where(np.indices((H, W))[1][mask, None] == 26, 0.66, 0.33) * (DON - REC)
    elif name == "foreign_colour":  # a belt of a third colour crossing the crop
        mask[:, 26:34] = True
        lab[mask] = (40, 0, -45)
    return lab, mask, valid, ink


TRANSFORMS = {
    "donor_left": (lambda a: a, lambda p: p),
    "donor_right": (lambda a: a[:, ::-1], lambda p: (W - 1 - p[0], p[1])),
    "donor_top": (lambda a: a.swapaxes(0, 1), lambda p: (p[1], p[0])),
}


class BoundaryEvidence(unittest.TestCase):
    def test_spill_in_several_orientations(self):
        for name, (image, point) in TRANSFORMS.items():
            with self.subTest(name):
                lab, mask, valid, ink = (np.ascontiguousarray(image(a)) for a in spill())
                before = [a.copy() for a in (lab, mask, valid, ink)]
                d, r = point(DONOR), point(RECEIVER)
                out = assess(lab, mask, valid, ink, PEN, d, r)
                self.assertEqual(out["state"], "spill", out["reason"])
                self.assertGreaterEqual(out["score"], 0.67)
                donor, receiver = out["donor"], out["receiver"]
                self.assertTrue(donor[d[1], d[0]] and receiver[r[1], r[0]])
                self.assertFalse(np.any(donor & receiver))
                self.assertFalse(np.any((donor | receiver) & (mask | ink | ~valid)))
                for a, b in zip((lab, mask, valid, ink), before, strict=True):
                    self.assertTrue(np.array_equal(a, b))

    def test_swapped_witnesses_are_not_a_spill(self):
        out = assess(*spill(), PEN, RECEIVER, DONOR)
        self.assertEqual((out["state"], out["reason"]), ("uncertain", "reversed_direction"))

    def test_normal_patterns_are_separate(self):
        for reason in (
            "detached_from_donor",
            "closed_outline",
            "parallel_shadow",
            "antialias_fringe",
            "foreign_colour",
        ):
            with self.subTest(reason):
                out = assess(*pattern(reason), PEN, DONOR, RECEIVER)
                self.assertEqual((out["state"], out["reason"]), ("separate", reason))
                self.assertLess(out["score"], 0.5)

    def test_missing_or_unusable_witness_is_uncertain(self):
        lab, mask, valid, ink = spill()
        cases = {
            "missing_witness": (None, RECEIVER),
            "bad_witness": ((30, 24), RECEIVER),  # inside the candidate
            "on_ink": ((24, 5), RECEIVER),
            "outside_crop": ((W, 0), RECEIVER),
        }
        for name, (d, r) in cases.items():
            with self.subTest(name):
                out = assess(lab, mask, valid, ink, PEN, d, r)
                self.assertEqual(out["state"], "uncertain")
                self.assertFalse(out["donor"].any() or out["receiver"].any())

    def test_malformed_inputs_raise(self):
        lab, mask, valid, ink = spill()
        args = {
            "lab": lab,
            "mask": mask,
            "valid": valid,
            "ink": ink,
            "pen": PEN,
            "donor_xy": DONOR,
            "receiver_xy": RECEIVER,
        }
        cases = {
            "lab_dtype": {"lab": lab.astype(np.float64)},
            "mask_dtype": {"mask": mask.astype(np.uint8)},
            "ink_shape": {"ink": ink[:-1]},
            "pen_zero": {"pen": 0},
            "pen_bool": {"pen": True},
            "float_witness": {"donor_xy": (10.0, 24)},
        }
        for name, change in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                assess(**{**args, **change})


if __name__ == "__main__":
    unittest.main()
