"""Regression tests for separate observation, localization and local repair."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import svg_repair
from character_kit import (
    colour_cards,
    colour_jobs,
    colour_localize,
    colourspace,
    host_trial,
)


def crossing():
    src = np.full((130, 164, 4), (199, 46, 50, 255), "u1")
    src[:, 82:86, :3] = 5
    src[:, 86:, :3] = (226, 216, 205)
    clean = src.copy()
    src[50:86, 86:94, :3] = src[0, 0, :3]
    src[60:65, 76:97, :3] = 0
    clean[60:65, 76:97, :3] = 0
    return (
        src,
        clean,
        {
            "kind": "bleed",
            "box": [82, 42, 100, 93],
            "point": [90, 75],
            "receiver": [104, 76],
            "donor": [70, 72],
        },
    )


class LocalizeColour(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source, self.clean, self.options = crossing()
        self.src = self.root / "input.png"
        Image.fromarray(self.source).save(self.src)
        self.proposal = self.root / "proposal"

    def test_separate_permission_and_lock(self):
        obs = colour_localize.prepare(self.src, self.proposal, **self.options)
        self.assertIs(obs["authorizes_edit"], False)
        self.assertFalse((self.proposal / "result.png").exists())
        self.assertTrue((self.proposal / "outline.png").exists())
        original = colour_jobs.observe.digest(self.src)
        mask, _ = colour_localize.checked(self.source, original, self.proposal)
        self.assertTrue(mask[52, 89] and mask[79, 89])
        self.assertFalse(mask[60:65].any())
        self.assertFalse(mask[:, :86].any())
        lock = np.zeros(mask.shape, bool)
        lock[70:72, 86:94] = True
        colour_jobs._binary(self.root / "lock.png", lock)
        dest = self.root / "repair"
        info = colour_jobs.fix(self.src, dest, proposal=self.proposal, edit_lock=self.root / "lock.png")
        self.assertGreater(info["changed"], 0)
        for field in ("outside_pixels", "locked_pixels", "alpha_changes"):
            self.assertEqual(info[field], 0)
        out = colourspace.load(dest / "result.png").rgba
        changed = np.any(out != self.source, axis=2)
        np.testing.assert_array_equal(out[~mask | lock], self.source[~mask | lock])
        self.assertLess(np.median(np.abs(out[changed, :3].astype(int) - self.clean[changed, :3])), 3)
        svg = svg_repair.render((dest / "overlay.svg").read_text())
        np.testing.assert_array_equal(svg[..., 3] > 0, changed)
        self.assertEqual(original, colour_jobs.observe.digest(self.src))

    def test_horizontal_and_foreground(self):
        o = self.options
        expected, _ = colour_localize.locate(self.source, **o)
        mapper = {k: a[::-1] for k, a in o.items() if k in ("point", "donor", "receiver")}
        out, _ = colour_localize.locate(self.source.transpose(1, 0, 2), "bleed", [42, 82, 93, 100], **mapper)
        np.testing.assert_array_equal(expected, out.T)

    def test_tamper_source_mask_and_replay(self):
        obs = colour_localize.prepare(self.src, self.proposal, **self.options)
        with self.assertRaises(ValueError):
            colour_localize.checked(self.source, "xx", self.proposal)
        wrong = self.proposal / "proposal.png"
        colour_jobs._binary(wrong, np.ones(self.source.shape[:2], bool))
        obs["mask_sha256"] = colour_jobs.observe.digest(wrong)
        del obs["record_sha256"]
        obs["record_sha256"] = colour_cards._digest(obs)
        (self.proposal / "proposal.json").write_text(json.dumps(obs))
        with self.assertRaises(ValueError):
            colour_jobs.fix(self.src, self.root / "tampered", proposal=self.proposal)
        self.assertFalse((self.root / "tampered").exists())

    def test_reject_inconsistent_witnesses_and_unmarked_surface(self):
        for changes in [
            {"box": [-1, 42, 101, 92]},
            {"receiver": [90, 75]},
            {"receiver": [100, 75], "donor": [99, 70]},
            {"point": [90.0, 75]},
            {"point": [True, False]},
            {"donor": None},
            {"kind": "spot"},
            {"box": []},
        ]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                colour_localize.locate(self.source, **{**self.options, **changes})
        with self.assertRaises(ValueError):
            colour_localize.locate(self.clean, **self.options)
        translucent = self.source.copy()
        translucent[75, 90, 3] = 0
        with self.assertRaises(ValueError):
            colour_localize.locate(translucent, **self.options)
        with self.assertRaises(ValueError):
            host_trial.repair(self.source, np.zeros(self.source.shape[:2], bool), [104, 76], [70, 72])

    def test_reject_mixed_approval(self):
        for kw in [
            {"candidate": "x"},
            {"mask": self.src},
            {"review_dir": self.root},
            {"kind": "spot"},
            {"receiver": [76, 20]},
        ]:
            with self.subTest(args=kw), self.assertRaises(ValueError):
                colour_jobs.fix(self.src, self.root / "mixed", proposal=self.proposal, **kw)

    def test_tint_and_intact_ridge(self):
        paint = np.full_like(self.source, (198, 80, 80, 255))
        paint[40:58, 70:90, :3] = (100, 85, 160)
        paint[15:65, 81, :3] = 0
        m, _ = colour_localize.locate(paint, "spot", [64, 37, 97, 61], [74, 48], [53, 39])
        self.assertTrue(m[46, 74])
        self.assertFalse(m[:, 81:].any())

    def test_black_and_white_matte_is_indeterminate(self):
        black = np.zeros((5, 6, 3), "u1")
        ink = np.ones((5, 6), bool)
        self.assertIsNone(
            colour_localize.ink_matte(black, ink, np.array([30.0, 0, 0]), np.array([80.0, 0, 0]))
        )


if __name__ == "__main__":
    unittest.main()
