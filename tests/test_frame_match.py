"""Registration controls with known coordinates. No user photos or private paths."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import frame_match as fm
from character_kit.target_view import prepare
from studio_grid import Grid


def panel(seed=17):
    rng = np.random.default_rng(seed)
    data = np.full((336, 296, 4), [247, 226, 231, 255], "u1")
    for k in range(50):
        x, y = map(int, rng.integers(0, 315, size=2))
        color = [*map(int, rng.integers(35, 190, size=3)), 255]
        cv2.circle(data, (x, y), int(rng.integers(3, 29)), color, -1 if k % 2 else 2)
    return data


class Registration(unittest.TestCase):
    def setUp(self):
        self.raw = panel()
        self.box = [74, 93, 205, 222]
        self.target = self.raw[93:222, 74:205].copy()

    def test_screenshot_at_known_scales(self):
        for size in ((131, 129), (234, 230), (86, 85)):
            with self.subTest(size=size):
                shot = cv2.resize(self.target, size, interpolation=cv2.INTER_AREA)
                status, candidates, _ = fm.match(self.raw, shot)
                self.assertEqual(status, "matched")
                self.assertGreater(fm._iou(candidates[0]["box"], self.box), 0.94)

    def test_jpeg_and_ring(self):
        shot = cv2.resize(self.target, (325, 320))
        cv2.ellipse(shot, (155, 158), (105, 71), 12, 0, 360, (13, 90, 247, 255), 4)
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(shot, cv2.COLOR_RGBA2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        jpg = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGBA)
        state, records, ring = fm.match(self.raw, jpg, marked=True)
        self.assertEqual(state, "matched")
        self.assertGreater(fm._iou(records[0]["box"], self.box), 0.94)
        self.assertTrue(ring["mask"][158, 155])
        self.assertFalse(ring["mask"][1, 1])

    def test_natural_coloured_circle_is_not_a_mark(self):
        cv2.circle(self.raw, (140, 154), 34, (252, 35, 55, 255), 2)
        self.assertEqual(fm.match(self.raw, self.raw[93:222, 74:205], marked=True)[0], "unverified_ring")

    def test_repeated_decoration_requires_location(self):
        repeated = np.concatenate((self.raw, self.raw), axis=1)
        status, rows, ring = fm.match(repeated, self.target)
        self.assertEqual(status, "multiple_matches")
        self.assertGreaterEqual(len(rows), 2)
        self.assertIsNone(ring)

    def test_two_annotations_cannot_be_merged(self):
        shot = cv2.resize(self.target, (260, 260))
        for x in (64, 190):
            cv2.circle(shot, (x, 130), 44, (20, 82, 252, 255), 3)
        state, _, ring = fm.match(self.raw, shot, marked=True)
        self.assertIn(state, ("multiple_rings", "no_match"))
        self.assertIsNone(ring)

    def test_a_uniform_match_is_not_identifiable(self):
        shot = np.full((80, 70, 4), 255, "u1")
        self.assertEqual(fm.match(self.raw, shot)[0], "insufficient_detail")

    def test_unrelated_and_mirrored_views_fail(self):
        for patch in (panel(38)[48:188, 50:210], self.target[:, ::-1]):
            self.assertNotEqual(fm.match(self.raw, patch)[0], "matched")

    def test_transparent_rgb_does_not_explain_a_match(self):
        shot = self.target.copy()
        shot[:, :, 3] = 0
        self.assertEqual(fm.match(self.raw, shot)[0], "insufficient_detail")

    def test_same_geometry_with_wrong_colours(self):
        shot = self.target.copy()
        shot[:, :, :3] //= 2
        self.assertNotEqual(fm.match(self.raw, shot)[0], "matched")

    def test_window_preserves_offset(self):
        framed = np.pad(self.target, ((65, 40), (5, 12), (0, 0)))
        state, meta, _ = fm.locate(self.raw, framed, window=[5, 65, 136, 194])
        self.assertEqual(state, "matched")
        self.assertEqual(meta["matches"][0]["box"], self.box)
        with self.assertRaises(ValueError):
            fm.locate(self.raw, framed, window=[0, 0, 700, 700])

    def test_cut_off_arcs_are_marked_partial(self):
        shot = np.zeros((250, 270, 3), "u1")
        cv2.ellipse(shot, (135, 115), (152, 85), 0, 0, 360, (2, 72, 244), 4)
        rings = fm._ring(shot)
        self.assertEqual(len(rings), 1)
        self.assertTrue(rings[0]["clipped"])
        self.assertTrue(rings[0]["mask"][115, 135])

    def test_viewer_ellipse_and_point_are_both_hard_bounds(self):
        view = SimpleNamespace(size=(296, 336), grid=Grid(296, 336))
        args = {"viewport": [50, 50, 250, 250], "screen_size": [400, 400], "circle": [200, 200, 50]}
        status, _, mask = prepare(view, **args, point=[150, 150])
        self.assertEqual(status, "matched")
        self.assertTrue(mask[150, 150])
        self.assertFalse(mask[150, 176])
        self.assertEqual(prepare(view, **args, point=[15, 15])[0], "conflicting_hints")
        self.assertEqual(prepare(view, **args, grid="A1")[0], "conflicting_hints")

    def test_invalid_combinations(self):
        view = SimpleNamespace(size=(296, 336), grid=Grid(296, 336))
        for hints in (
            {"viewport": [1, 1, 20, 20]},
            {"marked": True},
            {"circle": [1, 1, 2], "ellipse": [1, 1, 2, 3]},
            {"point": [0, -1]},
            {"circle": [2, 2, 0]},
            {"circle": [12, 4, np.inf]},
        ):
            with self.subTest(hints=hints), self.assertRaises(ValueError):
                prepare(view, **hints)


if __name__ == "__main__":
    unittest.main()
