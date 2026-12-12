"""Independent checks for annotated, automatic and deliberately ambiguous cases."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from contour_repair import Trace, continuation
from eye_locator import eye_windows, faces, verified_files
from eye_study import analyze_eye, stability, study_windows
from paint_guards import structural_marks
from paint_study import detail_floor, read_studies
from studio_grid import Grid


def painting():
    im = np.full((78, 126, 3), 0.95, np.float32)
    cv2.ellipse(im, (62, 39), (23, 29), 0, 0, 360, (0.22, 0.64, 0.86), -1)
    cv2.ellipse(im, (62, 39), (23, 29), 0, 180, 360, (0.11, 0.24, 0.42), -1)
    cv2.ellipse(im, (62, 39), (7, 14), 0, 0, 360, (0.06, 0.08, 0.19), -1)
    cv2.circle(im, (52, 26), 5, (1.0, 1.0, 1.0), -1)
    return im


class PainterChecks(unittest.TestCase):
    def test_aggregate_series_and_avoid_leakage(self):
        def item(name, group, v):
            return {
                "schema": "paint-study-1",
                "source_sha256": name,
                "original_sha256": name + "-raw",
                "series": group,
                "materials": {"hair": {"glare_p90": v, "shade_p90": v}},
            }

        target = item("a", "g1", 1)
        refs = [
            item("a", "g1", 1),
            item("b", "g1", 4),
            item("c", "g2", 1),
            item("d", "g2", 1),
            item("e", "g3", 3),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "refs.json"
            path.write_text(json.dumps({"schema": "paint-library-1", "studies": refs}))
            library = read_studies([path, path])
            self.assertEqual(len(library), 5)
            for name in ("a", "a-raw"):
                target["source_sha256"] = name
                self.assertEqual(detail_floor(target, library, "hair", "glare"), (1.75, 2))
                self.assertEqual(detail_floor(target, library, "skin", "glare"), (1.0, 0))
            bad = item("x", "g4", float("nan"))
            path.write_text(json.dumps(bad))
            self.assertRaises(ValueError, read_studies, [path])

    def test_two_sides_and_blocked_colour(self):
        shade = np.full((50, 86), 0.85, np.float32)
        shade[:, :40] = 0.31
        subject = np.ones_like(shade, bool)
        signal = np.zeros_like(subject)
        signal[10:40, 39:42] = True
        keep, stats = structural_marks(shade, subject, signal, 6, False)
        self.assertTrue(keep[signal].all())
        self.assertGreater(stats["step_samples"], 0)
        # The dark pigment lies just outside the matte. Blurring it into the
        # eligible area used to reject the start of a legitimate highlight.
        subject[:, :40] = False
        signal[:] = False
        signal[10:40, 45:48] = True
        keep, stats = structural_marks(shade, subject, signal, 6, False)
        self.assertFalse(keep.any())
        self.assertEqual(stats["step_samples"], 0)

    def test_hair_ribbon_and_tiny_fleck(self):
        values = np.full((64, 80), 0.65, np.float32)
        signal = np.zeros_like(values, bool)
        signal[12:54, 18:21] = True
        signal[27:31, 39:42] = True
        allowed = np.ones_like(signal)
        for n in range(4):
            keep, stats = structural_marks(
                np.rot90(values, n), np.rot90(allowed, n), np.rot90(signal, n), 6, True
            )
            keep = np.rot90(keep, -n)
            self.assertTrue(keep[12:54, 18:21].all())
            self.assertFalse(keep[27:31, 39:42].any())
            self.assertEqual(stats["hair_samples"], 126)
        self.assertFalse(structural_marks(values, allowed, signal, 6, False)[0].any())

    def test_multiscale_iris(self):
        im = painting()
        rec, mask = analyze_eye(im)
        self.assertEqual(rec["status"], "iris")
        self.assertEqual(rec["spots"], 1)
        self.assertSetEqual(set(np.unique(mask)), set(range(6)))
        self.assertLess(rec["upper"], rec["lower"])
        self.assertAlmostEqual(rec["pupil"][0], 62.5, delta=2)
        flip, _ = analyze_eye(im[:, ::-1])
        double, _ = analyze_eye(cv2.resize(im, None, fx=2, fy=2))
        self.assertAlmostEqual(flip["pupil"][0] + rec["pupil"][0], 126, delta=2)
        np.testing.assert_allclose(np.array(double["pupil"]) / 2, rec["pupil"], atol=1)

    def test_repeatable_point_and_abstention(self):
        image = painting()
        rgb = np.pad(image, ((16, 16), (16, 16), (0, 0)), constant_values=0.95)
        box = (16, 16, 142, 94)
        point = analyze_eye(image)[0]["pupil"]
        stable = stability(rgb, None, box, np.add(point, 16).tolist())
        self.assertEqual(stable["views"], 7)
        self.assertEqual(stable["state"], "stable")
        self.assertEqual(stability(rgb, None, box, None)["state"], "inspect")
        self.assertEqual(stability(rgb, None, box, [110, 25])["state"], "inspect")
        self.assertEqual(stability(np.ones_like(rgb), None, box, None)["state"], "unresolved")

    def test_closed_or_blank(self):
        for kind in ("closed", "empty", "tiny"):
            im = np.full((78, 126, 3), 0.95, np.float32)
            if kind == "closed":
                cv2.ellipse(im, (62, 61), (35, 23), 0, 190, 350, (0.16, 0.11, 0.22), 5)
            if kind == "tiny":
                im = im[:9, :9]
            rec, mask = analyze_eye(im)
            self.assertIsNone(rec.get("pupil"))
            self.assertFalse(mask.any())

    def test_selection_alpha_and_precedence(self):
        im = painting()
        alpha = np.full(im.shape[:2], 255, np.uint8)
        grid = Grid(126, 78)
        detected = [{"box": (1, 1, 124, 77), "closed_or_narrow": True}]
        with TemporaryDirectory() as d:
            out = Path(d)
            locked, records = study_windows(im, grid, ["0,0,126,78"], [], out, 0.25, alpha, detected)
            self.assertTrue(locked.all())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["origin"], "manual")
            self.assertIsNone(records[0].get("pupil"))
            self.assertFalse(np.array(Image.open(out / "eyes/001/zones.png")).any())
            _, hidden = study_windows(im, grid, ["0,0,126,78"], [], out / "hidden", 0.25, alpha * 0)
            self.assertIsNone(hidden[0].get("pupil"))

    def test_guide_and_lid_windows_keep_union(self):
        img = painting()
        guide = [{"id": 7, "box": [5, 4, 121, 76], "part": "eye"}]
        auto = [{"box": [3, 1, 124, 73], "closed_or_narrow": False}]
        with TemporaryDirectory() as root:
            lock, records = study_windows(img, Grid(126, 78), [], guide, Path(root), 0.25, detected=auto)
            self.assertEqual(len(records), 1)
            self.assertTrue(lock[74, 60] and lock[2, 65] and not lock[0, 0])
            self.assertEqual(records[0]["box"], tuple(auto[0]["box"]))
            self.assertEqual(records[0]["part_id"], 7)
            lock, records = study_windows(
                img, Grid(126, 78), ["0,0,126,78"], guide, Path(root) / "m", 0.25, detected=auto
            )
            self.assertTrue(lock.all())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["origin"], "manual")

    def test_lid_geometry_and_confidence(self):
        eye = np.array([[0, 3, 1], [10, 0, 1], [20, 3, 1], [0, 6, 1], [10, 12, 1], [20, 6, 1]], float)
        eye[3:, 1] += 4
        pair = np.stack((eye + [15, 30, 0], eye + [65, 30, 0]))
        pair[0, 3:] = pair[0, :3]
        box = (3, 15, 99, 89, 0.8)
        records = eye_windows(pair, box, (110, 120))
        self.assertEqual([r["closed_or_narrow"] for r in records], [True, False])
        theta = 0.38
        pair[:, :, :2] = pair[:, :, :2] @ np.array(
            [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
        ) + [16, 0]
        self.assertEqual([r["closed_or_narrow"] for r in eye_windows(pair, box, (140, 150))], [True, False])
        pair[:, :, 2] = 0.1
        self.assertEqual(eye_windows(pair, box, (110, 120)), [])

    def test_letterbox_and_duplicates(self):
        class Fake:
            def run(self, _, inputs):
                assert inputs["images"].shape == (1, 3, 768, 768)
                return [
                    np.float32(
                        [[[384, 384, 384, 384, 0.95], [383, 382, 384, 384, 0.82], [300, 320, 80, 90, 0.01]]]
                    ).transpose(0, 2, 1)
                ]

        result = faces(np.zeros((201, 101, 3), np.uint8), Fake())
        self.assertEqual(len(result), 1)
        x, y, w, h, _ = result[0]
        np.testing.assert_allclose([x + w / 2, y + h / 2, w, h], [50.5, 100.5, 100.5, 100.5], atol=0.25)

    def test_missing_and_wrong_eyes(self):
        with TemporaryDirectory() as d:
            self.assertRaisesRegex(ValueError, "Missing", verified_files, d)
            (Path(d) / "face.onnx").write_bytes(b"other model")
            self.assertRaisesRegex(ValueError, "SHA-256", verified_files, d)

    def test_conditional_continuation(self):
        z = np.full((1, 200), 0.5, np.float32)
        fill = np.ones(z.shape, np.uint16)
        review = np.zeros(z.shape, bool)
        index = (np.zeros(200, int), np.arange(200))
        short = Trace((), None, None, None, 3.0, 1, 14.0, 0.55)
        long = Trace((), None, None, None, 3.0, 1, 22.0, 1.0)

        def accepted(start=100, strong=True):
            return continuation(50, 92, short, (start, 190, long, strong), 3.0, 0, index, z, fill, review)

        self.assertTrue(accepted())
        self.assertFalse(accepted(132))
        self.assertFalse(accepted(strong=False))
        review[0, 90] = True
        self.assertFalse(accepted())
        review[:] = False
        z[0, 93] = 0.56
        self.assertFalse(accepted())
        z[:] = 0.5
        fill[0, 98] = 2
        self.assertFalse(accepted())
        fill[:] = 1
        long.part_id = 3
        self.assertFalse(accepted())


if __name__ == "__main__":
    unittest.main()
