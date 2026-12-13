"""Regression fixtures for pose-aware form painting, with no model downloads."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fold_study import _flare, anchors, possible_pins, relation, sleeve_supports
from form_color import Stroke, jobs, paint, read_guide
from form_pose import JOINTS, consensus, model_path
from form_study import _propose
from layers import Stack
from lock_flow import advisory_parts, trace_locks
from shadow_color import remove_islands, swatches
from studio import write_patch
from studio_grid import Grid, expand
from svg_repair import Patch, Skip, render


def pin(role="support"):
    return {"at": [64, 8], "towards": [64, 114], "reach": 120, "role": role, "origin": "guide"}


def painting_plate(mode="turn", amount=0.9):
    img = np.full((128, 128, 3), [0.83, 0.66, 0.69], np.float32)
    img[:, 64:] = [0.73, 0.54, 0.57]
    plane = np.zeros((128, 128), np.float32)
    active = np.zeros_like(plane, bool)
    active[14:115, 43:87] = True
    ids = np.ones_like(plane, dtype=np.int32)
    patch = Patch(img, active, plane == 0, ids, ids, plane.copy(), plane.copy(), plane.copy(), plane, 4)
    entry = {
        "id": "K1",
        "mode": mode,
        "pin": "A1",
        "points": [[63, 22], [64, 60], [64, 110]],
        "width": 14,
        "side": -1,
        "amount": amount,
        "part": "sleeve",
    }
    stroke = Stroke(entry, pin(), (0, 0, 128, 128), "B3")
    return patch, stroke


def draw(patch, stroke, style="hybrid"):
    return paint(patch, stroke, np.array([0, 0]), {1: "sleeve", 2: "arm"}, patch.groups, {}, style)


class FormTests(unittest.TestCase):
    def test_jitter_and_occlusion(self):
        votes = np.zeros((6, 12, 3))
        votes[..., :2] = [56, 50]
        votes[..., 2] = 0.8
        votes[:3, 3, 1] = 20
        votes[3:, 3, 1] = 96
        votes[:, 1, 2] = 0.2
        votes[:, 11, 0] = 240
        out = consensus(
            votes, (0, 0, 120, 120), Grid(128, 128), np.ones((128, 128), np.uint16), {1: "sleeve"}
        )
        self.assertEqual(len(out), len(JOINTS))
        self.assertEqual(out["right_elbow"]["status"], "uncertain")
        self.assertEqual(out["left_wrist"]["status"], "occluded")
        self.assertEqual(out["right_ankle"]["cell"], None)
        self.assertNotIn("right_elbow", anchors(out, {}))
        self.assertNotIn("right_shoulder", anchors(out, {}))

    def test_sha_gate(self):
        with TemporaryDirectory() as temp:
            self.assertRaises(ValueError, model_path, temp)
            (Path(temp) / "pose.onnx").write_bytes(b"wrong")
            self.assertRaises(ValueError, model_path, temp)

    def test_relation_and_scope(self):
        ab = relation((64, 38), (64, 90), {"a": pin()}, 150)
        self.assertEqual(ab["kind"], "pull")
        self.assertAlmostEqual(ab["radial_angle_deg"], 0)
        self.assertEqual(relation((26, 45), (96, 45), {"q": pin("bend")}, 150)["kind"], "compression")
        self.assertEqual(relation((56, 24), (59, 88), {"x": pin("hang")}, 150)["kind"], "drape")
        self.assertEqual(relation((520, 38), (530, 90), {"a": pin()}, 150)["kind"], "unknown")
        result = possible_pins({"left_hip": {**pin(), "origin": "pose"}}, 1, "sleeve", (55, 55), 128)
        self.assertEqual(result, {})

    @staticmethod
    def flare():
        y, x = np.indices((240, 280))
        return (y >= 20) & (y < 220) & (np.abs(x - 140 - 0.18 * (y - 120)) < 30 + (y - 20) / 10)

    def test_flare_projection(self):
        region = self.flare()
        support = _flare(region)
        self.assertIsNotNone(support)
        self.assertGreater(support["widths_px"][1], 1.24 * support["widths_px"][0])
        mirror = _flare(np.fliplr(region))
        half = _flare(region[::2, ::2])
        for key in ("at", "towards"):
            x, y = support[key]
            self.assertTrue(region[y, x])
            np.testing.assert_allclose(mirror[key], [region.shape[1] - 1 - x, y], atol=1)
            np.testing.assert_allclose(np.array(half[key]) * 2, support[key], atol=3)

    def test_flare_requires_visible_widening(self):
        region = self.flare()
        self.assertIsNone(_flare(region.T))
        self.assertIsNone(_flare(np.flipud(region)))
        self.assertIsNone(_flare(np.ones((200, 70), bool)))
        self.assertIsNone(_flare(np.zeros_like(region)))
        region[119:127, :] = False
        self.assertIsNone(_flare(region))

    def test_sleeve_does_not_project_through_a_bracelet(self):
        y, x = np.indices((280, 320))
        cloth = (y >= 20) & (y < 260) & (abs(x - 160) < np.maximum(25, 25 + (y - 100) * 0.22))
        self.assertLess(_flare(cloth)["at"][1], 80)
        bracelet = np.float32((y >= 80) & (y < 92))
        self.assertGreater(_flare(cloth, bracelet)["at"][1], 92)
        self.assertEqual(_flare(cloth, bracelet * 0.01), _flare(cloth))
        self.assertIsNone(_flare(cloth, np.float32((y >= 170) & (y < 196))))

    def test_only_reviewed_sleeve_without_artist_pin(self):
        region = self.flare()
        ids = region.astype(np.uint16)
        pins = {}
        sleeve_supports(pins, ids, {1: "top"}, region)
        sleeve_supports(pins, ids, {1: "sleeve"}, ~region)
        self.assertEqual(pins, {})
        sleeve_supports(pins, ids, {1: "sleeve"}, region)
        self.assertEqual(pins["flare1"]["role"], "hang")
        user = {"A": {**pin(), "part_id": 1}}
        sleeve_supports(user, ids, {1: "sleeve"}, region)
        self.assertEqual(list(user), ["A"])
        projected = {"right_shoulder": {"at": [130, 40], "origin": "pose"}}
        sleeve_supports(projected, ids, {1: "sleeve"}, region)
        self.assertEqual(projected["flare1"]["role"], "support")
        self.assertEqual(
            possible_pins(projected, 1, "sleeve", [144, 100], 240), {"flare1": projected["flare1"]}
        )
        self.assertEqual(possible_pins(projected, 2, "frill", [144, 100], 240), {})

    def test_mask_and_grid(self):
        _, stroke = painting_plate()
        plan = {
            "schema": "paint-form-1",
            "source_sha256": "digest",
            "pins": {"A1": {k: v for k, v in pin().items() if k != "origin"}},
            "strokes": [stroke.spec],
        }
        with TemporaryDirectory() as temp:
            p = Path(temp) / "artist.json"
            p.write_text(json.dumps(plan))
            self.assertRaises(ValueError, read_guide, p, "other", (128, 128))
            guide = read_guide(p, "digest", (128, 128))
            task = jobs(guide, anchors({}, guide), Grid(128, 128))[0]
            self.assertEqual(task[3], Grid(128, 128).locate(64, 60))
            left, top, right, bottom = task[1]
            self.assertEqual(task[2].mask().shape, (bottom - top, right - left))
            self.assertEqual(expand(task[1], (128, 128), 0.25)[1], 0)
            for key, value in (
                ("side", 0),
                ("width", float("inf")),
                ("id", "../bad"),
                ("amount", 1.01),
                ("points", [[7, 3], [7, 3]]),
            ):
                bad = {**plan, "strokes": [{**stroke.spec, key: value}]}
                p.write_text(json.dumps(bad))
                self.assertRaises(ValueError, read_guide, p, "digest", (128, 128))

    def test_inks_and_foreign_surface(self):
        patch, stroke = painting_plate()
        patch.ink[42:50, :] = 1
        patch.allowed[57:64, :] = False
        patch.parts[79:88, 78:] = 2
        svg, brush, weight, info = draw(patch, stroke)
        self.assertIn("<linearGradient", svg)
        np.testing.assert_array_equal(brush, render(svg)[..., :3])
        self.assertTrue(weight.any())
        self.assertFalse(weight[(patch.ink > 0) | ~patch.allowed | ~patch.target | (patch.parts != 1)].any())
        self.assertEqual(info["part_id"], 1)
        patch.allowed[:] = False
        self.assertRaises(Skip, draw, patch, stroke)

    def test_depth_and_wrong_part(self):
        patch, stroke = painting_plate()
        patch.depth[60:, :] = 0.5
        # A crossing is either rejected or its projection cannot span the break.
        try:
            _, _, weight, _ = draw(patch, stroke)
        except Skip:
            pass
        else:
            self.assertFalse(weight[59:61].any())
        patch.parts[:] = 2
        self.assertRaises(Skip, draw, patch, stroke)

    def test_print_not_fold(self):
        patch, stroke = painting_plate()
        patch.rgb[:, 64:] = (0.34, 0.76, 0.98)
        self.assertRaisesRegex(Skip, "colour boundary", draw, patch, stroke)

    def test_samplers(self):
        patch, stroke = painting_plate()
        style = {s: draw(patch, stroke, s)[2] for s in ("hybrid", "cel", "wash")}
        self.assertGreater(style["cel"].mean(), style["wash"].mean())
        self.assertGreater(style["hybrid"].max(), style["wash"].max())
        light, glint = painting_plate("bounce")
        _, brush, weight, _ = draw(light, glint)
        self.assertGreater(np.mean((brush - light.rgb)[weight > 0.1]), 0)
        patch, stroke = painting_plate(amount=0)
        self.assertRaises(Skip, draw, patch, stroke)

    def test_colour_delta_is_local(self):
        patch, _ = painting_plate()
        p = swatches(patch.rgb, patch.parts, {1: "sleeve"}, patch.depth, patch.ink, ~patch.allowed)
        self.assertTrue(p)
        patch.parts[:, 64:] = 2
        self.assertFalse(
            swatches(patch.rgb, patch.parts, {1: "sleeve", 2: "arm"}, patch.depth, patch.ink, ~patch.allowed)
        )
        m = np.zeros((22, 18), np.float32)
        m[:6, 2:6] = 0.4
        m[12, 12] = 0.7
        self.assertEqual(remove_islands(m, 5)[12, 12], 0.0)

    def test_lock_separation(self):
        img = np.full((132, 120, 3), 0.91, np.float32)
        img[:, 60:] = [0.9, 0.2, 0.2]
        ids = np.zeros((132, 120), np.int32)
        ids[:, 15:105] = 1
        ids[57:65, :] = 2
        locks, items = trace_locks(img, ids, {1: "hair", 2: "ornament"}, Grid(120, 132))
        self.assertGreaterEqual(len(items), 4)
        self.assertFalse(locks[ids != 1].any())
        self.assertNotEqual(locks[28, 34], locks[28, 80])
        self.assertNotEqual(locks[28, 34], locks[90, 34])
        self.assertEqual(sum(r["pixels"] for r in items), np.count_nonzero(locks))
        flips, _ = trace_locks(np.fliplr(img), np.fliplr(ids), {1: "hair", 2: "ornament"}, Grid(120, 132))
        np.testing.assert_array_equal(locks > 0, np.fliplr(flips) > 0)

    def test_advisory_never_paints(self):
        mask = np.ones((60, 50), bool)
        ids = mask.astype(np.uint16)
        out, _, extra = advisory_parts(mask, {"joints": {}}, ids, {1: "top"}, mask.astype(float), mask)
        self.assertFalse(extra.any())
        np.testing.assert_array_equal(out, ids)
        records = [
            {
                "id": 1,
                "part": "possible_hair",
                "axis": [[20, k] for k in range(5, 55)],
                "pixels": 500,
                "median_width": 7,
            }
        ]
        plan = _propose([], records, {}, Grid(50, 60), "a", np.zeros((60, 50, 3), np.float32), ids)
        self.assertFalse(plan["strokes"])

    def test_zero_rgb_difference_does_not_reserve_a_pixel(self):
        patch, _ = painting_plate()
        old = np.rint(patch.rgb * 255).astype(np.uint8)
        canvas = old.copy()
        changed = np.zeros_like(patch.target)
        colour = patch.rgb + 0.001
        weight = np.full_like(patch.ink, 0.01)
        stack = Stack(
            patch.rgb.copy(),
            np.ones_like(patch.rgb),
            np.zeros_like(patch.rgb),
            np.zeros((*changed.shape, 4), np.float32),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rec = {"action": "turn"}
            write_patch(
                path, rec, patch, "<svg/>", colour, weight, 1.0, np.s_[:, :], old, canvas, changed, stack
            )
            self.assertEqual(rec["changed_pixels"], 0)
            with Image.open(path / "opacity.png") as im:
                self.assertFalse(np.array(im).any())
            write_patch(
                path,
                rec,
                patch,
                "<svg/>",
                colour - 0.1,
                weight * 90,
                1.0,
                np.s_[:, :],
                old,
                canvas,
                changed,
                stack,
            )
            self.assertEqual(rec["changed_pixels"], int(patch.target.sum()))


if __name__ == "__main__":
    unittest.main()
