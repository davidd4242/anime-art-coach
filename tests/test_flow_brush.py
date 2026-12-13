"""Whole-stroke tests with synthetic curves, pigment interruptions and occluders."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import colour_field
import flow_brush
import flow_spline
import hair_flow
import studio
from colorfix import to_lab
from figure_parts import PART
from studio_grid import Grid, expand, slices
from svg_curves import outline
from svg_repair import Patch, render


class GlobalCurveTests(unittest.TestCase):
    def test_shared_knots_fit_both_rails_and_resist_tiny_outliers(self):
        y = np.arange(255) + 0.5
        x = 52.0 + 0.36 * y - 0.0011 * y * y
        raw = np.column_stack([x, x + 12])
        raw[139] += 15
        fit = flow_spline.smooth(y, raw, 3)
        controls = flow_spline.cubics(fit)
        self.assertEqual(controls.shape, (3, 4, 2))
        np.testing.assert_allclose(controls[:-1, 3], controls[1:, 0], atol=1.0e-8)
        np.testing.assert_allclose(
            controls[:-1, 3] - controls[:-1, 2], controls[1:, 1] - controls[1:, 0], atol=1.0e-8
        )
        self.assertLess(abs(fit(y[139])[0] - x[139]), 0.4)
        np.testing.assert_allclose(fit(y)[:, 1] - fit(y)[:, 0], 12, atol=0.01)
        with self.assertRaises(ValueError):
            flow_spline.smooth(np.ones(7), np.zeros(7), 4)

    def test_gradient_does_not_follow_every_small_oscillation(self):
        y = np.arange(190, dtype=float)
        x = 31.0 + np.sin(y * 0.025) * 11.0 + 0.12 * np.cos(y * 1.7)
        lo, hi = flow_spline.ribbon(x, x + 19, y)
        self.assertLessEqual(len(lo), 8)
        self.assertTrue(np.all(hi[:, :, 0] > lo[:, :, 0]))
        np.testing.assert_allclose(hi[:, :, 1], lo[:, :, 1])
        self.assertIsNone(flow_spline.ribbon(x[:4], x[:4] + 19, y[:4]))

    def test_whole_lock_reduces_controls_but_keeps_the_matte(self):
        yy, xx = np.indices((213, 99))
        mid = 36 + 0.10 * yy + 7 * np.sin(yy / 42)
        mask = (np.abs(xx - mid) < 4 + 0.65 * np.cos(yy * 1.4)) & (yy > 14) & (yy < 202)
        guide = np.column_stack([mid[::8, 0], yy[::8, 0]])
        path, alpha = flow_brush.fit_mask(mask, guide)
        self.assertLess(path.count("C"), outline(mask).count("C") * 0.4)
        self.assertGreater(alpha[mask].min(), 0.35)
        ids = np.ones_like(yy)
        ink = np.zeros_like(yy, np.float32)
        source = np.full((*yy.shape, 3), 0.95, np.float32)
        allow = ids == 1
        allow[86:89] = False
        patch = Patch(source, mask, allow, ids, ids, ink, ink, ink, ink, 3)
        item = colour_field.Field(
            1,
            "hair_patch",
            (0, 0, 99, 213),
            "A1",
            np.full(source.shape, [240, 171, 185], np.uint8),
            mask,
            {"flow_axis": guide.tolist()},
        )
        svg, rgb, amount, _ = colour_field.paint(patch, item, item.box)
        np.testing.assert_array_equal(render(svg)[:, :, :3], rgb)
        np.testing.assert_array_equal(amount > 0, mask & allow)
        self.assertFalse((amount[86:89] > 0).any())

    def test_detects_foldback_but_accepts_clean_periodic_loop(self):
        t = np.linspace(0, 2 * np.pi, 360, endpoint=False)
        xy = np.column_stack([60 + 30 * np.cos(t), 45 + 22 * np.sin(t)])
        control = flow_brush.curvefit(xy, 8)
        self.assertFalse(flow_brush.crosses(control))
        np.testing.assert_allclose(control[:, 3], np.roll(control[:, 0], -1, 0))
        # A bow tie has a genuine interior intersection, including on a
        # very short span among longer neighbours.
        p = np.array([[1.0, 1.0], [49.0, 50.0], [2.0, 48.0], [52.0, 1.0]])
        bow = np.linspace(p, np.roll(p, -1, 0), 4, axis=1)
        self.assertTrue(flow_brush.crosses(bow))

    def test_shadow_reference_belongs_to_the_receiving_part(self):
        y, x = np.indices((135, 200))
        lab = np.zeros((135, 200, 3), np.float32)
        edge = 62 + 13 * np.cos(x / 38)
        lab[..., 0] = np.where(y < edge, 79.0, 95.0)
        mask = (abs(y - edge) < 2) & (x > 21) & (x < 180)
        b = (20, 42, 181, 83)
        target = mask[slices(b)]
        ids = np.ones(y.shape, int)
        series = flow_brush.shadow_edge(lab, ids, 1, b, target)
        self.assertGreater(len(series), 7)
        xy = np.array(series)
        self.assertLess(np.median(abs(xy[:, 1] - 62 - 13 * np.cos(xy[:, 0] / 38))), 3.5)
        self.assertIsNone(flow_brush.shadow_edge(lab, ids, 2, b, target))
        lab[..., 0] = 94
        self.assertIsNone(flow_brush.shadow_edge(lab, ids, 1, b, target))

    def test_only_connect_shadows_on_an_unbroken_bank(self):
        y, x = np.indices((90, 120))
        mask = (abs(y - 42) < 5) & (x > 17) & (x < 103) & ((x < 55) | (x > 60))
        axis = [[12, 42], [56, 42], [106, 42]]
        clear = np.ones_like(mask)
        z = np.zeros_like(x, np.float32)
        path, alpha = flow_brush.follow_shadow(mask, axis, clear, z)
        self.assertEqual(path.count("M"), 1)
        self.assertGreater(alpha[42, 58], 0.9)
        # A stroke can share a smooth guide, but its write permissions
        # must not acquire the six originally unselected columns.
        rgb = np.full((*mask.shape, 3), 0.9, np.float32)
        ids = np.ones_like(x)
        patch = Patch(rgb, mask, clear, ids, ids, z, z, z, z, 3)
        field = colour_field.Field(
            1,
            "shadow_tint",
            (0, 0, 120, 90),
            "A1",
            np.full(rgb.shape, [243, 213, 217], np.uint8),
            mask,
            {"flow_axis": axis},
        )
        svg, _, amount, info = colour_field.paint(patch, field, field.box)
        self.assertTrue(info["joined_shadow"])
        np.testing.assert_array_equal(amount > 0, mask)
        self.assertGreater(render(svg)[42, 58, 3], 0.9)
        blocked = clear.copy()
        blocked[:, 58] = False
        self.assertIsNone(flow_brush.follow_shadow(mask, axis, blocked, z))
        depth = z.copy()
        depth[:, 59:] = 0.21
        self.assertIsNone(flow_brush.follow_shadow(mask, axis, clear, depth))
        elsewhere = [[12, 76], [56, 77], [106, 75]]
        self.assertIsNone(flow_brush.follow_shadow(mask, elsewhere, clear, z))


class PigmentFlowTests(unittest.TestCase):
    def setUp(self):
        self.h, self.w = 800, 560
        self.grid = Grid(self.w, self.h)
        self.rgb = np.full((self.h, self.w, 3), [253, 246, 249], np.float32) / 255
        self.ids = np.ones((self.h, self.w), np.uint16)
        self.ink = np.zeros_like(self.ids, np.float32)
        self.ok = self.ids > 0
        self.names = {1: "hair", 2: "sleeve"}

    def ribbons(self, pale=False):
        jobs = []
        hair_flow.ribbon_fixes(
            jobs,
            self.rgb,
            to_lab(self.rgb),
            self.ids,
            self.names,
            self.ok,
            self.ink,
            self.ok,
            self.grid,
            160,
            pale,
        )
        return jobs

    def test_accessory_needs_pale_flanks_and_dye_continuation(self):
        labels = np.full(self.ids.shape, PART["hair"], np.uint8)
        labels[250:395, 211:230] = PART["ornament"]
        self.rgb[250:395, 212:223] = np.float32([244, 126, 152]) / 255

        def find():
            return hair_flow.recover(labels, to_lab(self.rgb), self.ink, self.ok)

        self.assertFalse(find().any())
        self.rgb[395:436, 212:223] = self.rgb[260, 215]
        result = find()
        self.assertTrue(result[334, 216])
        self.assertFalse(result[240].any())
        labels[:, 230:272] = PART["dress"]
        self.assertFalse(find().any())

    def test_resolve_only_a_break_enclosed_on_both_sides(self):
        self.rgb[285:468, 211:224] = np.float32([250, 112, 145]) / 255
        self.assertFalse(self.ribbons())
        self.rgb[322:366, 216:219] = 1.0
        strokes = self.ribbons()
        self.assertEqual(len(strokes), 1)
        mark = strokes[0]
        self.assertEqual(mark.action, "taper_dye")
        self.assertGreater(mark.info["white_break_pixels"], 45)
        self.assertEqual(mark.info["length_px"], 183)
        l, t, r, b = mark.box
        self.assertTrue(mark.mask()[338 - t, 218 - l])
        self.assertLess(mark.rgb[338 - t, 218 - l, 1], 162)
        sl = expand(mark.box, (self.w, self.h), 0.25)
        loc = (l - sl[0], t - sl[1], r - sl[0], b - sl[1])
        area = slices(sl)
        permitted = self.ok[area].copy()
        permitted[338 - sl[1], 218 - sl[0]] = False
        z = self.ink[area]
        ids = self.ids[area]
        patch = Patch(self.rgb[area], ids > 0, permitted, ids, ids, z, z, z, z, 3)
        svg, col, w, _info = colour_field.paint(patch, mark, loc)
        self.assertIn("C", svg)
        self.assertFalse(w[~permitted].any())
        self.assertTrue(w[339 - sl[1], 218 - sl[0]] > 0)
        self.assertTrue(np.isfinite(col).all())
        self.rgb[285:468, 219:250] = 1.0
        self.assertFalse(self.ribbons())

    def test_interrupted_dye_needs_a_cloth_occluder_and_bilateral_support(self):
        self.rgb[254:317, 292:303] = np.float32([253, 102, 128]) / 255
        self.rgb[298:317, 292:303] = np.float32([249, 153, 173]) / 255
        self.assertFalse(self.ribbons())
        self.ids[317:370, 287:324] = 2
        normal = self.ribbons()
        white = self.ribbons(True)
        self.assertTrue(normal and white)
        self.assertEqual(normal[0].action, "inner_lock")
        self.assertGreater(
            np.mean(white[0].rgb[white[0].mask(), 1]), np.mean(normal[0].rgb[normal[0].mask(), 1])
        )
        self.ids[:317, 303:330] = 2
        self.assertFalse(self.ribbons())

    def test_uniform_dye_survives_near_a_sleeve(self):
        self.rgb[257:320, 292:303] = np.float32([253, 102, 128]) / 255
        self.ids[320:369, 288:317] = 2
        self.assertFalse(self.ribbons())
        self.assertFalse(self.ribbons(True))
        with self.assertRaisesRegex(ValueError, "requires --colour-only"):
            studio.run("never-read", "never-written", pale_insets=True)

    def test_bright_white_banks_restore_value_without_borrowing_another_lock(self):
        axis = [[210, t] for t in range(220, 440, 12)]
        track = {"id": 1, "part_id": 1, "axis": axis, "scan_axis": "y", "median_width": 44}
        labels = np.zeros_like(self.ids)
        labels[220:440, 190:232] = 1
        self.rgb[298:322, 208:213] = np.float32([255, 195, 208]) / 255
        self.rgb[:, 232:240] = np.float32([85, 125, 253]) / 255
        out = []
        hair_flow.pale_fixes(
            out,
            self.rgb,
            to_lab(self.rgb),
            self.ids,
            self.names,
            self.ok,
            self.ink,
            self.ok.copy(),
            self.grid,
            190,
            labels,
            [track],
        )
        self.assertTrue(out)
        mark = out[0]
        self.assertEqual(mark.info["lock"], 1)
        self.assertTrue((mark.rgb[mark.mask(), 1] > 220).all())
        self.assertTrue((labels[slices(mark.box)][mark.mask()] == 1).all())
        track["interlaced"] = True
        out = []
        hair_flow.pale_fixes(
            out,
            self.rgb,
            to_lab(self.rgb),
            self.ids,
            self.names,
            self.ok,
            self.ink,
            self.ok.copy(),
            self.grid,
            190,
            labels,
            [track],
        )
        self.assertFalse(out)

    def test_a_junction_requires_a_visible_jump_and_stable_light(self):
        import hair_junction

        y, x = np.indices((250, 260))
        center = 125 + 0.52 * (y - 127)
        ids = np.ones_like(x)

        def find(img):
            return hair_junction._interruption(
                img, ids, 115, 127, 9, np.arange(96, 169), lambda u: 125 + 0.52 * (u - 127)
            )

        lab = np.full((*x.shape, 3), [96, 4, -1], np.float32)
        self.assertIsNone(find(lab))
        lab[(x > center - 9) & (x < center) & (y >= 119) & (y < 130), 0] = 80
        found = find(lab)
        self.assertEqual(found[0], 1)
        self.assertGreater(found[-1], 12)
        ids[y > 130] = 2
        self.assertIsNone(find(lab))
