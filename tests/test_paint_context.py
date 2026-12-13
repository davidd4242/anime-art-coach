"""Read-only evidence, scale guards and control placement on synthetic arrays."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import colour_field
import curve_choice
import dye_family
import flow_brush
import flow_spline
import hair_islands
import hair_material
import hair_surface
import paint_planes
import pigment_review
import stroke_context
from colorfix import to_lab
from studio_grid import Grid, slices


class MaterialTests(unittest.TestCase):
    @staticmethod
    def samples():
        img = np.full((600, 512, 3), [239, 104, 141], np.float32) / 255
        img[130:172, 118:120] = 0.99
        img[180:187, [220, 225, 230, 235]] = 0.99
        img[150:260, 344:361] = 0.99
        return img

    def test_no_colour_reference_on_a_uniform_neutral_or_two_unrelated_dyes(self):
        img = self.samples()
        visible = np.ones(img.shape[:2], bool)
        self.assertIsNone(dye_family.measure(img, ~visible))
        self.assertIsNone(dye_family.measure(np.ones_like(img), visible))
        img[:300] = img[:300, :, ::-1].copy()
        self.assertIsNone(dye_family.measure(img, visible))

    def test_channel_permutations_change_the_pigment_but_not_the_line_decision(self):
        import itertools

        img = self.samples()
        ids = np.ones(img.shape[:2], np.uint16)
        for channels in itertools.permutations(range(3)):
            pixels = np.ascontiguousarray(img[..., list(channels)])
            saved = pixels.copy()
            area = ids > 0
            dye = dye_family.measure(pixels, area)
            self.assertEqual(dye.order[0], channels.index(0))
            self.assertEqual(dye.order[1], channels.index(1))
            roles = hair_material.analyse(pixels, to_lab(pixels), area, family=dye)
            self.assertEqual(roles[205, 353], hair_material.PALE)
            self.assertEqual(roles[182, 225], hair_material.GROUP)
            fields = []
            hair_islands.dye_lines(
                fields,
                pixels,
                ids,
                {1: "hair"},
                np.uint8(area) * 255,
                area,
                Grid(512, 600),
                roles,
                family=dye,
            )
            use = np.zeros_like(area)
            for job in fields:
                use[slices(job.box)] |= job.mask()
                actual = job.rgb[job.mask()].mean(0)
                self.assertGreater(actual[dye.order[0]], actual[dye.order[1]] + 60)
            self.assertTrue(use[145, 119])
            self.assertFalse(use[:, 200:].any())
            np.testing.assert_array_equal(pixels, saved)

    def test_exposure_calibration_needs_pale_pigment(self):
        pixels = self.samples()
        pixels[:, 360:, :] = 0.99
        mask = np.ones(pixels.shape[:2], bool)
        dark = pixels * 0.82
        measured = dye_family.measure(dark, mask)
        self.assertAlmostEqual(measured.exposure, 0.99 * 0.82, places=4)
        self.assertEqual(dye_family.measure(dark[:, :280], mask[:, :280]).exposure, 1.0)
        styles = hair_material.analyse(dark, to_lab(dark), mask)
        self.assertEqual(styles[182, 225], hair_material.GROUP)
        self.assertEqual(styles[70, 400], hair_material.PALE)
        self.assertFalse(styles[130, 119] == hair_material.GROUP)

    def test_cold_and_warm_materials_interpolate_on_their_own_axis(self):
        for dye in ([54, 120, 235], [40, 183, 213], [246, 86, 109]):
            a = np.full((120, 270, 3), 0.98, np.float32)
            frac = np.clip((np.arange(270) - 50) / 130, 0, 1)
            a += (np.float32(dye) / 255 - 0.98) * frac[None, :, None]
            z = to_lab(a)
            roles = hair_material.analyse(a, z, np.ones(a.shape[:2], bool))
            ids = np.ones(a.shape[:2], np.uint16)
            parts = [{"id": 1, "part": "hair", "box": [0, 0, 270, 120], "pixels": ids.size}]
            study = paint_planes.read(z, ids, parts, ids > 0, np.zeros(ids.shape, np.float32), roles)
            self.assertIn("dyed", [q["material"] for q in study.palette])
            self.assertFalse(study.light[60, 20])
            self.assertEqual(roles[60, 240], hair_material.DYE)

    def test_no_directional_cluster_is_seeded_by_two_pixel_noise(self):
        img = np.full((120, 120, 3), [240, 105, 127], np.float32) / 255
        img[30:32, 36:90:5] = 1
        mask = np.ones(img.shape[:2], bool)
        self.assertFalse(hair_material._grouped(img, mask, ~mask, mask, 800).any())


class IntentTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((180, 220), bool)
        self.z = np.full((180, 220, 3), [70, -12, -21], np.float32)

    def test_identical_colour_does_not_define_a_repeated_print(self):
        for x in [36, 48, 60, 72, 165]:
            self.z[60:64, x : x + 4] = [88, 1, 48]
        flags = stroke_context.patterns(self.z, self.mask, self.mask, 640)
        self.assertEqual(flags[62, 49], stroke_context.DOT)
        self.assertFalse(flags[62, 166])
        barrier = self.mask.copy()
        barrier[:, 54:56] = False
        split = stroke_context.patterns(self.z, barrier, barrier, 640)
        self.assertFalse(split.any())

    def test_no_pattern_from_material_edge_antialiasing(self):
        good = self.mask.copy()
        good[:60] = False
        for x in [36, 48, 60, 72]:
            self.z[60:64, x : x + 4] = [88, 1, 48]
        self.assertFalse(stroke_context.patterns(self.z, good, good, 640).any())

    def test_equal_value_repeated_hair_inlays_and_veto(self):
        for x in [45, 58, 71]:
            self.z[50:74, x : x + 3] = [70, 26, -11]
        flags = stroke_context.patterns(self.z, self.mask, self.mask, 640)
        self.assertEqual(flags[56, 46], stroke_context.ACCENT)
        ids = np.ones_like(flags, dtype=np.uint16)
        plane = paint_planes.Study(None, ids, flags * 0, flags * 0, flags * 0, [], strokes=flags)
        item = colour_field.Field(
            1,
            "pale_stain",
            (45, 50, 48, 74),
            "A1",
            np.zeros((24, 3, 3)),
            np.ones((24, 3), bool),
            {"material": "hair"},
        )
        jobs, veto, state, recs = pigment_review.assess(
            [item.job()],
            plane,
            self.z,
            ids,
            flags * 0,
            np.float32(ids) * 0.5,
            flags * 0,
            [{"id": 1, "part": "hair"}],
        )
        self.assertEqual(jobs, [])
        self.assertTrue(veto[55, 46])
        self.assertEqual(state[55, 46], 2)
        self.assertEqual(recs[0]["reason"], "recurring_dye")

    def test_highlight_on_shadow_and_seam_veto(self):
        self.z[92:97, 88:90, 0] = 85
        shade = np.full(self.mask.shape, 0.83, np.float32)
        h = np.zeros_like(shade)
        hit = stroke_context.raised_light(self.z, self.mask, shade, h, 1100)
        self.assertTrue(hit[94, 89])
        self.assertFalse(stroke_context.raised_light(self.z, self.mask, h, h, 1100).any())
        self.mask[:, 87] = False
        self.mask[:, 90] = False
        self.assertFalse(stroke_context.raised_light(self.z, self.mask, shade, h, 1100)[94, 89])

    def test_tone_change_on_only_one_bank_is_not_light(self):
        self.z[:, 90:, 0] += 10
        self.assertFalse(
            stroke_context.raised_light(self.z, self.mask, np.float32(self.mask), self.mask * 0.0, 960).any()
        )

    def test_repeated_accent_survives_ink_and_colour_exclusion(self):
        ids = np.ones_like(self.mask, np.uint16)
        palette = [{"part": "leg", "id": 1, "box": [0, 0, 220, 180], "pixels": ids.size}]
        self.z[:] = [82, 9, 7]
        ink = np.zeros_like(self.mask, np.float32)
        for x in [80, 89, 98]:
            self.z[73:87, x : x + 2] = [43, 1, -38]
            ink[73:87, x : x + 2] = 0.85
        study = paint_planes.read(self.z, ids, palette, self.mask, ink, np.zeros_like(ids))
        self.assertEqual(study.strokes[80, 89], stroke_context.ACCENT)
        self.assertFalse(study.light[80, 89])

    def test_pattern_proxy_is_separate_and_requires_a_continuous_surface(self):
        image = np.full(self.z.shape, [0.90, 0.85, 0.81], np.float32)
        for x in [60, 69, 78]:
            image[99:102, x : x + 3] = [0.28, 0.45, 0.81]
        source = image.copy()
        plate, n = stroke_context.structure_plate(image, to_lab(image), self.mask)
        self.assertIsNotNone(plate)
        self.assertGreater(n, 0)
        self.assertTrue(np.all(plate[100, 69] == source[80, 69]))
        self.mask[:, 65] = False
        missing, count = stroke_context.structure_plate(image, to_lab(image), self.mask)
        self.assertIsNone(missing)
        self.assertEqual(count, 0)
        np.testing.assert_array_equal(image, source)

    def test_contact_shadow_and_recurring_base_do_not_borrow_distant_colour(self):
        record = {"material": "hair", "reference_lab": [74, 11, -6]}
        common = {"support": 0.74, "rise_L": 1.5, "shadow_fraction": 0}
        self.assertEqual(
            pigment_review.decide("spot", record, common, np.array([99, 0, 0])), ("keep", "local_ground")
        )
        record["contact"] = True
        local = {"support": 0.24, "rise_L": -7.5, "shadow_fraction": 0.35}
        self.assertEqual(
            pigment_review.decide("spot", record, local, np.array([71, 9, -7])), ("review", "contact_shadow")
        )

    def test_shaded_lock_needs_a_break_before_accepting_an_equal_value_accent(self):
        ids = np.ones_like(self.mask, np.uint16)
        z = self.z.copy()
        z[64:111, 70:73] = [69, -6, -13]
        mask = np.ones((47, 3), bool)
        info = {"reference_lab": [70, -12, -21], "flow_axis": [[71, 60], [71, 80], [71, 120]]}
        planes = paint_planes.Study(None, ids, np.full_like(ids, 164), ids * 0, ids * 0, [])
        rec = pigment_review.classify(
            z,
            ids,
            np.float32(ids) * 0,
            np.float32(ids),
            planes,
            "hair_patch",
            (70, 64, 73, 111),
            mask,
            1,
            info,
        )
        self.assertEqual(rec["reason"], "aligned_shade")
        self.assertEqual(rec["status"], "review")
        info["flow_axis"] = [[37, 85], [100, 85]]
        cross = pigment_review.classify(
            z,
            ids,
            np.float32(ids) * 0,
            np.float32(ids),
            planes,
            "hair_patch",
            (70, 64, 73, 111),
            mask,
            1,
            info,
        )
        self.assertFalse(cross["evidence"]["follows_lock"])

    def test_uncertain_shadow_edge_requires_opposing_banks(self):
        e = {"rise_L": -12, "shadow_fraction": 0.72}
        record = {"opposed_white": 0.0}
        self.assertEqual(pigment_review.decide("pale_stain", record, e, np.zeros(3))[0], "review")
        record["opposed_white"] = 0.92
        self.assertEqual(pigment_review.decide("pale_stain", record, e, np.zeros(3))[0], "repair")


class GeometryTests(unittest.TestCase):
    def test_overshoot_is_checked_before_eliminating_longer_fits(self):
        # A slim shaded arc. The tight bounding box hides ink beyond its
        # endpoints, so testing only the cheapest fit can reject the loop.
        y, x = np.indices((96, 175))
        centre = 22 + 46 * np.abs((x - 87) / 62.5) ** 2.3
        mask = (abs(y - centre) < 2) & (abs(x - 87) <= 62.5)
        selected = []
        path, alpha = flow_brush._loop(mask, None, selected)
        self.assertEqual(path.count("M"), 1)
        self.assertTrue(selected)
        self.assertGreaterEqual(alpha[mask].min(), 0.40)
        self.assertLessEqual(alpha.sum(), mask.sum() * 2.3)
        # Extra padding outside the same target must not change the decision.
        choices = []
        _, padded_alpha = flow_brush._loop(np.pad(mask, 7), None, choices)
        self.assertEqual(selected, choices)
        np.testing.assert_allclose(alpha, padded_alpha[7:-7, 7:-7], atol=1 / 255)

    def test_local_ink_never_opens_the_marked_end_or_a_distributed_seam(self):
        shape = (380, 320)
        labels = np.ones(shape, np.uint16)
        labels[:, 160:] = 2
        depth = np.full(shape, 0.4, np.float32)
        paths = [
            {"id": i, "part_id": 1, "scan_axis": "y", "axis": [[x, y] for y in range(0, 380, 6)]}
            for i, x in [(1, 140), (2, 175)]
        ]
        ink = np.zeros(shape, np.float32)
        ink[20:100, 159:161] = 0.16
        rows, blocked = hair_surface.boundaries(labels, paths, depth, ink, Grid(320, 380))
        self.assertTrue(rows[0]["local_ink_guard"])
        self.assertTrue(blocked[55, 159])
        self.assertFalse(blocked[170, 160])
        ink[:] = 0
        ink[::5, 159:161] = 0.16
        rows, blocked = hair_surface.boundaries(labels, paths, depth, ink, Grid(320, 380))
        self.assertNotEqual(rows[0]["order"], "continuous")
        self.assertTrue(blocked[170, 159])

    def test_knots_and_validation_use_the_entire_pair_of_banks(self):
        t = np.arange(240, dtype=float)
        x = np.maximum(0, t - 63) * 0.86
        pair = np.column_stack([x, 15 + x])
        knots, report = curve_choice.banks(t, pair, 5)
        self.assertEqual(report["model"], "turn")
        self.assertLess(report["turn_p95"], report["even_p95"])
        self.assertTrue((np.diff(knots) > 0).all())
        self.assertFalse(np.allclose(np.diff(knots), 47.8))
        shape = flow_spline.smooth(t, pair, 5, breaks=knots)
        c = flow_spline.cubics(shape)
        np.testing.assert_allclose(c[1:, 0], c[:-1, -1])
        self.assertTrue(np.all(c[..., 1] > c[..., 0]))
        with self.assertRaises(ValueError):
            flow_spline.smooth(t, pair, 5, breaks=knots[::-1])

    def test_closed_controls_do_not_fold_or_depend_on_translation(self):
        a = np.linspace(0, 2 * np.pi, 240, endpoint=False)
        points = np.stack([20 * np.cos(a), 40 * np.sin(a)], axis=1)
        controls = flow_brush.curvefit(points, 8)
        self.assertFalse(flow_brush.crosses(controls))
        np.testing.assert_allclose(controls[:, 3], np.roll(controls[:, 0], -1, axis=0))
        np.testing.assert_allclose(
            controls + [60, 40], flow_brush.curvefit(points + [60, 40], 8), atol=0.0001
        )


if __name__ == "__main__":
    unittest.main()
