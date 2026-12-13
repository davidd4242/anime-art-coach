"""Source-free controls for material ownership, red lines, and skin palette tests."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hair_islands
import hair_material
import skin_pigment
import studio
from colorfix import to_lab
from layers import Stack
from studio_grid import Grid, slices


class PigmentTest(unittest.TestCase):
    def test_mode_does_not_accept_changes_of_style_or_manual_masks(self):
        for key in (
            "part_guide",
            "references",
            "eye_boxes",
            "form_guide",
            "auto_paint",
            "protect",
            "shadow_style",
            "fixes",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                studio.run("missing", "missing", colour_only=True, **{key: "unsupported"})

    def test_thin_highlight_vs_tapered_white_lock(self):
        shape = (520, 480)
        ids = np.ones(shape, np.uint16)
        alpha = np.full(shape, 255, np.uint8)
        rgb = np.full(shape + (3,), [244, 108, 136], np.float32) / 255
        # All candidates have the very same white colour even where they narrow.
        white = np.float32([1.0, 0.98, 0.98])
        for y in range(80, 230):
            spread = 1 + min(8, (y - 80) // 6, (230 - y) // 6)
            rgb[y, 108 - spread : 108 + spread] = white
        rgb[124:165, 266:268] = white
        for x in (336, 340, 344, 348):
            rgb[166:174, x : x + 1] = white
        for sign in (1, -1):
            pixels = rgb[:, ::sign].copy()
            role = hair_material.analyse(pixels, to_lab(pixels), ids > 0)
            plain = role[:, ::sign]
            self.assertEqual(plain[82, 108], hair_material.PALE)
            self.assertEqual(plain[160, 108], hair_material.PALE)
            self.assertEqual(plain[226, 108], hair_material.PALE)
            self.assertEqual(plain[170, 340], hair_material.GROUP)
            self.assertNotIn(plain[134, 266], (hair_material.PALE, hair_material.GROUP))
            fields = []
            hair_islands.red_lines(fields, pixels, ids, {1: "hair"}, alpha, ids > 0, Grid(480, 520), role)
            picked = np.zeros(shape, bool)
            for entry in fields:
                picked[slices(entry.box)] |= entry.mask()
            actual = picked[:, ::sign]
            self.assertTrue(actual[132:159, 266].all())
            self.assertFalse(actual[:, :130].any())
            self.assertFalse(actual[:, 320:].any())

    def test_subpixel_band_requires_repeated_directional_support(self):
        # A source could be cropped, so test the native short side separately.
        rgb = np.full((80, 100, 3), [252, 107, 127], np.float32) / 255.0
        for x in (24, 30, 36, 42, 73):
            rgb[34:44, x] = np.float32([252, 138, 151]) / 255.0
        hair = np.ones(rgb.shape[:2], bool)
        dye = (rgb[:, :, 1] * 255) < 120
        detected = hair_material._grouped(rgb, hair, ~hair, dye, 1024)
        self.assertTrue(detected[36, [24, 30, 36, 42]].all())
        self.assertFalse(detected[:, 73].any())
        resolved = hair_material._grouped(rgb, hair, ~hair, dye, 2048)
        self.assertFalse(resolved.any())

    def test_no_transfer_from_clothes_or_across_alpha(self):
        dims = (300, 280)
        ids = np.ones(dims, np.uint16)
        img = np.full(dims + (3,), [253, 104, 141], np.float32) / 255
        img[100:118, 106:108] = 1
        for name, opacity in (("dress", 255), ("hair", 0)):
            fields = []
            hair_islands.red_lines(
                fields,
                img,
                ids,
                {1: name},
                np.full(dims, opacity, np.uint8),
                ids > 0,
                Grid(280, 300),
                np.zeros(dims, np.uint8),
            )
            self.assertEqual(len(fields), 0)

    def test_reassignment_is_not_a_composite_edit(self):
        rng = np.random.default_rng(24)
        shape = (110, 126, 3)
        stack = Stack(
            *[rng.random(shape, dtype=np.float32) for _ in range(3)],
            rng.random((*shape[:2], 4), dtype=np.float32),
        )
        before = stack.composite()
        tags = rng.integers(0, 4, size=shape[:2])
        old = stack.highlight.copy()
        hair_material.regroup(stack, tags)
        np.testing.assert_allclose(before, stack.composite(), atol=1e-6)
        self.assertFalse(stack.highlight[tags == hair_material.PALE].any())
        np.testing.assert_array_equal(
            old[tags != hair_material.PALE], stack.highlight[tags != hair_material.PALE]
        )

    def test_shadow_keeps_a_clean_hard_or_gradual_terminator(self):
        for margin in (1.0, 30.0):
            y, _ = np.indices((96, 130))
            t = np.float32(np.clip((y - 28) / margin, 0, 1))
            lab = np.stack((78.0 + t * 15, 17.0 - t * 9, 4.0 - t * 2), axis=2)
            valid = np.ones_like(t, bool)
            _, clean, _ = skin_pigment._colour(lab, valid, 4, True)
            self.assertFalse(clean.any())
            lab[30:33, 22:86, 1] += 12
            target, power, _ = skin_pigment._colour(lab, valid, 4, True)
            np.testing.assert_array_equal(target[:, :, 0], lab[:, :, 0])
            self.assertTrue((power[31, 26:80] > 0.9).all())
            self.assertFalse(power[:, :21].any())

    def test_two_sided_contours_distinguish_even_a_thin_lock(self):
        rgb = np.full((640, 640, 3), [242, 102, 126], np.float32) / 255
        rgb[220:264, 184:186] = 1.0
        rgb[220:264, [183, 186]] = [0.46, 0.14, 0.21]
        tags = hair_material.analyse(rgb, to_lab(rgb), np.ones(rgb.shape[:2], bool))
        self.assertTrue((tags[220:264, 184:186] == hair_material.PALE).all())
        rgb[220:264, 186] = rgb[220:264, 190]
        tags = hair_material.analyse(rgb, to_lab(rgb), np.ones(rgb.shape[:2], bool))
        self.assertFalse((tags[220:264, 184:186] == hair_material.PALE).any())

    def test_headpiece_needs_continuous_colour_and_depth(self):
        from figure_parts import PART

        labels = np.full((370, 340), PART["hair"], np.uint8)
        labels[164:262, 110:216] = PART["face"]
        labels[80:147, 153:172] = PART["ornament"]
        z = np.full(labels.shape + (3,), [97, 3, -3], np.float32)
        z[68:161, 157:167] = [61, 47, 12]
        ink = np.zeros(labels.shape, np.float32)
        depth = np.ones_like(ink) * 0.53
        seam = labels == PART["ornament"]
        np.testing.assert_array_equal(hair_material.bridge(labels, ink, z, depth), seam)
        depth[seam] = 0.74
        self.assertFalse(hair_material.bridge(labels, ink, z, depth).any())
        depth[:] = 0.53
        z[seam] = [66.0, 25.0, 41.0]
        self.assertFalse(hair_material.bridge(labels, ink, z, depth).any())

    def test_colour_cannot_jump_between_disconnected_strands(self):
        area = np.zeros((30, 60), bool)
        area[4:26, 3:27] = True
        area[4:26, 30:44] = True
        area[4:26, 50:55] = True
        donors = np.zeros_like(area)
        donors[4:26, 2] = True
        donors[4:26, 29] = True
        z = np.full(area.shape + (3,), [78.0, 28.0, 1.0], np.float32)
        z[4:26, 2] = [18.0, 17.0, 16.0]
        z[4:26, 29] = [91.0, 6.0, 5.0]
        output = hair_islands.interpolate(z, area, donors, 6)
        np.testing.assert_allclose(output[18, 26], z[18, 2])
        np.testing.assert_allclose(output[18, 30], z[18, 29])
        np.testing.assert_array_equal(output[:, 50:55], z[:, 50:55])
        np.testing.assert_array_equal(output[~area], z[~area])

    def test_needs_shadows_on_both_sides_of_a_gap(self):
        y, x = np.indices((210, 140))
        zone = np.ones_like(x, dtype=bool)
        lower = np.float32([88.0, 13.0, 4.0])
        upper = np.float32([79.0, 20.0, 3.0])
        patch = np.full(y.shape + (3,), lower, dtype=np.float32)
        patch[:72] = upper
        patch[72:79, 47:84] = [95.0, 6.0, 2.0]
        _, gap = skin_pigment._white_gap(patch, zone, y - 40, 120.0)
        self.assertTrue(np.all(gap[73:78, 49:80] > 0.8))
        patch[79:] = [95.0, 6.0, 2.0]
        _, lit = skin_pigment._white_gap(patch, zone, y - 40, 120.0)
        self.assertFalse(lit.any())

    def test_white_streak_in_opaque_ink_can_be_encoded_exactly(self):
        rgb = np.full((4, 6, 3), 0.6, np.float32)
        lines = np.ones((4, 6, 4), np.float32)
        lines[..., 3] = np.linspace(0, 1, 6)
        stack = Stack(rgb.copy(), np.ones_like(rgb), np.zeros_like(rgb), lines)
        target = np.full_like(rgb, [0.9, 0.41, 0.53])
        hit = np.ones_like(lines[..., 3], bool)
        hit[1] = False
        original = stack.composite()
        studio.update_stack(stack, np.s_[:, :], hit, target, "hair_line", None, None)
        current = stack.composite()
        np.testing.assert_allclose(current[hit], target[hit], atol=1e-6)
        np.testing.assert_array_equal(current[~hit], original[~hit])
        np.testing.assert_array_equal(
            lines[..., 3], np.broadcast_to(np.linspace(0, 1, 6, dtype=np.float32), (4, 6))
        )

    def test_split_rejects_luminance_without_a_pigment_change(self):
        from colorfix import from_lab

        grid = Grid(220, 260)
        ids = np.ones((260, 220), np.uint16)
        alpha = np.full_like(ids, 255, dtype=np.uint8)
        alpha[130:200, 100:102] = 0
        ids[alpha == 0] = 0
        lab = np.full((*ids.shape, 3), [52.0, 29.0, -7.0], np.float32)
        for chroma, expected in [(29.0, False), (4.0, True)]:
            lab[127:130, 100:102] = [80.0, chroma, -6.0]
            fs = []
            hair_islands.forks(fs, from_lab(lab), lab, ids, {1: "hair"}, alpha, alpha > 150, grid)
            self.assertEqual(bool(fs), expected)
            for f in fs:
                self.assertTrue((alpha[slices(f.box)][f.mask()] == 255).all())

    def test_hem_stain_needs_both_receiving_materials(self):
        from figure_parts import PART

        test = np.full((500, 500, 3), [84.0, 4.0, -5.0], np.float32)
        test[132:145, 211:220] = [62.0, 46.0, 5.0]
        good = np.ones(test.shape[:2], bool)
        for divided in (False, True):
            labels = np.full(good.shape, PART["hair"], np.uint8)
            if divided:
                labels[:138] = PART["frill"]
            initial = labels.copy()
            confidence = np.ones(good.shape, np.float32)
            stains = hair_islands.reassign(test, labels, confidence, good, np.zeros_like(confidence))
            self.assertEqual(bool(stains), divided)
            if divided:
                self.assertTrue((labels[132:145, 211:220] == PART["hair"]).all())
                self.assertEqual(labels[124, 214], PART["frill"])
            else:
                np.testing.assert_array_equal(initial, labels)

    def test_observed_glints_are_paths_and_do_not_cover_adjacent_base(self):
        from tempfile import TemporaryDirectory

        from svg_repair import render

        ids = np.ones((80, 100), np.uint8)
        ids[27:38, 48] = hair_material.GROUP
        ids[27:35, 51:53] = hair_material.GROUP
        rgb = np.full((*ids.shape, 3), 0.89, np.float32)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            count = hair_material.observed_paths(folder, rgb, ids, Grid(100, 80))
            self.assertEqual(count, 2)
            xml = (folder / "observed_glints.svg").read_text()
            self.assertNotIn("<image", xml)
            self.assertEqual(xml.count("<path "), 2)
            np.testing.assert_array_equal(render(xml)[..., 3] > 0, ids == hair_material.GROUP)


if __name__ == "__main__":
    unittest.main()
