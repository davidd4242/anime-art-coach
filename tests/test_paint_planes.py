"""Synthetic checks for independent light/pigment layers, local stains and paint vetoes."""

import sys
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import foreign_pigment
import hair_material
import paint_planes
import pigment_review
from colorfix import to_lab
from layers import Stack
from studio_grid import Grid, slices


def materials(shape=(160, 180)):
    h, w = shape
    ids = np.ones(shape, np.uint16)
    roles = np.zeros(shape, np.uint8)
    ink = np.zeros(shape, np.float32)
    return ids, roles, ink, [{"id": 1, "part": "hair", "box": [0, 0, w, h], "pixels": h * w}]


def fit(rgb, kind="hair"):
    ids, roles, ink, parts = materials(rgb.shape[:2])
    parts[0]["part"] = kind
    lab = to_lab(rgb)
    roles = hair_material.analyse(rgb, lab, ids > 0)
    out = paint_planes.read(lab, ids, parts, ids > 0, ink, roles)
    return out, parts, roles


class PlaneTests(unittest.TestCase):
    def test_tinted_light_can_share_pale_base(self):
        rgb = np.full((160, 180, 3), 0.99, np.float32)
        rgb[45:116, 85:91] = np.float32([209, 242, 253]) / 255.0
        original = rgb.copy()
        study, parts, role = fit(rgb)
        self.assertTrue((role[51:111, 86] == hair_material.PALE).all())
        self.assertTrue((study.light[51:111, 86] >= 128).all())
        self.assertFalse(study.light[55:111, 120:].any())
        self.assertEqual(study.regions[50, 86], study.regions[50, 100])
        np.testing.assert_array_equal(rgb, original)
        stack = Stack(rgb.copy(), np.ones_like(rgb), np.zeros_like(rgb), np.zeros((160, 180, 4), np.float32))
        plate, shadow, glint, edge = paint_planes.separate(stack, study, parts)
        self.assertTrue((glint[51:111, 86, 3] > 0).all())
        self.assertFalse(edge.any())
        rebuild = plate.astype(float) * shadow / 255.0
        rebuild += (glint[..., :3] - rebuild) * glint[..., 3:] / 255.0
        np.testing.assert_allclose(rebuild, original * 255.0, atol=1.8)

    def test_uniform_pigment_is_not_its_own_light(self):
        for base in ([219, 242, 251], [255, 255, 255], [239, 100, 117], [248, 224, 208]):
            img = np.full((160, 180, 3), base, np.float32) / 255
            study, _, _ = fit(img)
            self.assertEqual(int(study.light.max()), 0)
            self.assertEqual(int(study.shade.max()), 0)

    def test_pale_skin_requires_more_than_a_screen_coefficient(self):
        ids, roles, ink, parts = materials()
        parts[0]["part"] = "arm"
        screen = np.zeros_like(ink)
        screen[10:36, 28:120] = 1
        screen[77:110, 82:84] = 1
        for colour in ([255, 255, 255], [255, 245, 235]):
            rgb = np.full((*ids.shape, 3), colour, np.float32) / 255
            rgb[73:115, 50:105] *= 0.72
            rgb[77:110, 82:84] = np.float32(colour) / 255
            study = paint_planes.read(to_lab(rgb), ids, parts, ids > 0, ink, roles, screen)
            self.assertFalse(study.light[10:36, 28:120].any())
            self.assertGreaterEqual(study.light[85, 82], 128)
            self.assertGreaterEqual(study.shade[85, 70], 128)

    def test_contour_separates_fills_but_a_hard_shadow_stays_on_the_cloth(self):
        rgb = np.full((160, 180, 3), 0.94, np.float32)
        rgb[:, :66] = 0.52
        shared, _, _ = fit(rgb, "dress")
        self.assertEqual(shared.regions[60, 30], shared.regions[60, 105])
        self.assertGreaterEqual(shared.shade[60, 30], 128)
        rgb[:, 66:68] = 0.22
        split, parts, _ = fit(rgb, "dress")
        self.assertNotEqual(split.regions[60, 30], split.regions[60, 105])
        self.assertEqual(split.shade[60, 30], 0)
        self.assertEqual(split.light[60, 105], 0)
        self.assertEqual(sum(p["pixels"] for p in split.palette), rgb.shape[0] * rgb.shape[1])
        stack = Stack(rgb, np.ones_like(rgb), np.zeros_like(rgb), np.zeros((*rgb.shape[:2], 4), np.float32))
        base, shadow, _, _ = paint_planes.separate(stack, split, parts)
        np.testing.assert_allclose(base[60, 30], rgb[60, 30] * 255, atol=1)
        self.assertGreaterEqual(shadow[60, 30, 0], 254)

    def test_separate_islands_of_one_colour_need_their_own_boundary(self):
        # A dark insert and a cast shadow can have the same RGB.
        rgb = np.full((160, 180, 3), 0.94, np.float32)
        rgb[15:145, 15:75] = 0.21
        rgb[17:143, 17:73] = 0.57
        rgb[42:75, 112:137] = 0.57
        study, _, _ = fit(rgb, "dress")
        self.assertNotEqual(study.regions[55, 52], study.regions[55, 122])
        self.assertEqual(study.regions[55, 122], study.regions[55, 100])
        self.assertEqual(study.shade[55, 52], 0)
        self.assertGreaterEqual(study.shade[55, 122], 128)

    def test_unseen_gap_does_not_prove_a_separating_outline(self):
        ids, roles, ink, parts = materials()
        parts[0]["part"] = "dress"
        rgb = np.full((*ids.shape, 3), 0.9, np.float32)
        rgb[:, :66] = 0.57
        rgb[:, 66:68] = 0.18
        ids[:, 66:68] = 0
        study = paint_planes.read(to_lab(rgb), ids, parts, ids > 0, ink, roles)
        self.assertEqual(study.regions[55, 52], study.regions[55, 122])
        self.assertFalse(study.regions[:, 66:68].any())

    def test_eye_window_continues_cheek_without_changing_samples_or_iris(self):
        ids, roles, ink, parts = materials()
        parts[0]["part"] = "face"
        rgb = np.full((*ids.shape, 3), [254, 229, 232], np.float32) / 255
        record = {"origin": "automatic", "box": [40, 42, 125, 92], "iris": [43, 24, 12, 14]}
        guard = np.zeros_like(ids, bool)
        guard[42:92, 40:125] = True
        ink[58:62, 48:110] = 1
        rgb[62:70, 110:117] = 1
        window = paint_planes.eye_margins(guard, [record])
        args = (to_lab(rgb), ids, parts, ~guard, ink, roles)
        normal = paint_planes.read(*args)
        fitted = paint_planes.read(*args, face_windows=window)
        self.assertEqual(fitted.regions[91, 95], fitted.regions[92, 95])
        self.assertTrue(fitted.cheek[91, 95])
        self.assertFalse(fitted.cheek[66, 83])
        self.assertFalse(fitted.cheek[58:62, 48:110].any())
        self.assertFalse(fitted.cheek[62:70, 110:117].any())
        self.assertFalse(fitted.cheek[~guard].any())
        self.assertFalse(fitted.light[guard].any())
        for key in ("rgb", "sample_count", "mid_lab"):
            self.assertEqual(normal.palette[0][key], fitted.palette[0][key])

    def test_eye_margin_needs_unbroken_skin_and_reliable_automatic_location(self):
        guard = np.full((100, 100), True)
        record = {"box": [25, 25, 75, 75], "origin": "automatic"}
        self.assertFalse(paint_planes.eye_margins(guard, [record]).any())
        record["locator"] = {"closed_or_narrow": True}
        manual = dict(record, origin="manual", box=[25, 25, 75, 35])
        area = paint_planes.eye_margins(guard, [manual, record])
        self.assertTrue(area[40, 50])
        self.assertFalse(area[29, 50])
        lab = np.full((100, 100, 3), [90, 8, 6], np.float32)
        ink = np.zeros_like(guard, np.float32)
        ink[37:71, 28:72] = 1
        ink[39:69, 30:70] = 0
        measured = paint_planes._cheek(lab, ink, ~area, area)
        self.assertFalse(measured[53, 51])
        self.assertTrue(measured[73, 51])
        lab[:, :, 1:] = 0
        self.assertFalse(paint_planes._cheek(lab, ink, ~area, area).any())

    def test_shadow_is_not_flat_pigment(self):
        rgb = np.full((160, 180, 3), [255, 238, 225], np.float32) / 255.0
        rgb[82:125] = np.float32([230, 183, 179]) / 255.0
        study, parts, _ = fit(rgb, "leg")
        self.assertGreaterEqual(study.shade[92, 101], 128)
        self.assertFalse(study.shade[53, 101])
        self.assertEqual(study.regions[92, 101], study.regions[53, 101])
        self.assertFalse(study.edge[92, 101])
        self.assertFalse(study.edge.any())
        source = Stack(rgb, np.ones_like(rgb), np.zeros_like(rgb), np.zeros((160, 180, 4), np.float32))
        plate, shadow, _, _ = paint_planes.separate(source, study, parts)
        self.assertLess(np.max(abs(plate[92, 101].astype(int) - plate[53, 101])), 3)
        self.assertLess(shadow[92, 101, 1], 215)

    def test_rim_needs_light_and_dark_banks_in_one_material(self):
        shape = (100, 100)
        z = np.full((*shape, 3), [95.0, 4.0, 0.0], np.float32)
        z[:, 49] = [82, 29, 2]
        mask = np.ones(shape, bool)
        self.assertFalse(paint_planes.rim_signal(z, mask, 900).any())
        z[:, :49] = [78, 16, 1]
        rim = paint_planes.rim_signal(z, mask, 900)
        self.assertGreater(rim[56, 49], 0.9)
        mask[:, :49] = False
        self.assertFalse(paint_planes.rim_signal(z, mask, 900).any())

    def test_repeated_warm_rim_is_distinct_from_chroma_spike(self):
        ids, roles, ink, _parts = materials()
        z = np.full((*ids.shape, 3), [88.0, 19.0, 4.0], np.float32)
        study = paint_planes.Study(np.zeros_like(z), ids, roles, roles, np.full_like(roles, 255), [])
        sl = (20, 20, 45, 25)

        def check():
            return pigment_review.classify(
                z, ids, ink, ink, study, "shadow_tint", sl, np.ones((5, 25), bool), 1, {}, 19.0
            )

        self.assertEqual(check()["status"], "keep")
        z[slices(sl)][..., 1] = 34.0
        self.assertEqual(check()["status"], "repair")

    def test_normal_layers_invert_even_white_and_black(self):
        rng = np.random.default_rng(41)
        a = rng.random((2000, 3), dtype=np.float32)
        a[:40] = 1.0
        a[40:80] = 0.0
        b = rng.random((2000, 3), dtype=np.float32)
        b[100:200] = 0.0
        b[300:400] = 1.0
        b[400:500] = a[400:500]
        over = paint_planes._over(a, b) / 255.0
        result = a + (over[:, :3] - a) * over[:, 3:]
        np.testing.assert_allclose(b, result, atol=0.51 / 255)
        self.assertTrue((over[400:500, 3] == 0).all())


class DefectTests(unittest.TestCase):
    def setUp(self):
        h, w = 720, 600
        self.ids, self.roles, self.ink, self.parts = materials((h, w))
        self.depth = np.zeros_like(self.ink)
        self.ok = self.ids > 0
        self.grid = Grid(w, h)
        self.image = np.full((h, w, 3), [244, 230, 221], np.uint8)
        self.image[:, :, 1] -= np.arange(w, dtype=np.uint16)[None, :] // 32
        self.mark = np.s_[332:337, 160:165]
        self.source = self.image.copy()
        self.image[self.mark] = [51, 160, 106]

    def detect(self):
        rgb = self.image.astype(np.float32) / 255.0
        return foreign_pigment.evidence(rgb, to_lab(rgb), self.ink, self.depth, self.ok, self.grid)

    def test_hidden_colour_cannot_attach_a_stain_to_the_silhouette(self):
        self.image[:] = [152, 48, 93]
        self.image[self.mark] = [162, 102, 58]
        self.ok[:, 170:] = False
        first = self.detect()
        self.assertEqual(len(first), 1)
        for hidden in ([0, 0, 0], [15, 254, 95]):
            self.image[~self.ok] = hidden
            found = self.detect()
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0].box, first[0].box)
            np.testing.assert_array_equal(found[0].mask(), first[0].mask())
            np.testing.assert_array_equal(found[0].rgb, first[0].rgb)
        self.ok[:, 166:] = False
        self.assertFalse(self.detect())

    def test_flat_and_grayscale_preflight_are_empty_lists(self):
        # A flat stage or a grayscale underpainting may have no chromatic
        # components at all. Studio still counts and iterates the proposal list.
        self.image[:] = self.source
        self.assertEqual(self.detect(), [])
        self.image[:] = 217
        self.image[:, 156:163] = 17
        fields = self.detect()
        self.assertEqual(fields, [])
        plate = Image.fromarray(self.image)
        self.assertIs(foreign_pigment.for_parsing(plate, fields), plate)
        self.assertEqual(foreign_pigment.assign(fields, self.ids, {}, self.ok, self.roles), [])
        self.ok[:] = False
        self.assertEqual(self.detect(), [])

    def test_stationary_wash_provenance_and_recovery(self):
        stains = self.detect()
        self.assertEqual(len(stains), 1)
        field = stains[0]
        self.assertEqual(field.part_id, 0)
        self.assertEqual(field.box, (160, 332, 165, 337))
        plate = Image.fromarray(self.image)
        candidate = foreign_pigment.for_parsing(plate, stains)
        np.testing.assert_array_equal(np.array(plate), self.image)
        restored = np.asarray(candidate)
        np.testing.assert_allclose(restored, self.source, atol=1)
        for name in ("hair", "leg", "arm", "sleeve"):
            bound = foreign_pigment.assign(stains, self.ids, {1: name}, self.ok, self.roles)
            self.assertEqual(bound[0].part_id, 1)
            self.assertEqual(bound[0].info["material"], name)
        self.assertEqual(stains[0].part_id, 0)
        self.assertTrue(np.all(self.image[self.mark] == [51, 160, 106]))

    def test_inference_never_overrides_material_or_protection(self):
        fields = self.detect()
        self.assertTrue(fields)
        for name in ("eye", "face", "ornament", "dress", "unknown"):
            self.assertFalse(foreign_pigment.assign(fields, self.ids, {1: name}, self.ok, self.roles))
        with_guard = self.ok.copy()
        with_guard[334, 161] = False
        self.assertFalse(foreign_pigment.assign(fields, self.ids, {1: "hair"}, with_guard, self.roles))
        self.roles[335, 161] = hair_material.GROUP
        self.assertFalse(foreign_pigment.assign(fields, self.ids, {1: "hair"}, self.ok, self.roles))
        self.roles[:] = 0
        self.ids[335:, 161:] = 2
        self.assertFalse(
            foreign_pigment.assign(fields, self.ids, {1: "hair", 2: "hair"}, self.ok, self.roles)
        )

    def test_repeat_and_inset_jewel_remain(self):
        self.image[332:337, 174:179] = [51, 160, 106]
        self.assertFalse(self.detect())
        self.image[332:337, 174:179] = self.source[332:337, 174:179]
        y, x = np.indices(self.ids.shape)
        d = np.hypot(y - 334, x - 162)
        self.image[(d >= 9) & (d <= 11)] = [53, 129, 110]
        self.assertFalse(self.detect())

    def test_outline_void_and_depth_jump_veto(self):
        self.ink[334, 135:154] = 1.0
        self.ink[334, 154:179] = 1.0
        self.assertFalse(self.detect())
        self.ink[:] = 0
        self.depth[:, 164:] = 0.33
        self.assertFalse(self.detect())
        self.depth[:] = 0
        self.ok[:, 167:] = False
        self.assertFalse(self.detect())

    def test_do_not_learn_colours_from_an_outline(self):
        self.image[332:337, 160:165] = self.source[self.mark]
        self.image[330:364, 160:162] = [53, 129, 110]
        self.assertFalse(self.detect())

    def test_bright_drop_near_reflections_and_unsupported_boundaries(self):
        stats = {
            "rise_L": 6.0,
            "shadow_fraction": 0.0,
            "support": 0.08,
            "glint_fraction": 0.0,
            "adjacent_light": 86,
            "same_part_fraction": 1.0,
            "contour_fraction": 0.1,
        }
        ref = {"reference_lab": [81, 8, 15], "material": "hair"}
        self.assertEqual(pigment_review.decide("spot", ref, stats, np.array([87, 6, 14]))[0], "keep")
        stats.update(rise_L=-7.0, adjacent_light=0, same_part_fraction=0.42)
        self.assertEqual(pigment_review.decide("spill", ref, stats, np.array([81, 8, -6]))[0], "review")
        stats.update(shadow_fraction=0.9, support=0.5, same_part_fraction=0.9)
        self.assertEqual(pigment_review.decide("spill", ref, stats, np.array([78, 7, 13]))[0], "keep")
        self.assertEqual(pigment_review.decide("spill", ref, stats, np.array([72, 38, 4]))[0], "repair")

    def test_exposure_is_per_material(self):
        colour = np.full((180, 200, 3), [255, 247, 248], np.float32) / 255.0
        colour[:, 104:] = [0.96, 0.38, 0.51]
        m, _, _ = fit(colour)
        self.assertNotEqual(m.regions[80, 30], m.regions[80, 150])
        self.assertTrue((m.shade[:, 130:] == 0).all())

    def test_evidence_overlay_preserves_exact_pixel_support(self):
        from tempfile import TemporaryDirectory

        from svg_repair import render

        a = np.zeros((80, 100), np.uint8)
        a[2:8, 6] = 128
        a[34:43, 67:92] = 220
        a[36, 69] = 0
        study = paint_planes.Study(None, None, a, np.zeros_like(a), np.zeros_like(a), [])
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            paint_planes.paths(folder, study, np.zeros_like(a))
            data = (folder / "evidence.svg").read_text()
            self.assertNotIn("<image", data)
            self.assertIn('id="shadow"', data)
            np.testing.assert_array_equal(render(data)[..., 3] > 0, a >= 128)

    def test_local_reference_preserves_all_other_pixels(self):
        chips = self.detect()
        self.assertEqual(len(chips), 1)
        current = self.image.astype(np.float32) / 255.0
        # This includes arbitrary (invisible) RGB on a hypothetical matte edge.
        current[0, :] = np.random.default_rng(12).random((current.shape[1], 3))
        stored = current.copy()
        ref = foreign_pigment.for_locks(current, chips)
        use = np.zeros(self.ids.shape, bool)
        use[self.mark] = True
        np.testing.assert_array_equal(current, stored)
        np.testing.assert_array_equal(ref[~use], current[~use])
        np.testing.assert_allclose(ref[use] * 255, self.source[use], atol=1)
        self.assertIsNone(foreign_pigment.for_locks(current, []))

    def test_preflight_logs_real_divider_without_authorising_edit(self):
        chips = self.detect()
        edge = np.zeros_like(self.ok)
        edge[334, 162] = True
        report = []
        strokes = foreign_pigment.assign(
            chips, self.ids, {1: "hair"}, self.ok, self.roles, report=report, separators=edge
        )
        self.assertEqual(strokes, [])
        self.assertEqual(report[0]["reason"], "protected_boundary")
        self.assertEqual(report[0]["boundary_pixels"], 1)

    def test_painted_white_on_opaque_ink_belongs_only_to_light(self):
        h, w = 70, 95
        view = np.full((h, w, 3), [240, 110, 130], np.uint8)
        roles = np.full((h, w), hair_material.DYE, np.uint8)
        for x in (36, 41, 48):
            roles[28:39, x : x + 1] = hair_material.GROUP
        center = roles == hair_material.GROUP
        view[center] = [254, 220, 225]
        ink = np.zeros((h, w, 4), np.uint8)
        ink[center] = [254, 220, 225, 255]
        flat = view.copy()
        shadow = np.full_like(view, 255)
        light = np.zeros_like(ink)
        edge = np.zeros_like(ink)
        planes = paint_planes.Study(
            None, np.ones_like(roles), None, None, None, [{"material": "dyed", "rgb": [240, 110, 130]}]
        )
        paint_planes.lift_dyed_glints(
            (flat, shadow, light, edge), ink, view.astype(np.float32) / 255, planes, roles
        )
        self.assertTrue((ink[center, 3] == 0).all())
        self.assertTrue((light[center, 3] > 0).all())
        self.assertTrue((flat[center, 1] < 115).all())
        actual = flat.astype(float) * shadow / 255
        actual += (light[:, :, :3] - actual) * light[:, :, 3:] / 255
        np.testing.assert_allclose(actual, view, atol=1.1)
