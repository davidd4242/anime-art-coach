"""Controlled, label-independent tests for native tone, mark and safety logic."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import colourspace as cs
from character_kit import paint_marks as marks
from character_kit import paint_native as native
from character_kit import paint_reference as reference
from character_kit import paint_surfaces as surfaces
from character_kit import reading_paint as paint
from character_kit import visible_parts as parts


def fields(rgba, material=parts.CLOTH, owner=None, lock=None):
    shape = rgba.shape[:2]
    family = np.full(shape, material, "u1")
    family[rgba[:, :, 3] == 0] = 0
    data = np.ones(shape, "u2") if owner is None else owner.copy()
    data[family == 0] = 0
    info = {"body_xywh": [0, 0, shape[1], shape[0]]}
    prior, _ = paint.paint_roles(rgba, family, data, info, np.zeros(shape, bool))
    return {
        "part_id": data,
        "material": family,
        "paint": prior,
        "lock_id": np.zeros_like(data) if lock is None else lock,
        "review": np.zeros_like(family),
        "feature_id": np.zeros_like(family),
    }


def classify(image, material=parts.CLOTH, owner=None, lock=None):
    low = fields(image, material, owner, lock)
    planes = {k: a.copy() for k, a in low.items()}
    tags, info = native.refine(image, image, planes, low, ["none"], {}, [], [])
    native.validate(tags, planes, info, {})
    return planes["paint"], tags, planes["review"]


def rgba_lab(L, a, b):
    lab = np.stack(np.broadcast_arrays(L, a, b), axis=-1).astype("f")
    rgb = cs.encode(cs.from_lab(lab).clip(0, 1))
    return np.dstack([np.uint8(np.rint(rgb * 255)), np.full(rgb.shape[:2], 255, "u1")])


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[:192, :256]

    def test_gradient_is_not_a_shadow_even_with_a_large_lightness_span(self):
        for L, a, b, material in [
            (66 - self.y * 0.10, 47, 16, parts.CLOTH),
            (88 - self.y * 0.17, 12 + 0.21 * self.y, 6, parts.HAIR),
        ]:
            pic = rgba_lab(L, a, b)
            copy = pic.copy()
            tones, _, _ = classify(pic, material)
            self.assertGreater(np.mean(tones == paint.BASE), 0.99)
            self.assertFalse((tones == paint.HIGHLIGHT).any())
            np.testing.assert_array_equal(pic, copy)

    def test_slanted_cel_shadow_on_a_red_fade_is_continuous(self):
        shade = self.x > 145 + 0.21 * self.y
        image = rgba_lab(70 - self.y * 0.11 - 7 * shade, 41, 14)
        tones, _, _ = classify(image)
        self.assertGreater(np.mean(tones[shade] == paint.SHADOW), 0.98)
        self.assertGreater(np.mean(tones[~shade] == paint.BASE), 0.98)
        self.assertTrue((tones[:, 210] == paint.SHADOW).all())
        self.assertFalse(np.isin(tones, [paint.LINE, paint.HIGHLIGHT]).any())

    def test_same_lightness_different_roles_due_to_local_gradient(self):
        shaded = self.x > 160
        image = rgba_lab(66 - self.y * 0.10 - 9 * shaded, 47, 16)
        tones, _, _ = classify(image)
        np.testing.assert_array_equal(image[140, 72], image[50, 200])
        self.assertEqual(tones[140, 72], paint.BASE)
        self.assertEqual(tones[50, 200], paint.SHADOW)

    def test_both_intermediate_and_deep_shadow_survive(self):
        image = rgba_lab(71 - 9 * (self.x > 110) - 9 * (self.x > 200), 34, 8)
        roles, _, _ = classify(image)
        self.assertEqual(roles[80, [66, 142, 216]].tolist(), [paint.BASE, paint.SHADOW, paint.SHADOW])

    def test_soft_white_cloth_and_warm_skin_are_not_ink(self):
        for image, material, cut in (
            (rgba_lab(98 - 6 * (self.x > 130), 2, -2 - 4 * (self.x > 130)), parts.CLOTH, 130),
            (rgba_lab(96 - 17 * (self.x > 168), 3 + 11 * (self.x > 168), 4), parts.LEG, 168),
        ):
            tones, _, _ = classify(image, material)
            self.assertGreater(np.mean(tones[self.x > cut] == paint.SHADOW), 0.99)
            self.assertFalse((tones == paint.LINE).any())

    def test_distinct_print_colour_is_a_flat_not_a_cast(self):
        image = rgba_lab(92 - 25 * (self.x > 120), 35 * (self.x > 120), 14 * (self.x > 120))
        roles, _, _ = classify(image)
        self.assertTrue((roles == paint.BASE).all())

    def test_two_regions_with_same_hue_do_not_share_a_reference(self):
        image = rgba_lab(84 - 23 * (self.x >= 126), 10, 4)
        owner = np.where(self.x < 126, 1, 2).astype("u2")
        roles, _, _ = classify(image, owner=owner)
        self.assertFalse((roles == paint.SHADOW).any())

    def test_sparse_marks_do_not_shift_the_lit_plane(self):
        y, x = np.indices((100, 112))
        expected = 65 + 5 * x.ravel() / 112 - 14 * y.ravel() / 100
        target = expected.copy()
        mask = x.ravel() % 7 == 0
        target[mask] = 99
        prediction = reference._lit_plane(x.ravel() / 112, y.ravel() / 100, target, ~mask)
        self.assertLess(np.max(np.abs(prediction - expected)), 1.5)

    def test_plateau_contacts_cannot_jump_an_unobserved_separator(self):
        plate = np.ones((55, 50), int)
        plate[:, 21:24] = 0
        plate[:, 24:] = 2
        owner = np.ones_like(plate)
        counts = np.bincount(plate.ravel())
        owner[:, 22] = 3
        self.assertEqual(len(surfaces._meetings(plate, owner, counts, 25)), 0)
        owner[:, 22] = 0
        self.assertEqual(len(surfaces._meetings(plate, owner, counts, 25)), 0)
        owner[:] = 1
        plate[:, 23] = 2
        self.assertGreater(len(surfaces._meetings(plate, owner, counts, 25)), 10)


class StrokeTests(unittest.TestCase):
    def test_single_isolated_hair_streak_is_review_only_but_a_row_is_retained(self):
        image = np.full((180, 192, 4), [184, 32, 70, 255], np.uint8)
        image[15:135, 24:36, :3] = 253
        image[29:150, 52:54, :3] = 251
        for x in (62, 72, 82):
            image[39:75, x : x + 2, :3] = [241, 163, 182]
        roles, tags, review = classify(image, parts.HAIR)
        self.assertEqual(roles[64, 28], paint.BASE)
        self.assertEqual(tags[64, 52], native.ISOLATED)
        self.assertEqual(roles[64, 52], paint.UNCERTAIN)
        self.assertTrue(review[64, 52] & 64)
        self.assertTrue((roles[64, [62, 72, 82]] == paint.HIGHLIGHT).all())

    def test_fan_requires_shared_direction_and_colour_context(self):
        def candidate(i, angle, colour):
            axis = np.array([np.sin(angle), np.cos(angle)])
            return (i, *(24 * axis), axis, 18.0, np.array(colour))

        pink = [244, 216, 222]
        row = [candidate(i, a, pink) for i, a in enumerate([-0.45, 0, 0.45])]
        self.assertEqual(marks._clustered(row, 1.0), {0, 1, 2})
        row[-1] = candidate(2, 0.45, [20, 58, 170])
        self.assertEqual(marks._clustered(row, 1.0), set())

    def test_different_hair_pieces_cannot_supply_reflection_banks(self):
        image = np.full((82, 99, 4), [178, 60, 91, 255], np.uint8)
        image[:, 50:53, :3] = [254, 254, 254]
        locks = np.full((82, 99), 1, "u2")
        locks[:, 50:53] = 2
        locks[:, 53:] = 3
        roles, _, _ = classify(image, parts.HAIR, lock=locks)
        self.assertFalse((roles[:, 50:53] == paint.HIGHLIGHT).any())

    def test_dark_ink_of_multiple_widths(self):
        image = np.full((180, 160, 4), [243, 153, 178, 255], np.uint8)
        image[14:150, 21:22, :3] = [174, 51, 79]
        image[14:150, 70:72, :3] = [100, 21, 50]
        image[14:150, 118:122, :3] = [109, 32, 54]
        roles, _, _ = classify(image)
        np.testing.assert_array_equal(roles[80, [21, 70, 71, 119, 120]], paint.LINE)
        self.assertFalse((roles == paint.HIGHLIGHT).any())

    def test_alpha_gap_has_no_colour_and_inner_border_does_not_borrow_light(self):
        a = np.full((140, 125, 4), [67, 42, 98, 255], np.uint8)
        a[:, 64:] = [251, 243, 247, 255]
        a[:, 63] = [15, 251, 7, 0]
        p = fields(a)
        config = {"one": {"ink": {"native_px": [1, 2.0, 2.6], "n": 300}}}
        ref = reference.estimate(a, p)
        tags, _ = native.read_pixels(a, p, ref, ["none"], config)
        self.assertFalse((tags[:, 62] == native.RIM).any())
        self.assertTrue((tags[:, 63] == native.OUT).all())
        a[:, 63] = [255, 32, 108, 0]
        updated, _ = native.read_pixels(a, p, reference.estimate(a, p), ["none"], config)
        np.testing.assert_array_equal(tags, updated)
        a[:, 64:66, :3] = [98, 22, 70]
        roles, _, _ = classify(a)
        self.assertTrue((roles[20:90, 64] == paint.LINE).all())

    def test_transitive_lock_connections_do_not_defeat_an_outline_or_occlusion(self):
        planes = {"part_id": np.ones((8, 60), "u2"), "lock_id": np.tile(np.repeat([1, 2, 3], 20), (8, 1))}
        contacts = [
            {"tracks": [a, b], "order": "continuous", "local_ink_guard": False} for a, b in [(1, 2), (2, 3)]
        ]
        self.assertEqual(np.unique(native.bank_owners(planes, contacts)).size, 1)
        for state in ("occluded", "crossing", "divider", "uncertain"):
            bad = contacts + [{"tracks": [1, 3], "order": state, "local_ink_guard": False}]
            self.assertEqual(np.unique(native.bank_owners(planes, bad)).size, 3)
        contacts[0]["local_ink_guard"] = True
        self.assertEqual(np.unique(native.bank_owners(planes, contacts)).size, 2)

    def test_distant_zero_support_never_converts_a_hard_step_to_ink(self):
        img = np.full((107, 88, 4), [241, 237, 235, 255], np.uint8)
        img[:, 37:] = [118, 50, 33, 255]
        roles, _, _ = classify(img)
        self.assertFalse(np.isin(roles, [paint.LINE, paint.HIGHLIGHT]).any())

    def test_coloured_iris_reflection_and_sclera_remain_separate(self):
        img = np.full((96, 111, 4), [36, 20, 83, 255], np.uint8)
        img[41:44, 50:53, :3] = [139, 109, 195]
        img[38:49, 67:74, :3] = 245
        low = fields(img, parts.FACE)
        low["feature_id"][40:46, 49:54] = 1
        eye = {"box": [28, 30, 84, 72], "iris": [49, 46], "radii": [13.0, 15.0]}
        ref = reference.estimate(img, low)
        tags, _ = native.read_pixels(img, low, ref, ["none", "eye_1_iris"], {}, eyes=[eye])
        self.assertEqual(tags[42, 51], native.GLINT)
        self.assertFalse((native.ROLES[tags][38:49, 67:74] == paint.HIGHLIGHT).any())


class RasterTests(unittest.TestCase):
    def test_tile_boundaries_leave_identical_marks_and_unchanged_source(self):
        rng = np.random.default_rng(16)
        h, w = 137, 163
        image = np.full((h, w, 4), [223, 59, 103, 255], np.uint8)
        image[:, :, 0] -= rng.integers(0, 4, (h, w), dtype="u1")
        image[8:121, 30:32, :3] = [245, 250, 250]
        image[60:64, 6:157, :3] = [121, 31, 58]
        image[66:91, 95:134, :3] = [151, 37, 70]
        image[85:91, 132:144, 3] = 0
        image[:36, :16, 3] = 0
        before = image.copy()
        planes = fields(image)
        refs = reference.estimate(image, planes)
        window = [{"box": [8, 13, 91, 88], "iris": [49, 51], "radii": [19, 20]}]
        profile = {"cloth": {"ink": {"native_px": [2.0, 2.7, 3.0], "n": 130}}}
        for size in (32, 49, 212):
            tags, _ = native.read_pixels(image, planes, refs, ["none"], profile, tile=size, eyes=window)
            if size == 32:
                expected = tags
            else:
                np.testing.assert_array_equal(tags, expected)
        np.testing.assert_array_equal(image, before)
        self.assertFalse(tags[85:91, 132:144].any())

    def test_unstable_capture_width_is_limited_on_thumbnails(self):
        profile = {"badge": {"ink": {"native_px": [0.8, 2.7, 3.0], "n": 120}}}
        self.assertEqual(native.stroke_width(profile, (400, 300)), 1.0)
        self.assertAlmostEqual(native.stroke_width(profile, (3600, 2800)), 2.7)

    def test_ink_ridge_preserves_thin_saturated_boundary_of_similar_lightness(self):
        image = np.full((101, 110, 4), [216, 166, 183, 255], np.uint8)
        image[7:-7, 50, :3] = [254, 139, 143]
        tones, tags, _ = classify(image)
        self.assertEqual(tones[25, 50], paint.LINE)
        self.assertIn(int(tags[25, 50]), (native.INK, native.TINT))

    def test_empty_support_and_single_visit_return_abstentions(self):
        pic = np.full((33, 51, 4), [0, 255, 0, 0], np.uint8)
        pic[17, 31] = [143, 58, 136, 18]
        result, tags, review = classify(pic)
        self.assertEqual(np.count_nonzero(result), 1)
        self.assertEqual(result[17, 31], paint.UNCERTAIN)
        self.assertEqual(tags[17, 31], native.UNRESOLVED)
        self.assertEqual(review[17, 31], 64)

    def test_iris_geometry_is_required_and_a_large_colour_band_is_not_a_glint(self):
        under = np.ones((40, 42), np.uint8)
        testing = under.copy()
        testing[4:15, 10:24] = native.PENDING_IRIS
        testing[22:24, 14:16] = native.PENDING_IRIS
        eyes = [{"box": [0, 0, 40, 40], "radii": [11, 9], "iris": [20, 15]}]
        marks.compact_glints(testing, under, eyes, native.PENDING_IRIS, native.GLINT)
        self.assertEqual(testing[8, 13], 1)
        self.assertEqual(testing[23, 15], native.GLINT)
        self.assertFalse((testing == native.PENDING_IRIS).any())

    def test_blank_hidden_rgb_is_ignored_even_next_to_a_stroke(self):
        a = np.full((130, 95, 4), [205, 40, 63, 255], np.uint8)
        a[7:121, 49:56, 3] = 0
        a[24:88, 58:60, :3] = 254
        one = classify(a, parts.HAIR)
        a[a[:, :, 3] == 0, :3] = [166, 233, 40]
        two = classify(a, parts.HAIR)
        for p, q in zip(one, two, strict=True):
            np.testing.assert_array_equal(p, q)


class KeylineTests(unittest.TestCase):
    def test_enclosed_white_inset_cannot_shade_the_entire_material(self):
        import cv2

        _, x = np.mgrid[:800, :194]
        image = rgba_lab(94 - 11 * (x > 160), 2.0, -4.0)
        cv2.ellipse(image, (85, 400), (35, 240), 0, 0, 360, (255, 255, 255, 255), -1)
        cv2.ellipse(image, (85, 400), (35, 240), 0, 0, 360, (203, 128, 146, 255), 1)
        base = fields(image, parts.SHOE)
        lab = cv2.cvtColor(image[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
        groups, _, _, graph = reference.pigment_ids(
            lab, base["material"], base["part_id"], base["lock_id"], base["part_id"] > 0
        )
        self.assertTrue(graph[2][graph[0][400, 85]])
        self.assertNotEqual(groups[400, 40], groups[400, 85])
        roles, _, _ = classify(image, parts.SHOE)
        self.assertTrue((roles[25:-25, 8:40] == paint.BASE).all())
        self.assertEqual(
            roles[400, [85, 120, 140, 178]].tolist(), [paint.BASE, paint.LINE, paint.BASE, paint.SHADOW]
        )

    def test_a_single_outlined_boundary_is_not_a_closed_insert(self):
        _, x = np.mgrid[:800, :168]
        a = rgba_lab(80 - 15 * (x >= 100), 22, 9)
        a[:, 99, :3] = 78
        base = fields(a)
        import cv2

        c = cv2.cvtColor(a[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
        graph = surfaces.plateaus(c, base["part_id"])
        self.assertFalse(graph[2].any())
        roles, _, _ = classify(a)
        self.assertEqual(roles[350, 110], paint.SHADOW)


class ProbeTests(unittest.TestCase):
    def test_only_approved_public_samples_and_exact_bound_coordinates(self):
        from character_kit.observe import read
        from score_paint import validate

        root = Path(__file__).resolve().parents[1]
        files = sorted((root / "tests" / "paint_samples").glob("*.json"))
        self.assertEqual([p.name for p in files], ["momo.json", "starfish.json"])
        for file in files:
            record = read(file)
            src = root / "examples" / (file.stem + ".png")
            validate(src, record)
            self.assertEqual(len(record["probes"]), 32)
            with self.assertRaises(ValueError):
                validate(src, dict(record, sha256="other"))
            with self.assertRaises(ValueError):
                validate(src, dict(record, probes=record["probes"] * 2))
            row = record["probes"][0]
            for kwargs in ({"xy": [-1, 1]}, {"xy": [0, 1.0]}, {"role": "outside"}, {"rgb": "#000000"}):
                with self.assertRaises(ValueError):
                    validate(src, dict(record, probes=[dict(row, **kwargs)]))

    def test_neighbouring_hit_cannot_alter_exact_score_and_collision_is_reported(self):
        from tempfile import TemporaryDirectory

        from character_kit.observe import save, write
        from score_paint import measure

        base = {"area": "ink", "role": "line", "split": "check"}
        probes = {
            "size": [100, 100],
            "probes": [dict(base, xy=[15, 14], key="a"), dict(base, xy=[14, 14], key="b")],
        }
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            image = np.full((50, 50), paint.BASE, "u1")
            image[7, 8] = paint.LINE
            save(p / "paint.png", image)
            save(p / "review.png", np.zeros_like(image))
            write(p / "inspection.json", {"source_sha256": "scaled", "size": [50, 50]})
            result = measure(p, probes)
        self.assertEqual(result["collisions"], 1)
        self.assertEqual(result["overall"]["hits"], 0)
        self.assertEqual(result["overall"]["classes"]["line"]["fn"], 2)
        self.assertEqual(result["overall"]["classes"]["base"]["fp"], 2)

    def test_unresolved_pixels_still_count_as_missed_target(self):
        from score_paint import summary

        rows = [
            {"role": "highlight", "prediction": p, "flags": 0}
            for p in ("uncertain", "transition", "highlight")
        ]
        record = summary(rows)
        self.assertEqual((record["hits"], record["n"], record["unresolved"]), (1, 3, 2))
        self.assertEqual(record["classes"]["highlight"]["fn"], 2)


class StabilityTests(unittest.TestCase):
    def test_area_reduction_takes_no_weight_from_hidden_colour(self):
        a = np.full((4, 4, 4), [0, 255, 0, 0], np.uint8)
        a[::2, ::2] = [207, 50, 118, 255]
        down = cs.reduced(a, 2)
        np.testing.assert_array_equal(down, np.full((2, 2, 4), [207, 50, 118, 64], np.uint8))

    def test_coordinates_ignore_transparent_canvas_and_never_relabel(self):
        from character_kit import paint_stability as scale

        small = np.uint8([[2, 4], [1, 0]])
        native = np.uint8([[1, 2, 3, 1], [2, 4, 4, 0], [5, 2, 1, 0], [1, 1, 1, 6]])
        original = native.copy()
        result, pairs = scale.compare(native, small)
        np.testing.assert_array_equal(native, original)
        np.testing.assert_array_equal(
            result, np.uint8([[2, 1, 5, 4], [1, 3, 1, 0], [6, 2, 7, 0], [1, 1, 7, 7]])
        )
        self.assertEqual(pairs.sum(), np.count_nonzero(native))
        self.assertEqual(scale._project(64, 65, 32), 31)
        with self.assertRaises(ValueError):
            scale.compare(small, native)
        with self.assertRaises(ValueError):
            scale.compare(native, np.full_like(small, 32))

    def test_optional_audit_protects_input_and_binds_both_passes(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from character_kit import inspection, observe
        from character_kit import paint_stability as scale
        from character_kit.observe import digest, save
        from test_inspection_roundtrip import observations

        with (
            TemporaryDirectory() as tmp,
            patch.object(observe, "models_at", lambda _: {}),
            patch.object(observe, "observe_master", observations),
        ):
            d = Path(tmp)
            src = d / "input.png"
            a = np.full((159, 97, 4), [212, 90, 102, 255], np.uint8)
            a[42:66, 22, :3] = 240
            save(src, a)
            inspection.run(src, d / "read", None)
            original = [digest(src), digest(d / "read/inspection.json"), digest(d / "read/paint.png")]
            result = scale.audit(src, d / "read", d / "study", None, points=[[16, 20], [96, 158]])
            self.assertEqual(result["half_size"], [49, 80])
            self.assertEqual(result["points"][1]["half_xy"], [48, 79])
            self.assertEqual(sum(result["counts"].values()), 159 * 97)
            self.assertFalse(result["authorizes_edit"])
            self.assertEqual(
                original, [digest(src), digest(d / "read/inspection.json"), digest(d / "read/paint.png")]
            )
            for name, expected in result["files"].items():
                self.assertEqual(digest(d / "study" / name), expected)
            with self.assertRaises(FileExistsError):
                scale.audit(src, d / "read", d / "study", None)
            with self.assertRaises(ValueError):
                scale.audit(src, d / "read", d / "bad", None, points=[[-1, 17]])
            self.assertFalse((d / "bad").exists())
            a[0, 0, 0] -= 1
            save(src, a)
            with self.assertRaisesRegex(ValueError, "Source"):
                scale.audit(src, d / "read", d / "changed", None)
