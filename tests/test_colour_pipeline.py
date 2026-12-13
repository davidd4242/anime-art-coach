"""Small deterministic fixtures, independent of the studio weights and user art."""

from __future__ import annotations

import struct
import sys
import unittest
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageCms

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import calibration as cal
from character_kit import cel, finish_colour
from character_kit import colour_key as key
from character_kit import colourspace as cs
from character_kit.observe import digest, save, write
from character_kit.surfaces import ID


def rgbpng(path, data, **chunks):
    code = cv2.COLOR_RGBA2BGRA if data.shape[2] == 4 else cv2.COLOR_RGB2BGR
    png = cv2.imencode(".png", cv2.cvtColor(data, code))[1].tobytes()
    insert = []
    for tag, v in chunks.items():
        chunk = tag.encode("ascii") + v
        insert.append(struct.pack(">I", len(v)) + chunk + struct.pack(">I", zlib.crc32(chunk)))
    path.write_bytes(png[:33] + b"".join(insert) + png[33:])


def label_error(before, after, visible):
    a, b = [cs.lab(cs.decode(f[visible, :3])) for f in (before, after)]
    return np.mean(np.linalg.norm(a[:, 1:] - b[:, 1:], axis=1))


class ColourSpaceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p = Path(temp.name)
        self.rng = np.random.default_rng(838)

    def test_piecewise_transfer_and_all_integer_codes(self):
        pts = np.array([0, 0.001, 0.04045, 0.5, 1], float)
        np.testing.assert_allclose(
            cs.decode(pts), [0, 0.001 / 12.92, 0.04045 / 12.92, 0.21404114048, 1], atol=1e-10
        )
        self.assertAlmostEqual(
            float(cs.encode(np.array([0.0031308], float))[0]), 0.0031308 * 12.92, places=10
        )
        for dtype in (np.uint8, np.uint16):
            maximum = np.iinfo(dtype).max
            ramp = np.arange(maximum + 1, dtype=dtype)
            np.testing.assert_array_equal(np.rint(cs.encode(cs.decode(ramp)) * maximum), ramp)
        mixed = cs.linear_mix(np.zeros(3), np.ones(3), 0.5)
        np.testing.assert_array_equal(np.rint(mixed * 255), [188] * 3)

    def test_d65_primaries_and_inverse(self):
        np.testing.assert_allclose(
            cs.lab(np.eye(3)),
            [[53.24, 80.09, 67.20], [87.73, -86.18, 83.18], [32.30, 79.19, -107.86]],
            atol=0.015,
        )
        np.testing.assert_allclose(cs.lab(np.ones((3, 3))), [[100, 0, 0]] * 3, atol=0.0001)
        samples = self.rng.random((37, 53, 3))
        np.testing.assert_allclose(cs.from_lab(cs.lab(samples)), samples, atol=1e-12)

    def test_gamut_mapping_preserves_lightness_and_hue(self):
        v = np.array([[75, 160, 45], [30, -90, 15], [90, 20, -140], [3, 0, 0]], float)
        rgb, compressed = cs.gamut(v)
        self.assertEqual(int(compressed.sum()), 3)
        out = cs.lab(rgb)
        np.testing.assert_allclose(out[:, 0], v[:, 0], atol=0.001)
        np.testing.assert_allclose(out[:3, 1] * v[:3, 2], v[:3, 1] * out[:3, 2], atol=0.055)
        self.assertTrue(np.all((rgb >= 0) & (rgb <= 1)))
        with self.assertRaises(ValueError):
            cs.gamut(np.array([[190.0, 0, 0]]))

    def test_reject_invalid_tensor_format(self):
        for x in (np.nan, np.inf, -0.01, 1.01):
            with self.assertRaises(ValueError):
                cs.decode(np.array([x]))
        with self.assertRaises(TypeError):
            cs.encode(np.ones((4, 3), dtype="i4"))
        with self.assertRaises(ValueError):
            cs.convert_tensor(np.ones((2, 2)), source="srgb", target="linear")
        with self.assertRaises(ValueError):
            cs.convert_tensor(np.ones((8, 8, 3)), source="bgr", target="srgb")
        with self.assertRaises(ValueError):
            cal.calibrate_tensor(np.ones((2, 3, 4)), space="srgb", reference=np.ones((2, 3, 3)))

    def test_chw_hwc_batched_and_linear_match(self):
        data = self.rng.random((2, 17, 16, 4)).astype("f")
        data[0, :2, :, 3] = 0
        opts = {"reference": data[0], "reference_space": "srgb"}
        a = cal.calibrate_tensor(data, space="srgb", **opts)
        b = cal.calibrate_tensor(
            np.moveaxis(data, 3, 1),
            space="srgb",
            channel_axis=1,
            reference=np.moveaxis(data[0], -1, 0),
            reference_space="srgb",
        )
        np.testing.assert_allclose(a, np.moveaxis(b, 1, -1), atol=1e-6)
        other = cs.convert_tensor(data, source="srgb", target="linear")
        c = cal.calibrate_tensor(other, space="linear", **opts)
        np.testing.assert_allclose(a, c, atol=3e-6)
        np.testing.assert_array_equal(a[:, :, :, 3], data[:, :, :, 3])
        np.testing.assert_array_equal(a[0, :2], data[0, :2])
        single = cal.calibrate_tensor(data[1], space="srgb", **opts)
        np.testing.assert_allclose(a[1], single, atol=2e-6)

    def test_colour_metadata_assumptions_and_profile_validation(self):
        p = self.p / "input.png"
        data = self.rng.integers(0, 256, (50, 53, 4), dtype="u1")
        rgbpng(p, data)
        self.assertIn("assumed", cs.load(p).metadata["source"])
        with self.assertRaises(ValueError):
            cs.load(p, require_profile=True)
        np.testing.assert_array_equal(cs.load(p, space="srgb", require_profile=True).rgba, data)
        rgbpng(p, data, gAMA=struct.pack(">I", 100000))
        got = cs.load(p, require_profile=True)
        np.testing.assert_array_equal(got.rgba[:, :, :3], np.rint(cs.encode(data[:, :, :3]) * 255))
        np.testing.assert_array_equal(got.rgba[:, :, 3], data[:, :, 3])
        rgbpng(p, data, gAMA=struct.pack(">I", 67000))
        with self.assertRaises(ValueError):
            cs.load(p)
        rgbpng(p, data, cHRM=struct.pack(">8I", 31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000))
        with self.assertRaises(ValueError):
            cs.load(p)
        rgbpng(p, data, iCCP=b"bad profile\0\0" + zlib.compress(b"no ICC"))
        with self.assertRaises(ValueError):
            cs.load(p)

    def test_tagged_srgb_png_roundtrips_at_both_depths(self):
        for dtype in (np.uint8, np.uint16):
            for channels in (3, 4):
                p = self.p / (str(dtype) + str(channels) + ".png")
                data = self.rng.integers(0, np.iinfo(dtype).max + 1, (65, 65, channels), dtype=dtype)
                cs.save_srgb(p, data)
                pic = cs.load(p, require_profile=True)
                self.assertEqual(pic.has_alpha, channels == 4)
                self.assertEqual(pic.rgba.dtype, dtype)
                np.testing.assert_array_equal(pic.rgba[:, :, :channels], data)
                with self.assertRaises(FileExistsError):
                    cs.save_srgb(p, data)
                with self.assertRaises(ValueError):
                    cs.load(p, space="linear")

    def test_icc_not_silently_dropped_or_reduced_to_eight_bits(self):
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for dtype in (np.uint8, np.uint16):
            arr = self.rng.integers(0, np.iinfo(dtype).max + 1, (174, 65, 4), dtype=dtype)
            p = self.p / "embedded.png"
            rgbpng(p, arr, iCCP=b"test\0\0" + zlib.compress(profile))
            try:
                result = cs.load(p)
            except ValueError as e:
                if dtype == np.uint16 and "LittleCMS entry points" in str(e):
                    self.skipTest("16-bit ICC native interface unavailable, explicit error verified")
                raise
            np.testing.assert_array_equal(result.rgba[:, :, 3], arr[:, :, 3])
            self.assertTrue(result.metadata["source"].startswith("icc_"))
            np.testing.assert_array_equal(arr, result.rgba)
            if dtype == np.uint16:
                self.assertTrue(np.any(result.rgba[:, :, :3] % 257))
            with self.assertRaises(ValueError):
                cs.load(p, space="linear")

    def test_exif_orientations_for_sixteen_bit_data(self):
        texture = np.arange(60, dtype=np.uint16).reshape(3, 5, 4)
        src = Image.fromarray(np.uint8(texture))
        for number, operation in enumerate(
            (
                None,
                "FLIP_LEFT_RIGHT",
                "ROTATE_180",
                "FLIP_TOP_BOTTOM",
                "TRANSPOSE",
                "ROTATE_270",
                "TRANSVERSE",
                "ROTATE_90",
            ),
            1,
        ):
            target = src.transpose(getattr(Image.Transpose, operation)) if operation else src
            np.testing.assert_array_equal(cs._orient_16(texture, number), np.array(target))


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.rng = np.random.default_rng(58822)
        self.raw = np.zeros((96, 80, 4), dtype=np.uint8)
        self.ids = np.zeros_like(self.raw[:, :, 3])
        cases = [
            ("front_hair", [187, 142, 99]),
            ("arm", [222, 180, 164]),
            ("white_cloth", [224, 224, 240]),
            ("coloured_cloth", [142, 109, 206]),
        ]
        for k, (name, colour) in enumerate(cases):
            section = np.s_[k * 24 : (k + 1) * 24, 3:-3]
            self.ids[section] = ID[name]
            self.raw[section] = np.array([*colour, 255], np.uint8)
        self.raw[:, 3, 3] = 162
        self.raw[:, 2, 3] = 5
        self.block = np.zeros(self.ids.shape, bool)
        self.block[15:21, 20:30] = True
        self.src = self.p / "base.png"
        cs.save_srgb(self.src, self.raw)

    def distorted(self, k):
        v = cs.lab(cs.decode(self.raw[:, :, :3]))
        v[:, :, 1:] *= k
        a = self.raw.copy()
        a[:, :, :3] = np.rint(cs.encode(cs.gamut(v)[0]) * 255)
        return a

    def test_saturated_input_has_fixed_lightness_and_hue(self):
        values = np.array(
            [[33.0, 31.0, -12.0], [78.0, 5.0, -8.0], [60.0, -10.0, 30.0], [100.0, 0, 0], [0, 0, 0]]
        )
        x = cal.transform(values, "front_hair", boost=0.62)
        np.testing.assert_array_equal(x[:, 0], values[:, 0])
        np.testing.assert_allclose(x[:, 1] * values[:, 2], x[:, 2] * values[:, 1], atol=1e-8)
        np.testing.assert_array_equal(values[3:], x[3:])
        self.assertGreater(np.linalg.norm(x[0, 1:]), np.linalg.norm(values[0, 1:]))

    def test_auto_correction_brings_back_chroma_in_either_direction(self):
        target = key.profiles(self.raw, self.ids)
        for strength in (0.57, 1.32):
            source = self.distorted(strength)
            out, report = cal.automatic(source, self.ids, target, protected=self.block)
            sel = (self.raw[:, :, 3] > 222) & ~self.block
            self.assertLess(label_error(self.raw, out, sel), 0.52 * label_error(self.raw, source, sel))
            self.assertEqual(report["common_drift"]["type"], "gain")
            np.testing.assert_array_equal(self.raw[:, :, 3], out[:, :, 3])
            np.testing.assert_array_equal(source[self.block], out[self.block])
            self.assertLess(report["max_abs_delta_L"], 0.3)
            self.assertEqual(report["excluded_changes"], 0)

    def test_identity_key_cannot_invent_any_colour(self):
        target = key.profiles(self.raw, self.ids)
        output, doc = cal.automatic(self.raw, self.ids, target)
        np.testing.assert_array_equal(output, self.raw)
        self.assertEqual(doc["net_change"]["mean_delta_E00"], 0.0)
        self.assertIsNone(doc["common_drift"])

    def test_lone_tint_change_does_not_imply_common_drift(self):
        target = key.profiles(self.raw, self.ids)
        test = self.raw.copy()
        test[:24, :, 1] = 100
        self.assertIsNone(cal.common_drift(key.profiles(test, self.ids), target))

    def test_boost_disabled_and_guarded_image_noop(self):
        ref = key.profiles(self.raw, self.ids)
        a = self.distorted(0.8)
        np.testing.assert_array_equal(cal.apply(a, self.ids, ref, strength=0, boost=0)[0], a)
        np.testing.assert_array_equal(cal.automatic(a, self.ids, ref, protected=~(self.ids < 0))[0], a)

    def test_key_hash_binding_and_single_change(self):
        folder = self.p / "key"
        key.make(self.src, folder)
        rec = key.verify(folder)
        self.assertEqual(rec["references"], ["subject.png", "colour-key.png"])
        p1 = key.prompt(folder, self.p / "prompt1", "Only change the left sleeve.")
        p2 = key.prompt(folder, self.p / "prompt2", "Only change the expression.")
        self.assertEqual(p1["colour_key_sha256"], p2["colour_key_sha256"])
        self.assertNotEqual(p1["prompt_sha256"], p2["prompt_sha256"])
        for line in (key.CEL_PROMPT, key.COLOUR_PROMPT, key.EXCLUDE):
            self.assertIn(line, (self.p / "prompt1/prompt.txt").read_text())
        with self.assertRaises(ValueError):
            key.prompt(folder, self.p / "bad", "item 1\nitem 2")
        (folder / "prompt.txt").write_text("stale")
        with self.assertRaises(ValueError):
            key.verify(folder)

    def test_patch_uses_same_chips_rejects_changed_alpha_mask(self):
        k = self.p / "k"
        key.make(self.src, k)
        d = self.p / "patch"
        d.mkdir()
        for f, a in [("input.png", self.raw), ("mask.png", self.block)]:
            save(d / f, a)
        write(
            d / "request.json",
            {"input_sha256": digest(d / "input.png"), "local_mask_sha256": digest(d / "mask.png")},
        )
        r = key.prompt(k, self.p / "local", "Restore one clasp.", patch=d)
        self.assertEqual(r["references"], ["input.png", "mask.png", "colour-key.png"])
        self.assertEqual(digest(k / "colour-key.png"), r["colour_key_sha256"])
        save(d / "mask.png", ~self.block)
        with self.assertRaises(ValueError):
            key.prompt(k, self.p / "stale", "One thing", patch=d)

    def test_source_swatch_must_be_visible_and_match_origin(self):
        file = self.p / "samples.json"
        recipe = {
            "source_sha256": digest(self.src),
            "size": [80, 96],
            "swatches": [{"name": "hair", "xy": [10, 12], "radius": 1}],
        }
        write(file, recipe)
        self.assertEqual(key.swatches(self.src, self.raw, self.ids, file)[0]["hex"], "#BB8E63")
        recipe["swatches"][0]["xy"] = [0, 0]
        write(file, recipe)
        with self.assertRaises(ValueError):
            key.swatches(self.src, self.raw, self.ids, file)
        write(file, recipe | {"source_sha256": "bad"})
        with self.assertRaises(ValueError):
            key.swatches(self.src, self.raw, self.ids, file)

    def test_hidden_rgb_never_feeds_visible_filter_or_palette(self):
        a = self.raw.copy()
        a[:, :2, :3] = [255, 0, 144]
        for method in ("bilateral", "guided", "both"):
            clean = cel.smooth(self.raw, self.ids, self.block, method)
            other = cel.smooth(a, self.ids, self.block, method)
            np.testing.assert_array_equal(clean[self.raw[:, :, 3] > 0], other[self.raw[:, :, 3] > 0])
            np.testing.assert_array_equal(other[a[:, :, 3] == 0], a[a[:, :, 3] == 0])
            np.testing.assert_array_equal(other[self.block], a[self.block])
            np.testing.assert_array_equal(cel.representative(clean), cel.representative(other))

    def test_filters_preserve_hard_edges_and_reduce_noise(self):
        a = self.raw.copy()
        a[:, 5:72, :3] = np.clip(a[:, 5:72, :3].astype(float) + self.rng.normal(0, 2, (96, 67, 3)), 0, 255)
        a[:, 35:37, :3] = 8
        for method in ("bilateral", "guided", "both"):
            b = cel.smooth(a, self.ids, self.block, method)
            self.assertLess(b[4:17, 42:68, 1].std(), a[4:17, 42:68, 1].std())
            np.testing.assert_array_equal(b[:, 35:37, :3], a[:, 35:37, :3])
            np.testing.assert_array_equal(b[:, :, 3], a[:, :, 3])

    def test_strict_palette_and_detail_recovery(self):
        a = self.raw.copy()
        a[:, 7:72, :3] = self.rng.integers(0, 256, (96, 65, 3), dtype="u1")
        pts = cel.representative(a)
        for k in (16, 32, 64):
            palette = cel.fit(pts, k)
            x, _, report = cel.quantize(a, palette, self.block, ids=self.ids, resample=0.97)
            self.assertLessEqual(len(np.unique(x[x[:, :, 3] > 0, :3], axis=0)), k)
            self.assertEqual(report["used"], k)
            b = cel.restore_edges(x, a, self.block, self.ids)
            np.testing.assert_array_equal(b[self.block], a[self.block])
            np.testing.assert_array_equal(x[:, :, 3], a[:, :, 3])
            np.testing.assert_array_equal(b[:, :, 3], a[:, :, 3])

    def test_translucent_layer_and_blank_image(self):
        a = self.raw.copy()
        a[:, :, 3] //= 3
        self.assertIn("global", key.profiles(a, self.ids))
        a[:, :, 3] = 0
        with self.assertRaises(ValueError):
            key.profiles(a, self.ids)

    def test_frozen_batch_palettes_and_native_depth(self):
        root = self.p / "inputs"
        root.mkdir()
        a = self.distorted(0.8)
        cs.save_srgb(root / "a.png", a.astype("u2") * 257)
        cs.save_srgb(root / "b.png", self.raw)
        k = self.p / "key"
        key.make(self.src, k)
        final = self.p / "final"
        opts = {"key": k, "colors": [16, 32], "method": "both", "nearest": 0.98}
        record = finish_colour.run(root, final, **opts)
        self.assertEqual(len(record["items"]), 2)
        for n, source in enumerate(sorted(root.iterdir()), 1):
            folder = final / f"{n:03d}-{source.stem}"
            d = self.p / f"repeat{n}"
            finish_colour.run(source, d, reuse=final / "palettes.json", **opts)
            for f in ("calibrated.png", "cel-16.png", "cel-32.png", "cel-32-detail.png"):
                self.assertEqual(digest(folder / f), digest(d / f))
                b = cs.load(d / f, require_profile=True)
                self.assertEqual(b.rgba.dtype, cs.load(source).rgba.dtype)
                np.testing.assert_array_equal(b.rgba[:, :, 3], cs.load(source).rgba[:, :, 3])
        with self.assertRaises(ValueError):
            finish_colour.run(self.src, self.p / "wrong", reuse=final / "palettes.json", colors=[16])

    def test_different_reference_size_and_filter_only(self):
        ref = self.p / "ref.png"
        cs.save_srgb(ref, self.raw[8:-8, 3:-3])
        finish_colour.run(
            self.src,
            self.p / "d",
            reference=ref,
            colors=[16],
            mode="histogram",
            method="guided",
            details=False,
        )
        self.assertTrue((self.p / "d/cel-16.png").exists())
        self.assertFalse((self.p / "d/cel-16-detail.png").exists())
        with self.assertRaises(ValueError):
            finish_colour.run(self.src, self.p / "e", colors=[1])

    def test_cloth_threshold_does_not_split_a_quiet_surface(self):
        a = self.raw.copy()
        zones = np.full(a.shape[:2], ID["coloured_cloth"], np.uint8)
        zones[:, 44:] = ID["white_cloth"]
        a[:, :, :3] = [205, 208, 231]
        a[:, 44:, :3] = 255
        zones[21:54, 22:23] = ID["white_cloth"]
        # Two nearly identical blue-grey fills are either side of the
        # chroma cutoff. Each must get one class across its interior.
        for blue, expected in [(231, "white_cloth"), (234, "coloured_cloth")]:
            a[:, :44, 2] = blue
            recovered = key.continuous_fabric(a, zones)
            self.assertTrue(np.all(recovered[25:49, 12:32] == ID[expected]))
            self.assertTrue(np.all(recovered[10:80, 50:70] == ID["white_cloth"]))

    def test_visible_layer_guard_never_overrides_strict_count(self):
        from character_kit.occlusion import separate

        meta = self.p / "layers.json"
        write(
            meta,
            {
                "source_sha256": digest(self.src),
                "size": [80, 96],
                "regions": [
                    {
                        "id": "ribbon",
                        "feature_class": "sheer",
                        "polygons": [[[13, 11], [35, 11], [35, 78], [13, 78]]],
                    }
                ],
                "relations": [],
            },
        )
        layers = self.p / "layers"
        separate(self.src, meta, layers)
        folder = self.p / "layerout"
        finish_colour.run(self.src, folder, layers=layers, colors=[2], boost=0)
        compare = self.p / "plain"
        finish_colour.run(self.src, compare, colors=[2], boost=0)
        self.assertEqual(digest(folder / "cel-2.png"), digest(compare / "cel-2.png"))
        with Image.open(folder / "visible-details.png") as f:
            m = np.asarray(f) > 0
        self.assertGreater(m.sum(), 600)
        result = cs.load(folder / "cel-2-detail.png").rgba
        np.testing.assert_array_equal(result[m], self.raw[m])
        other = cs.load(compare / "cel-2-detail.png").rgba
        np.testing.assert_array_equal(result[~m], other[~m])
        with self.assertRaises(ValueError):
            finish_colour.run(
                self.src, self.p / "invalid", layers=layers, colors=[3], keep_layers=["not_visible"]
            )
        (layers / "owner.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            finish_colour.run(self.src, self.p / "wrong-owner", layers=layers, colors=[3])

    def test_quantization_never_copies_a_shadow_to_a_lit_leg(self):
        labels = np.zeros_like(self.ids)
        labels[:, :39] = ID["leg_left"]
        labels[:, 41:] = ID["leg_right"]
        raw = self.raw.copy()
        raw[:, :39] = [255, 235, 235, 255]
        raw[:, 41:] = [133, 92, 102, 255]
        palette = np.array([[255, 235, 235], [133, 92, 102], [246, 222, 219], [100, 55, 49]], np.uint8)
        final, _, _ = cel.quantize(raw, palette, self.block, ids=labels)
        np.testing.assert_array_equal(final[:, :39], raw[:, :39])
        np.testing.assert_array_equal(final[:, 41:], raw[:, 41:])

    def test_batch_order_and_single_frame_replay(self):
        key_dir = self.p / "colours"
        key.make(self.src, key_dir)
        for folder, rows in (
            ("one", [self.raw, self.distorted(0.6)]),
            ("two", [self.distorted(0.6), self.raw]),
        ):
            d = self.p / folder
            d.mkdir()
            for j, a in enumerate(rows):
                cs.save_srgb(d / f"test{j}.png", a)
            finish_colour.run(d, self.p / (folder + "_out"), key=key_dir, colors=[4])
        self.assertEqual(digest(self.p / "one_out/palettes.json"), digest(self.p / "two_out/palettes.json"))
        self.assertEqual(
            digest(self.p / "one_out/001-test0/cel-4.png"), digest(self.p / "two_out/002-test1/cel-4.png")
        )

    def test_polish_cel_is_independent_and_bound_to_the_colour_masks(self):
        run = self.p / "colour"
        finish_colour.run(self.src, run, colors=[4])
        original = digest(run / "cel-4-detail.png")
        report = finish_colour.polish(run, self.p / "extra", 4)
        self.assertEqual(report["protected_changes"], 0)
        self.assertEqual(report["coverage_changes"], 0)
        self.assertEqual(digest(run / "cel-4-detail.png"), original)
        with self.assertRaises(ValueError):
            finish_colour.polish(run, self.p / "missing", 128)
        save(run / "protected.png", ~self.block)
        with self.assertRaises(ValueError):
            finish_colour.polish(run, self.p / "altered", 4)

    def test_strict_input_without_transfer_is_refused(self):
        d = self.p / "untagged.png"
        rgbpng(d, self.raw)
        with self.assertRaises(ValueError):
            finish_colour.run(d, self.p / "fail", require_profile=True)
        finish_colour.run(d, self.p / "linear", space="linear", boost=0, require_profile=True)
        expected = np.rint(cs.encode(self.raw[:, :, :3]) * 255)
        result = cs.load(self.p / "linear/calibrated.png").rgba
        np.testing.assert_array_equal(expected, result[:, :, :3])
        np.testing.assert_array_equal(self.raw[:, :, 3], result[:, :, 3])

    def test_uniform_cast_has_cross_material_evidence(self):
        values = cs.lab(cs.decode(self.raw[:, :, :3]))
        values[:, :, 1:] += [2.1, 3.7]
        tinted = self.raw.copy()
        tinted[:, :, :3] = np.uint8(np.rint(cs.encode(cs.gamut(values)[0]) * 255))
        profiles = key.profiles(self.raw, self.ids)
        got, report = cal.automatic(tinted, self.ids, profiles)
        self.assertEqual(report["common_drift"]["type"], "cast")
        use = self.raw[:, :, 3] > 250
        self.assertLess(label_error(got, self.raw, use), label_error(tinted, self.raw, use))
        self.assertEqual(report["alpha_changes"], 0)

    def test_unrelated_reference_or_component_cannot_override_report(self):
        import verify_colour

        folder = self.p / "verify"
        finish_colour.run(self.src, folder, colors=[3, 4])
        result = verify_colour.verify(self.src, folder)
        self.assertEqual(result["strict"], {"3": 3, "4": 4})
        self.assertEqual(result["hidden_changes"], 0)
        save(folder / "cel-4.png", self.raw)
        with self.assertRaises(ValueError):
            verify_colour.verify(self.src, folder)
