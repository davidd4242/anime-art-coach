"""Synthetic, weight-free controls for recovery and palette boundaries."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import benchmark_colour as bench
import verify_colour
from character_kit import calibration as cal
from character_kit import cel, colour_key, finish_colour
from character_kit import colourspace as cs
from character_kit.observe import read, write
from character_kit.surfaces import ID


def fixture():
    y, x = np.indices((120, 120))
    lab = np.zeros((120, 120, 3), "f")
    lab[..., 0] = 29 + 20 * (y // 40) + (x % 10) / 5
    lab[..., 1:] = np.float32([[2, -7], [11, 7], [-7, -9]])[x // 40]
    image = np.full((120, 120, 4), 255, "u1")
    image[:, :, :3] = np.rint(255 * cs.encode(cs.gamut(lab)[0]))
    ids = np.uint8([ID["front_hair"], ID["arm"], ID["coloured_cloth"]])[x // 40]
    return image, ids


class CastTests(unittest.TestCase):
    def test_cast_corrects_colour_instead_of_preserving_the_tint(self):
        clean, ids = fixture()
        shifted = bench.perturb(clean, 1, 2.5, 4.25)
        ref = colour_key.profiles(clean, ids)
        result, doc = cal.automatic(shifted, ids, ref)
        locked, _ = cal.automatic(shifted, ids, ref, lock_hue=True)
        self.assertIn("front_hair", doc["common_drift"]["midtones"]["materials"])
        score = bench.score(clean, shifted, result, ids)
        unchanged_hue = bench.score(clean, shifted, locked, ids)
        self.assertLess(score["hair"]["after"], 0.45 * score["hair"]["before"])
        self.assertLess(score["hair"]["after"], unchanged_hue["hair"]["after"])
        self.assertLess(score["all"]["p95_after"], score["all"]["p95_before"])
        # No spatial correspondence between the key and the corrected input.
        reversed_data, _ = cal.automatic(shifted[::-1].copy(), ids[::-1].copy(), ref)
        np.testing.assert_array_equal(result, reversed_data[::-1])

    def test_gain_and_cast_compete_using_the_same_bands(self):
        # Uniform radii would support a gain, yet the whole chromatic
        # distribution is translated without the spread of a gain.
        clean, ids = fixture()
        a, b = [colour_key.profiles(f, ids) for f in (bench.perturb(clean, 1, 3, -2.5), clean)]
        for name in a:
            a[name]["C"] = np.asarray(b[name]["C"]) / 0.8
        cast = cal.common_drift(a, b)
        self.assertEqual(cast["type"], "cast")
        scores = cast["midtones"]["fit_error"]
        self.assertLess(scores["cast"], scores["gain"])
        # One surviving band is not proof of a true hue change.
        a["global"]["bands"] = {"2": a["global"]["bands"]["2"]}
        self.assertEqual(cal.common_drift(a, b)["type"], "gain")

    def test_one_dyed_material_cannot_recolour_other_surfaces(self):
        clean, ids = fixture()
        ref = colour_key.profiles(clean, ids)
        shifted = clean.copy()
        shifted[:, :40] = bench.perturb(clean[:, :40], 1, -5, 3)
        result, doc = cal.automatic(shifted, ids, ref)
        self.assertIsNone(doc["common_drift"])
        np.testing.assert_array_equal(result[:, 40:], clean[:, 40:])

    def test_global_only_reference_cannot_supply_independent_votes(self):
        clean, ids = fixture()
        shifted = bench.perturb(clean, 1, 2.5, 4.25)
        ref = {"global": colour_key.profiles(clean, ids)["global"]}
        mapped = finish_colour._family_reference(ref, ids)
        self.assertIsNone(cal.common_drift(colour_key.profiles(shifted, ids), mapped))

    def test_near_white_extremes_black_and_guard_are_exact(self):
        clean, ids = fixture()
        clean[3:6, :4, :3] = [[255, 254, 254], [255, 255, 255], [0, 0, 0], [1, 1, 1]]
        shifted = bench.perturb(clean, 1, 2.5, 4.25)
        locked = np.zeros(ids.shape, bool)
        locked[12:31, 20:25] = True
        out, doc = cal.automatic(shifted, ids, colour_key.profiles(clean, ids), protected=locked)
        self.assertIn("midtones", doc["common_drift"])
        np.testing.assert_array_equal(out[3:6, :4], shifted[3:6, :4])
        np.testing.assert_array_equal(out[locked], shifted[locked])
        self.assertEqual(doc["excluded_changes"], 0)

    def test_compensation_keeps_lightness_and_fixed_hue_option(self):
        samples = np.uint8([[255, 210, 209], [0, 60, 128], [142, 211, 240], [255, 255, 255]])
        drift = {"type": "cast", "offset_ab": [-2, -4], "midtones": {}}
        for data in (samples, samples.astype("u2") * 257):
            vals = cs.lab(cs.decode(data))
            locked = cal._common(vals, drift, 0.8, True, data)
            unlocked = cal._common(vals, drift, 0.8, False, data)
            np.testing.assert_array_equal(locked[:, 0], vals[:, 0])
            np.testing.assert_array_equal(unlocked[:, 0], vals[:, 0])
            np.testing.assert_allclose(locked[:, 1] * vals[:, 2], locked[:, 2] * vals[:, 1], atol=0.001)
            np.testing.assert_array_equal(unlocked[-1], vals[-1])
            self.assertTrue(np.isfinite(unlocked).all())

    def test_circular_occupancy_and_old_key(self):
        samples = np.float32([[42, 10, -0.0001], [42, 10, 0.0001]])
        table = np.random.default_rng(77).random(colour_key.GAMUT_BINS)
        low, high = cal._lookup(table, samples)
        self.assertAlmostEqual(low, high, places=4)
        base = np.tile(np.uint8([255, 158, 160, 255]), (48, 50, 1))
        raw = colour_key.profiles(base, np.full((48, 50), ID["arm"], "u1"))["global"]
        confidence = cal._boundary_confidence(raw, raw)
        self.assertEqual(float(confidence.min()), 0)
        older = {k: v for k, v in raw.items() if k != "gamut_counts"}
        self.assertIsNone(cal._boundary_confidence(raw, older))

    def test_benchmark_excludes_hidden_rgb_during_resizing(self):
        frame = np.uint8([[[245, 15, 34, 255], [10, 190, 50, 0]]])
        reduced = bench.reduced(frame, 1)
        np.testing.assert_array_equal(reduced[0, 0], [245, 15, 34, 128])
        with self.assertRaises(ValueError):
            bench.score(frame * 0, frame, frame, np.ones((1, 2), "u1"))


class PaletteBoundaryTests(unittest.TestCase):
    def test_protected_layer_stays_exact_while_exterior_seam_is_removed(self):
        base = np.full((672, 50, 4), (171, 193, 227, 255), "u1")
        vis = np.zeros(base.shape[:2], bool)
        vis[15:-15, 18:30] = True
        guard = np.zeros_like(vis)
        guard[30:32, 12:39] = True
        before = base.copy()
        before[~vis, :3] = [155, 177, 215]
        before[guard] = base[guard]
        fixed, info = cel.reconcile_detail(before, base, base, guard, vis)
        self.assertGreater(info["seam_pixels"], 0)
        np.testing.assert_array_equal(fixed[vis | guard], base[vis | guard])
        np.testing.assert_array_equal(fixed[200:500, 17], base[200:500, 17])
        np.testing.assert_array_equal(fixed[200:500, 12:18], np.repeat(fixed[201:202, 12:18], 300, axis=0))
        np.testing.assert_array_equal(fixed[:, 0], before[:, 0])

    def test_real_shadow_and_transparent_edge_do_not_trigger_a_seam(self):
        base = np.full((55, 56, 4), [249, 207, 191, 255], "u1")
        base[22:44, :, :3] = [182, 131, 115]
        base[0:3, :, 3] = 0
        check = base.copy()
        check[22:44, :, :3] = [182, 128, 115]
        check[:3, :, :3] = 45
        guard = np.zeros(base.shape[:2], bool)
        fixed, info = cel.reconcile_detail(check, base, base, guard, guard)
        np.testing.assert_array_equal(fixed, check)
        self.assertEqual(info["changed_pixels"], 0)

    def test_recover_an_equal_value_colour_mark_in_16_bit(self):
        base = np.full((17, 31, 4), (43000, 32000, 38000, 65535), np.uint16)
        flat = base.copy()
        base[3:14, 15, :3] = [34000, 35000, 36500]
        guard = np.zeros(flat.shape[:2], bool)
        recovered, info = cel.reconcile_detail(flat, flat, base, guard, guard)
        self.assertGreater(info["stroke_pixels"], 0)
        np.testing.assert_array_equal(recovered, base)

    def test_all_modes_share_palette_and_report_checks_masks(self):
        base, _ = fixture()
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / "sample.png"
            cs.save_srgb(src, base)
            reuse = None
            for method in ["connected", "pixel", "adaptive"]:
                out = p / method
                finish_colour.run(src, out, colors=[4], cel_mode=method, reuse=reuse, method="none")
                info = verify_colour.verify(src, out)
                self.assertEqual(info["strict"]["4"], 4)
                self.assertEqual(info["detail_changes"]["4"], 0)
                if not reuse:
                    reuse = out / "palettes.json"
                self.assertEqual(read(reuse)["palettes"], read(out / "palettes.json")["palettes"])
            report = read(out / "report.json")
            self.assertIn("transitions", report["palettes"]["4"])
            Image.fromarray(np.ones(base.shape[:2], bool)).save(out / "protected.png")
            with self.assertRaisesRegex(ValueError, "protection mask"):
                verify_colour.verify(src, out)
            palette = read(reuse)
            palette["palettes"]["4"].reverse()
            write(reuse, palette)
            with self.assertRaisesRegex(ValueError, "Palette changed"):
                verify_colour.verify(src, p / "connected")

    def test_batch_verifier_uses_parent_palette(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            src = p / "input"
            src.mkdir()
            base, _ = fixture()
            cs.save_srgb(src / "one.png", base)
            finish_colour.run(src, p / "run", colors=[6], cel_mode="adaptive")
            info = verify_colour.verify(src / "one.png", p / "run/001-one")
            self.assertEqual(info["strict"]["6"], 6)

    def test_invalid_comparison_settings_do_not_create_a_run(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for kw in (
                {"cel_mode": "unknown"},
                {"cel_mode": "pixel", "nearest": 0.94, "colors": [4]},
                {"cel_mode": "adaptive"},
            ):
                with self.assertRaises(ValueError):
                    finish_colour.run(p / "input.png", p / "out", **kw)
                self.assertFalse((p / "out").exists())
