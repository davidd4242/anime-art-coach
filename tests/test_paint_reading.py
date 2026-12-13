"""Behavioural regressions for matching an artist's rendering without borrowing subject hues."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from character_kit import (
    accents,
    brush,
    ink,
    paint_reading,
    protection,
    restyle,
    retouch,
    surfaces,
    tone,
)
from character_kit.observe import digest, save, write
from character_kit.paint_reading import ROLE
from character_kit.surfaces import ID


class ReadingTests(unittest.TestCase):
    def test_visual_geometry_prompt_keeps_large_scale_and_redraws_local_form(self):
        from character_kit.guides import proportion_direction

        levels = {"cap": 0.032, "chin": 0.161, "hip": 0.436, "knee": 0.651, "ankle": 0.896}
        text = proportion_direction(levels)
        self.assertIn("chin 16%", text)
        self.assertIn("knees 65%", text)
        self.assertIn("Draw the local forms afresh", text)
        self.assertNotIn("pixel aligned", text)
        self.assertNotIn("%", proportion_direction({**levels, "hip": 0.81}))
        self.assertNotIn("%", proportion_direction())

    def test_existing_accent_group_cannot_sprout_another_row(self):
        self.raw[:, :, :3] = [239, 216, 189]
        self.raw[35:40, 56:65, :3] = 252
        self.raw[35:40, 78:87, :3] = 252
        ids = np.full_like(self.hair, ID["front_hair"])
        roles = np.full_like(ids, ROLE["light"])
        roles[50:55, 50:59] = roles[50:55, 76:85] = ROLE["chroma_accent"]
        glint = {"n": 180, "fraction": 0.012, "S": [26, 48, 52], "C": [22, 41, 47], "L": [85, 91, 96]}
        sample = {"regions": {"front_hair": {"roles": {"chroma_accent": glint}}}}
        self.guard[50:55, 50:59] = True
        dst, weights, res = retouch.rebalance(
            self.raw, ids, roles, self.info, self.guard, {"regions": {}}, sample
        )
        applied = np.any(self.raw != dst, axis=2)
        self.assertTrue(applied.any())
        self.assertEqual(res["accent"]["method"], "existing_colour_group")
        self.assertFalse((applied & (roles != ROLE["chroma_accent"])).any())
        self.assertFalse(weights[self.guard].any())

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.raw = np.full((176, 160, 4), 255, np.uint8)
        self.raw[:, :, :3] = [190, 224, 227]
        self.hair = np.full(self.raw.shape[:2], 2, np.uint8)
        self.info = {
            "face": {"eye_mid": [80, 87], "face_width": 76, "angle": 0.0},
            "analysis_size": [160, 176],
            "original_size": [160, 176],
            "source_sha256": "test",
        }
        self.guard = np.zeros(self.hair.shape, bool)

    def test_confirmed_cross_lock_colour_requires_spatial_support(self):
        m = self.guard.copy()
        m[40:44, 60:64] = True
        self.assertFalse(accents.coherent(m, self.info).any())
        m[39:43, 88:92] = True
        m[140:145, 45:51] = True
        c = accents.coherent(m, self.info)
        self.assertEqual(int(c.sum()), 32)
        self.assertIsNone(accents.geometry(c, {}))

    def test_glint_only_slightly_lighter_than_base_detected_by_chroma(self):
        self.raw[:, :, :3] = [177, 225, 230]
        for x in (60, 73, 89):
            self.raw[47:52, x : x + 6, :3] = [134, 247, 250]
        ids = np.full_like(self.hair, ID["front_hair"])
        roles, local = paint_reading.accent_fields(self.raw, ids, self.info, np.empty((0, 6)))
        self.assertEqual(roles[49, 75], ROLE["chroma_accent"])
        self.assertLess(float(local[49, 75, 0]), 5.5)
        self.assertGreater(float(local[49, 75, 1]), 10)
        self.assertEqual(roles[60, 75], ROLE["light"])

    def test_single_fitting_or_dark_wash_is_not_a_bright_accent(self):
        self.raw[52:55, 80:89, :3] = [250, 195, 80]
        self.raw[42:46, 68:73, :3] = [140, 40, 20]
        ids = np.full_like(self.hair, ID["front_hair"])
        roles, _ = paint_reading.accent_fields(self.raw, ids, self.info, np.empty((0, 6)))
        self.assertFalse((roles == ROLE["chroma_accent"]).any())

    def test_achromatic_glint_outside_face_or_in_guard_cannot_be_selected(self):
        self.raw[46:51, 55:66, :3] = 252
        self.raw[46:51, 88:98, :3] = 252
        m = accents.fringe(self.raw, self.hair == 2, self.info, self.guard)
        self.assertGreater(float(m.max()), 0.9)
        self.assertFalse(accents.fringe(self.raw, self.hair == 2, self.info, ~self.guard).any())
        self.assertFalse(accents.fringe(self.raw, self.hair == 2, {}, self.guard).any())
        self.raw[39:42, :, 3] = 0
        self.raw[53:63, :, 3] = 0
        self.assertFalse(accents.fringe(self.raw, self.hair == 2, self.info, self.guard).any())

    def test_no_fabric_reclassification_without_leg_evidence(self):
        feet = np.full_like(self.hair, 18)
        ids, k = surfaces.zones(self.raw, feet, self.info)
        self.assertTrue(np.all(ids == ID["footwear"]))
        self.assertFalse(k["leg_corridor"])

    def test_long_drapes_outside_both_ankles_remain_cloth(self):
        self.raw[:, :, :3] = [238, 238, 246]
        labels = np.zeros_like(self.hair)
        labels[108:165, 5:19] = 18
        labels[108:165, 60:70] = 18
        self.raw[108:165, 60:70, :3] = [130, 72, 21]
        self.info["joints"] = {
            s + "_" + n: {"xy": [x, y], "status": "projected"}
            for s, x in [("left", 65), ("right", 91)]
            for n, y in [("shoulder", 45), ("hip", 79), ("knee", 114), ("ankle", 152)]
        }
        ids, k = surfaces.zones(self.raw, labels, self.info)
        self.assertEqual(ids[142, 12], ID["draped_cloth"])
        self.assertEqual(ids[148, 66], ID["footwear"])
        self.assertEqual(
            k["prior_foot_pixels"], k["foot_pixels"] + k["foot_to_white_cloth"] + k["foot_to_unresolved_trim"]
        )

    def test_face_eyes_are_not_skin_or_fringe(self):
        self.info["face"]["eyes"] = [{"box": [54, 81, 75, 97]}]
        z = np.full_like(self.hair, ID["face"])
        roles, _ = paint_reading.accent_fields(self.raw, z, self.info, np.empty((0, 6)))
        self.assertTrue(np.all(roles[81:97, 54:75] == ROLE["facial_detail"]))

    def test_alpha_zero_rgb_cannot_supply_colour(self):
        self.raw[:24, :, 3] = 0
        copy = self.raw.copy()
        copy[:24, :, :3] = [1, 0, 255]
        self.assertEqual(tone.describe(self.raw, self.hair), tone.describe(copy, self.hair))
        ids = np.full_like(self.hair, ID["front_hair"])
        mask = paint_reading.accent_fields(copy, ids, self.info, np.empty((0, 6)))[0]
        self.assertFalse(mask[:24].any())

    def test_guard_combinations_are_independent(self):
        a = {"fabric": {"lab_quantiles": [[90, 5, 0]] * 5, "edges": {"hard": 60, "mixed": 30, "soft": 10}}}
        for chroma in (False, True):
            for shape in (False, True):
                b = {
                    "fabric": {
                        "lab_quantiles": [[90, 15 if chroma else 5, 0]] * 5,
                        "edges": {"hard": 6, "mixed": 3, "soft": 91} if shape else a["fabric"]["edges"],
                    }
                }
                for c in (True, False):
                    for s in (True, False):
                        row = protection.compare(a, b, colour=c, shadow=s)["regions"]["fabric"]
                        self.assertEqual("colour" in row["blocked_by"], c and chroma)
                        self.assertEqual("shadow" in row["blocked_by"], s and shape)
        with self.assertRaises(ValueError):
            protection.validate_mode("protect", False, True)

    def test_target_hair_hue_does_not_replace_character_hue(self):
        self.raw[:, :, :3] = [241, 223, 178]
        cool = self.raw.copy()
        cool[:, :, :3] = [88, 160, 204]
        self.assertEqual(
            tone.identity(tone.describe(self.raw, self.hair), tone.describe(cool, self.hair))["review"],
            ["hair"],
        )
        L, S, H = tone._channels(self.raw[:, :, :3])
        out = tone._render(H, S + 0.06, L - 5)
        self.assertLess(np.max(abs(H - tone._channels(out)[2])), 1.3)

    def test_no_reconstruction_of_a_missing_layer_or_leg_shadow(self):
        a = {
            "regions": {
                "leg_left": {"samples": 500, "roles": {"light": {"n": 420, "L": [88] * 3, "S": [14] * 3}}}
            }
        }
        b = {
            "regions": {
                "leg_left": {
                    "samples": 500,
                    "roles": {
                        "light": {"n": 250, "L": [95] * 3, "S": [7] * 3},
                        "deep": {"n": 250, "L": [50] * 3, "S": [14] * 3},
                    },
                }
            }
        }
        self.assertEqual([x["role"] for x in tone.pairs("leg_left", a, b)], ["light"])
        self.assertEqual(tone.pairs("leg_right", a, b), [])
        change = paint_reading.differences(b | {"source_sha256": "B"}, {"source_sha256": "C", "regions": {}})
        self.assertEqual(change["regions"]["leg_left"]["state"], "unresolved")

    def test_zero_strength_and_fully_guarded_subject_are_noops(self):
        z = np.full_like(self.hair, ID["front_hair"])
        roi = np.full_like(self.hair, ROLE["light"])
        for blocked, step in [(self.guard, 0), (~self.guard, 1)]:
            dst, _ = tone.calibrate(
                self.raw,
                self.hair,
                z,
                roi,
                np.zeros_like(z),
                {"regions": {}},
                {"regions": {}, "source_sha256": "x"},
                blocked,
                step,
            )
            np.testing.assert_array_equal(dst, self.raw)
        with self.assertRaises(ValueError):
            restyle.structure(Image.fromarray(self.raw), detail=1.3)

    def test_native_width_is_sampled_normal_to_the_stroke(self):
        self.raw[86:89, :, :3] = 28
        z = np.full_like(self.hair, ID["front_hair"])
        data, pts, steps = brush.measure(self.raw, self.raw, z)
        self.assertGreater(len(pts), 80)
        self.assertAlmostEqual(data["front_hair"]["ink"]["native_px"][1], 3.0, delta=0.5)
        self.assertFalse(len(steps))

    def test_smooth_cubic_ink_conserves_guard_and_alpha(self):
        j, i = np.indices(self.hair.shape)
        delta = j - (88 + 0.12 * i + 0.0004 * (i - 80) ** 2 + 0.21 * np.sin(i * 1.2))
        L = 225 - 134 * np.exp(-(delta**2) / (2 * 0.67**2))
        self.raw[:, :, :3] = np.uint8(L[:, :, None])
        self.guard[:, 70:85] = True
        trial, svg, report = ink.refine(self.raw, self.guard)
        self.assertIn("C", svg)
        self.assertGreater(report["profiles"], 30)
        self.assertLess(report["roughness_after"], report["roughness_before"])
        self.assertGreater(report["contrast_after"], 0.974 * report["contrast_before"])
        np.testing.assert_array_equal(trial[self.guard], self.raw[self.guard])
        np.testing.assert_array_equal(trial[:, :, 3], self.raw[:, :, 3])
        np.testing.assert_array_equal(ink.refine(self.raw, self.guard, 0)[0], self.raw)

    def test_no_ink_on_solid_or_transparent_field(self):
        trial, _, report = ink.refine(self.raw, self.guard)
        self.assertEqual(report["profiles"], 0)
        np.testing.assert_array_equal(self.raw, trial)

    def test_studio_patch_collision_vetoes_whole_patch_and_value_only_change(self):
        src = self.path / "subject.png"
        save(src, self.raw)
        after = self.raw.copy()
        after[30:34, 30:34, 0] = 168
        after[55:58, 55:58, 1] = 155
        after[66:70, 66:70, 2] = 84
        save(self.path / "result.png", after)
        save(self.path / "change_mask.png", np.any(self.raw != after, 2))
        write(
            self.path / "report.json",
            {
                "source_sha256": digest(src),
                "size": [160, 176],
                "changed_pixels": 41,
                "checkpoint": "studio-svg-11",
                "patches": [
                    {"action": "foreign_pigment", "folder": "x", "box": [30, 30, 34, 34]},
                    {"action": "shadow_gap", "folder": "y", "box": [55, 55, 58, 58]},
                    {"action": "spot", "folder": "z", "box": [66, 66, 70, 70]},
                ],
            },
        )
        self.guard[33, 33] = True
        dst, doc = retouch.protected_studio(src, self.path, self.guard, self.raw)
        self.assertEqual(doc["blocked_patches"], ["x", "y"])
        self.assertEqual(doc["applied_pixels"], 16)
        np.testing.assert_array_equal(self.raw[:60], dst[:60])
        self.assertTrue(np.array_equal(after[66:70], dst[66:70]))
        save(self.path / "change_mask.png", self.guard)
        with self.assertRaises(ValueError):
            retouch.protected_studio(src, self.path, self.guard, self.raw)

    def test_stale_guide_cannot_be_substituted(self):
        write(
            self.path / "generation.json",
            {"mode": "transfer", "profile": "rendering_only", "prior_generated_inputs": ["anything.png"]},
        )
        with self.assertRaises(ValueError):
            restyle.verify_brief(self.path)
        save(self.path / "protect.png", self.guard)
        save(self.path / "src.png", self.raw)
        write(
            self.path / "report.json",
            {
                "source_sha256": digest(self.path / "src.png"),
                "guard_sha256": digest(self.path / "protect.png"),
            },
        )
        self.assertFalse(retouch.guard_for(self.path / "src.png", self.path).any())
        save(self.path / "protect.png", ~self.guard)
        with self.assertRaises(ValueError):
            retouch.guard_for(self.path / "src.png", self.path)
