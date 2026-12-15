"""Controls for author intent, native scale warnings and read-only review evidence."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import mark_intent as mi
from character_kit import paint_native as pn
from character_kit import reading_context
from character_kit import reading_paint as paint
from character_kit import reading_review as review
from character_kit import visible_parts as vp


def plate(h=96, w=120):
    raw = np.full((h, w, 4), [214, 70, 94, 255], "u1")
    fields = {
        key: np.zeros((h, w), "u1")
        for key in (
            "paint_evidence",
            "paint",
            "part_id",
            "lock_id",
            "feature_id",
            "motif_id",
            "review",
            "material",
        )
    }
    fields["part_id"][:] = fields["lock_id"][:] = 1
    fields["material"][:] = vp.HAIR
    fields["paint"][:] = paint.BASE
    fields["paint_evidence"][:] = pn.FLAT
    return raw, fields


def bright(raw, fields, x=60):
    region = np.s_[30:60, x : x + 3]
    raw[region] = [252, 249, 240, 255]
    fields["paint"][region] = paint.UNCERTAIN
    fields["paint_evidence"][region] = pn.ISOLATED
    fields["review"][region] = 64
    return region


class Intent(unittest.TestCase):
    def setUp(self):
        self.raw, self.fields = plate()
        self.sl = bright(self.raw, self.fields)

    def study(self, contacts=()):
        reasons, ids, data = mi.analyse(
            self.raw, self.fields, 1.5, np.zeros(self.raw.shape[:2], bool), contacts=contacts
        )
        self.assertTrue(np.all(ids[self.sl] > 0))
        self.assertEqual(mi.REASONS[reasons[40, 60]], data[int(ids[40, 60]) - 1]["reason"])
        return data[int(ids[40, 60]) - 1]

    def test_flat_light_with_abrupt_ends_on_two_matching_banks(self):
        row = self.study()
        self.assertEqual(row["decision"], "suspect")
        self.assertTrue(row["detached"])
        self.assertEqual(row["pixels"], 90)
        self.assertNotIn("allowed", row)

    def test_coherent_ramp_has_a_separate_residual(self):
        self.raw[30:60, 60:63, 1] = np.arange(222, 252, dtype="u1")[:, None]
        row = self.study()
        self.assertGreater(row["colour_spread"], 5)
        self.assertLess(row["longitudinal_scatter"], 1)
        self.assertEqual(row["decision"], "suspect")

    def test_partly_missed_component_is_measured_as_a_whole(self):
        sl = np.s_[30:34, 60:63]
        self.fields["paint"][sl] = paint.BASE
        self.fields["paint_evidence"][sl] = pn.FLAT
        row = self.study()
        self.assertEqual(row["additional_base_pixels"], 12)
        self.assertEqual(row["pixels"], 90)

    def test_continuous_white_lock_is_not_a_closed_stroke(self):
        self.raw[:34, 60:63, :3] = 255
        self.fields["paint"][:] = paint.BASE
        self.fields["paint_evidence"][:] = pn.FLAT
        self.assertFalse(mi._embedded(self.raw, self.fields, 1).any())

    def test_true_taper_and_side_exposure(self):
        self.raw[:] = [214, 70, 90, 255]
        self.fields["paint_evidence"][:] = pn.FLAT
        self.fields["paint"][:] = paint.BASE
        for y in range(26, 74):
            u = round(2 * np.sin(np.pi * (y - 26) / 47) ** 2)
            region = np.s_[y, 61 - u : 62 + u]
            self.fields["paint_evidence"][region] = pn.ISOLATED
            self.fields["paint"][region] = paint.UNCERTAIN
            self.raw[region] = [248, 247, 236, 255]
        self.sl = self.fields["paint_evidence"] == pn.ISOLATED
        self.assertNotEqual(self.study()["decision"], "suspect")

    def test_parallel_dabs_are_not_several_defects(self):
        bright(self.raw, self.fields, 46)
        self.assertEqual(self.study()["decision"], "uncertain")
        bright(self.raw, self.fields, 74)
        self.assertEqual(self.study()["reason"], "coherent_light_group")

    def test_parallel_marks_in_different_parts_do_not_vote(self):
        self.fields["part_id"][:, :52] = 5
        bright(self.raw, self.fields, 46)
        self.assertEqual(self.study()["decision"], "suspect")

    def test_taper_or_colour_variation_weakens_the_claim(self):
        self.raw[30:44, 60:63, :3] = [251, 200, 206]
        self.assertEqual(self.study()["decision"], "uncertain")
        self.raw[self.sl] = [252, 249, 240, 255]
        self.raw[31, 60, 3] = 127
        self.assertEqual(self.study()["decision"], "uncertain")

    def test_pupil_and_motif_override_shape(self):
        for name in ("feature_id", "motif_id"):
            self.fields[name][40, 60] = 1
            self.assertEqual(self.study()["decision"], "preserve")
            self.fields[name][:] = 0

    def test_metal_or_skin_cannot_be_a_hair_anomaly(self):
        for klass in (vp.TRIM, vp.LEG, vp.FACE):
            self.fields["material"][:] = klass
            self.assertNotEqual(self.study()["decision"], "suspect")

    def test_different_pigments_across_the_banks(self):
        self.raw[:, 63:, :3] = [216, 199, 213]
        self.assertEqual(self.study()["decision"], "uncertain")

    def test_ambiguity_at_true_keyline(self):
        self.fields["paint"][29, 61] = paint.LINE
        row = self.study()
        self.assertTrue(row["touches_detail"])
        self.assertEqual(row["decision"], "uncertain")

    def test_crossing_requires_local_contact_and_no_opposing_order(self):
        self.fields["lock_id"][43:, :] = 2
        link = {"tracks": [1, 2], "box": [54, 40, 65, 46], "order": "continuous", "local_ink_guard": False}
        self.assertEqual(self.study()["reason"], "unverified_track_crossing")
        self.assertEqual(self.study([link])["decision"], "suspect")
        for changed in (
            dict(link, box=[87, 4, 90, 8]),
            dict(link, order="divider"),
            dict(link, local_ink_guard=True),
        ):
            self.assertEqual(self.study([changed])["decision"], "uncertain")
        self.assertEqual(self.study([link, dict(link, order="divider")])["decision"], "uncertain")

    def test_white_base_shadow_ink_and_glint(self):
        raw, fields = plate()
        raw[:, :20] = 255
        fields["paint"][:, 20:40] = paint.SHADOW
        fields["paint"][:, 40:65] = paint.LINE
        fields["paint"][:, 65:69] = paint.HIGHLIGHT
        fields["paint_evidence"][:, 65:69] = pn.GLINT
        reasons, cc, rows = mi.analyse(raw, fields, 1, np.zeros(raw.shape[:2], bool))
        self.assertEqual(
            [mi.REASONS[reasons[3, i]] for i in (6, 28, 54, 66)],
            ["continuous_pigment", "shadow_or_warm_turn", "ink_or_silhouette", "eye_detail"],
        )
        self.assertTrue((mi.CHOICES[reasons] == mi.PRESERVE).all())
        self.assertFalse(cc.any())
        self.assertFalse(rows)


class Warnings(unittest.TestCase):
    def test_independent_dark_patch_needs_shared_owner(self):
        raw, planes = plate()
        raw[43:52, 55:64, :3] = [100, 10, 20]
        m = reading_context.contrast(raw, planes["paint"], planes["part_id"], planes["lock_id"])
        self.assertTrue(m[47, 59] & 1)
        planes["part_id"][43:52, 55:64] = 2
        m = reading_context.contrast(raw, planes["paint"], planes["part_id"], planes["lock_id"])
        self.assertFalse(m[47, 59] & 1)

    def test_a_hidden_knee_cannot_mark_an_entire_lower_limb(self):
        joints = {
            "left_knee": {"xy": [15, 42], "state": "occluded"},
            "left_ankle": {"xy": [20, 70], "state": "projected"},
        }
        self.assertFalse(reading_context._lower_limbs((96, 120), joints, 1.0).any())
        joints["left_knee"]["state"] = "projected"
        self.assertTrue(reading_context._lower_limbs((96, 120), joints, 1.0)[50, 17])

    def test_projection_of_odd_dimensions(self):
        small = np.arange(4 * 7).reshape((4, 7))
        out = review._project(small, (9, 15))
        for y, x in np.ndindex(out.shape):
            self.assertEqual(out[y, x], small[int((y + 0.5) * 4 / 9), int((x + 0.5) * 7 / 15)])

    def test_review_is_not_a_material_prediction(self):
        _, planes = plate()
        before = planes["material"].copy()
        second = before[::2, ::2].copy()
        second[:, :10] = vp.TRIM
        first = review.owner_alerts(before, planes["review"], second)
        self.assertTrue(np.all((first[:, :20] & 2) > 0))
        self.assertFalse(first[:, 20:].any())
        self.assertTrue((before == vp.HAIR).all())

    def test_paint_conflict_is_separate(self):
        _, planes = plate()
        other = planes["paint"][::2, ::2].copy()
        other[20:25, :] = paint.SHADOW
        flags = review.paint_alerts(planes, 1, other)
        self.assertTrue(np.all(flags[40:50] == 2))
        self.assertFalse(np.any(flags[:40]))
        self.assertFalse(np.any(planes["review"]))

    def test_small_trim_over_hair_is_reviewed_without_reassigning_it(self):
        _, planes = plate()
        family = planes["material"]
        family[21:65, 59:61] = vp.TRIM
        flags = review.owner_alerts(family, planes["review"])
        self.assertTrue(flags[50, 60] & 16)
        self.assertEqual(family[50, 60], vp.TRIM)
        self.assertFalse((flags[family == vp.HAIR] & 16).any())

    def test_transparent_background_stays_out(self):
        _, planes = plate()
        planes["material"][:, :50] = vp.OUT
        planes["review"][:, :50] = 255
        flags = review.owner_alerts(planes["material"], planes["review"], np.ones((48, 60), "u1"))
        self.assertFalse(flags[:, :50].any())


if __name__ == "__main__":
    unittest.main()
