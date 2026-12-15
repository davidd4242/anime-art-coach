"""Small analytic controls for surface membership, conflicts and native projection."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import (
    layer_anatomy,
    material_details,
    material_wear,
    target_parts,
    target_words,
)
from character_kit import material_regions as ev
from character_kit import reading_paint as paint
from character_kit import visible_parts as vp
from character_kit.material_ownership import Ownership
from character_kit.observe import save, write
from character_kit.virtual_layers import _protection


class Frame(dict):
    def __init__(self, shape=(180, 144)):
        super().__init__()
        self.size = shape[::-1]
        self.raw = np.full((*shape, 4), 255, "u1")
        self["material"] = np.full(shape, vp.CLOTH, "u1")
        self["part_id"] = np.ones(shape, "u2")
        self["paint"] = np.full(shape, paint.BASE, "u1")
        for key in ["inverse_depth", "feature_id", "motif_id", "lock_id", "review", "paint_evidence"]:
            self[key] = np.zeros(shape, "u2")

    def fields(self):
        lab = cv2.cvtColor(self.raw, cv2.COLOR_RGB2LAB)
        return ev.Fields(
            self, self["material"], self["part_id"], lab, self["paint"], self["material"].copy(), None
        )


class OwnershipTests(unittest.TestCase):
    def test_losing_a_shadow_flank_cannot_unlock_the_mark(self):
        v = Frame()
        v.width = 1
        v["paint"][:] = paint.SHADOW
        v["paint"][80:83, 70:73] = paint.HIGHLIGHT
        before = layer_anatomy.light_carriers(v, v["part_id"])
        current = v["part_id"].copy()
        current[:, 73:] = 2
        flags = np.zeros_like(v["material"])
        flags[:, 73:] = layer_anatomy.CHANGED
        after = layer_anatomy.light_carriers(v, current)
        block, inherited = _protection(v, flags, after, SimpleNamespace(veto=flags != 0))
        self.assertTrue(inherited.any())
        self.assertTrue(block[before == 2].all())
        self.assertFalse(np.any(after[inherited] == 2))

    def test_second_opinion_cannot_reassign_a_plain_panel(self):
        v = Frame()
        votes = np.full(v.size[::-1], 2, "u1")
        with patch.object(ev, "second_view", return_value=(votes, np.full_like(votes, 245), "local")):
            f = v.fields()
        out = f.family.copy()
        ev.continuous_fields(f)
        f.decide(out)
        self.assertTrue(np.all(f.cues == ev.PARSER))
        np.testing.assert_array_equal(out, f.family)

    def test_tiny_sliver_requires_continuity_and_confirmation(self):
        v = Frame()
        v["material"][:, -2:] = vp.ARM
        for kind in ("unbroken", "no_vote", "depth", "ink", "motif", "track"):
            with self.subTest(kind=kind):
                f = v.fields()
                if kind != "no_vote":
                    f.vote[:] = vp.CLOTH
                if kind == "depth":
                    f.depth[:, -2:] = 0.25
                if kind == "ink":
                    f.ink[:, -3] = True
                if kind == "motif":
                    f.protected[:, -2:] = True
                if kind == "track":
                    f.tracks[:, -2:] = 6
                ev.continuous_fields(f)
                result = f.family.copy()
                f.decide(result)
                self.assertEqual(result[80, -1], vp.CLOTH if kind == "unbroken" else vp.ARM)
                if kind == "no_vote":
                    self.assertTrue(f.cues[80, -1] & ev.REVIEW)

    def test_proposals_with_incompatible_targets_abstain_in_both_orders(self):
        v = Frame()
        for pair in [(vp.ARM, vp.TRIM), (vp.TRIM, vp.ARM)]:
            f = v.fields()
            for goal in pair:
                f.propose(np.s_[:, :], f.visible, goal, ev.CONTINUOUS, accept=True)
            out = f.family.copy()
            f.decide(out)
            self.assertTrue(np.all(f.cues & ev.CONFLICT))
            self.assertFalse(f.alt.any())
            np.testing.assert_array_equal(out, f.family)

    def test_cord_and_repetition_are_both_required(self):
        for count, cord in [(1, True), (2, False), (2, True)]:
            v = Frame()
            # Both the fabric and the cords are light.
            v.raw[:, :, :3] = [182, 195, 215]
            for x in [42, 96][:count]:
                if cord:
                    cv2.line(v.raw, (x, 24), (x, 65), (255, 239, 239, 255), 1)
                cv2.circle(v.raw, (x, 65), 9, (222, 201, 209, 255), -1)
                cv2.circle(v.raw, (x, 63), 5, (255, 245, 247, 255), -1)
            f = v.fields()
            material_details.suspended(f)
            out = f.family.copy()
            f.decide(out)
            self.assertEqual(out[65, 42], vp.TRIM if count == 2 and cord else vp.CLOTH)
            self.assertEqual(out[34, 42], vp.CLOTH)
            if count == 2 and cord:
                v["material"][:] = vp.TRIM
                f = v.fields()
                material_details.suspended(f)
                self.assertTrue(f.cues[65, 42] & ev.CORD)
                self.assertFalse(f.alt.any())

    def test_head_panel_requires_pleats_and_hair_support(self):
        marks = {"face": {"eyes": [{"box": [48, 106, 56, 114]}, {"box": [88, 106, 96, 114]}]}}
        for folds, host in [(False, vp.HAIR), (True, vp.CLOTH), (True, vp.HAIR)]:
            v = Frame()
            v["material"][:] = host
            v["material"][:16] = vp.OUT
            v["material"][16:36, 26:118] = vp.TRIM
            # A one-pixel light connection to the side braid must not drag
            # another ornament into the pleated panel.
            v["material"][27, 118:130] = vp.TRIM
            v["material"][25:62, 130:140] = vp.TRIM
            f = v.fields()
            if folds:
                f.lab[16:36, 33:118:10, 0] = 184
            material_details.pleats(f, marks)
            out = f.family.copy()
            f.decide(out)
            self.assertEqual(out[20, 64], vp.CLOTH if folds and host == vp.HAIR else vp.TRIM)
            self.assertEqual(out[44, 64], host)
            self.assertEqual(out[38, 135], vp.TRIM)

    def test_projected_joint_and_real_cuff_are_needed_for_legwear(self):
        for direct, cuff in [(True, True), (True, False), (False, True)]:
            v = Frame()
            v["material"][:] = vp.OUT
            v["material"][16:158, 62:83] = vp.CLOTH
            v["material"][16:63, 62:83] = vp.LEG
            f = v.fields()
            f.skin[16:63, 62:83] = True
            f.ink[63, 62:83] = cuff
            bones = [
                {"bone": "left_thigh", "start": [72, 16], "end": [72, 88], "radius": 15, "direct": True},
                {"bone": "left_calf", "start": [72, 88], "end": [72, 158], "radius": 13, "direct": direct},
            ]
            limbs = np.ones_like(f.family)
            limbs[88:] = 2
            material_wear.lower_limbs(f, bones, limbs)
            out = f.family.copy()
            f.decide(out)
            self.assertEqual(out[100, 72], vp.SHOE if direct and cuff else vp.CLOTH)
            self.assertEqual(out[38, 72], vp.LEG)

    def test_slanted_straps_and_repeated_boot_badges(self):
        v = Frame()
        v["material"][:] = vp.OUT
        v["material"][20:62, 59:86] = vp.LEG
        v["material"][62:144, 59:86] = vp.SHOE
        y, x = np.indices(v["material"].shape)
        axis, across = (y - 20) / 130, (x - 72) / 23
        for crossed in (False, True):
            f = v.fields()
            f.skin = f.family > 0
            f.vote[:] = vp.LEG
            strip = np.zeros_like(f.family)
            if crossed:
                cv2.line(strip, (59, 68), (85, 119), 1, 2)
                cv2.line(strip, (85, 68), (59, 119), 1, 2)
            else:
                for row in (70, 100, 130):
                    cv2.ellipse(strip, (72, row), (7, 2), 0, 0, 360, 1, -1)
            f.skin[strip > 0] = False
            f.lab[strip > 0, 0] = 125
            material_wear._straps(f, np.s_[:, :], axis, across, f.visible, 23, 130)
            out = f.family.copy()
            f.decide(out)
            self.assertEqual(out[78, 72], vp.LEG if crossed else vp.SHOE)
            self.assertFalse(np.any(f.alt[strip > 0]))
            if not crossed:
                self.assertFalse(np.any(f.cues & ev.STRAP))

    def test_native_skin_edge_stops_at_strap_and_original_owner(self):
        v = Frame()
        v["material"][:] = vp.SHOE
        v.raw[:, :, :3] = [250, 226, 227]
        v["paint"][:, 82] = paint.LINE
        v["part_id"][:38] = 2
        v.raw[96:, :, :3] = [165, 105, 82]
        patches = np.zeros(v.size[::-1], bool)
        patches[40:98, 30:80] = True
        evidence = Ownership()
        evidence.cues = np.uint16(patches) * ev.STRAP
        evidence.look = np.zeros_like(v["material"])
        evidence.alt = np.uint8(patches) * vp.LEG
        target = evidence.alt.copy()
        material_wear.align_skin(v, evidence, patches, target, 5)
        self.assertTrue(patches[50, 81])
        self.assertFalse(patches[:, 82:].any())
        self.assertFalse(patches[:38].any())
        self.assertFalse(patches[96:].any())
        self.assertTrue(evidence.cues[50, 81] & ev.REVIEW)

    def test_native_veto_and_roundtrip(self):
        v = Frame()
        v["paint"][56, 55] = paint.HIGHLIGHT
        v["motif_id"][58, 55] = 4
        v["lock_id"][60, 55] = 3
        v.raw[62, 55, 3] = 157
        v["feature_id"][64, 55] = 5
        v["review"][66, 55] = 32
        f = v.fields()
        chosen = f.family.copy()
        chosen[50:72, 50:62] = vp.TRIM
        info = Ownership()
        info.resolve(v, {}, f.family, f.owner, f.lab, f.tone, [], np.zeros_like(chosen), chosen)
        material, owners, _, splits = layer_anatomy._split(
            v, f.family, chosen, np.zeros_like(chosen), f.shape, ownership=info
        )
        info.finish(v, material)
        self.assertEqual(len(splits), 1)
        self.assertTrue(np.all(owners[56:67:2, 55] == 1))
        self.assertTrue(np.all(info.veto[owners == 2]))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = info.save(folder)
            restored = Ownership.load(folder, v, material, record)
            self.assertEqual(restored.point(54, 54)["status"], "changed")
            self.assertEqual(restored.point(55, 58)["status"], "withheld")
            self.assertEqual(restored.point(55, 62)["status"], "retained")
            save(folder / "proposal.png", np.zeros_like(material))
            with self.assertRaisesRegex(ValueError, "provenance"):
                Ownership.load(folder, v, material, record)

    def test_new_detail_never_falls_back_to_an_entire_garment(self):
        v = Frame()
        mask = np.ones(v.size[::-1], bool)
        with TemporaryDirectory() as tmp:
            v.folder = Path(tmp)
            write(v.folder / "landmarks.json", {})
            write(v.folder / "parts.json", [{"id": 1, "part": "dress", "pixels": mask.size}])
            material = v["material"].copy()
            owners = v["part_id"].copy()
            owners[20:30, 20:30] = 2
            material[owners == 2] = vp.TRIM
            info = Ownership()
            info.cues = np.where(owners == 2, ev.CORD, 0).astype("u2")
            info.cues[20, :] = 0
            layers = SimpleNamespace(
                ownership=info,
                owners=owners,
                material=material,
                nodes={1: {"source_part": 1}, 2: {"source_part": 1, "attachment_type": "hanging_detail"}},
            )

            def locate(text, scene):
                return target_parts.candidates(v, {}, target_words.parse(text), mask, None, layers=scene)

            self.assertEqual(locate("标出毛球", None)[1], "needs_ownership_map")
            self.assertEqual(locate("标出头饰上的褶边", layers)[1], "no_supported_detail")
            picks, _ = locate("标出绒球", layers)
            self.assertEqual([c.area for c in picks], [90])
            self.assertFalse(locate("标出绒球，保护衣服", layers)[0])
            self.assertEqual(locate("标出衣服，保护饰物", layers)[0][0].area, mask.size - 100)

    def test_simple_attachment_phrases(self):
        for text, kind in [("头饰上的褶边", "cloth"), ("絨球", "trim"), ("小腿綁帶之間的皮膚", "leg")]:
            intent = target_words.parse("标出" + text)
            self.assertEqual(intent["target"], kind)
            self.assertFalse(intent["unresolved"])
        self.assertIn("multiple_subfeatures", target_words.parse("毛球和褶边头饰")["unresolved"])


if __name__ == "__main__":
    unittest.main()
