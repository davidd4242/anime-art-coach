"""Synthetic offline tests for local boundary role proposals."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import edge_roles
from character_kit.visible_parts import ARM, CLOTH, FACE, HAIR, LEG, OUT, SHOE, TRIM

SKIN = (245, 212, 188)
SKIN_SHADOW = (194, 146, 126)
SLEEVE = (54, 72, 138)
HAIR_NAVY = (42, 46, 84)
HAIR_BROWN = (108, 72, 54)
BOOT = (88, 36, 52)
GOLD = (212, 172, 68)
WHITE_CLOTH = (226, 222, 212)
INK_RGB = (32, 28, 38)


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


class EdgeRoleTests(unittest.TestCase):
    def assert_invariants(self, owners, material, ink, proposal, confidence):
        self.assertEqual(proposal.shape, owners.shape)
        self.assertEqual(confidence.shape, owners.shape)
        self.assertEqual(proposal.dtype, np.uint8)
        self.assertEqual(confidence.dtype, np.float32)
        self.assertTrue(np.isfinite(confidence).all())
        self.assertGreaterEqual(float(confidence.min()), 0.0)
        self.assertLessEqual(float(confidence.max()), 1.0)
        self.assertTrue(np.all(confidence[proposal == 0] == 0.0))
        if (proposal > 0).any():
            self.assertTrue(np.all(confidence[proposal > 0] > 0.0))
        self.assertTrue(np.all(proposal[owners == 0] == 0))
        self.assertTrue(np.all(proposal[ink] == 0))
        self.assertTrue(np.all(proposal[proposal == material] == 0))

    def test_hand_sleeve_ink_misaligned_sliver_and_parser_calibration(self):
        h, w = 160, 160
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        # True artwork: blue sleeve above ink cuff (y=79..80), skin hand below.
        rgb[20:79, 40:120] = SLEEVE
        rgb[79:81, 40:120] = INK_RGB
        rgb[81:140, 40:120] = SKIN
        ink[79:81, 40:120] = True

        # Coarse segmentation shifts the cuff boundary 6 px down into the hand.
        owners[20:87, 40:120] = 1
        material[20:87, 40:120] = CLOTH
        owners[87:140, 40:120] = 2
        material[87:140, 40:120] = ARM

        lab = _to_lab(rgb)
        prop0, conf0 = edge_roles.propose(owners, material, lab, ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop0, conf0)

        sliver = np.zeros((h, w), dtype=bool)
        sliver[81:87, 40:120] = True
        self.assertTrue(np.all(prop0[sliver] == ARM))
        self.assertGreater(float(conf0[sliver].mean()), 0.70)
        self.assertTrue(np.all(prop0[~sliver] == 0))

        # Corroborating parser boosts confidence; disagreeing parser lowers it.
        parser_agree = parser.copy()
        parser_agree[sliver] = ARM
        prop_up, conf_up = edge_roles.propose(owners, material, lab, ink, parser_agree, pen=2.0)
        self.assert_invariants(owners, material, ink, prop_up, conf_up)
        self.assertTrue(np.all(prop_up[sliver] == ARM))
        self.assertGreater(float(conf_up[sliver].mean()), float(conf0[sliver].mean()))

        parser_disagree = parser.copy()
        parser_disagree[sliver] = CLOTH
        prop_dn, conf_dn = edge_roles.propose(owners, material, lab, ink, parser_disagree, pen=2.0)
        self.assert_invariants(owners, material, ink, prop_dn, conf_dn)
        self.assertLess(float(conf_dn[sliver].mean()), float(conf0[sliver].mean()))

    def test_bangs_face_curved_tip_and_two_way_misalignment(self):
        h, w = 180, 180
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink_u8 = np.zeros((h, w), dtype=np.uint8)
        parser = np.zeros((h, w), dtype=np.uint8)

        fg = np.zeros((h, w), dtype=bool)
        fg[20:160, 20:160] = True
        xs = np.arange(w)
        y_curve = 75 + np.maximum(0, 18 - np.abs(xs - 90))
        yy, xx = np.indices((h, w))
        true_hair = fg & (yy < y_curve[xx])
        true_face = fg & (yy >= y_curve[xx])

        rgb[true_hair] = HAIR_NAVY
        rgb[true_face] = SKIN
        pts = np.column_stack([np.arange(20, 160), y_curve[20:160]]).astype(np.int32)
        cv2.polylines(ink_u8, [pts], False, 1, thickness=2)
        ink = (ink_u8 > 0) & fg
        rgb[ink] = INK_RGB

        # Flat coarse boundary at y=83 creates two-way misalignment:
        # face swallows the bang tip (y=83..93), hair spills onto forehead flanks (y=75..83).
        owners[fg & (yy < 83)] = 1
        material[fg & (yy < 83)] = HAIR
        owners[fg & (yy >= 83)] = 2
        material[fg & (yy >= 83)] = FACE

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)

        bang_tip = (owners == 2) & true_hair & ~ink
        cheek_spill = (owners == 1) & true_face & ~ink
        self.assertGreater(float(np.mean(prop[bang_tip] == HAIR)), 0.85)
        self.assertGreater(float(np.mean(prop[cheek_spill] == FACE)), 0.85)
        self.assertTrue(np.all(prop[(owners == 1) & true_hair] == 0))
        self.assertTrue(np.all(prop[(owners == 2) & true_face] == 0))

    def test_foot_boot_lineless_painterly_misaligned_sliver(self):
        h, w = 180, 160
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        # Cylindrical shading across the shin and boot with a soft lineless edge at y=90.
        x_prof = np.cos(np.linspace(-0.9, 0.9, 80, dtype=np.float32))
        shade = 14.0 * (x_prof - x_prof.mean())[None, :, None]
        rgb[20:90, 40:120] = np.clip(np.float32(SKIN) + shade, 0, 255)
        rgb[90:160, 40:120] = np.clip(np.float32(BOOT) + 0.6 * shade, 0, 255)
        rgb_u8 = np.rint(cv2.GaussianBlur(rgb, (3, 3), 0.7)).astype(np.uint8)

        # Coarse leg mask spills 7 px down onto the burgundy boot.
        owners[20:97, 40:120] = 1
        material[20:97, 40:120] = LEG
        owners[97:160, 40:120] = 2
        material[97:160, 40:120] = SHOE

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb_u8), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)

        interior_sliver = np.zeros((h, w), dtype=bool)
        interior_sliver[91:97, 42:118] = True
        self.assertGreater(float(np.mean(prop[interior_sliver] == SHOE)), 0.90)
        self.assertGreater(float(conf[interior_sliver].mean()), 0.55)
        self.assertTrue(np.all(prop[:88, :] == 0))
        self.assertTrue(np.all(prop[97:, :] == 0))

    def test_realistic_cast_shadow_lines_do_not_trigger(self):
        h, w = 160, 160

        # Case 1: Lineless dark warm-brown bangs casting a sharp cel shadow onto the face.
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        rgb[20:75, 30:130] = HAIR_BROWN
        rgb[75:83, 30:130] = SKIN_SHADOW
        rgb[83:140, 30:130] = SKIN
        owners[20:75, 30:130] = 1
        material[20:75, 30:130] = HAIR
        owners[75:140, 30:130] = 2
        material[75:140, 30:130] = FACE

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)
        self.assertTrue(np.all(prop == 0))

        # Case 2: Inked sleeve cuff with cast shadow on arm, even with erroneous parser vote.
        rgb2 = np.zeros((h, w, 3), dtype=np.uint8)
        owners2 = np.zeros((h, w), dtype=np.uint16)
        material2 = np.zeros((h, w), dtype=np.uint8)
        ink2 = np.zeros((h, w), dtype=bool)
        parser2 = np.zeros((h, w), dtype=np.uint8)

        rgb2[20:74, 30:130] = SLEEVE
        rgb2[74:76, 30:130] = INK_RGB
        rgb2[76:84, 30:130] = SKIN_SHADOW
        rgb2[84:140, 30:130] = SKIN
        ink2[74:76, 30:130] = True
        owners2[20:75, 30:130] = 1
        material2[20:75, 30:130] = CLOTH
        owners2[75:140, 30:130] = 2
        material2[75:140, 30:130] = ARM
        parser2[76:84, 30:130] = CLOTH

        prop2, conf2 = edge_roles.propose(owners2, material2, _to_lab(rgb2), ink2, parser2, pen=2.0)
        self.assert_invariants(owners2, material2, ink2, prop2, conf2)
        self.assertTrue(np.all(prop2 == 0))

    def test_highlights_and_rim_light_do_not_trigger(self):
        h, w = 160, 160
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        owners[20:80, 30:130] = 1
        material[20:80, 30:130] = CLOTH
        owners[80:140, 30:130] = 2
        material[80:140, 30:130] = SHOE

        # Mid-bright cool specular rim and pure white specular rim on dark boot next to white cloth.
        for rim_rgb in ((192, 188, 202), (255, 255, 255)):
            rgb = np.zeros((h, w, 3), dtype=np.uint8)
            rgb[20:80, 30:130] = WHITE_CLOTH
            rgb[80:86, 30:130] = rim_rgb
            rgb[86:140, 30:130] = BOOT
            prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
            self.assert_invariants(owners, material, ink, prop, conf)
            self.assertTrue(np.all(prop == 0))

    def test_skin_colored_sleeve_print_does_not_trigger(self):
        h, w = 180, 180
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        rgb[20:95, 30:150] = SLEEVE
        # Repeating skin-colored polka-dot print across sleeve, including dots touching y=95.
        for cy in range(28, 95, 16):
            for cx in range(40, 146, 16):
                cv2.circle(rgb, (cx, cy), 5, SKIN, -1)
        rgb[95:160, 30:150] = SKIN

        owners[20:95, 30:150] = 1
        material[20:95, 30:150] = CLOTH
        owners[95:160, 30:150] = 2
        material[95:160, 30:150] = ARM

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)
        self.assertTrue(np.all(prop == 0))

    def test_parser_alone_and_same_color_unconditional_expansion_blocked(self):
        h, w = 160, 160
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)

        owners[20:80, 40:120] = 1
        material[20:80, 40:120] = CLOTH
        owners[80:140, 40:120] = 2
        material[80:140, 40:120] = ARM

        # Aligned sleeve/hand where parser falsely votes neighbor and a third class.
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[20:80, 40:120] = SLEEVE
        rgb[80:140, 40:120] = SKIN
        parser = np.zeros((h, w), dtype=np.uint8)
        parser[80:90, 40:120] = CLOTH
        parser[90:105, 40:120] = TRIM
        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)
        self.assertTrue(np.all(prop == 0))

        # Identical colors across boundary with no ink: parser must not cause blind expansion.
        rgb_same = np.zeros((h, w, 3), dtype=np.uint8)
        rgb_same[20:140, 40:120] = WHITE_CLOTH
        material_same = material.copy()
        material_same[80:140, 40:120] = TRIM
        parser_same = np.zeros((h, w), dtype=np.uint8)
        parser_same[70:80, 40:120] = TRIM
        prop2, conf2 = edge_roles.propose(owners, material_same, _to_lab(rgb_same), ink, parser_same, pen=2.0)
        self.assert_invariants(owners, material_same, ink, prop2, conf2)
        self.assertTrue(np.all(prop2 == 0))

    def test_never_crosses_diagonal_ink_background_or_third_part(self):
        # Part 1: 1-px diagonal 8-connected ink line must block 4-connected growth even with a
        # matching skin trap directly behind the ink line.
        h, w = 160, 160
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)

        yy, xx = np.indices((h, w))
        fg = (yy >= 20) & (yy < 140) & (xx >= 20) & (xx < 140)
        diag_ink = fg & (xx == yy)
        ink[diag_ink] = True

        rgb[fg & (xx < yy)] = SLEEVE
        # Adversarial skin-colored patch directly behind the 1-px diagonal ink barrier.
        behind_trap = fg & (yy >= 72) & (yy < 88) & (xx >= yy - 6) & (xx < yy)
        rgb[behind_trap] = SKIN
        rgb[diag_ink] = INK_RGB
        rgb[fg & (xx > yy)] = SKIN

        owners[fg & (xx < yy + 6)] = 1
        material[fg & (xx < yy + 6)] = CLOTH
        owners[fg & (xx >= yy + 6)] = 2
        material[fg & (xx >= yy + 6)] = ARM

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)

        sliver = fg & (xx > yy) & (xx < yy + 6)
        self.assertGreater(float(np.mean(prop[sliver] == ARM)), 0.85)
        self.assertTrue(np.all(prop[fg & (xx <= yy)] == 0))
        self.assertTrue(np.all(prop[behind_trap] == 0))

        # Part 2: Background notch and third part (TRIM cuff between CLOTH and ARM).
        rgb3 = np.zeros((h, w, 3), dtype=np.uint8)
        owners3 = np.zeros((h, w), dtype=np.uint16)
        material3 = np.zeros((h, w), dtype=np.uint8)
        ink3 = np.zeros((h, w), dtype=bool)

        rgb3[20:68, 30:130] = SLEEVE
        rgb3[68:70, 30:130] = INK_RGB
        rgb3[70:84, 30:130] = GOLD
        rgb3[84:86, 30:130] = INK_RGB
        rgb3[86:140, 30:130] = SKIN
        ink3[68:70, 30:130] = True
        ink3[84:86, 30:130] = True

        owners3[20:75, 30:130] = 1
        material3[20:75, 30:130] = CLOTH
        owners3[75:86, 30:130] = 3
        material3[75:86, 30:130] = TRIM
        owners3[86:140, 30:130] = 2
        material3[86:140, 30:130] = ARM

        # Background notch splitting the cuff.
        owners3[68:84, 76:84] = 0
        material3[68:84, 76:84] = OUT
        ink3[68:84, 76:84] = False

        prop3, conf3 = edge_roles.propose(owners3, material3, _to_lab(rgb3), ink3, parser, pen=2.0)
        self.assert_invariants(owners3, material3, ink3, prop3, conf3)

        left_cuff = np.zeros((h, w), dtype=bool)
        left_cuff[70:75, 30:76] = True
        right_cuff = np.zeros((h, w), dtype=bool)
        right_cuff[70:75, 84:130] = True
        self.assertTrue(np.all(prop3[left_cuff | right_cuff] == TRIM))
        self.assertTrue(np.all(prop3[owners3 == 2] == 0))
        self.assertTrue(np.all(prop3[owners3 == 0] == 0))
        self.assertFalse((prop3 == ARM).any())

    def test_aligned_antialiased_boundary_and_input_validation(self):
        h, w = 140, 140
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        rgb[20:70, 30:110] = SLEEVE
        rgb[70:120, 30:110] = SKIN
        rgb_aa = cv2.GaussianBlur(rgb, (3, 3), 0.6)

        owners = np.zeros((h, w), dtype=np.uint16)
        material = np.zeros((h, w), dtype=np.uint8)
        ink = np.zeros((h, w), dtype=bool)
        parser = np.zeros((h, w), dtype=np.uint8)
        owners[20:70, 30:110] = 1
        material[20:70, 30:110] = CLOTH
        owners[70:120, 30:110] = 2
        material[70:120, 30:110] = ARM

        prop, conf = edge_roles.propose(owners, material, _to_lab(rgb_aa), ink, parser, pen=2.0)
        self.assert_invariants(owners, material, ink, prop, conf)
        self.assertTrue(np.all(prop == 0))

        # Empty foreground returns cleanly.
        empty = np.zeros((32, 32), dtype=np.uint16)
        p_emp, c_emp = edge_roles.propose(
            empty,
            np.zeros((32, 32), dtype=np.uint8),
            np.zeros((32, 32, 3), dtype=np.float32),
            np.zeros((32, 32), dtype=bool),
            np.zeros((32, 32), dtype=np.uint8),
            pen=2.0,
        )
        self.assertEqual(p_emp.shape, (32, 32))
        self.assertEqual(p_emp.dtype, np.uint8)
        self.assertEqual(c_emp.dtype, np.float32)
        self.assertTrue(np.all(p_emp == 0))
        self.assertTrue(np.all(c_emp == 0.0))

        # Invalid arguments raise ValueError.
        lab = _to_lab(rgb)
        with self.assertRaises(ValueError):
            edge_roles.propose(owners, material, lab, ink, parser, pen=0.0)
        with self.assertRaises(ValueError):
            edge_roles.propose(owners, material, lab, ink, parser, pen=float("nan"))
        with self.assertRaises(ValueError):
            edge_roles.propose(owners[:-1, :], material, lab, ink, parser, pen=2.0)
        with self.assertRaises(ValueError):
            edge_roles.propose(owners, material, lab[:, :, :2], ink, parser, pen=2.0)


if __name__ == "__main__":
    unittest.main()
