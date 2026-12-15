"""Synthetic seams through role_review.review and the real scene_regions.Claim / _offer contract."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import visible_parts as vp
from character_kit.role_review import review
from character_kit.scene_consensus import ACCEPT
from character_kit.scene_regions import Claim

S = 128
YY, XX = np.mgrid[:S, :S]
SKIN, SHADE, BLUE = (80.0, 12.0, 16.0), (65.0, 14.0, 18.0), (45.0, 5.0, -30.0)
HAIR, INK = (35.0, 15.0, 25.0), (10.0, 0.0, 0.0)


class Stub:
    """The subset of scene_fields.Fields read by role_review and scene_regions._offer."""

    def __init__(self, ids, family_of, lab, ink, other, *, arm=None, cranium=None, head=(64, 20), eyes=()):
        self.shape, self.scale, self.pen = ids.shape, np.array([1.0, 1.0]), 2.0
        self.ids, self.lab, self.ink, self.other = ids.astype(np.uint16), lab.astype(np.float32), ink, other
        self.family = np.zeros(ids.shape, np.uint8)
        for key, fam in family_of.items():
            self.family[ids == key] = fam
        self.visible = ids > 0
        self.solid = self.interior = self.visible & ~ink
        self.structure = np.zeros(ids.shape, np.uint8)
        self.cells = np.zeros(ids.shape, np.int32)
        colours, inverse = np.unique(lab.reshape(-1, 3), axis=0, return_inverse=True)
        for k in range(len(colours)):
            part, _n = ndimage.label(self.solid & (inverse.reshape(ids.shape) == k))
            self.cells[part > 0] = part[part > 0] + self.cells.max()
        self.skin_gap = np.linalg.norm(lab - SKIN, axis=-1)
        self.hair_gap = np.linalg.norm(lab - HAIR, axis=-1)
        self.fabric_gap = np.linalg.norm(lab - BLUE, axis=-1)
        self.arm = np.full(ids.shape, 9.0) if arm is None else arm
        self.leg = np.full(ids.shape, 9.0)
        none = np.zeros(ids.shape, bool)
        self.chest = self.below = self.footward = none
        self.cranium = none if cranium is None else cranium
        self.head, self.face_width, self.height = head, 40.0, float(S)
        self.original = SimpleNamespace(landmarks={"face": {"eyes": [{"box": list(b)} for b in eyes]}})

    def vote(self, name):
        return np.zeros(self.shape, np.float32)

    def context(self, point, kinds=None, *, target=None, host=None):
        return 0.0


def paint(*parts):
    lab = np.empty((S, S, 3), np.float32)
    for mask, colour in parts:
        lab[mask] = colour
    return lab


def sleeve_and_hand():
    """Ink at x=40. Rows 40-69 of the sleeve owner overrun four skin columns; rows 5-30 hold a skin shadow."""
    sliver = (YY >= 40) & (YY < 70) & (XX >= 41) & (XX <= 44)
    shadow = (YY >= 5) & (YY <= 30) & (XX >= 41) & (XX <= 44)
    ids = np.where((XX <= 40) | sliver, 1, 2)
    ink = XX == 40
    lab = paint((XX < 40, BLUE), (XX > 40, SKIN), (shadow, SHADE), (ink, INK))
    other = np.where(XX > 40, vp.ARM, vp.CLOTH).astype(np.uint8)
    prop = np.zeros((S, S), np.uint8)
    prop[sliver], prop[shadow] = vp.ARM, vp.CLOTH
    f = Stub(ids, {1: vp.CLOTH, 2: vp.ARM}, lab, ink, other, arm=np.where(XX > 36, 0.5, 3.0))
    return f, prop, np.full((S, S), 0.8, np.float32), sliver


def fringe_and_face():
    """A fringe lock over the forehead, a hair-coloured brow, and a parser-only vote on bare skin."""
    fringe = (YY >= 40) & (YY <= 44) & (XX >= 40) & (XX <= 60)
    brow = (YY >= 52) & (YY <= 54) & (XX >= 68) & (XX <= 80)
    bare = (YY >= 40) & (YY <= 44) & (XX >= 90) & (XX <= 100)
    ink = (YY == 45) & (XX >= 40) & (XX <= 60)
    ids = np.where(YY < 40, 3, 4)
    lab = paint((YY < 40, HAIR), (YY >= 40, SKIN), (fringe | brow, HAIR), (ink, INK))
    other = np.where((YY < 40) | fringe | bare, vp.HAIR, vp.FACE).astype(np.uint8)
    prop = np.zeros((S, S), np.uint8)
    prop[fringe | brow | bare] = vp.HAIR
    head = (64, 60)
    cranium = np.hypot(XX - head[0], YY - head[1]) < 50
    f = Stub(
        ids, {3: vp.HAIR, 4: vp.FACE}, lab, ink, other, cranium=cranium, head=head, eyes=[(66, 58, 80, 66)]
    )
    return f, prop, np.full((S, S), 0.8, np.float32), (fringe, brow, bare)


def as_full(c, shape):
    full = np.zeros(shape, bool)
    full[c.sl] = c.mask
    return full


class ReviewTest(unittest.TestCase):
    def test_skin_sliver_inside_sleeve_owner_becomes_arm(self):
        f, prop, conf, sliver = sleeve_and_hand()
        claims = review(f, prop, conf)
        self.assertEqual(len(claims), 1, [c.describe() for c in claims])
        c = claims[0]
        self.assertEqual((c.source, c.current, c.target, c.kind), (1, vp.CLOTH, vp.ARM, "edge_role"))
        self.assertTrue(np.array_equal(as_full(c, f.shape), sliver))
        self.assertGreaterEqual(c.score, ACCEPT)

    def test_shadow_behind_ink_is_not_moved_into_sleeve(self):
        f, prop, conf, sliver = sleeve_and_hand()
        prop[sliver] = 0
        self.assertEqual(review(f, prop, conf), [])

    def test_fringe_over_forehead_not_brow_or_parser_only_skin(self):
        f, prop, conf, (fringe, _brow, _bare) = fringe_and_face()
        claims = review(f, prop, conf)
        self.assertEqual(len(claims), 1, [c.describe() for c in claims])
        c = claims[0]
        self.assertEqual((c.source, c.current, c.target, c.kind), (4, vp.FACE, vp.HAIR, "foreground_hair"))
        self.assertTrue(np.array_equal(as_full(c, f.shape), fringe))
        self.assertGreaterEqual(c.score, ACCEPT)

    def test_without_drawn_edge_or_shared_cell_evidence_is_withheld(self):
        f, prop, conf, _sliver = sleeve_and_hand()
        f.arm = np.full(f.shape, 9.0)
        f.skin_gap = np.full(f.shape, 30.0)
        f.cells = np.zeros(f.shape, np.int32)
        f.ink = np.zeros(f.shape, bool)  # the far side is no longer a drawn edge
        f.solid = f.interior = f.visible.copy()
        self.assertEqual(review(f, prop, conf), [])

    def test_claim_contract(self):
        for build in (sleeve_and_hand, fringe_and_face):
            f, prop, conf, _ = build()
            before = prop.copy(), conf.copy(), f.ids.copy()
            for c in review(f, prop, conf):
                self.assertIsInstance(c, Claim)
                x, y, r, b = c.rect
                self.assertEqual(c.mask.shape, (b - y, r - x))
                self.assertEqual(c.mask.dtype, np.bool_)
                self.assertTrue(np.all(f.ids[c.sl][c.mask] == c.source))
                self.assertNotEqual(c.current, c.target)
                cx, cy = c.centre
                self.assertTrue(c.mask[cy - y, cx - x])
                self.assertTrue(0.0 <= c.score <= 1.0)
                json.dumps(c.describe())
            for a, b in zip(before, (prop, conf, f.ids)):
                np.testing.assert_array_equal(a, b)

    def test_joint_with_real_edge_roles_propose(self):
        """Neon's proposal, unedited, feeds the review; no hand-made proposal map."""
        from character_kit.edge_roles import propose

        for build, target, kind in (
            (sleeve_and_hand, vp.ARM, "edge_role"),
            (fringe_and_face, vp.HAIR, "foreground_hair"),
        ):
            f, _, _, expected = build()
            expected = expected if isinstance(expected, np.ndarray) else expected[0]
            prop, conf = propose(f.ids, f.family, f.lab, f.ink, f.other, f.pen)
            self.assertEqual((prop.dtype, conf.dtype, prop.shape), (np.uint8, np.float32, f.shape))
            self.assertTrue(np.all(prop[expected] == target), build.__name__)
            self.assertFalse(np.any(prop[f.ink]) or np.any(conf[prop == 0]))
            claims = review(f, prop, conf)
            self.assertEqual(len(claims), 1, [c.describe() for c in claims])
            c = claims[0]
            self.assertEqual((c.target, c.kind), (target, kind))
            self.assertTrue(np.array_equal(as_full(c, f.shape), expected))
            self.assertTrue(np.all(prop[as_full(c, f.shape)] == c.target))
            self.assertGreaterEqual(c.score, ACCEPT)

    def test_bad_input(self):
        f, prop, conf, _ = sleeve_and_hand()
        with self.assertRaises(ValueError):
            review(f, prop.astype(np.int32), conf)
        with self.assertRaises(ValueError):
            review(f, prop, conf + 0.5)
        with self.assertRaises(ValueError):
            review(f, prop[:-1], conf[:-1])


if __name__ == "__main__":
    unittest.main()
