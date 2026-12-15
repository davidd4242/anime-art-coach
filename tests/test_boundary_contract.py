"""Synthetic positive and negative cases for the boundary upgrade contract.

Only small in-memory arrays. No image, scene or inspection file is opened.
"""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import boundary_contract as bc
from character_kit import boundary_fields as bf
from character_kit import layer_anatomy, paint_native
from character_kit import material_regions as ev
from character_kit import reading_paint as paint

W, H = 10, 8
NATIVE, LIFTED = 5, 6  # arbitrary material codes; the contract is agnostic
REGION = np.s_[2:5, 3:7]
VETO = np.s_[6:8, 0:3]


class View(dict):
    """A plain dict of native planes with the few attributes a Reading exposes."""


def make_view():
    v = View(
        material=np.full((H, W), NATIVE, "u1"),
        part_id=np.ones((H, W), "u2"),
        lock_id=np.zeros((H, W), "u2"),
        feature_id=np.zeros((H, W), "u2"),
        motif_id=np.zeros((H, W), "u2"),
        paint=np.full((H, W), paint.BASE, "u1"),
        review=np.zeros((H, W), "u1"),
        paint_evidence=np.zeros((H, W), "u1"),
    )
    v.size = (W, H)
    v.source_hash = "source-a"
    v.stamp = "inspection-a"
    v.raw = np.full((H, W, 4), 255, "u1")
    return v


def make_pair(view, change=True):
    report = {
        "source_sha256": view.source_hash,
        "inspection_sha256": view.stamp,
        "size": [W, H],
        "read_only": True,
        "authorizes_edit": False,
        "review_sha256": None,
        "ownership": {"model_sha256": None, "counts": {}},
    }
    veto = np.zeros((H, W), bool)
    veto[VETO] = True
    before = SimpleNamespace(
        report=dict(report, version="local-surfaces-2"),
        stamp="scene-2",
        view=view,
        owners=np.ones((H, W), "u2"),
        material=np.full((H, W), NATIVE, "u1"),
        flags=np.zeros((H, W), "u1"),
        veto=veto,
        carrier=np.zeros((H, W), "u1"),
        inherited=None,
        boundaries=None,
        nodes={1: {}},
        ownership=SimpleNamespace(
            alt=np.zeros((H, W), "u1"), cues=np.zeros((H, W), "u2"), look=np.ones((H, W), "u1")
        ),
    )
    signals = np.zeros((H, W), "u1")
    owners, material, flags = before.owners.copy(), before.material.copy(), before.flags.copy()
    alt, cues, look = (
        before.ownership.alt.copy(),
        before.ownership.cues.copy(),
        before.ownership.look.copy(),
    )
    if change:
        signals[REGION] = bf.LAYERED
        owners[REGION] = 2
        material[REGION] = LIFTED
        flags[REGION] |= layer_anatomy.CHANGED
        cues[REGION] |= ev.REVIEW | ev.APPLIED
        alt[REGION] = LIFTED
        look[REGION] = 3
    after = SimpleNamespace(
        report=dict(
            report,
            version="local-surfaces-3",
            boundary_review={
                "previous_sha256": "scene-2",
                "previous_veto_pixels": int(veto.sum()),
                "authorizes_edit": False,
            },
        ),
        stamp="scene-3",
        view=view,
        owners=owners,
        material=material,
        flags=flags,
        veto=veto | (signals != 0) | (flags & layer_anatomy.CHANGED != 0),
        carrier=np.zeros((H, W), "u1"),
        nodes={1: {}, 2: {}},
        ownership=SimpleNamespace(alt=alt, cues=cues, look=look),
        boundaries=SimpleNamespace(signals=signals, prior=veto.copy(), stamp="scene-2"),
    )
    return before, after


class ContractControl(unittest.TestCase):
    def setUp(self):
        self.view = make_view()
        self.before, self.after = make_pair(self.view)

    def failing(self, *expected):
        with self.assertRaises(bc.ContractError) as caught:
            bc.validate_upgrade(self.before, self.after, self.view)
        self.assertIsInstance(caught.exception, ValueError)
        report = caught.exception.report
        json.dumps(report)
        self.assertFalse(report["passed"])
        for name in expected:
            self.assertIn(name, report["failures"])
        return report

    def test_versions_follow_the_real_modules(self):
        from character_kit import boundary_review, virtual_layers

        self.assertEqual(bc.FROM_VERSION, virtual_layers.VERSION)
        self.assertEqual(bc.TO_VERSION, boundary_review.VERSION)
        self.assertNotEqual(paint_native.ISOLATED, 0)

    def test_local_structural_split_passes(self):
        report = bc.validate_upgrade(self.before, self.after, self.view)
        json.dumps(report)
        self.assertTrue(report["passed"])
        self.assertEqual(report["changed_pixels"], 12)
        self.assertEqual(report["owner_changed_pixels"], 12)
        self.assertEqual(report["old_veto_pixels"], 6)
        self.assertEqual(report["lost_veto_pixels"], 0)
        self.assertEqual(report["new_surfaces"], 1)
        self.assertEqual(report["changed_evidence"][bf.REASONS[bf.LAYERED]], 12)
        self.assertEqual(set(report["forbidden_changes"]), set(bc.FORBIDDEN))
        self.assertFalse(any(report["forbidden_changes"].values()))
        self.assertIs(report["authorizes_edit"], False)

    def test_unchanged_upgrade_passes(self):
        before, after = make_pair(self.view, change=False)
        report = bc.validate_upgrade(before, after, self.view)
        self.assertEqual(report["changed_pixels"], 0)
        self.assertEqual(report["new_surfaces"], 0)

    def test_row_blocks_give_the_same_report(self):
        whole = bc.validate_upgrade(self.before, self.after, self.view)
        with patch.object(bc, "BLOCK", W):
            self.assertEqual(bc.validate_upgrade(self.before, self.after, self.view), whole)
        with patch.object(bc, "BLOCK", 1):
            self.assertEqual(bc.validate_upgrade(self.before, self.after, self.view), whole)

    def test_binding_errors_are_plain_value_errors(self):
        cases = {
            "stamp": lambda b, a, v: setattr(a.boundaries, "stamp", "other"),
            "receipt": lambda b, a, v: a.report["boundary_review"].update(previous_sha256="other"),
            "source": lambda b, a, v: a.report.update(source_sha256="source-b"),
            "inspection": lambda b, a, v: b.report.update(inspection_sha256="inspection-b"),
            "size": lambda b, a, v: a.report.update(size=[W, H + 1]),
            "plane": lambda b, a, v: setattr(a, "material", np.zeros((H, W + 1), "u1")),
            "version": lambda b, a, v: b.report.update(version="local-surfaces-1"),
            "twice": lambda b, a, v: setattr(b, "boundaries", a.boundaries),
            "authority": lambda b, a, v: a.report.update(authorizes_edit=True),
            "review": lambda b, a, v: a.report.update(review_sha256="audit"),
            "model": lambda b, a, v: a.report.update(ownership={"model_sha256": "m"}),
            "view": lambda b, a, v: setattr(
                a, "view", SimpleNamespace(size=(W, H), source_hash="x", stamp="y")
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                before, after = make_pair(self.view)
                mutate(before, after, self.view)
                with self.assertRaises(ValueError) as caught:
                    bc.validate_upgrade(before, after, self.view)
                self.assertNotIsInstance(caught.exception, bc.ContractError)

    def test_lost_old_veto(self):
        self.after.veto[7, 0] = False
        report = self.failing("lost_veto")
        self.assertEqual(report["lost_veto_pixels"], 1)

    def test_prior_veto_must_be_the_old_veto(self):
        self.after.boundaries.prior[0, 0] = True
        self.failing("prior_veto_mismatch")
        self.after.boundaries.prior[0, 0] = False
        self.after.report["boundary_review"]["previous_veto_pixels"] = 5
        self.failing("receipt_veto_count")

    def test_change_may_not_cross_old_veto(self):
        self.before.veto[3, 4] = True
        self.after.boundaries.prior[3, 4] = True
        self.after.report["boundary_review"]["previous_veto_pixels"] += 1
        report = self.failing("old_veto")
        self.assertEqual(report["forbidden_changes"]["old_veto"], 1)

    def test_protected_native_content_is_never_touched(self):
        cases = {
            "locked_strand": ("lock_id", 4),
            "eye_feature": ("feature_id", 2),
            "motif": ("motif_id", 7),
            "line": ("paint", paint.LINE),
            "highlight": ("paint", paint.HIGHLIGHT),
            "isolated_bright": ("paint_evidence", paint_native.ISOLATED),
            "translucent_or_overlap_review": ("review", 16),
        }
        for rule, (plane, value) in cases.items():
            with self.subTest(rule):
                view = make_view()
                view[plane][3, 4] = value
                self.before, self.after = make_pair(view)
                self.view = view
                report = self.failing(rule)
                self.assertEqual(report["forbidden_changes"][rule], 1)

    def test_transparent_pixel(self):
        self.view.raw[3, 4, 3] = 229
        self.failing("transparent")

    def test_old_bright_stroke_protection(self):
        self.before.carrier[3, 4] = 1
        self.failing("old_lit_carrier")
        self.before.carrier[3, 4] = 0
        self.before.inherited = np.zeros((H, W), bool)
        self.before.inherited[2, 3] = True
        self.failing("old_inherited_shadow")

    def test_change_needs_structure_and_no_competing_owner(self):
        self.after.boundaries.signals[2, 3] = 0
        self.failing("no_structure")
        self.after.boundaries.signals[2, 3] = bf.LAYERED | bf.AMBIGUOUS
        self.failing("ambiguous_owner")
        self.after.boundaries.signals[2, 3] = bf.AMBIGUOUS
        self.failing("no_structure", "ambiguous_owner")

    def test_change_must_be_under_the_new_veto(self):
        self.after.veto[4, 6] = False
        self.failing("outside_new_veto")

    def test_split_needs_fresh_identity_and_provenance(self):
        self.after.owners[2, 3] = 1
        self.failing("material_without_split", "ownership_without_split")
        self.setUp()
        self.before.owners[0, 0] = 2  # id 2 already existed before the upgrade
        self.after.owners[0, 0] = 2
        self.before.nodes[2] = {}
        self.failing("reused_surface_id")
        self.setUp()
        self.after.ownership.cues[2, 3] = ev.REVIEW
        self.failing("missing_provenance")
        self.setUp()
        self.after.flags[2, 3] = 0
        self.failing("missing_provenance")
        self.setUp()
        del self.after.nodes[2]
        self.failing("unlisted_new_surface")

    def test_no_second_split_of_a_previous_fragment(self):
        self.before.owners[REGION] = 9
        self.before.nodes[9] = {}
        self.after.owners[REGION] = 10
        self.after.nodes[10] = {}
        self.failing("prior_split")

    def test_withheld_old_proposal_and_ownership_drift(self):
        self.before.ownership.alt[3, 4] = 2
        self.failing("withheld_proposal")
        self.setUp()
        self.after.ownership.look[0, 9] = 7
        self.after.veto[0, 9] = True
        self.failing("ownership_without_split", "no_structure")

    def test_unowned_pixel(self):
        self.before.owners[3, 4] = 0
        self.failing("unowned")


if __name__ == "__main__":
    unittest.main()
