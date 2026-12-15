"""Physical invariants, unsupported hypotheses and repeatable fold inventories."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import cloth_directions as directions
from character_kit import cloth_mechanics as cm
from character_kit import fold_evidence as folds
from character_kit import inspection, observe
from character_kit.observe import digest, read, save, write
from test_inspection_roundtrip import observations


def strip():
    _, v, t = next(cm.panels(np.ones((143, 96), "u2"), 5))
    fixed = np.flatnonzero(v[:, 1] == v[:, 1].min())
    return v / 143, t, fixed


class Mechanics(unittest.TestCase):
    def test_triangle_operator_reproduces_affine_strain_in_both_windings(self):
        xy = np.array([[0.0, 0.0], [2.0, 0.4], [0.3, 1.0]])
        triangles = np.array([[0, 1, 2], [2, 1, 0]])
        B, area = cm.strain_operators(xy, triangles)
        np.testing.assert_allclose(area, [0.94, 0.94])
        displacement = xy @ np.array([[-0.05, 0.09], [-0.07, 0.06]]).T + [1.7, -3.0]
        result = (B @ displacement[triangles].reshape(2, 6, 1))[:, :, 0]
        np.testing.assert_allclose(result, [[-0.05, 0.06, 0.02]] * 2, atol=1e-13)

    def test_rigid_motion_has_no_wrinkle_and_zero_or_repeated_triangles_are_invalid(self):
        xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        tri = np.array([[0, 1, 2]])
        B, _ = cm.strain_operators(xy, tri)
        u = xy @ np.array([[0.0, 0.05], [-0.05, 0.0]]) + [0.3, -1.0]
        np.testing.assert_allclose(B @ u.ravel(), 0, atol=1e-13)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            cm.strain_operators(xy, np.array([[1, 1, 2]]))

    def test_principal_direction_is_axial_and_orthogonal_to_contraction(self):
        for angle in (0.0, 0.5, 1.4, 2.0, 3.14):
            a = np.array([np.cos(angle), np.sin(angle)])
            e = np.eye(2) * 0.004 - 0.013 * np.outer(a, a)
            vec, lo, hi, _ = cm.principal(np.array([e[0, 0], e[1, 1], 2 * e[0, 1]]))
            self.assertAlmostEqual(float(lo), -0.009)
            self.assertAlmostEqual(float(hi), 0.004)
            np.testing.assert_allclose(vec, -np.array([np.cos(2 * angle), np.sin(2 * angle)]), atol=1e-12)

    def test_pure_extension_or_isotropic_compression_is_not_a_direction(self):
        for e in ([0.1, 0.3, 0], [-0.4, -0.4, 0], [0, 0, 0]):
            v, *_ = cm.principal(e)
            self.assertFalse(v.any())
        strain = np.array([[[-0.1, 0.02, 0], [0.02, -0.1, 0]]])
        _, w, a, *_ = cm.summarize(strain)
        self.assertEqual(w[0], 0.0)
        self.assertAlmostEqual(a[0], 90.0)

    def test_unsupported_sheet_never_uses_a_stabilizing_fake_spring(self):
        v, t, fixed = strip()
        for clamps in ([], fixed[:1], np.arange(len(v))):
            with self.assertRaises(ValueError):
                cm.solve(v, t, clamps)
        with self.assertRaises(ValueError):
            cm.solve(v, t, fixed, poisson=0.5)

    def test_downward_gravity_on_hung_strip_is_balanced_and_vertical(self):
        v, t, fixed = strip()
        strain, residual = cm.solve(v, t, fixed)
        self.assertLess(residual, 1e-7)
        axis, quality, _, lo, _ = cm.summarize(strain)
        stable = quality > 0.2
        self.assertGreater(stable.mean(), 0.65)
        self.assertTrue(np.all(lo[stable] < 0))
        self.assertLess(np.median(axis[stable, 0]), -0.95)

    def test_signed_support_acceleration_and_free_fall(self):
        np.testing.assert_allclose(cm.effective_gravity([0.25, 0.3]), [-0.25, 0.7])
        np.testing.assert_allclose(cm.effective_gravity([-0.6, 0]), [0.6, 1])
        for invalid in ([1], [1, 2, 3], [float("nan"), 0.0], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                cm.effective_gravity(invalid)
        v, t, fixed = strip()
        strain, _ = cm.solve(v, t, fixed, acceleration=(0.0, 1.0))
        np.testing.assert_allclose(strain[:, 0], 0.0, atol=1e-14)
        self.assertFalse(cm.summarize(strain)[1].any())

    def test_left_right_inertia_superposes_and_vertical_acceleration_changes_scale(self):
        v, t, fixed = strip()
        gravity = cm.solve(v, t, fixed)[0][:, 0]
        left, right, up = [
            cm.solve(v, t, fixed, acceleration=a)[0][:, 0] for a in ((-0.5, 0), (0.5, 0), (0, -1))
        ]
        self.assertGreater(np.linalg.norm(left - right), 0.001)
        np.testing.assert_allclose(left + right, 2 * gravity, atol=1e-10)
        np.testing.assert_allclose(up, 2 * gravity, atol=1e-10)

    def test_balanced_compression_and_grip_survive_weightlessness(self):
        v, t, clamp = strip()
        for kwargs in (
            {"pairs": [(len(v) - 1, len(v) - 5, 0.45)]},
            {"tractions": [(len(v) - 4, [0.3, 0.2])]},
        ):
            strain, error = cm.solve(v, t, clamp, acceleration=(0.0, 1.0), **kwargs)
            self.assertLess(error, 1e-7)
            self.assertGreater(np.max(abs(strain[:, 0])), 0.001)

    def test_bending_requires_a_reliable_chain_and_distinct_fabric(self):
        vertices = np.indices((101, 101)).reshape(2, -1).T
        pins = {
            "left_" + n: {"state": "projected", "xy": xy}
            for n, xy in zip(("shoulder", "elbow", "wrist"), ([20, 45], [50, 45], [50, 78]), strict=True)
        }
        pairs, details = cm.bend_pairs(vertices, [], pins, 100, 2)
        self.assertEqual(len(pairs), 1)
        self.assertGreater(details[0]["projected_shortening"], 0.2)
        pins["left_wrist"]["state"] = "inferred"
        self.assertFalse(cm.bend_pairs(vertices, [], pins, 100, 2)[0])
        pins["left_wrist"] = {"state": "projected", "xy": [82, 45]}
        self.assertFalse(cm.bend_pairs(vertices, [], pins, 100, 2)[0])

    def test_mirrored_outlines_choose_opposite_hypotheses_and_static_is_default(self):
        pins = [{"at": [100, 0]}]
        for factor in [-0.5, 0.0, 0.5]:
            v = np.array([[100 + x + y * factor, y] for y in range(0, 151, 5) for x in range(-25, 26, 5)])
            self.assertEqual(cm.frame_hypothesis(v, pins, 5)["acceleration_g"], [-factor, 0.0])
            self.assertEqual(cm.frame_hypothesis(v, pins, 5, other_loads=True)["acceleration_g"], [0.0, 0.0])
            self.assertEqual(cm.frame_hypothesis(v, [], 5)["acceleration_g"], [0.0, 0.0])

    def test_mesh_cells_never_span_a_pinhole_or_two_same_coloured_parts(self):
        ids = np.ones((82, 92), "u2")
        ids[18, 18] = 0
        ids[:, 47:] = 2
        sheets = list(cm.panels(ids, 4))
        self.assertEqual(len(sheets), 2)
        for part, v, t in sheets:
            for tri in v[t]:
                x, y = tri.min(0)
                u, b = tri.max(0)
                self.assertTrue(np.all(ids[y : b + 1, x : u + 1] == part))

    def test_without_a_support_keep_an_empty_field(self):
        ids = np.ones((82, 92), "u2")
        panels, field, _step = cm.project(
            ids,
            [{"family": "cloth", "part": "sleeve", "id": 1}],
            {"joints": {}},
            {"pins": {}, "contacts": []},
        )
        self.assertTrue(panels)
        self.assertEqual(panels[0]["state"], "unsupported")
        self.assertEqual(len(field["vertices"]), 0)
        self.assertFalse(directions.mechanical_field(ids, ids.shape[1::-1], panels, field).any())


class DirectionTests(unittest.TestCase):
    def test_no_fold_in_a_flat_colour_even_with_strong_forces(self):
        colour = np.full((101, 110, 3), [83, 5, -4], np.float32)
        depth = np.ones(colour.shape[:2], "f")
        ids = np.ones(depth.shape, "u2")
        gravity = np.full(colour.shape, [-1, 0, 1], "f")
        v = directions.visual_field(colour, ids, depth)
        lines = directions.segments(v, colour, ids, depth, weak=True)
        self.assertEqual(lines, [])
        self.assertEqual(directions.corroborate(lines, gravity, ids.shape[1::-1]), [])

    def test_physics_can_only_reference_supported_weak_visual_ids(self):
        candidates = [
            {"start": [2, 3], "end": [21, 3], "visual_id": 1},
            {"start": [4, 2], "end": [4, 20], "visual_id": 2},
        ]
        model = np.full((25, 25, 3), [1, 0, 0.8], np.float32)
        result = directions.corroborate(candidates, model, (25, 25))
        self.assertEqual([r["visual_id"] for r in result], [1])
        self.assertNotIn("start", result[0])
        self.assertTrue(result[0]["review_only"])
        model[:, :, 0] = -1
        self.assertEqual([r["visual_id"] for r in directions.corroborate(candidates, model, (25, 25))], [2])
        model[:, :, 2] = 0.1
        self.assertFalse(directions.corroborate(candidates, model, (25, 25)))

    def test_dark_crease_on_single_panel_and_reject_hue_only_print(self):
        image = np.full((110, 122, 3), [78, 0, 0], "f")
        z = np.zeros(image.shape[:2], "f")
        ids = np.ones_like(z, "u2")
        image[:, 40:53, 2] = 42
        v = directions.visual_field(image, ids, z)
        self.assertFalse(directions.segments(v, image, ids, z))
        image[:, 63:, :] = [66, 0, 0]
        v = directions.visual_field(image, ids, z)
        strokes = directions.segments(v, image, ids, z)
        self.assertTrue(strokes)
        self.assertTrue(all(s["start"][0] == s["end"][0] for s in strokes))

    def test_native_check_rejects_motif_hole_and_wrong_owner(self):
        owners = np.ones((96, 77), np.uint16)
        row = {"part_id": 1, "start": [10, 23], "end": [60, 23]}
        self.assertTrue(folds.supported(row, owners))
        owners[23, 30] = 0
        self.assertFalse(folds.supported(row, owners))
        owners[23, 30] = 2
        self.assertFalse(folds.supported(row, owners))
        self.assertFalse(folds.supported(dict(row, start=[-1, 0]), owners))

    def test_grip_needs_contact_and_a_projected_wrist(self):
        v = np.array([[x, y] for x in range(22, 66, 2) for y in range(50, 90, 2)])
        joints = {
            "left_elbow": {"xy": [46, 50], "state": "projected"},
            "left_wrist": {"xy": [27, 50], "state": "projected"},
        }
        owners = np.ones((106, 106), "u2")

        def grip():
            return cm._hand_loads(v, [], joints, owners, {1: "cloth", 2: "arm"}, 2)[0]

        self.assertFalse(grip())
        owners[43:50, 20:30] = 2
        self.assertTrue(grip())
        joints["left_wrist"]["state"] = "occluded"
        self.assertFalse(grip())


class AttachedFoldEvidence(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source.png"
        rgba = np.full((128, 80, 4), [217, 224, 245, 255], np.uint8)
        rgba[:, 60:, :3] = [183, 191, 202]
        save(self.src, rgba)
        self.atlas = self.root / "read"

        def predict(*args):
            image, raw, maps, info = observations(*args)
            info["joints"]["right_shoulder"] = {"state": "projected", "status": "projected", "xy": [53, 8]}
            return image, raw, maps, info

        for key, value in [("models_at", lambda _: {}), ("observe_master", predict)]:
            p = patch.object(observe, key, value)
            p.start()
            self.addCleanup(p.stop)
        inspection.run(self.src, self.atlas, None, mechanics={"acceleration_g": [0.5, 0.0], "compare": True})

    def test_optional_study_uses_the_same_inventory_and_no_reinference(self):
        old = digest(self.src)
        result = inspection.verify(self.src, self.atlas)
        self.assertGreater(result["counts"]["mechanics"]["estimated_panels"], 0)
        item = read(self.atlas / "mechanics/folds.json")
        self.assertFalse(item["authorizes_edit"])
        self.assertEqual(set(item["trials"]), {"gravity", "visual", "selected", "left", "right"})
        self.assertEqual(item["panels"][0]["motion"]["effective_g"], [-0.5, 1.0])
        fresh = self.root / "still"
        with patch.object(observe, "observe_master", side_effect=AssertionError("reran a model")):
            folds.run(self.src, self.atlas, fresh, acceleration=[0.0, 0.0])
            self.assertEqual(
                read(fresh / "folds.json")["trials"]["gravity"]["suggestions"],
                read(fresh / "folds.json")["trials"]["selected"]["suggestions"],
            )
        self.assertEqual(digest(self.src), old)
        with self.assertRaises(FileExistsError):
            folds.run(self.src, self.atlas, fresh)

    def test_loads_never_change_a_single_visual_endpoint_or_its_order(self):
        primary = self.atlas / "mechanics"
        for name, value in (("auto", None), ("freefall", [0.0, 1.0]), ("left", [-0.5, 0.2])):
            dest = self.root / name
            folds.run(self.src, self.atlas, dest, acceleration=value, compare=True)
            self.assertEqual(digest(primary / "primary.json"), digest(dest / "primary.json"))
            self.assertEqual(digest(primary / "directions.png"), digest(dest / "directions.png"))
            if name == "freefall":
                self.assertEqual(read(dest / "folds.json")["trials"]["selected"]["suggestions"], [])

    def test_overwriting_visual_geometry_is_detected_even_with_updated_hash(self):
        study = self.atlas / "mechanics"
        doc = read(study / "folds.json")
        original = read(study / "primary.json")
        self.assertTrue(original["visual"])
        original["visual"][0]["start"][0] += 1
        doc["visual"] = original["visual"]
        write(study / "primary.json", original)
        doc["files"]["primary.json"] = digest(study / "primary.json")
        write(study / "folds.json", doc)
        with self.assertRaisesRegex(ValueError, "Visual geometry"):
            folds.verify(self.src, self.atlas, study)

    def test_do_not_accept_changed_source_or_swapped_frame(self):
        study = self.atlas / "mechanics"
        doc = read(study / "folds.json")
        doc["panels"][0]["motion"]["effective_g"] = [0.5, 1.0]
        write(study / "folds.json", doc)
        with self.assertRaisesRegex(ValueError, "inertia"):
            folds.verify(self.src, self.atlas, study)
        with self.assertRaisesRegex(ValueError, "evidence"):
            inspection.verify(self.src, self.atlas)
        save(self.src, np.ones((128, 80, 4), "u1"))
        with self.assertRaisesRegex(ValueError, "source"):
            folds.verify(self.src, self.atlas, study)

    def test_nonfinite_or_changed_evidence_is_never_published(self):
        result = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "finite"):
            folds.run(self.src, self.atlas, result, acceleration=[float("nan"), 0])
        self.assertFalse(result.exists())
        (self.atlas / "mechanics/field.npz").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "evidence"):
            inspection.verify(self.src, self.atlas)

    def test_read_again_carries_acceleration_but_not_the_old_field(self):
        from character_kit import recheck, repair

        spec = self.root / "target.json"
        point = inspection.points(self.src, self.atlas, [[52, 50]])
        opts = {
            "id": "sample",
            "part_ids": [point["points"][0]["part_id"]],
            "polygons": [[[48, 46], [55, 46], [55, 53], [48, 53]]],
        }
        write(
            spec,
            {
                "size": point["size"],
                "source_sha256": point["source_sha256"],
                "instruction": "spot",
                "inspection_sha256": point["inspection_sha256"],
                "regions": [opts],
            },
        )
        loc = self.root / "select"
        edit = self.root / "edit"
        req = repair.make_request(self.src, spec, loc, inspection=self.atlas)
        l, t, r, b = req["crop"]
        save(self.root / "patch.png", np.full((b - t, r - l, 4), [81, 114, 134, 255], np.uint8))
        repair.apply(self.src, loc, self.root / "patch.png", edit, native_patch=True)
        out = self.root / "accepted"
        recheck.recheck(self.src, self.atlas, loc, edit, out, None)
        old = read(self.atlas / "mechanics/folds.json")
        new = read(out / "inspection/mechanics/folds.json")
        self.assertEqual(old["settings"], new["settings"])
        self.assertNotEqual(old["source_sha256"], new["source_sha256"])
        self.assertEqual(new["source_sha256"], digest(edit / "result.png"))


class VisualPriorityTests(unittest.TestCase):
    def test_a_closer_mechanical_proposal_cannot_replace_visual_evidence(self):
        from score_folds import compare

        near = {"start": [33, 20], "end": [33, 85], "part_id": 1}
        other = {"start": [10, 56], "end": [74, 56], "part_id": 1}
        record = {
            "size": [500, 1000],
            "source_sha256": "id",
            "base": [near],
            "withheld_base": 1,
            "visual": [],
            "weak": [other],
            "trials": {"visual": {"suggestions": []}, "selected": {"suggestions": [{"visual_id": 1}]}},
        }
        original = {
            "sha256": "id",
            "size": [500, 1000],
            "grid": [500, 1000],
            "checks": {"fold": [[16, 52, 64, 52]]},
        }
        extra = {
            "sha256": "id",
            "grid": [500, 1000],
            "folds": [[16, 52, 64, 52]],
            "controls": [[12, 56, "print"]],
        }
        r = compare({"folds": [other, near]}, record, original, extra)
        self.assertEqual(
            r["with_suggestions"]["visual"]["segments"], r["with_suggestions"]["selected"]["segments"]
        )
        self.assertEqual(r["with_suggestions"]["selected"]["counts"]["added"], {"angle": 1})
        self.assertEqual(r["with_suggestions"]["selected"]["counts"]["controls"], {"triggered": 1})
        stats = r["with_suggestions"]["selected"]["items"]
        self.assertEqual(stats["controls"][0]["basis"], "weak_corroborated")
        self.assertEqual(stats["added"][0]["basis"], "visual")
        extra["sha256"] = "other"
        with self.assertRaises(ValueError):
            compare({"folds": []}, record, original, extra)


class VisualVetoTests(unittest.TestCase):
    def test_three_parallel_ribs_but_no_imaginary_pattern_from_one_crease(self):
        ids = np.full((101, 120), 2, "u2")
        x = np.arange(120, dtype="f")

        def pattern(peaks):
            profile = 80 - sum(2.5 * np.exp(-0.5 * ((x - q) / 1.5) ** 2) for q in peaks)
            return np.tile(profile, (101, 1))

        self.assertTrue(directions.repeated_ribs(pattern([47, 60, 73]), ids, np.array([60, 50]), 1.0))
        self.assertFalse(directions.repeated_ribs(pattern([60]), ids, np.array([60, 50]), 1.0))
        ids[:, 61:] = 3
        self.assertFalse(directions.repeated_ribs(pattern([47, 60, 73]), ids, np.array([60, 50]), 1.0))

    def test_hand_shadow_and_uncertain_material_have_priority_over_mechanical_support(self):
        lab = np.zeros((100, 160, 3), "f")
        ids = np.ones((100, 160), "u2")
        materials = np.full(ids.shape, 5, "u1")
        materials[56, 52] = 3
        flags = np.zeros_like(materials)
        flags[30, 75] = 32
        marks = [
            {"at": [50, 55], "visual_id": 12},
            {"at": [75, 30], "visual_id": 13},
            {"at": [100, 30], "visual_id": 14},
        ]
        self.assertEqual(
            directions.visual_vetoes(marks, materials, flags, lab, ids),
            {"12": "near_occluder", "13": "uncertain_surface"},
        )

    def test_primary_keylines_and_predicted_axes_both_block_new_marks(self):
        from character_kit import reading_paint

        with TemporaryDirectory() as d:
            folder = Path(d)
            roles = np.full((99, 144), reading_paint.BASE, "u1")
            roles[20:80, 75] = reading_paint.LINE
            save(folder / "paint.png", roles)
            locked = folds.locked_pixels(folder, [{"start": [30, 10], "end": [30, 70]}])
            self.assertTrue(locked[40, 30] and locked[40, 75])
            self.assertFalse(locked[40, 52])
