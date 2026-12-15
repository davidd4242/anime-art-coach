"""Recognition tests with artificial colour and geometry, no model downloads."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from benchmark_inspection import agreement
from character_kit import inspection, reading_folds
from character_kit import reading_paint as paint
from character_kit import reading_structure as structure
from character_kit import visible_parts as parts
from character_kit.observe import digest, read
from score_inspection import (
    _match_joints,
    _segment_query,
    _validate,
    _which_order,
    evaluate,
)


class VisibleOwnershipTests(unittest.TestCase):
    def test_separate_islands_and_minuscule_unassigned_pieces(self):
        m = np.zeros((44, 60), "u1")
        m[2:24, 4:20] = m[12:33, 21:51] = m[41, 8] = parts.HAIR
        labels, names = parts.number_regions(m, np.zeros_like(m), m)
        self.assertEqual(list(names.values()), ["hair", "hair"])
        self.assertNotEqual(labels[4, 6], labels[14, 22])
        self.assertEqual(labels[41, 8], 0)

    def test_detached_partner_and_narrow_tress(self):
        m = np.zeros((240, 230), "u1")
        m[30:216, 80:170] = parts.CLOTH
        m[30:85, 84:165] = parts.HAIR
        m[31:65, 4:45] = parts.HAIR
        m[78:210, 181:188] = parts.HAIR
        z = np.ones_like(m, dtype="f")
        info = {"face": {"eye_mid": [120, 55]}}
        parts._satellites(m, m > 0, info, z, 44, 185, np.zeros((*m.shape, 3), "f"), np.zeros_like(m), [])
        self.assertEqual(m[48, 12], parts.EXTRA)
        self.assertEqual(m[95, 184], parts.HAIR)
        self.assertEqual(m[56, 94], parts.HAIR)

    def test_visible_occlusion_needs_connected_banks_and_an_object_in_front(self):
        m = np.full((120, 96), parts.HAIR, "u1")
        m[40:59, :] = parts.ARM
        head = np.indices(m.shape)[0] < 40
        z = np.where(m == parts.ARM, 0.8, 0.2)
        lab = np.zeros((*m.shape, 3), "f")

        def bridge():
            return parts._continues_behind(m, head, z, lab, 20, 59, np.ones((50, 50), bool), 45)

        evidence = bridge()
        self.assertEqual(evidence["state"], "possible_continuation")
        self.assertGreaterEqual(evidence["supported"], 10)
        self.assertGreater(evidence["banks"][0][1], evidence["banks"][1][1])
        z[40:59] = 0.1
        self.assertIsNone(bridge())
        z[40:59] = 0.8
        lab[:40, :, 2] = 55
        self.assertIsNone(bridge())
        lab[:] = 0
        m[50] = 0
        self.assertIsNone(bridge())

    def test_coloured_inset_on_boot_but_not_a_long_seam(self):
        lab = np.zeros((110, 100, 3), "f")
        lab[:, :, 0] = 88
        cv2.circle(lab, (30, 44), 6, (60, 52, 11), -1)
        lab[10:80, 79:82, :] = [40, 50, 14]
        ids = np.full(lab.shape[:2], parts.SHOE, "u1")
        parts._ornaments(lab, ids, 80)
        self.assertEqual(ids[44, 30], parts.TRIM)
        self.assertEqual(ids[34, 80], parts.SHOE)

    def test_preserve_a_band_matching_the_surrounding_fabric(self):
        lab = np.full((100, 90, 3), [72.0, 10.0, 9.0], "f")
        family = np.full(lab.shape[:2], parts.CLOTH, "u1")
        family[31:38, 4:83] = parts.TRIM
        family[50:96, 4:83] = parts.TRIM
        parts._fabric(lab, family, {"joints": {"left_shoulder": {"xy": [2, 5], "status": "projected"}}}, 60)
        self.assertEqual(family[34, 14], parts.TRIM)
        self.assertEqual(family[66, 14], parts.CLOTH)

    def test_non_divisible_grid_and_native_alpha(self):
        coords = inspection.Coordinates((65, 95), (27, 32))
        src = np.arange(27 * 32).reshape((27, 32))
        big = coords.expand(src)
        for y, x in [(0, 0), (7, 12), (26, 31)]:
            u, v = coords.point([x, y])
            self.assertEqual(src[y, x], big[v, u])
        self.assertIsNone(coords.address([-1, 12]))
        with self.assertRaises(ValueError):
            coords.expand(src.T)
        a = np.full((95, 65), 65535, np.uint16)
        a[10, 11] = 0
        a[10, 12] = 31
        small = {k: np.ones((27, 32), np.uint8) for k in inspection.PLANES}
        out = inspection._native_planes(coords, small, a, "alpha")
        self.assertFalse(any(field[10, 11] for field in out.values()))
        self.assertTrue(out["review"][10, 12] & 16)

    def test_native_contact_witness_stays_in_same_analysis_cell(self):
        coords = inspection.Coordinates((60, 90), (30, 20))
        owner = np.ones((90, 60), np.uint16)
        owner[:, 30:] = 2
        rows = [{"parts": [1, 2], "banks": [[28, 25], [31, 25]]}]
        owner[25, 28] = 0
        points = inspection._supported_contacts(rows, owner, coords)[0]["banks"]
        x, y = points[0]
        self.assertEqual((owner[y, x], coords.x[x], coords.y[y]), (1, 9, 8))
        owner[24:27, 27:30] = 0
        self.assertEqual(inspection._supported_contacts(rows, owner, coords), [])


class StructureTests(unittest.TestCase):
    def test_two_depth_banks_and_unknown_order(self):
        ids = np.ones((100, 88), "u2")
        ids[:, 44:] = 2
        family = np.where(ids == 1, parts.HAIR, parts.CLOTH)
        depth = np.where(ids == 1, 0.2, 0.8)
        rows, review = structure.contacts(ids, family, depth, 45)
        self.assertTrue(rows)
        self.assertTrue(all(q["front"] == 2 for q in rows))
        self.assertFalse(np.any(review))
        rows, review = structure.contacts(ids, family, depth * 0, 45)
        self.assertTrue(all(q["front"] is None for q in rows))
        self.assertTrue(np.any(review))
        ids[:, 44:47] = 0
        rows, _ = structure.contacts(ids, family, depth, 45)
        self.assertEqual(rows, [])

    def test_orders_can_differ_on_opposite_ends(self):
        ids = np.ones((154, 128), "u2")
        ids[:, 64:] = 2
        family = np.where(ids == 1, parts.HAIR, parts.CLOTH)
        depth = np.where(ids == 1, 0.2, 0.8)
        depth[80:] = 1 - depth[80:]
        rows, _ = structure.contacts(ids, family, depth, 45)
        self.assertIn(1, {q["front"] for q in rows})
        self.assertIn(2, {q["front"] for q in rows})

    def test_two_scales_of_t_junction_ignore_background(self):
        h = w = 120
        y, x = np.indices((h, w))
        labels = np.where(x < 60, parts.ARM, np.where(y < 60, parts.HAIR, parts.CLOTH))
        args = (np.array([59, 59]), np.array([58, 59]), parts.ARM, parts.HAIR, 8)
        a, b = structure._junctions(labels, *args)
        self.assertGreater(a, b)
        labels[labels == parts.CLOTH] = 0
        self.assertEqual(structure._junctions(labels, *args), (0, 0))

    def test_hair_spline_stays_inside_cross_sections_in_both_orientations(self):
        for scan in ["x", "y"]:
            locks = np.zeros((90, 90), "u2")
            locks[:, 30:50] = 1
            locks[24:46, 40:50] = 2
            raw = [[37 if i % 2 else 32, i] for i in range(6, 79, 3)]
            if scan == "x":
                locks = locks.T
                raw = [p[::-1] for p in raw]
            row = {"id": 1, "axis": raw, "scan_axis": scan, "width_profile": [14] * len(raw)}
            structure.smooth_axes([row], locks, 50)
            self.assertEqual(row["observed_axis"], raw)
            self.assertLess(row["spans"], len(raw))
            for x, y in row["axis"]:
                self.assertEqual(locks[round(y), round(x)], 1)

            def bend(path):
                return np.abs(np.diff(path, 2, axis=0)).sum()

            self.assertLess(bend(row["axis"]), bend(raw))

    def test_repeated_prints_are_not_tension_edges(self):
        raw = np.full((106, 98, 4), 255, np.uint8)
        family = np.full(raw.shape[:2], parts.CLOTH, "u1")
        cv2.circle(raw, (28, 38), 6, (95, 80, 203, 255), -1)
        self.assertFalse(structure.motifs(raw, family, 80)[1])
        cv2.circle(raw, (62, 38), 6, (95, 80, 203, 255), -1)
        marks, rows = structure.motifs(raw, family, 80)
        self.assertEqual(len(rows), 2)
        edge = {"start": [24, 38], "end": [35, 38], "part_id": 1}
        retained, rejected = structure.screen_folds([edge], raw, np.ones_like(family), marks, 80)
        self.assertEqual(retained, [])
        self.assertEqual(rejected[0]["reason"], "repeated_motif")

    def test_pleat_requires_the_same_cloth_both_sides(self):
        raw = np.full((100, 88, 4), 255, np.uint8)
        raw[12:82, 31:36, :3] = 210
        ids = np.ones(raw.shape[:2], np.uint16)
        marks = np.zeros_like(ids)

        def detect():
            return reading_folds.pleats(raw, ids, {1: "dress", 2: "dress"}, marks, 60)

        self.assertEqual(detect()[0]["state"], "valley_only")
        marks[12:82, 31:36] = 1
        self.assertEqual(detect(), [])
        marks[:] = 0
        # The two banks must actually lie on opposite sides of the ownership seam.
        ids[:, 36:] = 2
        self.assertEqual(detect(), [])


class PigmentTests(unittest.TestCase):
    def test_highlight_needs_one_continuous_owner(self):
        light = np.full((33, 38), 50.0, "f")
        light[:, 19] = 96
        ids = np.ones_like(light, "u2")
        _, peak = paint.opposed(light, ids, ids > 0, 6)
        self.assertGreater(peak[13, 19], 30)
        ids[:, 20] = 2
        _, peak = paint.opposed(light, ids, ids > 0, 6)
        self.assertEqual(peak[13, 19], 0)

    def test_broad_white_flat_and_narrow_reflection(self):
        image = np.full((88, 90, 4), [197, 64, 103, 255], np.uint8)
        image[8:71, 7:33, :3] = 250
        image[7:79, 47, :3] = 253
        image[20:70, 72, :3] = 30
        mask = np.ones(image.shape[:2], "u1")
        roles, _ = paint.paint_roles(
            image,
            mask,
            mask,
            {"body_xywh": [0, 0, 88, 90], "face": {"face_width": 140}},
            np.zeros_like(mask, bool),
        )
        self.assertNotEqual(roles[32, 21], paint.HIGHLIGHT)
        self.assertEqual(roles[32, 47], paint.HIGHLIGHT)
        self.assertEqual(roles[32, 72], paint.LINE)

    def test_warm_skin_shadow_and_missing_owner(self):
        image = np.full((70, 90, 4), [253, 240, 236, 255], np.uint8)
        image[:28, :, :3] = [216, 160, 175]
        ids = np.ones(image.shape[:2], "u2")
        ids[:, 67:] = 0
        roles, _ = paint.paint_roles(
            image, np.full_like(ids, parts.LEG), ids, {"body_xywh": [0, 0, 88, 90]}, np.zeros_like(ids, bool)
        )
        self.assertEqual(roles[11, 32], paint.SHADOW)
        self.assertEqual(roles[60, 32], paint.BASE)
        self.assertEqual(roles[60, 78], paint.UNCERTAIN)

    def test_wink_supplies_no_pupil_or_catchlight(self):
        raw = np.full((70, 90, 4), [230, 230, 230, 255], np.uint8)
        _, names, glints = paint.eyes(
            raw, {"face": {"eyes": [{"box": [4, 5, 30, 24], "closed_or_narrow": True}]}}
        )
        self.assertEqual(names, ["unassigned"])
        self.assertFalse(glints.any())


class EvaluationTests(unittest.TestCase):
    def test_samples_are_bound_to_only_the_approved_examples(self):
        root = Path(__file__).resolve().parents[1]
        samples = sorted((root / "tests/inspection_samples").glob("*.json"))
        self.assertEqual(
            [p.name for p in samples],
            [f"{k}-{kind}.json" for k in ("momo", "starfish") for kind in ("axes", "checks")],
        )
        for p in samples:
            item = read(p)
            if "checks" in item:
                _validate(item["grid"], item["checks"])
            else:
                for a, b, c, d in item["folds"]:
                    self.assertTrue(0 <= min(a, c) <= max(a, c) < item["grid"][0])
                    self.assertTrue(0 <= min(b, d) <= max(b, d) < item["grid"][1])
            self.assertEqual(digest(root / "examples" / (p.stem.split("-")[0] + ".png")), item["sha256"])

    def test_refuse_invalid_probes_and_cross_image_scores(self):
        for key, point in [
            ("hair", [[-1, 2]]),
            ("order", [["hair", "arm", 3, 3, 10, 2]]),
            ("paint", {"line": [[2, 24]]}),
        ]:
            with self.assertRaises(ValueError):
                _validate([10, 24], {key: point})
        with self.assertRaises(ValueError):
            evaluate({"source_sha256": "first"}, {}, {}, {}, {"sha256": "second"})

    def test_one_detected_eye_cannot_match_two_labels(self):
        r = _match_joints([[4, 6], [5, 6]], [[4, 6]], np.ones(2), 3)
        self.assertEqual(r, [(0, 0.0), None])

    def test_nearest_segment_is_chosen_before_angle(self):
        lines = [[[1, 5], [9, 5]], [[4, 1], [4, 9]]]
        self.assertEqual(_segment_query([5, 1, 5, 9], lines, 2)["state"], "angle")
        self.assertEqual(_segment_query([22, 3, 22, 8], lines, 4)["state"], "absent")
        self.assertEqual(_segment_query([9, 5, 1, 5], lines, 2)["state"], "hit")

    def test_wrong_order_counts_as_reversed(self):
        m = np.ones((48, 48), "u1")
        m[:, 24:] = parts.ARM
        group = [{"parts": [1, 3], "front": 3, "banks": [[23, 12], [24, 12]], "state": "hypothesis"}]
        expect = ["hair", "arm", 20, 12, 26, 12]
        self.assertEqual(_which_order(m, m, group, expect, np.ones(2), 48), "reversed")
        group[0]["front"] = None
        self.assertEqual(_which_order(m, m, group, expect, np.ones(2), 48), "unknown")

    def test_agreement_is_not_accuracy(self):
        row = {"group": "material", "probe": [0, 0], "expected": "face", "prediction": "hair", "hit": False}
        a = agreement({"items": [row]}, {"items": [row]})["material"]
        self.assertEqual((a["n"], a["same_label"], a["both_correct"]), (1, 1, 0))
        with self.assertRaises(ValueError):
            agreement({"items": [row]}, {"items": [dict(row, probe=[2, 1])]})


class SizeTests(unittest.TestCase):
    def test_enlarging_transparency_does_not_import_hidden_neon(self):
        src = np.full((300, 165, 4), [7, 255, 4, 0], np.uint8)
        src[30:215, 20:100] = [121, 24, 65, 255]
        a = inspection._enlarge_for_materials(src)
        src[src[:, :, 3] == 0, :3] = 0
        b = inspection._enlarge_for_materials(src)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (1200, 660, 4))

    def test_size_disagreements_are_flagged_and_do_not_expand_the_silhouette(self):
        first = np.uint8([[1, 0, 3, 4, 5]])
        aux = np.uint8([[6, 1, 0, parts.UNKNOWN, 5]])
        review = np.zeros_like(first)
        out = inspection._apply_scale_check(first, review, (aux, np.zeros_like(first)))
        np.testing.assert_array_equal(first, [[6, 0, 3, 4, 5]])
        np.testing.assert_array_equal(review, [[4, 0, 4, 4, 0]])
        self.assertEqual(out, {"disagreed_pixels": 3, "reassigned_pixels": 1})


class SmallEyeTests(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((54, 70, 4), [247, 229, 221, 255], np.uint8)
        self.raw[17:19, :, :3] = 53
        self.raw[20:25, 42:47, :3] = 80
        closed = np.array([[12, 18], [18, 17], [24, 18], [12, 18], [18, 17], [24, 18]])
        opened = closed + [26, 0]
        opened[3:, 1] += 6
        points = np.ones((28, 3))
        points[11:17, :2] = closed
        points[17:23, :2] = opened
        self.face = {"face_count": 1, "points": points.tolist(), "eyes": []}
        self.large = {"face_count": 1, "points": points.tolist(), "eyes": []}
        for index, group in enumerate([closed, opened]):
            x = 8 + 26 * index
            self.large["eyes"].append(
                {
                    "closed_or_narrow": index == 0,
                    "box": [x * 2, 26, (x + 20) * 2, 54],
                    "lid_ratio": 0 if index == 0 else 0.5,
                    "landmark_peak": 0.9,
                    "landmarks": ((group + 0.5) * 2 - 0.5).tolist(),
                    "study": {} if not index else {"iris": [20, 16, 8, 6], "pupil": [2, 2]},
                }
            )

    def candidates(self):
        return paint.small_lids(self.raw, self.face, self.large, [140, 108])

    def test_small_lids_keep_scale_evidence_separate_from_native_detail(self):
        eyes = self.candidates()
        self.assertEqual([e["closed_or_narrow"] for e in eyes], [True, False])
        self.assertTrue(all(e["review"] for e in eyes))
        self.assertNotIn("iris", eyes[0])
        self.assertEqual(eyes[1]["iris_evidence"], "enlarged_candidate_only")
        self.assertNotIn("pupil_candidate", eyes[1])
        self.assertEqual(eyes[1]["tones"], {})

    def test_disagreeing_lids_multiple_subjects_and_missing_signal_abstain(self):
        self.large["eyes"][0]["closed_or_narrow"] = False
        self.assertEqual(self.candidates(), [])
        self.large["eyes"][0]["closed_or_narrow"] = True
        self.face["face_count"] = 2
        self.assertEqual(self.candidates(), [])
        self.face["face_count"] = 1
        self.raw[:, :, :3] = 178
        self.assertEqual(self.candidates(), [])

    def test_no_pigment_misassigned_to_opposite_eye_when_one_window_is_missing(self):
        image, names, glints = paint.eyes(self.raw, {"face": {"eyes": [self.large["eyes"][1]]}})
        self.assertFalse(image.any() or glints.any())
        self.assertEqual(names, ["unassigned"])
