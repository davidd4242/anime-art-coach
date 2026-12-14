"""Source-independent controls for directional sampling and region boundaries."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import foreign_pigment as fp
import lock_pigment as lp
import pigment_review
import stroke_context
from colorfix import from_lab
from studio_grid import Grid


def trial(kind="plain", horizontal=False, inter=False):
    h, w = 140, 90
    y = np.indices((h, w))[0]
    l = np.full((h, w, 3), [63, 48, 12], np.float32)
    l[:, :, 1] += (y - 70) * 0.047
    if kind != "plain":
        l[67:74, 40:47] += [-2, -8, 5]
    locks = np.ones((h, w), np.uint16)
    ids = locks.copy()
    roles = np.full_like(locks, 3)
    ink = np.zeros_like(y, dtype=np.float32)
    depth = ink.copy()
    flags = np.zeros_like(roles)
    div = ink > 0
    if kind == "across":
        locks[:, 46:] = 2
    if kind == "gap":
        div[73:75, :] = True
    if kind == "repeat":
        l[81:88, 40:47] += [-2, -8, 5]
    if kind == "glint":
        roles[67:74, 40:47] = 2
    if kind == "light":
        l[67:74, 40:47, 0] += 5
    if kind == "shadow":
        l[75:, :, 0] -= 20
    if kind == "ink":
        ink[63:67, :] = 0.3
    if kind == "depth":
        depth[73:] = 0.1
    if kind == "line":
        l[44:84, 40:47] = [61, 38, 17]
    if kind == "pattern":
        flags[67:74, 40:47] = 2
    if kind == "transparent":
        locks[73:] = 0
    if horizontal:
        l = l.transpose(1, 0, 2).copy()
        locks, ids, roles, ink, depth, flags, div = [
            s.T.copy() for s in (locks, ids, roles, ink, depth, flags, div)
        ]
    record = {
        "id": 1,
        "part_id": 1,
        "part": "hair",
        "scan_axis": "x" if horizontal else "y",
        "axis": ([[0, 43], [139, 43]] if horizontal else [[43, 0], [43, 139]]),
        "median_width": 45,
        "interlaced": inter,
    }
    return lp.inspect(
        from_lab(l),
        l,
        ids,
        locks,
        [record],
        [],
        div,
        roles,
        ink,
        locks > 0,
        depth,
        Grid(*locks.shape[::-1]),
        flags,
    )


class LockSamplingTests(unittest.TestCase):
    def test_clipped_dot_is_completed_without_bridging_the_line_between_dots(self):
        lab = np.full((68, 56, 3), [58, 51, 12], "f")
        for y in (24, 34, 44):
            cv2.circle(lab, (28, y), 2, (56, 42, 10), -1)
        # The last dot is partly masked by a slanted white hair streak.
        lab[42:47, 25:28] = [70, 29, 9]
        flags = stroke_context._inlays(lab, np.ones(lab.shape[:2], bool), 5, 2160)
        self.assertTrue(flags[44, 26] & stroke_context.DOT)
        self.assertTrue(flags[24, 28] & stroke_context.DOT)
        self.assertFalse(flags[29].any() or flags[39].any())

    def test_contour_can_ignore_transparent_corners_but_not_foreground_or_clipping(self):
        y, x = np.indices((21, 21))
        core = (y - 10) ** 2 + (x - 10) ** 2 <= 4**2
        halo = (y - 10) ** 2 + (x - 10) ** 2 <= 10**2
        ids = np.uint16(halo) * 3
        alpha = np.uint8(halo) * 255
        mark = SimpleNamespace(
            info={"detector": "lock_wash", "review_only": False, "opposed_samples": [9, 10, 11, 12]},
            mask=lambda: core[6:-6, 6:-6],
        )
        self.assertTrue(fp._contour_support(mark, ids, alpha, 3, 6))
        self.assertFalse(fp._contour_support(mark, ids, None, 3, 6))
        self.assertFalse(fp._contour_support(mark, ids[:, 1:], alpha[:, 1:], 3, 6))
        mark.info["interlaced"] = True
        self.assertFalse(fp._contour_support(mark, ids, alpha, 3, 6))
        mark.info["interlaced"] = False
        alpha[0, 0] = 100
        self.assertFalse(fp._contour_support(mark, ids, alpha, 3, 6))
        alpha[0, 0] = 0
        ids[0, 0] = 2
        self.assertFalse(fp._contour_support(mark, ids, alpha, 3, 6))
        ids[0, 0] = 0
        alpha[10, 15] = 199
        self.assertFalse(fp._contour_support(mark, ids, alpha, 3, 6))

    def test_failed_ring_can_be_rechecked_on_the_same_narrow_lane(self):
        z = np.full((51, 51, 3), [64, 39, 5], "f")
        surface = np.ones(z.shape[:2], bool)
        seed = np.zeros_like(surface)
        seed[21:30, 21:30] = True
        z[seed] += [-3, -10, 1]
        z[:, :20] += [0, 9, 8]
        z[:, 31:] += [0, -7, 7]
        axis = np.array([0, 1])
        self.assertIsNone(lp._fit(z, seed, surface, axis, 1800))
        result = lp._fit(z, seed, surface, axis, 1800, narrow=True)
        colour, _, fit, check, meta = result
        self.assertTrue(meta["narrow_donors"])
        self.assertFalse(meta["review_only"])
        self.assertFalse(np.any(fit & check))
        self.assertTrue(np.all(abs(np.where(fit | check)[1] - 25) <= 4))
        np.testing.assert_allclose(colour[25, 25], [64, 39, 5], atol=0.001)
        surface[30, :] = False
        self.assertIsNone(lp._fit(z, seed, surface, axis, 1800, narrow=True))

    def test_inlay_veto_only_covers_overlapping_dots_and_pigmented_strokes(self):
        lab = np.full((1420, 1500, 3), [61, 40, 6], "f")
        for y in (70, 82, 94):
            cv2.circle(lab, (113, y), 2, (59, 31, 5), -1)
        cv2.circle(lab, (113, 164), 2, (59, 31, 5), -1)
        lab[120:138, 112:115] = [59, 51, 13]
        lab[180:205, 112:115] = [82, 28, 0]
        ids = np.ones(lab.shape[:2], "u1")
        guard = np.zeros(ids.shape, bool)
        stamps = np.zeros_like(ids)
        target = np.ones((180, 5), bool)
        item = SimpleNamespace(part_id=1, mask=lambda: target)
        line = ("hair_line", (111, 50, 116, 230), item, "A1")
        n = stroke_context.protect_inlays(lab, ids, ids > 0, [line, line], stamps, guard)
        self.assertEqual(n, int(guard.sum()))
        self.assertTrue(np.all(stamps[[70, 82, 94], 113] == stroke_context.DOT))
        self.assertEqual(stamps[128, 113], stroke_context.ACCENT)
        self.assertFalse(guard[164, 113])
        self.assertFalse(guard[180:205].any())
        self.assertFalse(guard[:, :111].any() or guard[:, 116:].any())
        ids[76] = 2
        guard.fill(False)
        stroke_context.protect_inlays(lab, ids, ids > 0, [line], stamps, guard)
        self.assertFalse(guard[65:100].any())

    def test_refit_keeps_a_darker_line_and_drops_new_target_from_donors(self):
        wash = np.full((45, 45, 3), [65, 45, 7], np.float32)
        full = np.zeros(wash.shape[:2], bool)
        full[18:27, 18:27] = True
        seed = full.copy()
        seed[:, 18:20] = False
        wash[full] += [-3, 0, -10]
        wash[18:27, 19, 0] -= 4
        target, amount, fit, test, meta = lp._fit(wash, seed, np.ones_like(seed), np.array([0, 1]), 1600)
        self.assertTrue(meta["refit"])
        self.assertTrue((amount[full] > 0.9).all())
        self.assertFalse(amount[~full].any())
        self.assertFalse(((fit | test) & full).any())
        self.assertLess(target[22, 19, 0], target[22, 22, 0] - 3)
        self.assertAlmostEqual(float(target[22, 19, 2]), 7, places=1)

    def test_a_veto_covers_the_fringe_and_stops_at_the_zone(self):
        fields, zones, _ = trial("repeat")
        field = fields[0]
        x, y, r, b = field.box
        zones[y:b, x - 1] = 20
        blocked = lp.guard([field], zones)
        self.assertTrue(blocked[y:b, r].any())
        self.assertFalse(blocked[y:b, x - 1].any())
        self.assertFalse(blocked[y:b, r + 1].any())
        self.assertTrue(blocked[y:b, x:r][field.mask()].all())
        dividers = np.zeros_like(zones, bool)
        dividers[:, r : r + 3] = True
        locks = np.ones_like(zones)
        locks[:, r + 2 :] = 2
        zones[dividers] = 0
        extension = lp.guard([field], zones, locks, dividers)
        self.assertTrue(extension[y:b, r + 1].any())
        self.assertFalse(extension[:, r + 2 :].any())
        self.assertFalse(zones[dividers].any())

    def test_opposed_donors_are_disjoint_and_owned(self):
        for direction in [True, False]:
            fields, zones, proof = trial("dot", direction)
            self.assertEqual(len(fields), 1)
            mark = fields[0]
            sample = proof[0]
            self.assertFalse(mark.info["review_only"])
            self.assertEqual(mark.info["detector"], "lock_wash")
            self.assertFalse(fp.for_reference(mark.info))
            self.assertEqual(mark.info["tangent"], [1.0, 0.0] if direction else [0.0, 1.0])
            self.assertGreaterEqual(min(sample["opposed_samples"]), 4)
            self.assertFalse(set(map(tuple, sample["fit_xy"])) & set(map(tuple, sample["test_xy"])))
            for group in (sample["fit_xy"], sample["test_xy"]):
                x, y = np.asarray(group).T
                self.assertTrue(np.all(zones[y, x] == mark.info["dye_zone"]))
            status = pigment_review.decide(
                mark.action, mark.info, {"glint_fraction": 0, "edge_fraction": 0}, np.zeros(3)
            )
            self.assertEqual(status[0], "repair")

    def test_reflection_ink_depth_and_shadows_block_write(self):
        for kind in ("plain", "gap", "glint", "ink", "depth", "shadow", "line", "pattern", "transparent"):
            with self.subTest(kind=kind):
                fields, _, _ = trial(kind)
                self.assertFalse(fields)

    def test_another_track_never_supplies_a_sample(self):
        fields, _, proof = trial("across")
        for sample in proof:
            for x, _ in sample["fit_xy"] + sample["test_xy"]:
                self.assertLess(x, 46)
        for f in fields:
            self.assertLessEqual(f.box[2], 46)

    def test_interlaced_lock_is_measurable_but_not_writable(self):
        fields, zones, _ = trial("dot", inter=True)
        self.assertEqual(len(fields), 1)
        record = fields[0]
        self.assertTrue(record.info["review_only"])
        report = []
        out = fp.assign(
            fields,
            np.ones_like(zones),
            {1: "hair"},
            zones > 0,
            np.zeros_like(zones),
            report=report,
            separators=zones > 0,
        )
        self.assertEqual(len(out), 0)
        self.assertEqual(report[0]["reason"], "protected_boundary")
        self.assertEqual(report[0]["detector"], "lock_wash")
        self.assertFalse(fp.analysis_fields(fields))

    def test_recurring_and_light_tints(self):
        for kind, decision in [("light", "review"), ("repeat", "keep")]:
            fields, _, _ = trial(kind)
            self.assertTrue(fields)
            for f in fields:
                self.assertTrue(f.info["review_only"])
                self.assertEqual(pigment_review.decide(f.action, f.info, {}, np.zeros(3))[0], decision)

    def test_occluded_bank_in_same_connected_component_is_not_visible(self):
        visible = np.ones((26, 36), bool)
        visible[5:19, 16] = False
        island = np.zeros_like(visible)
        island[12:15, 5:8] = True
        probes = np.zeros_like(visible)
        probes[13, 26] = True
        probes[13, 1] = True
        donors = lp._visible_donors(visible, island, probes)
        self.assertTrue(donors[13, 1])
        self.assertFalse(donors[13, 26])

    def test_touching_pixels_split_on_actual_value_or_depth_discontinuity(self):
        shape = (23, 40)
        mask = np.ones(shape, bool)
        depth = np.zeros(shape, np.float32)
        lab = np.zeros((*shape, 3), np.float32)
        lab[:, 13:, 0] = 18
        depth[:, 26:] = 0.12
        blocks, count = lp._zones(mask, lab, depth)
        self.assertEqual(count, 3)
        self.assertEqual(len(set(blocks[8, [4, 20, 35]])), 3)
        self.assertFalse(blocks[:, [12, 13, 25, 26]].any())


if __name__ == "__main__":
    unittest.main()
