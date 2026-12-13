"""Photometrically identical tips must give different results under occlusion."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import hair_gradient as grade
import hair_surface
from colorfix import from_lab
from studio_grid import Grid, expand
from svg_repair import Patch, render


def hair_case():
    # Two visible strips in a narrow, unobstructed lock, with an accidental
    # taper of the light base against a running scarlet dye.
    size = 256
    y, x = np.indices((size, size))
    ids = np.zeros_like(x, np.uint16)
    mask = (x >= 107) & (x < 136) & (y >= 14) & (y < 230)
    ids[mask] = 1
    labels = np.uint16(np.where(mask, np.where(x < 121, 1, 2), 0))
    records = [
        {"id": i, "axis": [[u, t] for t in range(14, 230, 6)], "scan_axis": "y", "part_id": 1}
        for i, u in ((1, 114), (2, 127))
    ]
    z = np.zeros_like(x, np.float32)
    z[mask] = 0.41
    ink = np.zeros_like(z)
    lab = np.full((*x.shape, 3), [67, 44, 9], np.float32)
    white = mask & (x >= 114) & (x < 134) & (y < 142 + ((x - 114) * 1.15))
    lab[white] = [94, 4, -1]
    return ids, mask, labels, records, z, ink, lab, Grid(size, size)


def detect(data):
    ids, mask, labels, records, z, ink, lab, grid = data
    rel, blocked = hair_surface.boundaries(labels, records, z, ink, grid)
    jobs = grade.find(ids, {1: "hair"}, labels, rel, lab, ink, z, mask, mask & ~blocked, grid)
    return rel, blocked, jobs


class HairSurfaceTests(unittest.TestCase):
    def test_same_surface_interpolates_without_repainting_edges(self):
        data = hair_case()
        ids, mask, _labels, _records, z, ink, lab, _grid = data
        rel, guard, jobs = detect(data)
        self.assertEqual(rel[0]["order"], "continuous")
        self.assertFalse(guard.any())
        self.assertEqual(len(jobs), 1)
        job = jobs[0]
        l, t, r, b = job.box
        u, v, x, y = expand(job.box, ids.shape[::-1], 0.25)
        sl = np.s_[v:y, u:x]
        local = (l - u, t - v, r - u, b - v)
        active = np.zeros_like(mask)
        active[t:b, l:r] = job.mask()
        allowed = mask.copy()
        allowed[137, 117] = False
        plate = from_lab(lab)
        patch = Patch(
            plate[sl], active[sl], allowed[sl], ids[sl], ids[sl], ink[sl], ink[sl], ink[sl], z[sl], 2
        )
        svg, pigment, opacity, info = grade.paint(patch, job, (u, v), local)
        self.assertIn("linearGradient", svg)
        self.assertNotIn("<image", svg)
        np.testing.assert_array_equal(render(svg)[..., :3], pigment)
        self.assertEqual(info["flow_links"], [[1, 2]])
        self.assertFalse(opacity[~patch.allowed].any())
        self.assertFalse(opacity[~patch.target].any())
        after = patch.rgb + opacity[..., None] * (pigment - patch.rgb)
        col = 120 - u
        orig = patch.rgb[137 - v : 164 - v, col, 1]
        edited = after[137 - v : 164 - v, col, 1]
        self.assertLess(np.max(abs(np.diff(edited))), 0.30 * np.max(abs(np.diff(orig))))

    def test_front_and_back_retained_for_the_same_colours(self):
        data = hair_case()
        data[4][data[2] == 2] = 0.62
        rel, guard, jobs = detect(data)
        self.assertEqual((rel[0]["order"], rel[0]["front"], rel[0]["back"]), ("occluded", 2, 1))
        self.assertTrue(guard[145, 120])
        self.assertFalse(jobs)

    def test_continuous_ink_is_a_separator(self):
        data = hair_case()
        data[5][:, 120:122] = 1.0
        rel, _, jobs = detect(data)
        self.assertEqual(rel[0]["order"], "divider")
        self.assertFalse(jobs)

    def test_conflicting_tangents_do_not_merge(self):
        data = hair_case()
        data[3][1].update(axis=[[x, 143] for x in range(0, 246, 6)], scan_axis="x")
        rel, _, jobs = detect(data)
        self.assertEqual(rel[0]["order"], "crossing")
        self.assertFalse(jobs)

    def test_occluding_object_stops_panel(self):
        data = hair_case()
        data[0][139:146] = 2
        data[2][139:146] = 0
        self.assertFalse(detect(data)[2])

    def test_normal_glint_and_ordinary_dye_are_retained(self):
        data = hair_case()
        data[6][:] = [67.0, 44.0, 9.0]
        data[6][125:139, 121:125] = [95.0, 1.0, 0.0]
        self.assertFalse(detect(data)[2])
        t = np.clip((np.arange(256) - 48) / 140, 0, 1)
        data[6][:] = np.float32([94.0, 4.0, -1.0]) + (t[:, None, None] * np.float32([-27.0, 40.0, 10.0]))
        self.assertFalse(detect(data)[2])

    def test_protected_or_interlaced_cluster_never_supplies_dye(self):
        data = hair_case()
        data[3][0].update(interlaced=True)
        self.assertFalse(detect(data)[2])
        data = hair_case()
        data[1][:] = False
        self.assertFalse(detect(data)[2])


if __name__ == "__main__":
    unittest.main()
