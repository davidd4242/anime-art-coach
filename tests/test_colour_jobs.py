"""Native-grid checks for the offline colour commands. No reference art required."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import colour_defects as detect
from character_kit import (
    colour_haze,
    colour_seam,
    colourspace,
    paint_intent,
    pigment_evidence,
    pigment_margin,
    pigment_model,
)
from character_kit import colour_jobs as jobs
from character_kit import colour_patch as repair
from character_kit.pigment_scan import Frame
from svg_repair import render


def scene():
    y, x = np.indices((98, 116))
    im = np.zeros((*y.shape, 4), np.uint8)
    im[:] = (205, 152, 126, 255)
    im[..., 0] += np.uint8(x // 9)
    im[..., 1] += np.uint8(y // 9)
    m = (x - 61) ** 2 + (y - 48) ** 2 < 9**2
    damaged = im.copy()
    damaged[m, 1] -= 18
    damaged[m, 2] += 9
    return im, damaged, m


def lab_scene(h, w):
    a = np.zeros((h, w, 3), np.float32)
    a[:] = (68, 7, 8)
    return a


def rgba(lab):
    data = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(data, cv2.COLOR_RGB2RGBA)


class Repair(unittest.TestCase):
    def test_edit_does_not_leak_and_round_trips_through_svg(self):
        reference, damaged, mask = scene()
        before = damaged.copy()
        locked = np.zeros_like(mask)
        locked[44:51, 59:64] = True
        output, report, svg = repair.restore(damaged, mask, "spot", protected=locked)
        self.assertTrue(np.array_equal(before, damaged))
        changed = (damaged != output).any(axis=2)
        self.assertFalse(np.any(changed & (~mask | locked)))
        self.assertGreater(report["changed"], 0.7 * mask.sum())
        self.assertTrue(np.array_equal(output[..., 3], damaged[..., 3]))
        self.assertLess(np.abs(reference[changed, :3].astype(float) - output[changed, :3]).mean(), 2)
        x, y, r, b = report["box"]
        self.assertGreaterEqual(min(53 - x, 40 - y, r - 70, b - 57), 5)
        rendered = np.rint(render(svg) * 255).astype("u1")
        self.assertTrue(np.array_equal(rendered[..., 3] > 0, changed[y:b, x:r]))
        np.testing.assert_array_equal(rendered[rendered[..., 3] > 0, :3], output[changed, :3])

    def test_original_alpha_is_an_immutable_boundary(self):
        _, im, m = scene()
        im[44:49, :, 3] = 40
        changed, _, _ = repair.restore(im, m, "spot")
        self.assertTrue(np.array_equal(changed[44:49], im[44:49]))
        self.assertTrue(np.array_equal(im[..., 3], changed[..., 3]))
        im[..., 3] = 0
        with self.assertRaises(ValueError):
            repair.restore(im, m, "spot")

    def test_linked_core_is_a_second_lock(self):
        _, im, m = scene()
        inner = m.copy()
        inner[:49] = False
        out, _, _ = repair.restore(im, m, "spot", linked=True, core=inner)
        self.assertFalse(np.any((out != im).any(2) & ~inner))
        for bad in [None, ~m, m[:20], m.astype("u1")]:
            with self.assertRaises(ValueError):
                repair.restore(im, m, "spot", linked=True, core=bad)

    def test_do_not_lift_a_complete_cast_shadow(self):
        _, im, m = scene()
        im[m, :3] = [75, 57, 52]
        after, info, svg = repair.restore(im, m, "shadow")
        np.testing.assert_array_equal(im, after)
        self.assertIsNone(svg)
        self.assertEqual(info["status"], "abstained")

    def test_contained_coloured_stroke_survives(self):
        _, im, m = scene()
        im[48, 55:67, :3] = [100, 67, 65]
        after, _, _ = repair.restore(im, m, "spot")
        np.testing.assert_array_equal(after[48, 55:67], im[48, 55:67])

    def test_bleed_unlocks_only_enclosed_ink_matching_the_stain(self):
        lab = lab_scene(66, 80)
        lab[...] = (44, 40, -2)
        lab[:, 54:] = (21, 28, -2)
        m = np.zeros(lab.shape[:2], bool)
        m[20:46, 45:50] = True
        lab[m] = (37, 36, -2)
        lab[22:44, 46:49] = (30, 33, -2)
        f = Frame.read(rgba(lab))
        # A complete dark core on one continuous colour vector.
        f.pen = 1.8
        f.ink[:] = False
        f.ink[22:44, 46:49] = True
        self.assertEqual(int(repair._barrier(f, m).sum()), 66)
        self.assertFalse(repair._barrier(f, m, spill=True).any())
        # A true stroke continuing beyond the selection remains locked.
        f.ink[14:24, 47] = True
        self.assertTrue(repair._barrier(f, m, spill=True)[33, 47])
        # Enclosed ink of an unrelated hue is protected too.
        f.ink[14:22, 47] = False
        f.lab[22:44, 46:49, 1:] = [5, 21]
        self.assertTrue(repair._barrier(f, m, spill=True)[33, 47])

    def test_dilated_tip_never_grants_write_permission(self):
        lab = lab_scene(110, 120)
        mask = np.zeros(lab.shape[:2], bool)
        mask[40:60, 60:70] = True
        lab[40:62, 60:70] = [50, -6, 3]
        im = rgba(lab)
        frame = Frame.read(im)
        frame.ink[:] = False
        frame.ink[54:62, 65] = True
        expanded = pigment_margin.include_tips(frame, mask)
        self.assertTrue(expanded[61, 65])
        result, _, _ = repair.restore(im, expanded, "bleed", linked=True, core=mask)
        np.testing.assert_array_equal(result[~mask], im[~mask])
        frame.ink[62:73, 65] = True
        self.assertFalse(pigment_margin.include_tips(frame, mask)[61, 65])

    def test_invalid_and_incomplete_witnesses(self):
        _, im, m = scene()
        for d, r in [
            ((35, 46), None),
            ((35, 46), (35, 46)),
            ((36, 40), (61, 48)),
            ((5, 48), (75, 48)),
            ((40.5, 48), (77, 48)),
        ]:
            with self.assertRaises(ValueError):
                repair.restore(im, m, "bleed", donor_xy=d, receiver_xy=r)

    def test_readonly_donor_is_available_but_unchanged(self):
        lab = lab_scene(80, 100)
        lab[:, 50:] = [57, -24, 1]
        mask = np.zeros(lab.shape[:2], bool)
        mask[24:35, 41:48] = True
        lab[mask] = [63, -7, 4]
        lock = np.zeros_like(mask)
        lock[:, 50:] = True
        im = rgba(lab)
        out, _, _ = repair.restore(im, mask, "bleed", donor_xy=[58, 30], receiver_xy=[35, 30], protected=lock)
        self.assertFalse(np.array_equal(im, out))
        np.testing.assert_array_equal(out[~mask], im[~mask])


class Detection(unittest.TestCase):
    def test_symmetric_measurement_clamps_the_near_edge(self):
        a = np.zeros((6, 8), "f")
        a[:, 0] = 1
        a[:, -1] = 13
        first, second = list(pigment_margin._neighbours(a))[1]
        self.assertTrue(np.all(first[:, 0] == 1) and np.all(second[:, -1] == 13))
        self.assertTrue(np.all(first[:, 1] == 1))

    def test_old_and_malformed_margin_tables_rejected(self):
        with (
            patch.object(Path, "read_text", return_value='{"version":1,"n":80}'),
            self.assertRaises(ValueError),
        ):
            pigment_model._read("margin")
        with self.assertRaises(ValueError):
            pigment_model.inside([1, 2, 3])

    def test_isolated_dark_detail_without_continuity_is_not_a_spill(self):
        x = np.zeros(106, dtype="f")
        x[pigment_evidence.HOST_SECTORS] = 8
        x[pigment_evidence.LIGHT_SHIFT] = -16
        item = {
            "kind": "bleed",
            "evidence": {"direction": {"reason": "no_continuity"}, "context": {"reason": "isolated_spot"}},
        }
        self.assertTrue(detect._is_fold(None, {"values": x}, item))
        item["evidence"]["direction"]["reason"] = "bleed"
        self.assertFalse(detect._is_fold(None, {"values": x}, item))

    def test_distant_lit_plane_needs_review_before_writing(self):
        _, im, m = scene()
        f = Frame.read(im)
        row = {
            "box": [53, 40, 70, 57],
            "mask": m[40:57, 53:70],
            "values": np.zeros(106, "f"),
            "source": "plateau",
            "confidence": 0.999,
            "probabilities": {"spot": 0.08, "bleed": 0.01, "shadow": 0.91},
        }
        evidence = {"conflict": False, "shade": {"shadow": True, "score": 0.88, "light_xy": [1, 1]}}

        def good_area(frame, mask, *, close_bank):
            return mask, mask.copy(), 1.0

        with (
            patch.object(detect, "_local_claim", return_value=("shadow", evidence)),
            patch.object(pigment_margin, "region", side_effect=good_area),
        ):
            r = detect._resolve(f, row)
        self.assertTrue(r["review_only"])
        self.assertTrue(r["evidence"]["conflict"])

    def test_hidden_colours_do_not_change_predictions(self):
        _, im, _ = scene()
        im[:, :50, 3] = 0
        v = im.copy()
        v[:, :50, :3] = [0, 255, 255]
        a, b = Frame.read(im), Frame.read(v)
        for k in ("ink", "lab", "edge"):
            np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
        self.assertEqual([q["box"] for q in detect.find(im)], [q["box"] for q in detect.find(v)])

    def test_glint_moves_towards_a_neutral_highlight(self):
        descriptor = np.zeros(106, dtype=np.float32)
        descriptor[[5, 10, 11, 12]] = (3.0, 92, 15, 7)
        self.assertTrue(detect._glint(descriptor))
        descriptor[[5, 10, 11, 12]] = (8.8, 92, 31, 19)
        self.assertTrue(detect._glint(descriptor))
        descriptor[[5, 10, 11, 12]] = (3, 92, 15, 21)
        self.assertFalse(detect._glint(descriptor))
        descriptor[[5, 10, 11, 12]] = (-5, 70, 9, 4)
        self.assertFalse(detect._glint(descriptor))

    def test_soft_haze_preserves_a_real_shadow_boundary(self):
        y, x = np.indices((176, 176))
        surface = lab_scene(176, 176)
        surface[:] = [55, 17, 47]
        surface[x >= 97] = [77, 17, 60]
        haze = np.exp(-((x - 80) ** 2 / 312 + (y - 88) ** 2 / 210)).astype("f")
        m = (haze > 0.045) & (x < 97)
        stained = surface.copy()
        stained[m, 2] -= haze[m] * 34
        stained[m, 0] -= haze[m] * 6.9
        im = rgba(stained)
        out, detail, _ = repair.restore(im, m, "shadow")
        self.assertEqual(detail["method"], "diffuse_cast")
        self.assertGreater(detail["changed"], m.sum() * 0.65)
        np.testing.assert_array_equal(im[~m], out[~m])
        self.assertLess(np.median(np.abs(Frame.read(out).lab[m, 2] - 47)), 1.8)

    def test_no_colour_information_in_fully_transparent_picture(self):
        rng = np.random.default_rng(77)
        a = rng.integers(0, 256, size=(144, 238, 4), dtype="u1")
        a[..., 3] = 0
        self.assertEqual(detect.find(a), [])

    def test_gradient_preserved_and_model_loaded_without_pickle(self):
        clean, im, m = scene()
        self.assertEqual(detect.find(clean), [])
        f = Frame.read(im)
        values, _, _ = pigment_evidence.describe(f, m)
        records = [{"values": values}]
        pigment_model.rank(records)
        self.assertTrue(np.isfinite(records[0]["confidence"]))
        self.assertEqual(set(records[0]["probabilities"]), {"spot", "bleed", "shadow"})
        region, core, p = pigment_margin.region(f, m)
        self.assertTrue(0 <= p <= 1)
        self.assertFalse(np.any(core & ~region))
        self.assertTrue(region.any())
        with self.assertRaises(ValueError):
            pigment_model.rank([{"values": np.array([1, np.nan])}])

    def test_intent_veto_and_contradictory_heads(self):
        clean, im, m = scene()
        for raw, scores in [(clean, [0.98, 0.01, 0.01]), (im, [0.99, 0.99, 0.01])]:
            f = Frame.read(raw)
            _, ev = detect._local_claim(
                f,
                m,
                {"probabilities": dict(zip(pigment_model.NAMES, scores, strict=True))},
            )
            self.assertTrue(ev["conflict"])
        f = Frame.read(im)
        with patch.object(
            paint_intent,
            "assess",
            return_value={"protect": False, "reason": "insufficient_context"},
        ):
            _, ev = detect._local_claim(
                f, m, {"probabilities": {"spot": 0.99, "bleed": 0.01, "shadow": 0.02}}
            )
            self.assertTrue(ev["conflict"])

    def test_no_spill_when_both_witness_points_in_selection(self):
        _, _, m = scene()
        item = {"donor_xy": [57, 46], "receiver_xy": [66, 49]}
        ev = {"direction": {"bleed": False}}
        self.assertEqual(detect._witnesses(item, ev, m, [0, 0, 116, 98]), (None, None))

    def test_haze_rejection_of_highlight_and_sharp_crease(self):
        y, x = np.indices((176, 176))
        lab = lab_scene(176, 176)
        lab[:] = [53, 17, 43]
        lab[x >= 110] = [78, 18, 59]
        haze = np.exp(-((x - 83) ** 2 / 315 + (y - 80) ** 2 / 195)).astype("f")
        lab[..., 2] -= haze * 38
        lab[..., 0] += haze * 17
        self.assertEqual(list(colour_haze.detect(Frame.read(rgba(lab)))), [])
        lab[..., 0] -= haze * 24
        frame = Frame.read(rgba(lab))
        m = haze > 0.07
        after = colour_haze.restore(frame, m)
        self.assertIsNotNone(after)
        self.assertGreater(after[80, 83, 2], 35)
        np.testing.assert_array_equal(after[~m], frame.lab[~m])

    def test_seam_does_not_sample_through_closed_ink(self):
        lab = lab_scene(88, 130)
        lab[:] = [48, 6, 8]
        lab[:, 91:] = [65, -23, -13]
        m = np.zeros(lab.shape[:2], bool)
        m[15:72, 68:80] = True
        lab[m] = [65, -23, -13]
        ring = cv2.dilate(m.astype("u1"), np.ones((3, 3), "u1")) > 0
        lab[ring & ~m] = [5, 1, -1]
        f = Frame.read(rgba(lab))
        out = colour_seam.restore(f, m, (101, 49), (45, 49))
        np.testing.assert_array_equal(out[m], f.lab[m])

    def test_light_donor_dark_receiver_and_transpose(self):
        lab = lab_scene(110, 130)
        lab[:] = [39, 10, -18]
        lab[:, 82:] = [89, -12, 28]
        lab[:, 80:82] = [8, 0, 0]
        mask = np.zeros(lab.shape[:2], bool)
        mask[22:83, 71:80] = True
        lab[mask] = [89, -12, 28]
        f = Frame.read(rgba(lab))
        a = colour_seam.restore(f, mask, (94, 35), (52, 35))
        ft = Frame.read(rgba(lab.transpose(1, 0, 2)))
        b = colour_seam.restore(ft, mask.T, (35, 94), (35, 52))
        self.assertLess(float(np.mean(a[mask, 0])), 42)
        np.testing.assert_allclose(b.transpose(1, 0, 2), a, atol=0.02)
        np.testing.assert_array_equal(a[~mask], f.lab[~mask])

    def test_long_bleed_is_always_reviewed(self):
        h, w = 155, 148
        lab = lab_scene(h, w)
        lab[:] = [85, 8, 14]
        lab[:, 80:] = [46, -26, -7]
        lab[:, 79] = [9, 1, -1]
        truth = np.zeros((h, w), bool)
        for y in range(17, 123):
            width = 7 + int(6 + 5 * np.sin(y / 8.0))
            lab[y, 79 - width : 79] = lab[y, 100]
            truth[y, 79 - width : 79] = True
        a = rgba(lab)
        for im, expected in (
            (a, truth),
            (a[:, ::-1], truth[:, ::-1]),
            (a.swapaxes(0, 1), truth.T),
        ):
            hits = [q for q in detect.find(im) if q["source"] == "ink_crossing"]
            self.assertEqual(len(hits), 1)
            self.assertTrue(hits[0]["review_only"])
            rec = hits[0]
            m = detect.plane(im.shape[:2], rec)
            np.testing.assert_array_equal(m, expected)
            for x, y in (rec["donor_xy"], rec["receiver_xy"]):
                self.assertFalse(m[y, x])


class Jobs(unittest.TestCase):
    def setUp(self):
        self.t = TemporaryDirectory()
        self.addCleanup(self.t.cleanup)
        self.folder = Path(self.t.name)
        self.src = self.folder / "source.png"
        self.clean, self.im, self.mask = scene()
        Image.fromarray(self.im).save(self.src)
        self.mark = self.folder / "mask.png"
        Image.fromarray(self.mask.astype(np.uint8) * 255).save(self.mark)
        self.out = self.folder / "out"

    def test_no_overwrite_and_no_unselected_writes(self):
        before = self.src.read_bytes()
        got = jobs.fix(self.src, self.out, kind="spot", mask=self.mark)
        self.assertGreater(got["changed"], 0)
        self.assertEqual(before, self.src.read_bytes())
        report = json.loads((self.out / "repair.json").read_text())
        self.assertEqual(report["alpha_changes"] + report["outside_pixels"], 0)
        self.assertTrue((self.out / "paint.svg").is_file())
        with self.assertRaises(FileExistsError):
            jobs.fix(self.src, self.out, kind="spot", mask=self.mark)
        with self.assertRaises(FileExistsError):
            jobs.scan(self.src, self.src)

    def test_overlay_and_lock_are_in_the_original_frame(self):
        lock = np.zeros_like(self.mask)
        lock[44:49, 57:65] = True
        loc = self.folder / "lock.png"
        Image.fromarray(np.uint8(lock) * 65).save(loc)
        record = jobs.fix(self.src, self.out, kind="spot", mask=self.mark, edit_lock=loc)
        self.assertEqual(record["locked_selection_pixels"], int(lock.sum()))
        self.assertEqual(record["locked_pixels"], 0)
        np.testing.assert_array_equal(np.asarray(Image.open(self.out / "lock.png")) > 0, lock)
        rgba = render((self.out / "overlay.svg").read_text())
        changed = colourspace.load(self.out / "result.png").rgba
        m = np.any(changed != self.im, axis=2)
        np.testing.assert_array_equal(rgba[..., 3] > 0, m)
        np.testing.assert_array_equal(np.rint(rgba[m, :3] * 255).astype("u1"), changed[m, :3])
        np.testing.assert_array_equal(changed[lock], self.im[lock])

    def test_duplicate_candidate_ids_fail_before_publishing(self):
        m = self.mask[40:57, 53:70]
        row = {
            "box": [53, 40, 70, 57],
            "kind": "spot",
            "source": "plateau",
            "donor_xy": None,
            "receiver_xy": None,
            "mask": m,
            "core": m,
            "review_only": False,
        }
        with (
            patch.object(detect, "find", return_value=[row, row]),
            self.assertRaisesRegex(ValueError, "Ambiguous"),
        ):
            jobs.scan(self.src, self.out)
        self.assertFalse(self.out.exists())

    def test_invalid_selection_creates_no_directory(self):
        for options in (
            {},
            {"mask": self.mark},
            {"mask": self.mark, "candidate": "abc"},
            {"candidate": "not-a-real-choice"},
        ):
            with self.assertRaises(ValueError):
                jobs.fix(self.src, self.out, **options)
            self.assertFalse(self.out.exists())
        Image.fromarray(np.full_like(self.mask, 47, dtype="u1")).save(self.mark)
        with self.assertRaises(ValueError):
            jobs.fix(self.src, self.out, kind="spot", mask=self.mark)

    def test_id_binds_approval_and_source_without_trusting_saved_mask(self):
        m = self.mask[40:57, 53:70]
        row = {
            "box": [53, 40, 70, 57],
            "kind": "spot",
            "source": "plateau",
            "donor_xy": None,
            "receiver_xy": None,
            "mask": m,
            "core": m,
            "review_only": False,
        }
        with patch.object(detect, "find", return_value=[row]):
            p = self.folder / "scan"
            scan = jobs.scan(self.src, p)
            key = scan["candidates"][0]["id"]
            Image.fromarray(np.full_like(self.mask, 255, dtype="u1")).save(p / key / "core.png")
            jobs.fix(self.src, self.out, candidate=key)
            fixed = colourspace.load(self.out / "result.png").rgba
            np.testing.assert_array_equal(fixed[~self.mask], self.im[~self.mask])
            self.im[0, 0, 0] ^= 1
            Image.fromarray(self.im).save(self.src)
            with self.assertRaises(ValueError):
                jobs.fix(self.src, self.folder / "other", candidate=key)


if __name__ == "__main__":
    unittest.main()
