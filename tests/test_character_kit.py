"""Offline tests for native sampling, layer order and the protected edit chain."""

import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import antialias as aa
from character_kit import geometry, native, occlusion, pigments, repair
from character_kit.observe import digest, rgba, save, write
from character_kit.pieces import vision_masks
from character_kit.proportion import rigid_details


class ArtTests(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)
        a = np.zeros((160, 128, 4), np.uint8)
        a[:, :, :3] = [213, 90, 8]
        cv2.ellipse(a, (57, 75), (41, 58), 17, 0, 360, (181, 164, 214, 255), -1)
        a[38:57, 41:74] = [164, 214, 76, 255]
        a[67:78, 40:44, 3] = 0
        a[11, 108] = [42, 21, 195, 1]
        self.raw = a
        self.source = self.d / "A.png"
        save(self.source, a)

    def path(self, name):
        return self.d / name

    def test_unannotated_transfer_has_no_rigid_pins(self):
        grid = np.meshgrid(np.arange(9), np.arange(12))
        result, pins = rigid_details(grid, {"source_sha256": digest(self.source)})
        self.assertEqual(pins, [])
        np.testing.assert_array_equal(result, grid)

    def spec(self):
        return {
            "source_sha256": digest(self.source),
            "size": [128, 160],
            "regions": [
                {"id": "clasp", "polygons": [[[41, 38], [73, 38], [73, 56], [41, 56]]]},
                {"id": "fabric", "polygons": [[[10, 5], [111, 5], [111, 155], [10, 155]]]},
            ],
            "relations": [
                {
                    "front": "clasp",
                    "back": "fabric",
                    "curve": [[35, 48], [48, 45], [59, 50], [84, 48]],
                    "width": 4,
                }
            ],
        }

    def layers(self):
        write(self.path("layers.json"), self.spec())
        return occlusion.separate(self.source, self.path("layers.json"), self.path("layers"))

    def test_every_visible_code_is_invertible_including_alpha_one(self):
        summary = pigments.colour_index(rgba(self.source), self.d)
        self.assertEqual(summary["pixels"], np.count_nonzero(self.raw[:, :, 3]))
        path = self.path("color_positions.npz")
        self.assertEqual(pigments.locate_colour(path, "#2A15C3", self.path("one.csv")), 1)
        self.assertIn("108,11,1", self.path("one.csv").read_text(encoding="utf-8-sig"))
        with self.assertRaises(ValueError):
            pigments.locate_colour(path, "D55A08", self.path("hidden.csv"))
        with np.load(path, allow_pickle=False) as d:
            hits = d["positions"]
            self.assertEqual(len(np.unique(hits)), len(hits))
            np.testing.assert_array_equal(d["alpha"], self.raw.reshape(-1, 4)[hits, 3])
            self.assertEqual(d["offsets"][-1], len(hits))

    def test_opaque_and_identity_field_preserve_rgb(self):
        a = rgba(self.source)
        xy = np.meshgrid(np.arange(32, dtype=np.float32), np.arange(40, dtype=np.float32))
        rendered = native.sample(a, tuple(native.native_fields(xy, a.size)))
        np.testing.assert_array_equal(rendered, self.raw)
        np.testing.assert_array_equal(
            geometry.reshape_rgba(self.raw, tuple(native.native_fields(xy, a.size))), self.raw
        )

    def test_refit_rejects_a_generation_instead_of_the_original(self):
        info = {"source_sha256": digest(self.source)}
        write(self.path("manifest.json"), {"files": {}})
        self.path("character").mkdir()
        write(self.path("character/reading.json"), info)
        write(self.path("generation.json"), {"character_sha256": info["source_sha256"]})
        save(self.path("returned.png"), np.flipud(self.raw))
        with self.assertRaises(ValueError):
            native.export(self.d, self.path("returned.png"), self.source, self.path("output"))
        self.assertFalse(self.path("output").exists())

    def test_distinct_output_positions_do_not_read_hidden_matte(self):
        first = self.raw.copy()
        second = first.copy()
        second[second[:, :, 3] == 0, :3] = [0, 255, 255]
        y, x = np.indices(self.raw.shape[:2], np.float32)
        grid = (x + 0.42, y - 0.33)
        a = native.sample(Image.fromarray(first), grid)
        b = native.sample(Image.fromarray(second), grid)
        np.testing.assert_array_equal(a, b)

    def test_rejects_swapped_vision_notes_and_nonlocal_ids(self):
        spec = self.spec()
        with self.assertRaises(ValueError):
            list(vision_masks(self.raw, spec, "0" * 64))
        spec["regions"][0]["id"] = "../b"
        with self.assertRaises(ValueError):
            list(vision_masks(self.raw, spec, spec["source_sha256"]))

    def test_brow_and_eye_registration_keeps_upright_figure_stable_at_zero(self):
        g = {"size": [128, 160], "points": [{"source": [0, 0], "guide": [0, 0]}]}
        np.testing.assert_array_equal(geometry.reshape_rgba(self.raw, geometry.mapping(g)), self.raw)
        matrix = geometry.mapping(g)
        _, pins = rigid_details(
            matrix, {"size": [128, 160], "rigid": [{"key": "gem", "center": [48, 44], "radii": [6, 5]}]}
        )
        self.assertEqual(pins[0]["original_anisotropy"], 1.0)

    def test_layer_conflict_requires_splitting_a_crossing(self):
        spec = self.spec()
        with self.assertRaises(ValueError):
            occlusion.order(spec["regions"], spec["relations"] + [{"front": "fabric", "back": "clasp"}])
        with self.assertRaises(ValueError):
            occlusion.order(spec["regions"], [{"front": "missing", "back": "clasp"}])
        self.assertEqual(occlusion.order(spec["regions"][::-1], spec["relations"]), ["clasp", "fabric"])

    def test_inferred_regions_are_hidden_and_their_pixels_are_not_repainted(self):
        report = self.layers()
        root = self.path("layers")
        self.assertEqual(report["two_sided"], 1)
        with Image.open(root / "owner.png") as labels, Image.open(root / "possible_hidden.png") as hidden:
            self.assertEqual(set(np.asarray(labels)[np.asarray(hidden) > 0].tolist()), {1})
        with ZipFile(root / "layers.ora") as z:
            groups = ET.fromstring(z.read("stack.xml")).find("stack")
            self.assertEqual(groups[0].get("visibility"), "hidden")
            self.assertEqual(groups[1].get("visibility"), "visible")
        out = np.asarray(rgba(root / "reassembled.png"))
        a = self.raw[:, :, 3] > 0
        np.testing.assert_array_equal(out[a], self.raw[a])
        self.assertEqual(report["alpha_changes"], 0)

    def test_occlusion_crop_does_not_overwrite_clasp(self):
        self.layers()
        spec = self.spec()
        spec["instruction"] = "fabric only"
        spec["regions"] = [{"id": "fabric", "polygons": [[[34, 28], [81, 28], [81, 65], [34, 65]]]}]
        review = self.path("review.json")
        write(review, spec)
        request = self.path("request")
        meta = repair.make_request(self.source, review, request, layers=self.path("layers"))
        with Image.open(request / "allowed.png") as im:
            mask = np.array(im) > 0
        self.assertFalse(mask[38:57, 41:74].any())
        l, t, r, b = meta["crop"]
        self.assertLess(l, 34)
        self.assertGreater(b, 65)
        patch = np.full((b - t, r - l, 4), [233, 52, 132, 255], np.uint8)
        save(self.path("patch.png"), patch)
        out = self.path("applied")
        result = repair.apply(self.source, request, self.path("patch.png"), out)
        self.assertGreater(result["changed_pixels"], 0)
        self.assertEqual(result["outside_mask"], 0)
        art = np.asarray(rgba(out / "result.png"))
        np.testing.assert_array_equal(art[~mask], self.raw[~mask])
        save(request / "allowed.png", ~mask)
        with self.assertRaises(ValueError):
            repair.apply(self.source, request, self.path("patch.png"), self.path("bad"))

    def test_mapped_texture_does_not_move_the_generated_canvas(self):
        g = self.raw.copy()
        g[38:57, 41:74, :3] = [60, 40, 140]
        target = self.path("candidate.png")
        save(target, g)
        q = [[42, 39], [71, 39], [71, 54], [42, 54]]
        review = {
            "original_sha256": digest(self.source),
            "canvas_sha256": digest(target),
            "size": [128, 160],
            "original_size": [128, 160],
            "regions": [{"id": "pin", "source_quad": q, "target_quad": q, "target_mask": q}],
        }
        path = self.path("choice.json")
        write(path, review)
        r = repair.restore_original(self.source, target, path, self.path("restore"))
        self.assertFalse(r["generated_canvas_resampled"])
        self.assertGreater(r["changed"], 0)
        self.assertEqual(r["outside_mask"], 0)
        self.assertEqual(r["changed_alpha"], 0)
        review["regions"][0]["source_quad"] = q[::-1]
        write(path, review)
        with self.assertRaises(ValueError):
            repair.restore_original(self.source, target, path, self.path("bad"))

    def test_bezier_and_fourier_keep_holes_pixels_and_topology(self):
        mask = np.zeros_like(self.raw[:, :, 3], bool)
        mask[:74] = True
        guard = self.path("review")
        guard.mkdir()
        save(guard / "protect.png", mask)
        write(
            guard / "report.json",
            {"source_sha256": digest(self.source), "guard_sha256": digest(guard / "protect.png")},
        )
        folder = self.path("aa")
        quality = aa.antialias(self.source, folder, guard=guard)
        self.assertGreater(quality["methods"]["bezier"]["cubic_count"], 0)
        self.assertEqual(quality["methods"]["fourier"]["cubic_count"], 0)
        for method in ("bezier", "fourier", "result"):
            actual = np.asarray(rgba(folder / (method + ".png")))
            np.testing.assert_array_equal(self.raw[mask], actual[mask])
            np.testing.assert_array_equal(self.raw[:, :, 3] >= 128, actual[:, :, 3] >= 128)
        self.assertNotEqual(quality["chosen"], "original")
        save(guard / "protect.png", ~mask)
        with self.assertRaises(ValueError):
            aa.antialias(self.source, self.path("misplaced"), guard=guard)

    def test_zero_amount_is_lossless_including_unassociated_rgb(self):
        output = self.path("edges")
        aa.antialias(self.source, output, amount=0)
        np.testing.assert_array_equal(self.raw, np.asarray(rgba(output / "result.png")))

    def test_incomplete_or_untrusted_inputs_must_not_displace_the_master(self):
        spec = self.spec()
        spec["source_sha256"] = "wrong"
        dest = self.path("stale")
        write(self.path("mask.json"), spec)
        with self.assertRaises(ValueError):
            repair.make_request(self.source, self.path("mask.json"), dest)
        self.assertFalse(dest.exists())
        with self.assertRaises(ValueError):
            occlusion.separate(self.source, self.path("mask.json"), dest)
        self.assertFalse(dest.exists())


if __name__ == "__main__":
    unittest.main()
