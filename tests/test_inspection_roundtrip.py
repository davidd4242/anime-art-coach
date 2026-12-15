"""End-to-end inventory and writeback tests with only model predictions stubbed."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import colourspace, inspection, observe, recheck, repair
from character_kit.observe import digest, read, save, write
from studio_grid import PART_NAMES


def observations(path, _models, master):
    raw, _, bg = observe.plate_of(master)
    h, w = raw.shape[:2]
    labels = np.full((h, w), PART_NAMES.index("hair"), "u1")
    labels[:, w // 2 :] = PART_NAMES.index("dress")
    labels[raw[:, :, 3] == 0] = 0
    votes = np.full_like(labels, 8)
    votes[39:42, 20:23] = 1
    maps = {
        "labels": labels,
        "votes": votes,
        "depth": np.where(labels == PART_NAMES.index("hair"), 0.75, 0.2).astype("f"),
    }
    info = {
        "analysis_size": [w, h],
        "canvas": bg,
        "source_sha256": digest(path),
        "views": 8,
        "joints": {},
        "body_xywh": [0, 0, w, h],
        "face": {"state": "no_reliable_face"},
    }
    return master, raw, maps, info


def plane(path):
    with Image.open(path) as im:
        return np.asarray(im)


class InspectionRoundTrip(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "input.png"
        self.atlas = self.root / "reading"
        self.raw = np.full((110, 80, 4), [62, 13, 95, 0], np.uint8)
        self.raw[3:-3, 4:40] = [207, 51, 79, 255]
        self.raw[3:-3, 40:-4] = [241, 240, 245, 255]
        self.raw[3, 9, 3] = 1
        save(self.source, self.raw)
        for field, fn in [("models_at", lambda _: {}), ("observe_master", observations)]:
            p = patch.object(observe, field, fn)
            p.start()
            self.addCleanup(p.stop)
        inspection.run(self.source, self.atlas, None, layers=True)

    def describe(self, src, atlas, x=20, y=35):
        item = inspection.points(src, atlas, [[x, y]])
        point = item["points"][0]
        self.assertGreater(point["lock_id"], 0)
        return {
            "source_sha256": digest(src),
            "inspection_sha256": item["inspection_sha256"],
            "size": [80, 110],
            "instruction": "Repair this spot only",
            "regions": [
                {
                    "id": "spot",
                    "part_ids": [point["part_id"]],
                    "lock_ids": [point["lock_id"]],
                    "polygons": [[[x - 6, y - 5], [x + 6, y - 5], [x + 6, y + 5], [x - 6, y + 5]]],
                }
            ],
        }

    def one_round(self, source, atlas, name, guard=None, y=35):
        review = self.root / (name + ".json")
        write(review, self.describe(source, atlas, y=y))
        dst = self.root / (name + "-selection")
        request = repair.make_request(source, review, dst, inspection=atlas, protect=guard)
        patch_file = self.root / (name + ".png")
        l, t, r, b = request["crop"]
        save(patch_file, np.full((b - t, r - l, 4), [202, 56, 86, 255], np.uint8))
        applied = self.root / (name + "-applied")
        repair.apply(source, dst, patch_file, applied)
        return dst, applied

    def test_exact_native_layers_and_point_lookup(self):
        rec = inspection.verify(self.source, self.atlas)
        self.assertEqual(rec["verified_files"], 35)
        result = inspection.points(self.source, self.atlas, [[22, 35], [0, 0], [60, 42], [20, 40], [9, 3]])
        self.assertFalse(result["authorizes_edit"])
        a, b, c, d, e = result["points"]
        self.assertEqual([a["material"], b["material"], c["material"]], ["hair", "outside", "cloth"])
        self.assertEqual(a["hex"], "#CF334F")
        self.assertIsNone(b["hex"])
        self.assertIn("weak_view_support", d["review"])
        self.assertIn("translucent_edge", e["review"])
        self.assertEqual(read(self.atlas / "landmarks.json")["face"]["eyes"], [])
        with self.assertRaises(ValueError):
            inspection.points(self.source, self.atlas, [[-1, 10]])

    def test_16_bit_layer_readback_preserves_low_bits(self):
        original = self.root / "high.png"
        raw = self.raw.astype(np.uint16) * 257
        raw[33, 14, 0] += 95
        colourspace.save_srgb(original, raw)
        atlas = self.root / "high"
        inspection.run(original, atlas, None, layers=True)
        point = inspection.points(original, atlas, [[14, 33]])["points"][0]
        self.assertEqual(point["rgba"], raw[33, 14].tolist())
        self.assertEqual(point["hex"], "#CF334F")
        write(self.root / "high.json", self.describe(original, atlas))
        with self.assertRaisesRegex(ValueError, "8-bit"):
            repair.make_request(original, self.root / "high.json", self.root / "invalid", inspection=atlas)

    def test_rejects_stale_source_or_missing_file(self):
        with self.assertRaises(FileExistsError):
            inspection.run(self.source, self.atlas, None)
        altered = self.root / "other.png"
        save(altered, self.raw[::-1])
        with self.assertRaisesRegex(ValueError, "Source"):
            inspection.verify(altered, self.atlas)
        (self.atlas / "layers/shadow.png").unlink()
        with self.assertRaisesRegex(ValueError, "evidence"):
            inspection.verify(self.source, self.atlas)

    def test_corrupted_context_rejected_even_if_hash_table_was_regenerated(self):
        folder = self.atlas / "context"
        path = folder / "classes.png"
        save(path, np.zeros(self.raw.shape[:2], "u1"))
        meta = read(folder / "detection.json")
        meta["mask_sha256"]["classes.png"] = digest(path)
        write(folder / "detection.json", meta)
        report = read(self.atlas / "inspection.json")
        for p in ("context/classes.png", "context/detection.json"):
            report["files"][p] = digest(self.atlas / p)
        write(self.atlas / "inspection.json", report)
        with self.assertRaisesRegex(ValueError, "Context does not match"):
            inspection.verify(self.source, self.atlas)

    def test_two_reviews_carry_all_previous_exclusions(self):
        first, edit = self.one_round(self.source, self.atlas, "one")
        folder = self.root / "after1"
        r1 = recheck.recheck(self.source, self.atlas, first, edit, folder, None)
        self.assertEqual(r1["decision"], "needs_visual_review")
        self.assertGreater(r1["changed_pixels"], 0)
        self.assertTrue(np.array_equal(plane(folder / "protected.png"), plane(first / "allowed.png")))
        self.assertFalse(plane(first / "allowed.png")[40, 21])
        self.assertGreater(read(first / "request.json")["withheld_pixels"], 0)
        new = edit / "result.png"
        with self.assertRaises(ValueError):
            recheck.recheck(new, self.atlas, first, edit, self.root / "stale", None)
        # A partly overlapping second polygon cannot write back over the first.
        second, fix = self.one_round(new, folder / "inspection", "two", guard=folder, y=43)
        a, b = plane(first / "allowed.png") > 0, plane(second / "allowed.png") > 0
        self.assertFalse((a & b).any())
        with self.assertRaisesRegex(ValueError, "protection"):
            recheck.recheck(new, folder / "inspection", second, fix, self.root / "missing", None)
        r2 = recheck.recheck(
            new, folder / "inspection", second, fix, self.root / "after2", None, protect=folder
        )
        self.assertEqual((r2["outside_changes"], r2["alpha_changes"], r2["protected_changes"]), (0, 0, 0))
        self.assertEqual(r1["after_sha256"], r2["before_sha256"])
        np.testing.assert_array_equal(plane(self.root / "after2/protected.png") > 0, a | b)
        np.testing.assert_array_equal(plane(new)[a], plane(fix / "result.png")[a])
        np.testing.assert_array_equal(plane(self.source), self.raw)
        with self.assertRaisesRegex(ValueError, "another image"):
            recheck.protection(folder, self.source, self.atlas, a.shape)
        save(folder / "before.png", self.raw)
        with self.assertRaisesRegex(ValueError, "Changed review evidence"):
            recheck.protection(folder, new, folder / "inspection", a.shape)

    def test_no_edit_in_a_different_part_or_uncertain_strip(self):
        spec = self.describe(self.source, self.atlas)
        spec["regions"][0]["polygons"] = [[[12, 20], [65, 20], [65, 60], [12, 60]]]
        spec["exclude"] = [[[19, 31], [24, 31], [24, 34], [19, 34]]]
        src = self.root / "target.json"
        write(src, spec)
        request = repair.make_request(self.source, src, self.root / "safe", inspection=self.atlas)
        mask = plane(self.root / "safe/allowed.png")
        self.assertTrue(mask[25, 20])
        self.assertFalse(mask[32, 21] or mask[41, 20] or mask[:, 40:].any())
        self.assertGreater(request["withheld_pixels"], 0)
        with self.assertRaisesRegex(ValueError, "inspection"):
            repair.make_request(self.source, src, self.root / "bypass")
        spec["regions"][0]["lock_ids"] = [60001]
        write(src, spec)
        with self.assertRaisesRegex(ValueError, "lock"):
            repair.make_request(self.source, src, self.root / "invalid", inspection=self.atlas)

    def test_description_binds_inventory_and_mask(self):
        spec = self.describe(self.source, self.atlas)
        spec["inspection_sha256"] = "other"
        location = self.root / "spec.json"
        write(location, spec)
        with self.assertRaisesRegex(ValueError, "Bind"):
            repair.make_request(self.source, location, self.root / "wrong", inspection=self.atlas)
        selection, edit = self.one_round(self.source, self.atlas, "apply")
        req = read(selection / "request.json")
        req["crop"] = [0, 0, 1, 1]
        write(selection / "request.json", req)
        with self.assertRaisesRegex(ValueError, "changed edit request"):
            recheck.recheck(self.source, self.atlas, selection, edit, self.root / "small", None)

    def test_lie_about_writeback_does_not_hide_pixel_outside_the_mask(self):
        selection, edit = self.one_round(self.source, self.atlas, "lying")
        result = edit / "result.png"
        values = plane(result).copy()
        values[21, 60, 2] += 1
        save(result, values)
        log = read(edit / "writeback.json")
        log["result_sha256"] = digest(result)
        log["outside_mask"] = 0
        log["changed_pixels"] += 1
        write(edit / "writeback.json", log)
        with self.assertRaisesRegex(ValueError, "outside the selected"):
            recheck.recheck(self.source, self.atlas, selection, edit, self.root / "invalid", None)
        self.assertFalse((self.root / "invalid").exists())

    def test_refuse_noop_alpha_hidden_rgb_bit_depth_and_guard(self):
        allowed = np.ones(self.raw.shape[:2], bool)

        def rejected(a, message):
            save(self.root / "bad.png", a)
            with self.assertRaisesRegex(ValueError, message):
                recheck._compare(self.source, self.root / "bad.png", allowed, allowed)

        rejected(self.raw, "No changed")
        a = self.raw.copy()
        a[4, 18, 3] = 254
        rejected(a, "alpha")
        a = self.raw.copy()
        a[0, 0, 0] = 120
        rejected(a, "Invisible")
        a = self.raw.copy()
        a[22, 22, 0] -= 1
        rejected(a, "protected")
        _, tiny = recheck._compare(self.source, self.root / "bad.png", allowed)
        self.assertEqual(tiny, 1)
        colourspace.save_srgb(self.root / "other.png", a.astype(np.uint16) * 257)
        with self.assertRaisesRegex(ValueError, "bit depth"):
            recheck._compare(self.source, self.root / "other.png", allowed)
        save(self.root / "soft.png", np.full(allowed.shape, 77, "u1"))
        with self.assertRaisesRegex(ValueError, "non-binary"):
            recheck._mask(self.root / "soft.png", allowed.shape)

    def test_wrong_or_unconfirmed_external_candidate(self):
        selection, edit = self.one_round(self.source, self.atlas, "external")
        req = read(selection / "request.json")
        (selection / "request.json").unlink()
        ctx = {k + "_sha256": digest(self.atlas / "context" / (k + ".png")) for k in ("classes", "uncertain")}
        item = dict(
            req,
            status="ambiguous",
            selected=None,
            context=req["crop"],
            stage1_context=ctx,
            candidates=[{"id": 3, "box": req["box"], "pixels": req["pixels"]}],
        )
        report = dict(
            read(edit / "writeback.json"),
            selected=3,
            allowed_pixels=req["pixels"],
            mask_sha256=req["mask_sha256"],
            context=req["crop"],
        )

        def validate():
            write(selection / "localization.json", item)
            report["localization_sha256"] = digest(selection / "localization.json")
            write(edit / "writeback.json", report)
            return recheck._validate_selection(self.source, self.atlas, selection, edit)

        with self.assertRaisesRegex(ValueError, "Unconfirmed"):
            validate()
        item.update(status="ready", selected=3)
        self.assertEqual(validate()[3], req["box"])
        item["candidates"][0]["pixels"] += 1
        with self.assertRaisesRegex(ValueError, "candidate"):
            validate()
        item["candidates"][0]["pixels"] -= 1
        report["context"] = item["context"] = req["box"]
        with self.assertRaisesRegex(ValueError, "required context"):
            validate()
        ctx["classes_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "hair evidence"):
            validate()

    def test_failure_cannot_publish_an_unverified_next_pass(self):
        selection, edit = self.one_round(self.source, self.atlas, "failure")

        def fail(*args, **kwargs):
            raise RuntimeError("interrupted inference")

        with (
            patch.object(observe, "observe_master", fail),
            self.assertRaisesRegex(RuntimeError, "interrupted"),
        ):
            recheck.recheck(self.source, self.atlas, selection, edit, self.root / "invalid", None)
        self.assertFalse((self.root / "invalid").exists())
        self.assertFalse(list(self.root.glob(".review-*")))

    def test_native_patch_does_not_resample_edges_or_unselected_pixels(self):
        target = self.describe(self.source, self.atlas)
        region = target["regions"][0]
        region["colour_seed"] = {"xy": [20, 35], "delta_e76": 0}
        filename = self.root / "exact.json"
        write(filename, target)
        selection = self.root / "selected"
        req = repair.make_request(self.source, filename, selection, inspection=self.atlas)
        l, t, r, b = req["crop"]
        patch_pixels = np.full((b - t, r - l, 4), [45, 88, 123, 255], np.uint8)
        patch_file = self.root / "returned.png"
        save(patch_file, patch_pixels)
        edited = self.root / "exact"
        report = repair.apply(self.source, selection, patch_file, edited, native_patch=True)
        self.assertTrue(report["native_patch"])
        candidate = plane(edited / "result.png")
        inside = plane(selection / "allowed.png") > 0
        self.assertTrue((candidate[inside] == patch_pixels[0, 0]).all())
        np.testing.assert_array_equal(candidate[~inside], self.raw[~inside])
        save(patch_file, patch_pixels[1:])
        with self.assertRaisesRegex(ValueError, "native size"):
            repair.apply(self.source, selection, patch_file, self.root / "bad", native_patch=True)
        patch_pixels[:, :, 3] = 251
        save(patch_file, patch_pixels)
        with self.assertRaisesRegex(ValueError, "opaque"):
            repair.apply(self.source, selection, patch_file, self.root / "bad", native_patch=True)
        with self.assertRaisesRegex(ValueError, "registration"):
            repair.apply(self.source, selection, patch_file, self.root / "bad", filename, native_patch=True)

    def test_distant_white_patches_and_diagonal_contact_do_not_spread(self):
        a = self.raw.copy()
        a[11:23, 18:20, :3] = 250
        a[23:35, 20:22, :3] = 250
        a[12:24, 28:30, :3] = 250
        allow = np.ones(a.shape[:2], bool)
        select = repair._colour_component(a, allow, {"xy": [19, 18], "delta_e76": 3.0})
        self.assertEqual(select.sum(), 24)
        allow[18, 19] = False
        for xy in [[19, 18], [-1, 7], [90, 0], [True, 0]]:
            with self.assertRaises(ValueError):
                repair._colour_component(a, allow, {"xy": xy, "delta_e76": 4.0})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            repair._colour_component(a, allow, {"xy": [19, 15], "delta_e76": float("nan")})
        with self.assertRaisesRegex(ValueError, "opaque"):
            repair._colour_component(a, allow, {"xy": [9, 3], "delta_e76": 10})

    def test_colour_flood_uses_fixed_seed_on_a_ramp(self):
        a = self.raw.copy()
        a[45:48, 12:34, :3] = np.arange(22)[None, :, None] * 4 + 104
        selected = repair._colour_component(a, np.ones(a.shape[:2], bool), {"xy": [12, 45], "delta_e76": 5})
        self.assertTrue(selected[46, 13])
        self.assertFalse(selected[46, 31])

    def test_continuous_track_requires_local_unanimous_evidence(self):
        ids = np.ones((30, 50), "u2")
        ids[:, 18:] = 2
        ids[:, 37:] = 3
        m = np.ones(ids.shape, bool)
        contact = {"box": [10, 8, 23, 19], "tracks": [1, 2], "order": "continuous", "local_ink_guard": False}
        further = dict(contact, box=[33, 10, 42, 19], tracks=[2, 3])

        def reach(*rows):
            out = recheck._reachable_locks(ids, m, [14, 11], rows)
            return set(ids[out].tolist())

        self.assertEqual(reach(contact, further), {1, 2})
        for item in (
            dict(contact, local_ink_guard=True),
            dict(contact, order="occluded"),
            dict(contact, order="uncertain"),
        ):
            self.assertEqual(reach(contact, item), {1})
        m[:9] = False
        self.assertEqual(reach(dict(contact, box=[10, 0, 23, 6])), {1})
        m[11, 14] = False
        with self.assertRaisesRegex(ValueError, "reliable hair"):
            reach(contact)

    def test_streak_cycle_is_explicit_protected_and_reversible(self):
        from character_kit import streak

        source = self.root / "marked.png"
        marked = self.raw.copy()
        marked[61:76, 20:22, :3] = 248
        save(source, marked)
        src_hash = digest(source)
        atlas = self.root / "new"
        inspection.run(source, atlas, None)
        target = self.describe(source, atlas, x=20, y=68)
        area = target["regions"][0]
        area["polygons"] = [[[12, 58], [29, 58], [29, 78], [12, 78]]]
        area.pop("lock_ids")
        area["colour_seed"] = {"xy": [20, 68], "delta_e76": 5}
        spec = self.root / "white.json"
        write(spec, target)
        selection = self.root / "selected"
        out = self.root / "trial"
        with self.assertRaisesRegex(ValueError, "reliable hair"):
            repair.make_request(source, spec, self.root / "not-confirmed", inspection=atlas)
        area["confirm_light_mark"] = True
        write(spec, target)
        request = repair.make_request(source, spec, selection, inspection=atlas)
        self.assertEqual(request["pixels"], 30)
        summary = streak.cycle(source, atlas, selection, out, None)
        self.assertEqual(summary["decision"], "needs_visual_review")
        self.assertEqual(
            (summary["changed_pixels"], summary["outside_changes"], summary["alpha_changes"]), (30, 0, 0)
        )
        recovered = out / "repair/result.png"
        self.assertEqual(digest(source), src_hash)
        np.testing.assert_array_equal(plane(recovered), self.raw)
        inspection.verify(recovered, out / "review/inspection")
        with self.assertRaises(FileExistsError):
            streak.cycle(source, atlas, selection, out, None)
        with self.assertRaisesRegex(ValueError, "Stale"):
            streak.cycle(recovered, atlas, selection, self.root / "incorrect", None)

    def test_streak_abstains_on_wrong_pigment_width_and_missing_banks(self):
        from character_kit import streak

        tile = np.full((28, 21, 4), [217, 64, 94, 255], np.uint8)
        mask = np.zeros(tile.shape[:2], bool)
        mask[5:23, 9:11] = True
        lock = np.ones_like(mask, "u2")
        safe = lock == 1

        def run():
            return streak._fit(tile, mask, lock, safe, 6)

        with self.assertRaisesRegex(ValueError, "non-white"):
            run()
        tile[mask, :3] = 248
        lock[:, 9:11] = 2
        with self.assertRaisesRegex(ValueError, "donors|extrapolate|Degenerate"):
            run()
        lock[:] = 1
        tile[~mask, :3] = [55, 148, 245]
        with self.assertRaisesRegex(ValueError, "surroundings"):
            run()
        tile[:, :, :3] = 245
        with self.assertRaisesRegex(ValueError, "surroundings"):
            run()
        mask[4:24, 1:20] = True
        with self.assertRaisesRegex(ValueError, "broad"):
            run()
        mask[9] = False
        with self.assertRaisesRegex(ValueError, "connected"):
            run()

    def test_wrong_size_protection_or_changed_profile_never_enters_edit(self):
        spec = self.root / "target.json"
        write(spec, self.describe(self.source, self.atlas))
        guard = self.root / "guard.png"
        save(guard, np.zeros((9, 10), bool))
        with self.assertRaisesRegex(ValueError, "source-sized"):
            repair.make_request(self.source, spec, self.root / "wrong", inspection=self.atlas, protect=guard)
        selection, edit = self.one_round(self.source, self.atlas, "one")
        # Simulate another set of weights when measuring the returned pixels.
        with (
            patch.object(observe, "models_at", lambda _: {"illustration": self.source}),
            self.assertRaisesRegex(ValueError, "weights"),
        ):
            recheck.recheck(self.source, self.atlas, selection, edit, self.root / "wrong", None)
        self.assertFalse((self.root / "wrong").exists())

    def test_isolated_light_confirmation_cannot_bypass_other_flags_or_exclusion(self):
        src = self.root / "two.png"
        issued = self.raw.copy()
        issued[32:50, 20:22, :3] = 248
        issued[68:87, 20:22, :3] = 248
        save(src, issued)
        atlas = self.root / "two"
        inspection.run(src, atlas, None)
        query = inspection.points(src, atlas, [[20, 36], [20, 40], [20, 76]])
        first, blocked, last = query["points"]
        self.assertEqual([first["paint_reason"], last["paint_reason"]], ["isolated_light_mark"] * 2)
        self.assertIn("weak_view_support", blocked["review"])
        row = {
            "part_ids": [first["part_id"]],
            "polygons": [[[8, 22], [35, 22], [35, 92], [8, 92]]],
            "colour_seed": {"xy": [20, 36], "delta_e76": 6},
            "confirm_light_mark": True,
        }
        spec = {
            "source_sha256": digest(src),
            "size": [80, 110],
            "inspection_sha256": query["inspection_sha256"],
            "instruction": "One confirmed light stroke",
            "regions": [row],
        }
        verdict = self.root / "approved.json"
        write(verdict, spec)
        repair.make_request(src, verdict, self.root / "one", inspection=atlas)
        mask = plane(self.root / "one/allowed.png") > 0
        self.assertTrue(mask[36, 20])
        self.assertFalse(mask[39:].any())
        row["colour_seed"]["xy"] = [20, 40]
        write(verdict, spec)
        with self.assertRaisesRegex(ValueError, "eligible"):
            repair.make_request(src, verdict, self.root / "rejected", inspection=atlas)
        row["colour_seed"]["xy"] = [20, 76]
        spec["exclude"] = [[[18, 70], [24, 70], [24, 79], [18, 79]]]
        write(verdict, spec)
        with self.assertRaisesRegex(ValueError, "eligible"):
            repair.make_request(src, verdict, self.root / "masked", inspection=atlas)
        with self.assertRaisesRegex(ValueError, "inspection"):
            repair.make_request(src, verdict, self.root / "stale")

    def test_changed_paint_evidence_is_rejected_even_if_digest_was_regenerated(self):
        from character_kit import paint_native

        f = self.atlas / "paint_evidence.png"
        updated = plane(f).copy()
        updated[51, 50] = paint_native.INK
        save(f, updated)
        info = read(self.atlas / "inspection.json")
        info["files"][f.name] = digest(f)
        write(self.atlas / "inspection.json", info)
        with self.assertRaisesRegex(ValueError, "Paint evidence"):
            inspection.verify(self.source, self.atlas)

    def test_v15_inventories_still_verify_and_do_not_offer_light_mark_confirmation(self):
        info = read(self.atlas / "inspection.json")
        del info["paint_analysis"]
        for file in ("views/marks.png", "paint_evidence.png"):
            (self.atlas / file).unlink()
            del info["files"][file]
        write(self.atlas / "inspection.json", info)
        self.assertEqual(inspection.verify(self.source, self.atlas)["verified_files"], 33)
        self.assertIsNone(inspection.points(self.source, self.atlas, [[20, 35]])["points"][0]["paint_reason"])
        spec = self.describe(self.source, self.atlas)
        spec["regions"][0].update(confirm_light_mark=True, colour_seed={"xy": [20, 35], "delta_e76": 4})
        write(self.root / "no-proof.json", spec)
        with self.assertRaisesRegex(ValueError, "Confirm exactly"):
            repair.make_request(
                self.source, self.root / "no-proof.json", self.root / "try", inspection=self.atlas
            )
