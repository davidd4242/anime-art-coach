"""Exercise the instruction to confirmation handoff with model inference stubbed only."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import (
    inspection,
    locate,
    observe,
    reading_review,
    repair,
    target_parts,
    target_words,
)
from character_kit.observe import digest, read, save, write
from test_inspection_roundtrip import observations, plane


class Wording(unittest.TestCase):
    def test_simple_colour_words_are_constraints(self):
        arr = np.uint8([[[244, 250, 254, 255], [57, 100, 220, 255], [255, 83, 102, 255]]])
        for name, idx in [("白", 0), ("蓝", 1)]:
            record = target_words.parse("识别画面左侧的" + name + "色头发")
            selected = np.ones((1, 3), bool)
            target_parts._colour_filter(arr, selected, record["hair_colour"])
            self.assertEqual(np.flatnonzero(selected).tolist(), [idx])

    def test_fringe_is_narrower_than_all_hair(self):
        record = target_words.parse("去掉画面左侧红发白线，保留高光和白色刘海")
        self.assertEqual(record["protect"], ["fringe", "highlight"])
        self.assertFalse(record["unresolved"])
        self.assertTrue(target_words.parse("删除白色刘海，保护刘海")["unresolved"])

    def test_exclusions_are_not_targets(self):
        intent = target_words.parse("只清理画面右侧红发上的白色细线，保留反光、描线和发饰。")
        self.assertEqual(intent["target"], "hair")
        self.assertEqual(intent["role"], "streak")
        self.assertEqual(intent["protect"], ["highlight", "line", "trim"])
        self.assertTrue(intent["red_hair"])
        self.assertFalse(intent["unresolved"])

    def test_identify_is_not_negation(self):
        p = target_words.parse("识别画面左眼的高光")
        self.assertEqual((p["side"], p["target"], p["role"]), ("left", "eye", "highlight"))
        self.assertFalse(p["unresolved"])

    def test_traditional_and_grid(self):
        p = target_words.parse("去掉畫面左側頭髮 A4.c4 的白線，別動眼睛")
        self.assertEqual((p["side"], p["grid"], p["role"]), ("left", "A4.c4", "streak"))
        self.assertEqual(p["protect"], ["eye"])

    def test_conditions_never_authorize(self):
        for words in (
            "如果是高光就保留，否则删白线",
            "左眼反光",
            "角色的上次那个位置",
            "去掉白线，保护白线",
            "修复左眼和右眼",
            "不要修改发丝",
            "不需要处理红发白线",
            "把头发和袖子都修一下",
            "修一下 B2.a7 的暗部",
            "移除头发上的白线，保留原有感觉",
            "修复前面那束头发",
        ):
            with self.subTest(words=words):
                self.assertTrue(target_words.parse(words)["unresolved"])

    def test_keep_clause_first(self):
        p = target_words.parse("保留眼睛和衣服，修复画面左边红发的白色短线")
        self.assertEqual(p["protect"], ["cloth", "eye"])
        self.assertEqual(p["target"], "hair")

    def test_eye_details(self):
        for q, t in [
            ("画面右眼的眼白", "sclera"),
            ("画面左眼的虹膜", "iris"),
            ("眉毛", "brow"),
            ("画面左眼的眼角", "corner"),
            ("眼睛的瞳孔", "pupil"),
        ]:
            self.assertEqual(target_words.parse(q)["target"], t)

    def test_projected_side_not_static_mirror(self):
        class MockView:
            size = (160, 240)

        prompt = target_words.parse("人物左腿的阴影")
        joints = {
            side + "_knee": {"state": "projected", "xy": [x, 154]}
            for side, x in [("left", 101), ("right", 53)]
        }
        marks = {"joints": joints, "face": {"eyes": []}}
        self.assertEqual(target_parts._side(MockView(), prompt, marks)[0], "right")
        joints["left_knee"]["xy"][0] = 30
        self.assertEqual(target_parts._side(MockView(), prompt, marks)[0], "left")
        joints["left_knee"]["state"] = "estimated"
        self.assertEqual(target_parts._side(MockView(), prompt, marks)[0], "orientation_unverified")

    def test_read_request_has_no_repair_action(self):
        self.assertEqual(target_words.parse("只看红发白线的修复位置")["action"], "locate")


class Location(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "native.png"
        self.atlas = self.root / "atlas"
        self.audit = self.root / "review"
        self.preview = self.root / "preview"
        self.result = self.root / "selection"
        self.raw = np.full((164, 130, 4), [225, 79, 99, 255], "u1")
        self.raw[:, 65:, :3] = [214, 223, 241]
        self.raw[:4, :, 3] = 0
        self.raw[-4:, :, 3] = 0
        self.raw[65:91, 28:31, :3] = [255, 252, 249]
        self.raw[107:119, 90:102, :3] = [65, 97, 126]
        self.raw[110:113, 95:99, :3] = [214, 223, 241]
        save(self.source, self.raw)
        self.stamp = digest(self.source)
        for field, fn in (("models_at", lambda _: {}), ("observe_master", observations)):
            p = patch.object(observe, field, fn)
            p.start()
            self.addCleanup(p.stop)
        inspection.run(self.source, self.atlas, None)
        self.reader = locate.Locator(self.source, self.atlas)

    def tearDown(self):
        self.assertEqual(self.stamp, digest(self.source))

    def location(self, words, **opts):
        return self.reader.run(self.preview, locate.options(words, **opts))

    def approve(self, **kw):
        return locate.confirm(self.source, self.atlas, self.preview, self.result, candidate="C01", **kw)

    def test_wrong_grid_or_target(self):
        record = self.location("画面右侧衣料的底色", point=[24, 55])
        self.assertEqual(record["status"], "protected_or_incompatible_point")
        self.assertFalse(record["candidates"])
        with self.assertRaises(ValueError):
            self.approve()

    def test_no_target_and_no_instruction(self):
        rec = self.location("")
        self.assertEqual(rec["status"], "needs_clarification")
        self.assertFalse((self.preview / "candidate_id.png").exists())

    def test_fresh_review_and_hashes(self):
        report = reading_review.run(self.source, self.atlas, self.audit, None, points=[[29, 74]])
        self.assertFalse(report["authorizes_edit"])
        self.assertEqual(report["points"][0]["xy"], [29, 74])
        result = reading_review.load_review(self.reader.view, self.audit)
        self.assertEqual(result["priority"].shape, self.raw.shape[:2])
        save(self.audit / "decision.png", np.zeros(self.raw.shape[:2], "u1"))
        with self.assertRaisesRegex(ValueError, "Changed reading review"):
            reading_review.load_review(self.reader.view, self.audit)

    def test_no_mismatched_half_inventory(self):
        with self.assertRaises(ValueError):
            reading_review.run(self.source, self.atlas, self.audit, None, cached=self.atlas)
        self.assertFalse(self.audit.exists())

    def test_missing_sampling_point_is_not_an_entire_garment(self):
        record = self.location("修复衣料上的异色块")
        self.assertEqual(record["status"], "needs_colour_sample")
        self.assertFalse(record["candidates"])

    def test_colour_spot_and_inner_hole(self):
        rec = self.location("修复画面右侧衣服上的色斑", point=[93, 109])
        self.assertEqual(rec["status"], "needs_confirmation")
        mask = plane(self.preview / "candidate_id.png") > 0
        self.assertTrue(mask[109, 93])
        self.assertFalse(mask[111, 96])
        self.assertFalse(mask[:, :65].any())
        self.assertEqual(rec["candidates"][0]["pixels"], 132)
        request = self.approve()
        self.assertTrue(np.array_equal(plane(self.result / "allowed.png") > 0, mask))
        self.assertEqual(request["crop"], [87, 104, 105, 122])
        self.assertFalse((self.result / "result.png").exists())

    def test_select_cannot_exceed_the_visible_circle(self):
        rec = self.location("看一下衣服", circle=[105, 110, 14])
        self.assertFalse(rec["authorizes_edit"])
        self.assertGreater(rec["candidates"][0]["pixels"], 0)
        m = plane(self.preview / "candidate_id.png") > 0
        self.assertFalse((m & (plane(self.preview / "scope.png") == 0)).any())
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.approve()

    def test_ambiguous_side_demands_clarification(self):
        rec = self.location("修复左边红发的白线")
        self.assertEqual(rec["status"], "needs_clarification")
        with self.assertRaisesRegex(ValueError, "Resolve"):
            self.approve(confirm_light=True)

    def test_protected_target_cannot_be_resurrected(self):
        protected = self.root / "protected.png"
        save(protected, np.uint8(self.raw[:, :, 0] == 65) * 255)
        picker = locate.Locator(self.source, self.atlas, protect=protected)
        rec = picker.run(self.preview, locate.options("清理衣服异色", point=[92, 110]))
        self.assertFalse(rec["candidates"])
        with self.assertRaises(ValueError):
            self.approve()

    def test_tampered_preview_and_rehashed_index(self):
        self.location("修复衣服色斑", point=[93, 109])
        image = self.preview / "candidate_id.png"
        mask = plane(image).copy()
        mask[110, 21] = 1
        save(image, mask)
        with self.assertRaisesRegex(ValueError, "preview changed"):
            self.approve()
        manifest = self.preview / "location.json"
        record = read(manifest)
        record["files"][image.name] = digest(image)
        write(manifest, record)
        with self.assertRaisesRegex(ValueError, "stored candidate"):
            self.approve()
        self.assertFalse(self.result.exists())

    def test_white_stroke_requires_separate_confirmation(self):
        rec = self.location("移除画面左侧红发白线", circle=[29, 78, 20])
        self.assertTrue(rec["candidates"])
        with self.assertRaises(ValueError):
            self.approve()
        self.assertFalse(self.result.exists())

    def test_separate_light_island_is_not_an_automatic_error(self):
        self.assertEqual(self.reader.evidence["decision"][72, 29], 2)
        self.assertEqual(self.reader.view["paint"][72, 29], 1)
        self.assertTrue(self.reader.evidence["paint_alert"][72, 29] & 128)
        rec = self.location("去掉画面左侧红发白线", circle=[29, 78, 23])
        self.assertEqual(rec["candidates"][0]["anchor"]["cue"], "possible_light_mark_read_as_base")
        with self.assertRaises(ValueError):
            self.approve(confirm_light=True)

    def test_grid_and_original_are_not_interchangeable(self):
        self.location("修复衣服色斑", point=[93, 109])
        record = read(self.preview / "location.json")
        record["options"]["point"] = [31, 60]
        write(self.preview / "location.json", record)
        with self.assertRaises(ValueError):
            self.approve()

    def test_changing_protection_cannot_approve_an_old_candidate(self):
        self.location("修复衣服色斑", point=[93, 109])
        guard = self.root / "new-protection.png"
        save(guard, np.zeros(self.raw.shape[:2], "u1"))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.approve(protect=guard)

    def test_partial_stroke_not_confirmable(self):
        rec = self.location("移除画面左侧红发白线", circle=[29, 78, 6])
        self.assertTrue(rec["candidates"][0]["stroke"]["partial"])
        with self.assertRaises(ValueError):
            self.approve(confirm_light=True)

    def test_bad_runs_never_expand_selection(self):
        mask = np.eye(8, dtype=bool)
        self.assertTrue(np.array_equal(repair._clip_to_runs(mask, [[i, 0, 8] for i in range(8)]), mask))
        for invalid in (
            [],
            [[1, 4, 3]],
            [[2, 1, 6], [2, 5, 7]],
            [[0, -1, 5]],
            [[True, 0, 5]],
            [[0, 4, 8], [0, 1, 3]],
        ):
            with self.assertRaises(ValueError):
                repair._clip_to_runs(mask, invalid)


if __name__ == "__main__":
    unittest.main()
