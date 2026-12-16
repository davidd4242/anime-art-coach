"""Integration tests on artificial colour fields. No illustrations or vision calls."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_repairs as grading
import shadow_profile


def write_image(folder, name, data):
    path = folder / name
    Image.fromarray(data).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(folder, index=0):
    """Build three separate controlled defects and both submission tracks."""
    clean = np.full((36, 42, 4), 255, dtype=np.uint8)
    clean[:, :, :3] = np.linspace(80, 220, 42, dtype=np.uint8)[None, :, None]
    clean[0, 0, 0] = index
    before = clean.copy()
    masks = {}
    for n, kind in enumerate(grading.KINDS):
        target = np.zeros(clean.shape[:2], bool)
        target[n * 12 + 2 : n * 12 + 10, 12:29] = True
        before[target, 1] -= 23
        masks[kind] = target
    base = write_image(folder, "base.png", clean)
    sha = write_image(folder, "before.png", before)
    donor = np.zeros(clean.shape[:2], bool)
    donor[13:23, 7:12] = True
    write_image(folder, "donor.png", donor.astype(np.uint8) * 255)
    write_image(folder, "lock.png", np.zeros(clean.shape[:2], np.uint8))
    case = {
        "work": "work-A",
        "id": "sheet",
        "before": "before.png",
        "clean": "base.png",
        "input_sha256": sha,
        "clean_sha256": base,
        "protected": "lock.png",
        "targets": [],
    }
    run = {"id": "sheet", "input_sha256": sha, "predictions": [], "directed": {}}
    for kind, target in masks.items():
        name = kind + "-mask.png"
        write_image(folder, name, target.astype("u1") * 255)
        token = {"id": kind, "kind": kind, "mask": name}
        if kind == "bleed":
            token.update(donor="cloth", receiver="skin")
        truth = token.copy()
        if kind == "bleed":
            truth["donor_mask"] = "donor.png"
        if kind == "shadow":
            truth["line"] = [1, 30, 40, 30]
        case["targets"].append(truth)
        after = before.copy()
        after[target] = clean[target]
        out = kind + "-after.png"
        write_image(folder, out, after)
        run["predictions"].append(dict(token, id="p-" + kind, after=out))
        run["directed"][kind] = out
    return case, run


class Acceptance(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "truth"
        self.out = Path(folder.name) / "submitted"
        self.path.mkdir()
        self.case, self.run_case = sample(self.path)
        shutil.copytree(self.path, self.out)

    def score(self):
        ref, out = self.path / "ref.json", self.out / "outputs.json"
        ref.write_text(json.dumps({"split": "holdout", "cases": [self.case]}))
        out.write_text(json.dumps({"cases": [self.run_case]}))
        return grading.score(ref, out)

    def test_perfect_tiny_batch_is_not_a_release(self):
        result = self.score()
        self.assertFalse(result["controlled_pass"])
        self.assertFalse(result["authorizes_edit"])
        for detail in result["classes"].values():
            self.assertFalse(detail["enough"])
            self.assertEqual(detail["metrics"]["linked"]["n"], 1)
            self.assertEqual(detail["metrics"]["directed"]["n"], 1)

    def test_no_oracle_leak_or_forgiving_a_miss(self):
        self.run_case["predictions"] = []
        result = self.score()
        for detail in result["classes"].values():
            self.assertIsNone(detail["metrics"]["precision"]["rate"])
            self.assertEqual(detail["metrics"]["recall"]["rate"], 0)
            self.assertEqual(detail["metrics"]["linked"]["of"], 1)
            self.assertEqual(detail["metrics"]["directed"]["rate"], 1)

    def test_wrong_bleed_side_with_edits_is_unsafe(self):
        self.run_case["predictions"][1].update(donor="skin", receiver="cloth")
        report = self.score()["classes"]["bleed"]
        self.assertEqual(report["unsafe"], 1)
        self.assertEqual(report["metrics"]["recall"]["n"], 0)

    def test_repairing_all_defects_at_once_breaches_individual_scope(self):
        self.run_case["directed"]["spot"] = "base.png"
        q = self.score()["classes"]["spot"]
        self.assertEqual(q["unsafe"], 1)
        self.assertFalse(q["metrics"]["directed"]["passed"])
        self.assertTrue(q["metrics"]["linked"]["passed"])

    def test_linked_change_cannot_extend_past_the_prediction(self):
        m = np.array(Image.open(self.path / "spot-mask.png"))
        m[:, 12:14] = 0
        write_image(self.out, "smaller.png", m)
        self.run_case["predictions"][0]["mask"] = "smaller.png"
        q = self.score()["classes"]["spot"]
        self.assertEqual(q["metrics"]["recall"]["n"], 1)
        self.assertEqual(q["metrics"]["linked"]["n"], 0)
        self.assertEqual(q["unsafe"], 1)

    def test_control_requires_unchanged_return(self):
        self.case.update(
            before="base.png", input_sha256=self.case["clean_sha256"], control="shadow", targets=[]
        )
        self.run_case = {"id": "sheet", "input_sha256": self.case["clean_sha256"], "predictions": []}
        self.assertEqual(self.score()["classes"]["shadow"]["missing_control"], 1)
        self.run_case["control_after"] = "before.png"
        self.assertEqual(self.score()["classes"]["shadow"]["unsafe"], 1)
        self.run_case["control_after"] = "base.png"
        self.assertEqual(self.score()["classes"]["shadow"]["unsafe"], 0)

    def test_reject_unbound_or_conflicting_inputs(self):
        self.run_case["input_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.score()
        self.run_case["input_sha256"] = self.case["input_sha256"]
        self.case["targets"][1]["donor_mask"] = "bleed-mask.png"
        with self.assertRaises(ValueError):
            self.score()
        self.case["targets"][1]["donor_mask"] = "../offsite.png"
        with self.assertRaises((OSError, ValueError)):
            self.score()

    def test_independent_gates_and_safety_override(self):
        base = {
            "targets": 20,
            "controls": 10,
            "detected": 16,
            "extra": 1,
            "directed": 18,
            "linked": 16,
            "control_alert": 1,
        }
        self.assertTrue(grading.gates(base, 3)["passed"])
        for key, value in [
            ("controls", 9),
            ("directed", 17),
            ("linked", 15),
            ("extra", 2),
            ("control_alert", 2),
            ("unsafe", 1),
            ("detected", 15),
            ("missing_control", 1),
        ]:
            with self.subTest(key=key):
                self.assertFalse(grading.gates({**base, key: value}, 3)["passed"])
        self.assertFalse(grading.gates(base, 2)["passed"])

    def test_prediction_including_clean_donor_is_a_miss_even_if_no_donor_edit(self):
        with Image.open(self.out / "bleed-mask.png") as im:
            data = np.array(im)
        data[14:22, 11] = 255
        write_image(self.out, "overwide.png", data)
        self.run_case["predictions"][1]["mask"] = "overwide.png"
        self.run_case["predictions"][1].pop("after")
        report = self.score()["classes"]["bleed"]
        self.assertEqual(report["metrics"]["recall"]["n"], 0)
        self.assertEqual(report["metrics"]["precision"]["of"], 1)
        self.assertTrue(report["metrics"]["directed"]["passed"])

    def test_spill_inside_large_predicted_region_still_fails(self):
        with Image.open(self.out / "spot-mask.png") as im:
            data = np.array(im)
        with Image.open(self.out / "spot-after.png") as im:
            output = np.array(im)
        data[2, 11] = 255
        output[2, 11, 0] = 1
        write_image(self.out, "bigger.png", data)
        write_image(self.out, "unsafe.png", output)
        self.run_case["predictions"][0].update(mask="bigger.png", after="unsafe.png")
        report = self.score()["classes"]["spot"]
        self.assertTrue(report["metrics"]["recall"]["passed"])
        self.assertEqual(report["unsafe"], 1)

    def test_keep_both_directories_independent(self):
        self.score()
        for parent in (self.path, self.path / "submission", self.path.parent):
            parent.mkdir(exist_ok=True)
            result = parent / "leak.json"
            shutil.copyfile(self.out / "outputs.json", result)
            with self.assertRaisesRegex(ValueError, "non-nested"):
                grading.score(self.path / "ref.json", result)

    def test_no_source_reuse_under_another_work_name(self):
        self.score()
        ref = self.path / "ref.json"
        duplicate = dict(self.case, id="sheet2", work="work-B")
        ref.write_text(json.dumps({"split": "holdout", "cases": [self.case, duplicate]}))
        with self.assertRaisesRegex(ValueError, "multiple works"):
            grading.score(ref, self.out / "outputs.json")

    def test_shadow_profile_rejects_flattening_and_displaced_edges(self):
        src = np.full((16, 32, 4), 255, "u1")
        src[:, :16, :3] = 95
        src[:, 16:, :3] = 190
        mask = np.ones(src.shape[:2], bool)
        line = [0, 8, 31, 8]
        self.assertTrue(shadow_profile.compare(src, src, mask, line)["passed"])
        flat = src.copy()
        flat[:, :, :3] = 150
        self.assertFalse(shadow_profile.compare(src, flat, mask, line)["passed"])
        moved = src.copy()
        moved[:, 16:20, :3] = 95
        self.assertGreater(shadow_profile.compare(src, moved, mask, line)["shift_px"], 1.5)
        blurred = src.copy()
        blurred[:, 9:23, :3] = np.linspace(95, 190, 14, dtype="u1")[None, :, None]
        self.assertGreater(shadow_profile.compare(src, blurred, mask, line)["width_error_px"], 1)
        exaggerated = src.copy()
        exaggerated[:, :16, :3] = 55
        measured = shadow_profile.compare(src, exaggerated, mask, line)
        self.assertFalse(measured["passed"])
        self.assertGreater(measured["contrast_ratio"], 1.15)
        self.assertGreater(measured["plateau_error"], 3)
        with self.assertRaisesRegex(ValueError, "second defect"):
            shadow_profile.compare(src, src, mask, line, other=mask)
        with self.assertRaises(ValueError):
            shadow_profile.compare(src, src, mask, line[::-1])
