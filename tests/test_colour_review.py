"""End-to-end constraints on multi-view review and local trial selection."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import svg_repair
from character_kit import colour_cards as cards
from character_kit import colour_jobs as jobs
from character_kit import colour_review as review
from character_kit import colour_ruling as ruling
from character_kit import colour_trials as trials
from character_kit import (
    colourspace,
    pigment_light,
    shade_planes,
    stroke_support,
)
from character_kit.pigment_scan import Frame


def bright_tint():
    y, x = np.indices((116, 127))
    rgba = np.empty((116, 127, 4), "u1")
    rgba[:] = (198, 138, 116, 255)
    rgba[..., 0] += np.uint8(y // 12)
    mask = (x - 64) ** 2 + (y - 52) ** 2 < 100
    rgba[mask, 1] -= 20
    rgba[mask, 2] += 11
    rr = {
        "mask": mask[43:62, 55:74],
        "core": mask[43:62, 55:74].copy(),
        "box": [55, 43, 74, 62],
        "kind": "spot",
        "probabilities": {"spot": 0.99, "shadow": 0.01, "bleed": 0.0},
        "source": "plateau",
        "confidence": 0.998,
        "review_only": True,
        "donor_xy": None,
        "receiver_xy": None,
        "evidence": {},
    }
    return rgba, mask, review.inspect(Frame.read(rgba), rgba, rr)


def ballot(label, issue="spot", confidence="high"):
    data = cards.template(label)
    data["decisions"][0].update(
        surface="skin",
        issue=issue,
        light="lit",
        confidence=confidence,
        reason="孤立异色，不随皮肤的明暗变化。",
    )
    return data


class VisualReview(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.im, self.mask, self.row = bright_tint()
        self.src = self.root / "src.png"
        Image.fromarray(self.im).save(self.src)
        self.stamp = jobs.observe.digest(self.src)
        self.cards = self.root / "cards"
        self.out = self.root / "output"
        self.chosen = self.root / "answers.json"
        self.label, self.raw = cards.packet(self.im, self.stamp, [self.row])
        self.key = self.label["items"][0]["id"]
        cards.save_packet(self.cards, self.label, self.raw)

    def test_question_set_omits_prediction_and_auth(self):
        self.assertFalse(self.label["authorizes_edit"])
        self.assertEqual(set(self.label["items"][0]), {"id", "ask", "card_sha256"})
        self.assertNotIn("probabilities", json.dumps(self.label))
        with Image.open(self.cards / (self.key + ".png")) as img:
            self.assertEqual(img.size, (1276, 386))
        new = {**self.row, "kind": "shadow"}
        alt, raw = cards.packet(self.im, self.stamp, [new])
        self.assertNotEqual(self.label["batch_id"], alt["batch_id"])
        self.assertEqual(list(self.raw.values()), list(raw.values()))

    def test_altered_question_or_source_fails(self):
        (self.cards / (self.key + ".png")).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cards.verify(self.cards, self.im, self.stamp, [self.row])
        with self.assertRaises(ValueError):
            cards.verify(self.cards, self.im, "other", [self.row])

    def test_visual_veto_low_confidence_and_no_vote(self):
        for issue, confidence, want in [
            ("intent", "high", "protect"),
            ("spot", "low", "review"),
            ("uncertain", "high", "review"),
            ("bleed", "high", "review"),
            ("spot", "high", "ready"),
        ]:
            with self.subTest(issue=issue, confidence=confidence):
                val = ruling.apply_votes([self.row], self.label, ballot(self.label, issue, confidence))[0]
                self.assertEqual(val["state"], want)
        self.assertEqual(ruling.apply_votes([self.row], self.label)[0]["state"], "review")

    def test_shape_of_stain_and_sampling_layer_are_separate(self):
        row = copy.deepcopy(self.row)
        row.update(
            kind="shadow", review_only=False, probabilities={"shadow": 0.99, "spot": 0.01, "bleed": 0.0}
        )
        row["evidence"]["shade"] = {"shadow": True}
        answer = ballot(self.label)["decisions"][0]
        answer.update(issue="spot", light="shade")
        kind, state, why = review.decide(row, answer)
        self.assertEqual((kind, state), ("shadow", "ready"))
        self.assertEqual(why, "visual_anomaly_with_physical_layer")
        row.update(review_only=True)
        row["layers"]["pigment"]["kind"] = "intent"
        self.assertEqual(review.decide(row, answer)[1], "review")
        answer.update(issue="intent")
        self.assertEqual(review.decide(row, answer)[1], "protect")

    def test_credible_two_bank_mixture_and_vetoes(self):
        row = copy.deepcopy(self.row)
        row.update(
            kind="bleed",
            probabilities={"shadow": 0.0, "spot": 0.1, "bleed": 0.99},
            donor_xy=[44, 35],
            receiver_xy=[39, 35],
        )
        row["layers"].update(
            crossing={"state": "separate", "reason": "detached_from_donor"},
            mixing={"supported": True, "fraction": 0.97, "axis_fraction": 0.99, "median_alpha": 0.45},
        )
        row["evidence"]["intent"] = {"reason": "isolated_spot"}
        answer = ballot(self.label, "shadow", "medium")["decisions"][0]
        answer["light"] = "shade"
        self.assertEqual(review.decide(row, answer)[:2], ("bleed", "ready"))
        for veto in ["reversed_direction", "closed_outline", "parallel_shadow", "foreign_colour"]:
            row["layers"]["crossing"]["reason"] = veto
            self.assertEqual(review.decide(row, answer)[1], "review")
        row["layers"]["crossing"]["reason"] = "detached_from_donor"
        row["layers"]["mixing"]["fraction"] = 0.05
        self.assertEqual(review.decide(row, answer)[1], "review")

    def test_proposal_cannot_replace_a_judgement(self):
        with self.assertRaises(ValueError):
            jobs.fix(self.src, self.out, candidate=self.key, review_dir=self.root, proposal=self.root)

    def test_inconsistent_light_or_unstable_boundary_cannot_be_promoted(self):
        row = copy.deepcopy(self.row)
        answer = ballot(self.label)["decisions"][0]
        answer["light"] = "shade"
        row["evidence"]["shade"] = {"shadow": True}
        row["probabilities"]["spot"] = 0.7
        row["layers"]["lighting"]["supported"] = True
        row["layers"]["shading_fraction"] = 0.99
        self.assertEqual(review.decide(row, answer)[1:], ("review", "ambiguous_dark_bank"))
        row["kind"] = "shadow"
        row["probabilities"]["shadow"] = 0.93
        row["layers"]["lighting"]["supported"] = False
        row["layers"]["pigment"]["anomaly"] = 0.4
        self.assertEqual(review.decide(row, answer)[1:], ("review", "unconfirmed_shadow_layer"))
        row["kind"] = answer["issue"] = "bleed"
        row.update(donor_xy=[40, 41], receiver_xy=[78, 75])
        row["layers"]["mixing"] = {"score": 0.12}
        row["layers"]["crossing"]["reason"] = "mixed_profiles"
        self.assertEqual(review.decide(row, answer)[1:], ("review", "ambiguous_source_at_shadow"))

    def test_a_vote_never_unlocks_a_highlight_or_enlarges_a_mask(self):
        r = copy.deepcopy(self.row)
        r["evidence"]["intent"] = {"reason": "aligned_highlight_group"}
        self.assertEqual(review.decide(r, ballot(self.label)["decisions"][0])[1], "review")
        data = ballot(self.label)
        data["decisions"][0]["mask"] = [[10, 12]]
        with self.assertRaises(ValueError):
            ruling.apply_votes([self.row], self.label, data)
        altered = copy.deepcopy(self.row)
        altered["core"][9, 9] = False
        with self.assertRaises(ValueError):
            ruling.apply_votes([altered], self.label, ballot(self.label))

    def test_cli_replay_and_mask_lock(self):
        self.chosen.write_text(json.dumps(ballot(self.label)))
        with patch.object(review, "find", return_value=[self.row]):
            result = ruling.judge(self.src, self.cards, self.out, answers=self.chosen)
            self.assertEqual(result["summary"]["ready"], 1)
            self.assertFalse((self.out / "result.png").exists())
            d = self.root / "repair"
            lock = np.zeros_like(self.mask, "u1")
            lock[48:52, 61:65] = 255
            Image.fromarray(lock).save(self.root / "guard.png")
            info = jobs.fix(
                self.src, d, candidate=self.key, review_dir=self.out, edit_lock=self.root / "guard.png"
            )
            fixed = colourspace.load(d / "result.png").rgba
            svg = svg_repair.render((d / "overlay.svg").read_text())
            self.assertTrue(info["scope_verified"])
            self.assertGreater(info["changed"], 0)
            self.assertTrue(info["trials"])
            np.testing.assert_array_equal(fixed[~self.mask | (lock > 0)], self.im[~self.mask | (lock > 0)])
            np.testing.assert_array_equal((fixed != self.im).any(2), svg[..., 3] > 0)
            self.assertEqual(self.stamp, jobs.observe.digest(self.src))
            self.assertTrue((self.out / self.key / "darkness.png").is_file())

    def test_altered_ruling_still_fails_if_record_digest_recomputed(self):
        with patch.object(review, "find", return_value=[self.row]):
            ruling.judge(self.src, self.cards, self.out, offline=True)
            doc = self.out / "judgement.json"
            obj = json.loads(doc.read_text())
            with self.assertRaises(ValueError):
                ruling.selected(self.im, self.stamp, self.out, self.key)
            for k, v in [("state", "ready"), ("box", [0, 0, 90, 90]), ("new_field", "test")]:
                payload = copy.deepcopy(obj)
                payload["entries"][0][k] = v
                del payload["record_sha256"]
                payload["record_sha256"] = cards._digest(payload)
                doc.write_text(json.dumps(payload))
                with self.assertRaises(ValueError):
                    ruling.selected(self.im, self.stamp, self.out, self.key)

    def test_reject_incompatible_or_overlarge_inputs(self):
        with self.assertRaises(ValueError):
            jobs.fix(self.src, self.out, mask=self.src, kind="spot", review_dir=self.cards)
        self.chosen.write_bytes(b"x" * (2**21 + 1))
        with self.assertRaises(ValueError):
            cards.json_file(self.chosen)

    def test_local_review_transport_uses_validated_image_and_no_paths(self):
        model = {"name": "offline:v1", "digest": "model-fingerprint"}
        answer = ballot(self.label)["decisions"][0]
        del answer["id"]
        response = {"done": True, "message": {"content": json.dumps(answer)}}
        with (
            patch.object(cards.layer_vision, "local_model", return_value=model),
            patch.object(cards.layer_vision, "_local", return_value=response) as call,
        ):
            data, meta = cards.local_votes(self.label, self.raw, model["name"], 11434)
        self.assertEqual(meta["transport"], "loopback")
        self.assertEqual(data["decisions"][0]["id"], self.key)
        self.assertEqual(call.call_args.args[:3], ("POST", "chat", 11434))
        self.assertNotIn(str(self.root), str(call.call_args))

    def test_empty_scene_has_no_questions(self):
        label, raw = cards.packet(self.im, "a" * 64, [])
        self.assertFalse(raw)
        self.assertEqual(ruling.apply_votes([], label, cards.template(label)), [])


class Photometry(unittest.TestCase):
    def test_weak_fringe_can_only_shrink_the_selected_area(self):
        y, x = np.indices((77, 82))
        rgba = np.full((77, 82, 4), [95, 62, 122, 255], np.uint8)
        rgba[..., 1] += np.uint8((x + y) % 5)
        m = (abs(x - 41) < 11) & (abs(y - 35) < 9)
        rgba[m, :3] = [159, 122, 100]
        rgba[35, 31, :3] = [95, 63, 122]
        limited = trials._uncertain_rim(rgba, m, m.copy())
        self.assertFalse(limited[35, 31])
        self.assertTrue(limited[35, 41])
        self.assertFalse((limited & ~m).any())

    def test_shadow_does_not_turn_a_round_spot_into_a_shadow_stain(self):
        yy, xx = np.indices((90, 90))
        lab = np.empty((90, 90, 3), "f")
        lab[:] = [52, 20, 9]
        lab[:, 45:] = [77, 15, 12]
        valid = np.ones_like(xx, bool)
        ink = ~valid
        spot = (xx - 37) ** 2 + (yy - 42) ** 2 < 6**2
        p = shade_planes.analyse(lab, spot, valid, ink, 1.5)
        self.assertTrue(p["supported"], p["reason"])
        lab[spot, 1:] = [-12, 18]
        mark = pigment_light.assess(lab, spot, valid, ink, 1.5, p)
        self.assertNotEqual(mark["kind"], "shadow", mark)

    def test_gamut_mapping_preserves_lightness(self):
        q = np.array([[[40, 140, -78], [88, -47, 115], [12, -110, -90]]], dtype="f")
        actual = colourspace.lab(colourspace.decode(trials._display(q)))
        np.testing.assert_allclose(actual[..., 0], q[..., 0], atol=0.6)

    def test_stroke_trace_checks_half_pixel_and_crossed_ink(self):
        valid = np.ones((16, 16), bool)
        ink = ~valid
        ink[3, 4] = True
        self.assertTrue(stroke_support._step_blocked(2.5, 2.5, 5.5, 5.5, ink, valid)[0])
        self.assertTrue(stroke_support._step_blocked(2.5, 3.0, 5.5, 3.0, ink, valid)[0])
        self.assertFalse(stroke_support._step_blocked(2.5, 7.0, 5.5, 7.0, ink, valid)[0])

    def test_tampered_pixels_are_fatal_even_if_seam_improves(self):
        im, m, _ = bright_tint()
        after = im.copy()
        after[0, 0, 3] = 0
        with self.assertRaises(ValueError):
            trials._verify(Frame.read(im), m, m, im, after, "spot", None)

    def test_linear_inverse_and_joint_comparison_respect_banks(self):
        h, w = 76, 90
        scene = np.full((h, w, 3), [0.76, 0.52, 0.38], "f")
        scene[:, 54:] = [0.13, 0.28, 0.62]
        m = np.zeros((h, w), bool)
        m[20:56, 42:51] = True
        clean = np.rint(colourspace.encode(scene) * 255).astype("u1")
        scene[m] = 0.62 * scene[m] + 0.38 * scene[30, 65]
        image = np.full((h, w, 4), 255, "u1")
        image[..., :3] = np.rint(colourspace.encode(scene) * 255).astype("u1")
        out, info, _ = trials.restore(image, m, "bleed", donor_xy=[62, 34], receiver_xy=[34, 31])
        self.assertIn("linear_unmix", [t["name"] for t in info["trials"]])
        self.assertTrue(info["scope_verified"])
        np.testing.assert_array_equal(image[~m], out[~m])
        self.assertLess(np.median(np.abs(out[m, :3].astype(int) - clean[m])), 3)
        self.assertTrue(all(t["changed"] <= int(m.sum()) for t in info["trials"]))

    def test_coloured_trough_must_end_before_a_continuing_contour(self):
        rgba, mask, _ = bright_tint()
        f = Frame.read(rgba)
        f.ink[:] = False
        f.ink[50:54, 60:68] = True
        drive = np.array([-20.0, 14.0, -8.0])
        f.lab[mask, 0] = 25
        alpha = mask.astype("f")
        info = (f, mask, drive, alpha, np.zeros_like(alpha))
        self.assertEqual(review._dark_fragment(*info).sum(), 32)
        f.ink[50:54, 30:60] = True
        self.assertFalse(review._dark_fragment(*info).any())


if __name__ == "__main__":
    unittest.main()
