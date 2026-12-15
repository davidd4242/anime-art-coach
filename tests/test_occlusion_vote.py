import copy
import itertools
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.occlusion_cues import measure
from character_kit.occlusion_vote import adjudicate


def _row(parts=(1, 2), box=(0, 0, 20, 20), host=None, host_source=None, **kw):
    row = {
        "parts": list(parts),
        "banks": [[box[0] + 5, box[1] + 5], [box[0] + 5, box[1] + 6]],
        "box": list(box),
        "samples": 40,
        "paired": 30,
        "delta_e": 12.0,
        "same": 0.1,
        "ink": 0.6,
        "step": 0.0,
        "consensus": 0.5,
        "noise": 0.01,
        "evidence": {"previous": None, "host": host, "curve": None, "host_source": host_source},
    }
    row.update(kw)
    return row


CLEAR_A = {"step": 0.08, "consensus": 0.95}  # depth term +3.02 (strong, toward the first part)
CLEAR_B = {"step": -0.08, "consensus": 0.95}  # -3.02
SOFT_A = {"step": 0.03, "consensus": 0.8}  # +2.02
WEAK_B = {"step": -0.03, "consensus": 0.66}  # -1.08 (notable, below the decision bar)
BLURRED = {"same": 0.9, "delta_e": 2.5, "ink": 0.1}  # unlined, same-coloured boundary
BOX2 = (40, 0, 60, 20)


def _cue(front, confidence=0.9, scales=2, support=12, reason="ink_t_termination"):
    return {
        "front": front,
        "confidence": confidence,
        "support": support,
        "scales": scales,
        "reason": reason,
    }


def _abstain(reason):
    return {"front": None, "confidence": 0.0, "support": 0, "scales": 0, "reason": reason}


class AdjudicateTest(unittest.TestCase):
    def test_strong_depth_decides_without_previous(self):
        out = adjudicate([1, 2], None, [_row(**CLEAR_A)], None, [])
        self.assertEqual(
            (out["front"], out["reason"], out["sources"], out["conflict"]), (1, "local", ["depth"], False)
        )
        self.assertGreater(out["confidence"], 0.9)
        json.dumps(out)

    def test_row_order_and_duplicates_do_not_change_the_result(self):
        rows = [_row(**CLEAR_A), _row(box=BOX2, **SOFT_A), _row(box=(0, 40, 20, 60), **CLEAR_A)]
        cue = _cue(1)
        base = adjudicate([1, 2], None, rows, cue, None)
        for perm in itertools.permutations(rows):
            self.assertEqual(adjudicate([1, 2], None, list(perm), cue, None), base)
        self.assertEqual(adjudicate([1, 2], None, rows * 3, cue, None), base)

    def test_same_source_counts_once(self):
        alone = adjudicate([1, 2], None, [_row(**CLEAR_A)], None, None)
        more = adjudicate([1, 2], None, [_row(**CLEAR_A), _row(box=BOX2, **SOFT_A)], None, None)
        self.assertEqual(more, alone)

    def test_inherited_fields_and_verdict_are_not_evidence(self):
        row = _row(host=1, host_source="reference")
        row["evidence"].update(previous=1, curve=1)
        row["verdict"] = {
            "front": 1,
            "confidence": 0.9,
            "reason": "kept_previous",
            "sources": ["previous", "prior"],
        }
        out = adjudicate([1, 2], None, [row], None, None)
        self.assertEqual((out["front"], out["reason"], out["sources"]), (None, "no_local_evidence", []))

    def test_physical_host_counts(self):
        for source in ("physical", "both"):
            out = adjudicate([1, 5], None, [_row(parts=(1, 5), host=1, host_source=source)], None, None)
            self.assertEqual((out["front"], out["sources"]), (5, ["host"]), source)

    def test_previous_never_adds_weight(self):
        kept = adjudicate([1, 2], 1, [_row()], None, None)
        self.assertEqual((kept["front"], kept["reason"], kept["confidence"]), (1, "kept_previous", 0.5))
        fresh = adjudicate([1, 2], None, [_row(**CLEAR_A)], None, None)
        confirmed = adjudicate([1, 2], 1, [_row(**CLEAR_A)], None, None)
        self.assertEqual(confirmed["reason"], "confirmed_previous")
        self.assertEqual(confirmed["confidence"], fresh["confidence"])

    def test_two_strong_independent_sources_overturn_previous(self):
        out = adjudicate([1, 2], 1, [_row(**CLEAR_B)], _cue(2), None)
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (2, "overturned_previous", True))
        self.assertEqual(out["sources"], ["depth", "cue"])
        self.assertTrue(0.8 < out["confidence"] < 0.86)

    def test_single_strong_counter_source_returns_undecided(self):
        out = adjudicate([1, 2], 1, [_row(**CLEAR_B)], None, None)
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (None, "reverted_unknown", True))

    def test_weak_counter_evidence_is_only_a_contest(self):
        out = adjudicate([1, 2], 1, [_row(**WEAK_B)], None, None)
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (1, "kept_previous_contested", True))
        self.assertLess(out["confidence"], 0.5)

    def test_conflicting_measurements_do_not_guess_whichever_row_is_first(self):
        rows = [_row(**CLEAR_A), _row(box=BOX2, **CLEAR_B)]
        for previous in (None, 1, 2):
            for order in (rows, rows[::-1]):
                out = adjudicate([1, 2], previous, order, None, None)
                self.assertEqual(
                    (out["front"], out["reason"], out["conflict"]), (None, "measurement_conflict", True)
                )
        out = adjudicate([1, 2], 2, [_row(**CLEAR_A)], _cue(2), None)
        self.assertEqual((out["front"], out["sources"]), (None, ["depth", "cue"]))

    def test_swapping_parts_keeps_the_same_physical_answer(self):
        rows, cue = [_row(**CLEAR_B)], _cue(2)
        self.assertEqual(adjudicate([1, 2], 1, rows, cue, None), adjudicate([2, 1], 1, rows, cue, None))
        flipped = _row(parts=(2, 1), step=-0.08, consensus=0.95)
        self.assertEqual(adjudicate([1, 2], None, [flipped], None, None)["front"], 1)
        self.assertEqual(adjudicate([2, 1], None, [flipped], None, None)["front"], 1)

    def test_prior_alone_cannot_decide(self):
        layers = [{"front": "hair", "back": "face", "strength": "clear"}]
        out = adjudicate([1, 2], None, [_row()], None, layers)
        self.assertEqual((out["front"], out["reason"]), (None, "no_local_evidence"))

    def test_cue_needs_two_scales_a_named_part_and_notable_weight(self):
        for cue in (_cue(1, scales=1), _cue(1, confidence=0.1), _cue(3), _cue(None), _abstain("x_crossing")):
            out = adjudicate([1, 2], None, [_row()], cue, None)
            self.assertEqual((out["front"], out["reason"]), (None, "no_local_evidence"), cue)
        out = adjudicate([1, 2], None, [_row()], _cue(2), None)
        self.assertEqual((out["front"], out["sources"]), (2, ["cue"]))

    def test_weak_cue_cannot_decide_but_still_contests(self):
        out = adjudicate([1, 2], None, [_row()], _cue(2, confidence=0.45), None)
        self.assertEqual((out["front"], out["reason"], out["sources"]), (None, "weak_evidence", ["cue"]))
        out = adjudicate([1, 2], None, [_row(**CLEAR_A)], _cue(2, confidence=0.45), None)
        self.assertEqual((out["front"], out["reason"]), (None, "measurement_conflict"))

    def test_lineless_material_cue_only_supports(self):
        material = _cue(1, confidence=0.95, scales=3, reason="material_t_termination")
        out = adjudicate([1, 2], None, [_row()], material, None)
        self.assertEqual((out["front"], out["reason"]), (None, "weak_evidence"))
        out = adjudicate([1, 2], 2, [_row()], material, None)
        self.assertEqual((out["front"], out["reason"]), (2, "kept_previous_contested"))
        out = adjudicate([1, 2], None, [_row(**SOFT_A)], material, None)
        self.assertEqual((out["front"], out["sources"]), (1, ["depth", "cue"]))

    def test_competing_cue_is_a_conflict(self):
        for reason in ("competing_evidence", "competing_scales"):
            out = adjudicate([1, 2], 1, [_row(**CLEAR_A)], _abstain(reason), None)
            self.assertEqual(
                (out["front"], out["reason"], out["conflict"]), (None, "measurement_conflict", True)
            )

    def test_blurred_depth_alone_is_ambiguous(self):
        out = adjudicate([1, 2], None, [_row(**CLEAR_A, **BLURRED)], None, None)
        self.assertEqual((out["front"], out["reason"]), (None, "ambiguous_edge"))
        out = adjudicate([1, 2], 2, [_row(**CLEAR_A, **BLURRED)], None, None)
        self.assertEqual((out["front"], out["reason"]), (2, "kept_previous_contested"))
        out = adjudicate([1, 2], None, [_row(**CLEAR_A, **BLURRED)], _cue(1), None)
        self.assertEqual((out["front"], out["sources"]), (1, ["depth", "cue"]))

    def test_no_contact(self):
        self.assertEqual(adjudicate([1, 2], 1, [], None, None)["reason"], "no_contact")
        out = adjudicate([1, 2], 1, [_row(samples=2, **CLEAR_B)], None, None)
        self.assertEqual((out["front"], out["reason"]), (None, "no_contact"))

    def test_invalid_inputs(self):
        for args in (
            ([1, 1], None, []),
            ([1, True], None, []),
            ([1, 2], 3, []),
            ([1, 2], True, []),
            ([1, 2], None, [_row(parts=(1, 3))]),
            ([1, 2], None, "rows"),
        ):
            with self.assertRaises(ValueError):
                adjudicate(*args, None, None)

    def test_inputs_are_not_modified(self):
        rows, cue = [_row(**CLEAR_B), _row(box=BOX2, **WEAK_B)], _cue(2)
        before = copy.deepcopy((rows, cue))
        adjudicate([1, 2], 1, rows, cue, [])
        self.assertEqual((rows, cue), before)


class JointWithOcclusionCuesTest(unittest.TestCase):
    """occlusion_cues.measure output fed straight into adjudicate (synthetic inked T, part 4 in front)."""

    @staticmethod
    def _scene(t_junction=True):
        size, pw = 140, 3.0
        ys, xs = np.mgrid[0:size, 0:size]
        cx, cy = xs - 70.0, ys - 70.0
        if t_junction:
            owners = np.where(cy < 0.0, 4, np.where(cx < 0.0, 11, 17)).astype(np.uint16)
            ink = (np.abs(cy) <= pw / 2.0) | ((np.abs(cx) <= pw / 2.0) & (cy >= 0.0))
        else:  # plain straight two-way boundary: no termination evidence either way
            owners = np.where(cy < 0.0, 4, 11).astype(np.uint16)
            ink = np.abs(cy + 0.5) <= pw / 2.0
        lab = np.full((size, size, 3), (62.0, 0.0, 0.0), dtype=np.float32)
        return measure(owners, lab, ink, [4, 11], [[58.0, 66.0], [58.0, 74.0]], pw)

    def test_cue_and_depth_agree_and_overturn_a_wrong_previous(self):
        cue = self._scene()
        self.assertEqual(cue["front"], 4, cue)
        self.assertGreaterEqual(cue["scales"], 2, cue)
        depth = _row(parts=(4, 11), **CLEAR_A)  # depth also says 4 is nearer
        out = adjudicate([11, 4], 11, [depth], cue, None)
        self.assertEqual(
            (out["front"], out["reason"], out["sources"]), (4, "overturned_previous", ["depth", "cue"])
        )
        self.assertEqual(out, adjudicate([4, 11], 11, [depth, depth], cue, None))

    def test_cue_against_depth_is_left_undecided(self):
        cue = self._scene()
        out = adjudicate([4, 11], 4, [_row(parts=(4, 11), **CLEAR_B)], cue, None)
        self.assertEqual((out["front"], out["reason"], out["conflict"]), (None, "measurement_conflict", True))

    def test_abstaining_cue_on_a_plain_boundary_adds_nothing(self):
        cue = self._scene(t_junction=False)
        self.assertIsNone(cue["front"], cue)
        out = adjudicate([4, 11], 11, [_row(parts=(4, 11))], cue, None)
        self.assertEqual((out["front"], out["reason"], out["sources"]), (11, "kept_previous", ["previous"]))


if __name__ == "__main__":
    unittest.main()
