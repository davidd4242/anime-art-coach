import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.scene_order import resolve

LABELS = {1: "hair", 2: "face", 3: "cloth", 4: "arm", 5: "trim"}
PROFILE = {
    "layers": [
        {"front": "hair", "back": "face", "strength": "clear"},
        {"front": "cloth", "back": "arm", "strength": "clear"},
    ]
}


def _row(parts=(1, 2), **kw):
    row = {
        "parts": list(parts),
        "banks": [[10, 10], [10, 11]],
        "box": [0, 0, 20, 20],
        "samples": 40,
        "paired": 30,
        "delta_e": 12.0,
        "same": 0.1,
        "ink": 0.6,
        "step": 0.0,
        "consensus": 0.5,
        "noise": 0.01,
    }
    row.update(kw)
    return row


CLEAR_A = {"step": 0.08, "consensus": 0.95}  # a clearly nearer
CLEAR_B = {"step": -0.08, "consensus": 0.95}  # b clearly nearer
SOFT_B = {"step": -0.03, "consensus": 0.8}  # b nearer, below the strong bar
RAMP = {"step": 0.008, "consensus": 0.7}  # residual of a smooth slope


class ResolveTest(unittest.TestCase):
    def one(self, row, labels=LABELS, profile=PROFILE):
        return resolve([row], labels, profile)[0]

    def test_clear_depth_with_and_against_prior(self):
        agree = self.one(_row(**CLEAR_A))
        self.assertEqual((agree["front"], agree["reason"], agree["conflict"]), (1, "local_and_prior", False))
        self.assertEqual(agree["sources"], ["depth", "prior"])
        self.assertGreater(agree["confidence"], 0.9)
        against = self.one(_row(**CLEAR_B))
        self.assertEqual(
            (against["front"], against["reason"], against["conflict"]), (2, "local_overrides_prior", True)
        )
        self.assertEqual(against["sources"], ["depth"])

    def test_moderate_contradiction_of_prior_is_not_forced(self):
        result = self.one(_row(**SOFT_B))
        self.assertEqual(
            (result["front"], result["reason"], result["conflict"]), (None, "prior_conflict", True)
        )

    def test_flat_slope_and_noisy_step_leave_only_the_prior(self):
        for name, kw in {"ramp": RAMP, "noisy": {"step": 0.05, "consensus": 0.9, "noise": 0.08}}.items():
            with self.subTest(name):
                result = self.one(_row(**kw))
                self.assertEqual((result["front"], result["reason"]), (None, "prior_only"))
                self.assertEqual(result["confidence"], 0.0)
        self.assertEqual(self.one(_row(**RAMP), labels={})["reason"], "no_local_evidence")

    def test_previous_verdict_is_kept_corrected_or_contested(self):
        corrected = self.one(_row(previous=2, **CLEAR_A))
        self.assertEqual(
            (corrected["front"], corrected["reason"], corrected["conflict"]), (1, "corrected_previous", True)
        )
        contested = self.one(_row(parts=(1, 2), previous=1, step=0.03 * -1, consensus=0.8), profile={})
        self.assertEqual(
            (contested["front"], contested["reason"], contested["conflict"]),
            (1, "kept_previous_contested", True),
        )
        self.assertLess(contested["confidence"], 0.5)
        confirmed = self.one(_row(previous=1, **CLEAR_A))
        self.assertEqual(
            (confirmed["front"], confirmed["reason"], confirmed["conflict"]), (1, "confirmed_previous", False)
        )
        self.assertIn("previous", confirmed["sources"])
        kept = self.one(_row(previous=2, **RAMP), profile={})
        self.assertEqual((kept["front"], kept["reason"]), (2, "kept_previous"))

    def test_blurred_boundary_does_not_force_or_correct(self):
        blurred = {"delta_e": 1.5, "same": 0.95, "ink": 0.0, "step": 0.05, "consensus": 0.9}
        self.assertEqual(self.one(_row(**blurred), profile={})["reason"], "ambiguous_edge")
        kept = self.one(_row(previous=2, **dict(blurred, step=0.08, consensus=0.98)), profile={})
        self.assertEqual(kept["front"], 2)

    def test_self_contradiction(self):
        rows = resolve([_row(parts=(3, 4), host=3, curve=3)], LABELS, {})
        self.assertEqual(
            (rows[0]["front"], rows[0]["reason"], rows[0]["conflict"]), (None, "weak_evidence", True)
        )
        both = {
            "layers": [
                {"front": "hair", "back": "face", "strength": "clear"},
                {"front": "face", "back": "hair", "strength": "clear"},
            ]
        }
        self.assertEqual(self.one(_row(**RAMP), profile=both)["reason"], "no_local_evidence")
        self.assertEqual(self.one(_row(**CLEAR_B), profile=both)["reason"], "local")

    def test_same_pair_crossing_several_times(self):
        rows = [
            _row(parts=(3, 4), **CLEAR_A),
            _row(parts=(3, 4), **CLEAR_B),
            _row(parts=(3, 4), **CLEAR_A),
            _row(parts=(3, 4), **CLEAR_B),
            _row(parts=(3, 4), **RAMP),
        ]
        result = resolve(rows, LABELS, PROFILE)
        self.assertEqual([r["front"] for r in result], [3, 4, 3, 4, None])
        self.assertEqual(result[4]["reason"], "prior_only")
        self.assertNotIn("sibling", result[4]["sources"])

    def test_unanimous_siblings_support_a_flat_contact(self):
        rows = [_row(**CLEAR_A), _row(**CLEAR_A), _row(**RAMP)]
        result = resolve(rows, LABELS, PROFILE)
        self.assertEqual((result[2]["front"], result[2]["reason"]), (1, "pair_consistency"))
        self.assertEqual(result[2]["sources"], ["sibling", "prior"])
        self.assertIsNone(resolve(rows, {}, PROFILE)[2]["front"])

    def test_small_patch_in_front_of_its_host(self):
        patch = self.one(_row(parts=(3, 5), samples=8, paired=2, host=3))
        self.assertEqual((patch["front"], patch["reason"], patch["sources"]), (5, "local", ["host"]))

    def test_no_physical_contact(self):
        result = self.one(_row(samples=0, previous=1, **CLEAR_A))
        self.assertEqual((result["front"], result["reason"], result["sources"]), (None, "no_contact", []))

    def test_order_json_and_inputs_untouched(self):
        rows = [_row(**CLEAR_A), _row(parts=(3, 5), samples=8, paired=2, host=3), _row(samples=1)]
        labels, profile = dict(LABELS), copy.deepcopy(PROFILE)
        before = copy.deepcopy((rows, labels, profile))
        result = resolve(rows, labels, profile)
        self.assertEqual([r["front"] for r in result], [1, 5, None])
        self.assertEqual(json.loads(json.dumps(result)), result)
        self.assertEqual((rows, labels, profile), before)
        string_keys = resolve(rows, {str(k): v for k, v in LABELS.items()}, profile)
        self.assertEqual(string_keys, result)

    def test_invalid_rows_raise(self):
        for bad in (
            [_row(parts=(1, 1))],
            [_row(parts=(0, 2))],
            [_row(parts=(1,))],
            [{"parts": [1, True]}],
            "rows",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                resolve(bad, LABELS, PROFILE)


if __name__ == "__main__":
    unittest.main()
