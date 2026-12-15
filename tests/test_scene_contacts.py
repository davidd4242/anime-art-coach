"""End to end through the real contact_scan.scan_edges and scene_order.resolve."""

import copy
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.scene_contacts import analyse

S, PEN = 64, 2.0
COLOURS = {
    1: (40, 30, 10),
    2: (80, -10, 20),
    3: (55, 45, -30),
    4: (70, 5, 40),
    5: (35, -25, -25),
    6: (85, 30, 60),
}
LABELS = {1: "hair", 2: "face", 3: "cloth", 4: "arm", 5: "cloth", 6: "trim"}
PROFILE = {"layers": [{"front": "cloth", "back": "arm", "strength": "clear"}]}


def _inputs(owners, depth_by_label=None, depth=None):
    lab = np.zeros((*owners.shape, 3), np.float32)
    for k, colour in COLOURS.items():
        lab[owners == k] = colour
    if depth is None:
        depth = np.zeros(owners.shape, np.float32)
        for k, value in (depth_by_label or {}).items():
            depth[owners == k] = value
    return owners, lab, depth.astype(np.float32), np.zeros(owners.shape, bool)


def _halves(gap=0):
    owners = np.zeros((S, S), np.uint16)
    owners[:, : S // 2 - gap] = 1
    owners[:, S // 2 + gap :] = 2
    return owners


def _crossing():
    """Arm band (4) crossed by a strap (3): over the arm on the left edge, under it on the right."""
    owners = np.zeros((S, S), np.uint16)
    owners[20:44, :] = 4
    owners[4:60, 28:37] = 3
    depth = np.zeros((S, S), np.float32)
    depth[owners == 3] = 0.6
    arm = owners == 4
    depth[arm & (np.arange(S)[None, :] < 28)] = 0.4
    depth[arm & (np.arange(S)[None, :] > 36)] = 0.8
    return _inputs(owners, depth=depth)


def _patch(size=6):
    owners = np.full((S, S), 5, np.uint16)
    lo = 28 if size <= 6 else 10
    owners[lo : lo + size, lo : lo + size] = 6
    return _inputs(owners, {5: 0.5, 6: 0.5})


def _ref(rid, parts, a_xy, b_xy, front=None, host=None, curve=None):
    return {
        "id": rid,
        "parts": list(parts),
        "banks": [list(a_xy), list(b_xy)],
        "front": front,
        "host": host,
        "curve": curve,
    }


def _run(inputs, references=(), labels=LABELS, profile=PROFILE):
    return analyse(*inputs, PEN, labels, profile, list(references))


class AnalyseTest(unittest.TestCase):
    def test_clear_step_corrects_a_wrong_old_front(self):
        inputs = _inputs(_halves(), {1: 0.8, 2: 0.4})
        rows = _run(
            inputs, [_ref(7, (2, 1), (32, 30), (31, 30), front=2), _ref(8, (1, 2), (3, 3), (4, 3), front=1)]
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        for key in (
            "parts",
            "banks",
            "box",
            "samples",
            "paired",
            "delta_e",
            "same",
            "ink",
            "step",
            "consensus",
            "noise",
        ):
            self.assertIn(key, row)
        self.assertEqual(row["reference"], 7)
        self.assertEqual(row["evidence"]["references"], [7])
        self.assertEqual(row["evidence"]["previous"], 2)
        self.assertEqual(
            (row["verdict"]["front"], row["verdict"]["reason"], row["verdict"]["conflict"]),
            (1, "corrected_previous", True),
        )

    def test_smooth_ramp_stays_unknown(self):
        ramp = np.tile(np.linspace(0.2, 0.6, S, dtype=np.float32), (S, 1))
        rows = _run(_inputs(_halves(), depth=ramp))
        self.assertEqual(rows[0]["verdict"]["front"], None)
        self.assertIsNone(rows[0]["reference"])
        stepped = ramp + np.where(_halves() == 1, 0.3, 0.0).astype(np.float32)
        self.assertEqual(_run(_inputs(_halves(), depth=stepped))[0]["verdict"]["front"], 1)

    def test_same_pair_crossing_twice_is_matched_by_position(self):
        refs = [_ref(12, (3, 4), (36, 30), (37, 30), front=4), _ref(11, (3, 4), (28, 30), (27, 30), front=3)]
        rows = [r for r in _run(_crossing(), refs) if r["parts"] == [3, 4]]
        self.assertEqual(len(rows), 2)
        by_side = {("left" if r["box"][0] < 32 else "right"): r for r in rows}
        self.assertEqual(by_side["left"]["reference"], 11)
        self.assertEqual(by_side["right"]["reference"], 12)
        self.assertEqual(by_side["left"]["verdict"]["front"], 3)
        self.assertEqual(by_side["right"]["verdict"]["front"], 4)
        self.assertEqual(by_side["left"]["verdict"]["reason"], "confirmed_previous")
        self.assertEqual(by_side["right"]["verdict"]["reason"], "confirmed_previous")
        unmatched = [r for r in _run(_crossing()) if r["parts"] == [3, 4]]
        self.assertEqual(sorted(r["verdict"]["front"] for r in unmatched), [3, 4])

    def test_small_trim_gets_physical_host(self):
        rows = _run(_patch())
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["evidence"]["host"], 5)
        self.assertEqual(row["evidence"]["host_source"], "physical")
        self.assertGreater(row["evidence"]["contact_share"], 0.9)
        self.assertLess(row["evidence"]["area_ratio"], 0.05)
        self.assertEqual((row["verdict"]["front"], row["verdict"]["sources"]), (6, ["host"]))

    def test_host_needs_size_category_and_agreement(self):
        big = _run(_patch(size=40))[0]
        self.assertIsNone(big["evidence"]["host"])
        self.assertIsNone(big["verdict"]["front"])
        face = _run(_patch(), labels=LABELS | {6: "face"})[0]
        self.assertIsNone(face["evidence"]["host"])
        disputed = _run(_patch(), [_ref(3, (5, 6), (27, 30), (28, 30), host=6)])[0]
        self.assertEqual(
            (disputed["evidence"]["host"], disputed["evidence"]["host_source"]), (None, "conflict")
        )
        self.assertIsNone(disputed["verdict"]["front"])

    def test_no_contact_generates_nothing(self):
        rows = _run(_inputs(_halves(gap=2), {1: 0.8, 2: 0.4}), [_ref(1, (1, 2), (29, 30), (34, 30), front=1)])
        self.assertEqual(rows, [])

    def test_json_and_inputs_untouched(self):
        inputs = _crossing()
        refs = [_ref(11, (3, 4), (28, 30), (27, 30), front=3)]
        before = ([a.copy() for a in inputs], copy.deepcopy(refs), copy.deepcopy(PROFILE), dict(LABELS))
        rows = _run(inputs, refs)
        self.assertEqual(json.loads(json.dumps(rows)), rows)
        for a, b in zip(inputs, before[0]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual((refs, PROFILE, LABELS), before[1:])

    def test_invalid_references_raise(self):
        inputs = _inputs(_halves(), {1: 0.8, 2: 0.4})
        bad = {
            "duplicate id": [_ref(1, (1, 2), (31, 3), (32, 3)), _ref(1, (1, 2), (31, 9), (32, 9))],
            "parts": [_ref(1, (1, 1), (31, 3), (32, 3))],
            "banks": [{"id": 1, "parts": [1, 2], "banks": [[31, 3]]}],
            "not list": "refs",
        }
        for name, refs in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                analyse(*inputs, PEN, LABELS, PROFILE, refs)


if __name__ == "__main__":
    unittest.main()
