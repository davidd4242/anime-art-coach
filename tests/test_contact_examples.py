"""Unit tests for selecting high-reliability directed contact examples."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_examples import select

REQUIRED_KEYS = {"parts", "families", "front", "weight", "grid", "id"}


def _row(row_id: int, parts=(1, 2), families=("hair", "face"), front=1, grid="C4", samples=32, **kw):
    a, b = parts
    ev = kw.pop("evidence", [{"source": "native", "cue": "depth_consensus", "front": front, "weight": 2.1}])
    base = {
        "id": row_id,
        "parts": list(parts),
        "families": list(families),
        "grid": grid,
        "samples": samples,
        "original_front": front,
        "original_state": "hypothesis",
        "original_cue": "depth_consensus",
        "front": front,
        "back": b if front == a else a,
        "state": "hypothesis",
        "cue": "depth_consensus",
        "scores": [2.1, 0.0] if front == a else [0.0, 2.1],
        "margin": 2.1,
        "review": False,
        "evidence": ev,
    }
    base.update(kw)
    return base


class ContactExamplesTests(unittest.TestCase):
    def test_selects_high_reliability_and_scales_weight(self) -> None:
        r_low = _row(1, samples=8)
        r_high = _row(
            2,
            parts=(3, 4),
            families=("arm", "cloth"),
            front=3,
            samples=64,
            scores=[4.25, 0.0],
            margin=4.25,
            evidence=[
                {"source": "native", "cue": "continuous_contour", "front": 3, "weight": 2.1},
                {"source": "contour", "cue": "two_radius_termination", "front": 3, "weight": 2.15},
            ],
        )
        out = select([r_low, r_high])
        self.assertEqual([r["id"] for r in out], [1, 2])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        for item in out:
            self.assertEqual(set(item.keys()), REQUIRED_KEYS)
            self.assertIn(item["front"], item["parts"])
            self.assertTrue(0.0 < item["weight"] <= 1.0)
        self.assertLess(out[0]["weight"], out[1]["weight"])

    def test_rejects_unverified_weak_prior_conflict_and_post_review(self) -> None:
        rows = [
            _row(10, front=None, back=None, state="unknown"),
            _row(11, review=True),
            _row(12, samples=4),
            _row(13, state="attachment", cue="attached_detail", original_cue="attached_detail"),
            _row(
                14,
                original_front=None,
                evidence=[{"source": "terminal", "cue": "fringe_across_face", "front": 1, "weight": 2.4}],
            ),
            _row(
                15,
                scores=[2.1, 1.0],
                margin=1.1,
                evidence=[
                    {"source": "native", "cue": "depth_consensus", "front": 1, "weight": 2.1},
                    {"source": "scale", "cue": "independent_view", "front": 2, "weight": 1.0},
                ],
            ),
            _row(16, original_cue="depth_with_local_conflict", cue="depth_with_local_conflict"),
            _row(17, recovered=True),
            _row(18, bank_review=True),
            _row(19, original_state="new_seam", original_front=None),
            _row(20, cue="local_cycle"),
        ]
        self.assertEqual(select(rows), [])

    def test_rejects_same_grid_cycle_but_keeps_cross_grid_opposite_orders(self) -> None:
        rows = [
            _row(30, parts=(1, 2), families=("hair", "cloth"), front=1, grid="B2"),
            _row(31, parts=(2, 3), families=("cloth", "arm"), front=2, grid="B2"),
            _row(32, parts=(1, 3), families=("hair", "arm"), front=3, grid="B2"),
            _row(33, parts=(4, 5), families=("hair", "cloth"), front=4, grid="A1"),
            _row(34, parts=(4, 5), families=("hair", "cloth"), front=5, grid="D5"),
        ]
        out = select(rows)
        self.assertEqual([(r["id"], r["front"], r["grid"]) for r in out], [(33, 4, "A1"), (34, 5, "D5")])


if __name__ == "__main__":
    unittest.main()
