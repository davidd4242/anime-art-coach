"""Synthetic offline tests for contact_choices.choose."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_choices import choose


def _cand(cid, parts, fams, xy, **kw):
    base = {
        "id": cid,
        "parts": list(parts),
        "families": list(fams),
        "xy": list(xy),
        "samples": 40,
        "paired": 32,
        "ink": 0.75,
        "delta_e": 28.0,
        "peer_confidence": 0.80,
        "shape_confidence": 0.30,
    }
    base.update(kw)
    return base


class ContactChoicesTests(unittest.TestCase):
    def test_order_invariance_symmetry_and_dedup(self):
        rows = [
            _cand(10, [1, 2], ["hair", "face"], [0.2, 0.2]),
            _cand(10, [2, 1], ["face", "hair"], [0.2, 0.2], samples=12, paired=6),
            _cand(11, [2, 1], ["face", "hair"], [0.21, 0.2], peer_confidence=0.50),
            _cand(20, [3, 4], ["arm", "cloth"], [0.7, 0.45]),
            _cand(30, [5, 6], ["leg", "shoe"], [0.5, 0.85]),
        ]
        a = choose(rows, limit=6)
        b = choose(list(reversed(rows)), limit=6)
        self.assertEqual(a, b)
        self.assertEqual(set(a), {10, 20, 30})
        self.assertEqual(len(a), len(set(a)))
        # Family renaming must not alter selection (no fixed material order).
        renamed = [dict(r, families=[f"z_{f}" for f in r["families"][::-1]]) for r in rows]
        self.assertEqual(choose(renamed, limit=6), a)

    def test_coverage_spatial_spread_and_peer_review_value(self):
        rows = [
            _cand(1, [1, 2], ["arm", "cloth"], [0.20, 0.30], peer_confidence=0.85, shape_confidence=0.25),
            _cand(2, [1, 3], ["arm", "cloth"], [0.23, 0.31], peer_confidence=0.85, shape_confidence=0.25),
            _cand(3, [4, 5], ["hair", "face"], [0.45, 0.25], peer_confidence=0.80, shape_confidence=0.30),
            _cand(4, [6, 7], ["leg", "shoe"], [0.80, 0.85], peer_confidence=0.82, shape_confidence=0.28),
            _cand(5, [8, 9], ["cloth", "trim"], [0.75, 0.30], peer_confidence=0.10, shape_confidence=0.85),
        ]
        picked = choose(rows, limit=3)
        self.assertEqual(len(picked), 3)
        self.assertIn(1, picked)
        self.assertIn(4, picked)
        self.assertIn(3, picked)
        self.assertNotIn(2, picked)
        self.assertNotIn(5, picked)

    def test_low_info_and_already_settled_prefer_fewer_and_limit_bounds(self):
        rows = [
            _cand(1, [1, 2], ["arm", "cloth"], [0.2, 0.3]),
            _cand(2, [3, 4], ["hair", "face"], [0.6, 0.2], samples=4, paired=2),
            _cand(3, [5, 6], ["leg", "shoe"], [0.5, 0.8], delta_e=2.0, ink=0.05),
            _cand(4, [7, 8], ["cloth", "trim"], [0.8, 0.5], peer_confidence=0.95, shape_confidence=0.95),
        ]
        self.assertEqual(choose(rows, limit=6), [1])
        self.assertEqual(choose(rows, limit=0), [])
        many = [
            _cand(i + 1, [i * 2 + 1, i * 2 + 2], [f"a{i}", f"b{i}"], [(i % 5) * 0.2, (i // 5) * 0.4])
            for i in range(10)
        ]
        self.assertEqual(len(choose(many, limit=12)), 8)


if __name__ == "__main__":
    unittest.main()
