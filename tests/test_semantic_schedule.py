"""Synthetic unit tests for deterministic semantic proposal scheduling."""

from __future__ import annotations

import ast
import random
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from character_kit.semantic_proposals import Proposal
from character_kit.semantic_schedule import pick

SIZE = (1000, 1000)


def _proposal(
    kind: str,
    x: int,
    y: int,
    owners: tuple[int, int],
    priority: float,
    *,
    dx: int = 8,
    dy: int = 0,
    box_pad: int = 24,
    neighbour: int = 0,
    contact: int = 0,
) -> Proposal:
    a = (x - dx, y - dy)
    b = (x + dx, y + dy)
    box = (max(0, x - box_pad), max(0, y - box_pad), x + box_pad, y + box_pad)
    return Proposal(kind, (a, b), box, owners, float(priority), neighbour=neighbour, contact=contact)


class SemanticScheduleTests(unittest.TestCase):
    def test_validation_and_empty_input(self):
        self.assertEqual(pick([], 1, SIZE), [])
        self.assertEqual(pick((p for p in ()), 4, SIZE), [])
        for bad_budget in (0, 9, -1, True, 2.0, "2"):
            with self.assertRaises(ValueError):
                pick([], bad_budget, SIZE)
        for bad_size in ((0, 100), (100, -5), (float("nan"), 100), (float("inf"), 100), (100,), "bad"):
            with self.assertRaises(ValueError):
                pick([], 2, bad_size)

    def test_returns_original_objects_without_mutating_input(self):
        items = [
            _proposal("shared_label", 150, 150, (1, 1), 3.0, neighbour=2),
            _proposal("contact", 800, 800, (3, 4), 2.0, contact=10),
            _proposal("conflict", 150, 800, (5, 6), 5.0, neighbour=6),
        ]
        snapshot = list(items)
        picked = pick(items, 3, SIZE)
        self.assertEqual(len(picked), 3)
        self.assertEqual(items, snapshot)
        for before, after in zip(snapshot, items):
            self.assertIs(before, after)
        for chosen in picked:
            self.assertTrue(any(chosen is orig for orig in items))
        picked_from_gen = pick((p for p in items), 3, SIZE)
        self.assertEqual(picked_from_gen, picked)
        for a, b in zip(picked_from_gen, picked):
            self.assertIs(a, b)

    def test_deterministic_and_shuffle_invariant(self):
        items = [
            _proposal("shared_label", 120, 140, (1, 1), 9.0, neighbour=2),
            _proposal("shared_label", 126, 142, (1, 1), 8.9, neighbour=2),
            _proposal("shared_label", 860, 180, (3, 3), 7.5, neighbour=4),
            _proposal("shared_label", 480, 860, (5, 5), 7.5, neighbour=6),
            _proposal("contact", 220, 480, (7, 8), 4.2, contact=101),
            _proposal("contact", 780, 520, (7, 9), 3.8, contact=102),
            _proposal("contact", 520, 220, (10, 11), 3.8, contact=103),
            _proposal("island", 300, 760, (12, 2), 6.1, neighbour=2),
            _proposal("island", 720, 780, (13, 2), 5.4, neighbour=2),
            _proposal("conflict", 305, 762, (12, 2), 18.0, neighbour=2),
            _proposal("conflict", 640, 380, (14, 15), 11.0, neighbour=15),
            _proposal("conflict", 880, 880, (16, 17), 9.5, neighbour=17),
        ]
        for budget in (1, 2, 3, 4, 6, 8):
            baseline = pick(items, budget, SIZE)
            self.assertLessEqual(len(baseline), budget)
            for seed in range(10):
                shuffled = list(items)
                random.Random(seed).shuffle(shuffled)
                self.assertEqual(pick(shuffled, budget, SIZE), baseline)

    def test_pool_scale_invariance(self):
        items = [
            _proposal("shared_label", 120, 150, (1, 1), 8.0, neighbour=2),
            _proposal("shared_label", 880, 150, (3, 3), 6.0, neighbour=4),
            _proposal("shared_label", 500, 880, (5, 5), 2.0, neighbour=6),
            _proposal("contact", 150, 850, (7, 8), 5.0, contact=1),
            _proposal("contact", 850, 850, (9, 10), 4.0, contact=2),
            _proposal("contact", 500, 150, (11, 12), 1.0, contact=3),
            _proposal("island", 280, 500, (13, 2), 7.0, neighbour=2),
            _proposal("island", 720, 500, (14, 4), 3.0, neighbour=4),
            _proposal("conflict", 500, 500, (15, 16), 9.0, neighbour=16),
            _proposal("conflict", 300, 260, (17, 18), 5.0, neighbour=18),
            _proposal("conflict", 700, 740, (19, 20), 2.0, neighbour=20),
        ]
        transforms = {
            "shared_label": (1e-4, -5.0),
            "contact": (1e5, 1000.0),
            "island": (0.03, 12.0),
            "conflict": (500.0, -200.0),
        }
        scaled_items = [
            Proposal(
                p.kind,
                p.anchors,
                p.box,
                p.owners,
                p.priority * transforms[p.kind][0] + transforms[p.kind][1],
                neighbour=p.neighbour,
                contact=p.contact,
            )
            for p in items
        ]
        for budget in (2, 3, 5, 7):
            base_idx = [items.index(p) for p in pick(items, budget, SIZE)]
            scaled_idx = [scaled_items.index(p) for p in pick(scaled_items, budget, SIZE)]
            self.assertEqual(scaled_idx, base_idx)

    def test_budget_two_reserves_contact_and_mislabel_with_lookahead(self):
        c_small = _proposal("contact", 150, 150, (1, 2), 0.01, contact=1)
        sl_small = _proposal("shared_label", 850, 150, (3, 3), 0.02, neighbour=4)
        conf_huge = _proposal("conflict", 500, 850, (5, 6), 1e9, neighbour=6)
        picked_sl = pick([c_small, sl_small, conf_huge], 2, SIZE)
        self.assertEqual({p.kind for p in picked_sl}, {"contact", "shared_label"})

        isl_small = _proposal("island", 850, 150, (3, 4), 0.02, neighbour=4)
        picked_isl = pick([c_small, isl_small, conf_huge], 2, SIZE)
        self.assertEqual({p.kind for p in picked_isl}, {"contact", "island"})

        # Top shared_label collides with the only contact; lookahead should keep contact + second shared_label.
        m_clash = _proposal("shared_label", 155, 150, (1, 1), 10.0, neighbour=2)
        m_free = _proposal("shared_label", 850, 850, (7, 7), 6.0, neighbour=8)
        picked_lookahead = pick([c_small, m_clash, m_free], 2, SIZE)
        self.assertEqual(set(picked_lookahead), {c_small, m_free})

    def test_budget_three_covers_conflict_with_lookahead(self):
        c1 = _proposal("contact", 150, 150, (1, 2), 8.0, contact=1)
        m_clash = _proposal("shared_label", 500, 500, (3, 3), 10.0, neighbour=4)
        m_free = _proposal("shared_label", 850, 150, (5, 5), 7.0, neighbour=6)
        f1 = _proposal("conflict", 508, 500, (3, 4), 9.0, neighbour=4)

        picked = pick([c1, m_clash, m_free, f1], 3, SIZE)
        self.assertEqual(set(picked), {c1, m_free, f1})
        self.assertEqual({p.kind for p in picked}, {"contact", "shared_label", "conflict"})

    def test_spatial_diversity_prefers_spread_over_clustered(self):
        top = _proposal("shared_label", 150, 150, (1, 1), 10.0, neighbour=2)
        close = _proposal("shared_label", 220, 150, (3, 3), 9.2, neighbour=4)
        far = _proposal("shared_label", 850, 850, (5, 5), 9.0, neighbour=6)
        weak = _proposal("shared_label", 850, 150, (7, 7), 8.0, neighbour=8)

        picked = pick([top, close, far, weak], 2, SIZE)
        self.assertEqual(picked, [top, far])

    def test_near_duplicates_rejected_and_may_return_fewer_than_budget(self):
        top = _proposal("shared_label", 300, 300, (1, 1), 10.0, neighbour=2)
        dups = [
            _proposal("shared_label", 304, 302, (1, 1), 9.9, neighbour=2),
            _proposal("shared_label", 310, 298, (1, 1), 9.8, neighbour=2),
            _proposal("shared_label", 295, 303, (1, 1), 9.7, neighbour=2),
            _proposal("conflict", 305, 301, (1, 2), 15.0, neighbour=2),
        ]
        picked = pick([top, *dups], 4, SIZE)
        self.assertEqual(picked, [top])

        # Dense near-duplicate cluster around top does not push a distant candidate down in rank.
        distant = _proposal("shared_label", 850, 850, (5, 5), 9.0, neighbour=6)
        weak = _proposal("shared_label", 150, 850, (9, 9), 1.0, neighbour=10)
        picked_with_far = pick([top, *dups[:-1], distant, weak], 2, SIZE)
        self.assertEqual(picked_with_far, [top, distant])

    def test_multiple_distinct_seams_of_same_part_are_preserved(self):
        c_top = _proposal("contact", 200, 150, (1, 2), 9.0, contact=10)
        c_same_id = _proposal("contact", 500, 500, (1, 2), 8.8, contact=10)
        c_near = _proposal("contact", 240, 150, (1, 2), 8.7, contact=11)
        c_other_partner = _proposal("contact", 200, 550, (1, 3), 8.0, contact=12)
        c_distant_same_pair = _proposal("contact", 800, 800, (1, 2), 7.5, contact=13)

        picked = pick([c_top, c_same_id, c_near, c_other_partner, c_distant_same_pair], 4, SIZE)
        self.assertEqual(picked, [c_top, c_other_partner, c_distant_same_pair])

    def test_avoids_wasting_slots_on_same_disputed_object(self):
        isl7 = _proposal("island", 300, 300, (7, 2), 10.0, neighbour=2)
        conf7 = _proposal("conflict", 340, 310, (7, 2), 20.0, neighbour=2)
        sl7 = _proposal("shared_label", 380, 320, (7, 7), 15.0, neighbour=2)
        conf9 = _proposal("conflict", 750, 750, (9, 4), 5.0, neighbour=4)
        seam = _proposal("contact", 750, 200, (11, 12), 6.0, contact=21)

        picked = pick([isl7, conf7, sl7, conf9, seam], 3, SIZE)
        self.assertIn(seam, picked)
        self.assertIn(conf9, picked)
        self.assertNotIn(conf7, picked)
        self.assertEqual(sum(1 for p in picked if 7 in p.owners), 1)

        # Even if only object 7 exists across generators, do not spend extra slots on it.
        only_seven = pick([isl7, conf7, sl7], 4, SIZE)
        self.assertEqual(len(only_seven), 1)

        # Even when far apart on a non-island part, soft penalty routes conflict to a fresh part.
        sl7_top = _proposal("shared_label", 200, 200, (7, 7), 10.0, neighbour=2)
        conf7_far = _proposal("conflict", 400, 200, (7, 2), 10.0, neighbour=2)
        conf9_fresh = _proposal("conflict", 800, 800, (9, 4), 8.0, neighbour=4)
        seam_fresh = _proposal("contact", 200, 800, (11, 12), 6.0, contact=22)
        picked_soft = pick([sl7_top, conf7_far, conf9_fresh, seam_fresh], 3, SIZE)
        self.assertEqual(set(picked_soft), {seam_fresh, sl7_top, conf9_fresh})

    def test_distinct_islands_on_same_host_are_both_selectable(self):
        i1 = _proposal("island", 200, 200, (8, 2), 9.0, neighbour=2)
        i2 = _proposal("island", 700, 700, (9, 2), 8.0, neighbour=2)
        self.assertEqual(pick([i1, i2], 2, SIZE), [i1, i2])

    def test_module_uses_standard_library_only(self):
        source = (ROOT / "scripts" / "character_kit" / "semantic_schedule.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        stdlib = set(sys.stdlib_module_names) | {"__future__"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".")[0], stdlib)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                self.assertIsNotNone(node.module)
                self.assertIn(node.module.split(".")[0], stdlib)


if __name__ == "__main__":
    unittest.main()
