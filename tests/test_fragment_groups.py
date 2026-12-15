"""Synthetic controls for fragment grouping and direct-contact membership."""

import random
import sys
import unittest
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import numpy as np
from character_kit.fragment_groups import direct_members, group_surfaces
from character_kit.fragment_links import measure_links
from character_kit.visible_parts import ARM, CLOTH, FACE, HAIR, LEG, TRIM


def link(a, b, material=CLOTH, **kw):
    row = {
        "parts": [a, b],
        "material": material,
        "support": 24,
        "continuity": 0.95,
        "barrier": 0.0,
        "gap": 2.0,
        "confidence": 0.92,
        "reason": "continuous_surface",
    }
    row.update(kw)
    return row


def contact(i, a, b, front, review=False):
    return {"id": i, "parts": [a, b], "front": front, "cue": "depth_consensus", "review": review}


class Grouping(unittest.TestCase):
    def test_opposite_orders_with_already_grouped_host_stay_separate(self):
        labels = {1: CLOTH, 2: CLOTH, 3: ARM, 4: ARM}
        links = [link(3, 4, ARM, confidence=0.99), link(1, 2)]
        contacts = [contact(1, 1, 3, 1), contact(2, 2, 4, 4)]
        groups = group_surfaces(labels, links, contacts)
        self.assertEqual(groups[3], groups[4])
        self.assertNotEqual(groups[1], groups[2])

    def test_strong_chain_merges_and_singletons_map_to_self(self):
        labels = {2: CLOTH, 5: CLOTH, 9: CLOTH, 4: ARM}
        groups = group_surfaces(labels, [link(5, 9), link(2, 5)], [])
        self.assertEqual(groups, {2: 2, 4: 4, 5: 2, 9: 2})

    def test_chain_cannot_bridge_a_barred_pair(self):
        labels = {1: CLOTH, 2: CLOTH, 3: CLOTH}
        links = [link(1, 2), link(2, 3), link(1, 3, barrier=0.9, reason="ink_between")]
        groups = group_surfaces(labels, links, [])
        self.assertNotEqual(groups[1], groups[3])
        self.assertEqual(len(set(groups.values())), 2)

    def test_weak_or_lined_evidence_never_links(self):
        labels = {1: CLOTH, 2: CLOTH}
        weak = (
            {"barrier": 0.5},
            {"continuity": 0.4},
            {"gap": 25.0},
            {"confidence": 0.5},
            {"support": 3},
            {"reason": "weak_contact"},
            {"reason": "mixed_boundary"},
            {"reason": "no_support"},
        )
        for kw in weak:
            self.assertEqual(group_surfaces(labels, [link(1, 2, **kw)], []), {1: 1, 2: 2}, kw)

    def test_same_colour_different_layers_stay_apart(self):
        # A continuous-looking seam, yet the old contact drew 3 over 4.
        labels = {3: CLOTH, 4: CLOTH}
        groups = group_surfaces(labels, [link(3, 4)], [contact(1, 3, 4, front=3, review=True)])
        self.assertEqual(groups, {3: 3, 4: 4})

    def test_opposite_order_through_a_third_surface(self):
        labels = {3: CLOTH, 4: CLOTH, 7: ARM}
        rows = [contact(1, 3, 7, front=3), contact(2, 7, 4, front=7)]
        self.assertEqual(group_surfaces(labels, [link(3, 4)], rows)[4], 4)
        # A reviewed (unsettled) order is not used as a contradiction.
        rows[1]["review"] = True
        self.assertEqual(group_surfaces(labels, [link(3, 4)], rows)[4], 3)

    def test_chain_blocked_by_order_contradiction(self):
        labels = {1: CLOTH, 2: CLOTH, 3: CLOTH, 8: ARM}
        rows = [contact(1, 1, 8, front=1), contact(2, 8, 3, front=8)]
        groups = group_surfaces(labels, [link(1, 2), link(2, 3)], rows)
        self.assertNotEqual(groups[1], groups[3])

    def test_conflicting_duplicates_veto_and_agreeing_duplicates_merge(self):
        labels = {1: CLOTH, 2: CLOTH}
        self.assertEqual(group_surfaces(labels, [link(1, 2), link(2, 1, barrier=0.8)], [])[2], 2)
        self.assertEqual(group_surfaces(labels, [link(1, 2), link(2, 1, confidence=0.85)], [])[2], 1)

    def test_semantics_and_default_apart_materials(self):
        self.assertEqual(group_surfaces({1: CLOTH, 2: LEG}, [link(1, 2)], [])[2], 2)
        self.assertEqual(group_surfaces({1: CLOTH, 2: CLOTH}, [link(1, 2, material=LEG)], [])[2], 2)
        for material in (HAIR, FACE, TRIM):
            self.assertEqual(group_surfaces({1: material, 2: material}, [link(1, 2, material)], [])[2], 2)

    def test_order_invariant(self):
        labels = {k: CLOTH for k in range(1, 7)} | {9: ARM}
        links = [
            link(1, 2),
            link(2, 3, confidence=0.85),
            link(1, 3, barrier=0.7),
            link(4, 5),
            link(5, 6),
            link(6, 4, confidence=0.81),
            link(3, 4, continuity=0.3),
        ]
        rows = [contact(1, 5, 9, front=5), contact(2, 9, 1, front=9), contact(3, 2, 9, front=None)]
        expected = group_surfaces(labels, links, rows)
        rng = random.Random(0)
        for _ in range(20):
            rng.shuffle(links)
            rng.shuffle(rows)
            shuffled = dict(rng.sample(sorted(labels.items()), len(labels)))
            self.assertEqual(group_surfaces(shuffled, links, rows), expected)

    def test_rejects_malformed_links(self):
        with self.assertRaises(ValueError):
            group_surfaces({1: CLOTH, 2: CLOTH}, [link(1, 2, confidence=1.5)], [])
        with self.assertRaises(ValueError):
            group_surfaces({1: CLOTH}, [link(1, 2)], [])
        with self.assertRaises(ValueError):
            group_surfaces({1: CLOTH, 2: CLOTH}, [link(1, 1)], [])
        with self.assertRaises(ValueError):
            group_surfaces({1: CLOTH, 2: CLOTH}, [link(1, 2, reason=None)], [])


class JointWithMeasuredLinks(unittest.TestCase):
    """measure_links output fed straight into group_surfaces on three 20px strips."""

    def _strips(self, material=CLOTH, inked=False):
        owners = np.zeros((48, 60), np.uint16)
        for k in range(3):
            owners[:, 20 * k : 20 * (k + 1)] = k + 1
        mat = np.full(owners.shape, material, np.uint8)
        lab = np.zeros((48, 60, 3), np.float32)
        lab[..., 0] = 30.0 + 0.5 * np.arange(60, dtype=np.float32)[None, :]
        lab[..., 1], lab[..., 2] = 10.0, -5.0
        ink = np.zeros(owners.shape, bool)
        if inked:
            ink[:, 39:41] = True
            lab[:, 39:41] = (8.0, 0.0, 0.0)
        links = measure_links(owners, mat, lab, ink, pen=3.0)
        return {k: material for k in (1, 2, 3)}, links

    def test_continuous_fragments_merge(self):
        labels, links = self._strips()
        self.assertEqual([r["reason"] for r in links], ["continuous_surface"] * 2)
        self.assertEqual(group_surfaces(labels, links, []), {1: 1, 2: 1, 3: 1})

    def test_ink_line_splits_the_chain(self):
        labels, links = self._strips(inked=True)
        self.assertEqual(group_surfaces(labels, links, []), {1: 1, 2: 1, 3: 3})

    def test_same_colour_but_old_order_keeps_layers(self):
        labels, links = self._strips()
        groups = group_surfaces(labels, links, [contact(1, 1, 2, front=1)])
        self.assertEqual(groups, {1: 1, 2: 2, 3: 2})

    def test_continuous_hair_locks_stay_apart(self):
        labels, links = self._strips(material=HAIR)
        self.assertEqual(group_surfaces(labels, links, []), {1: 1, 2: 2, 3: 3})


class DirectMembers(unittest.TestCase):
    groups: ClassVar = {1: 1, 2: 1, 3: 3, 4: 4}
    rows: ClassVar = [
        {"id": 10, "parts": [2, 3]},
        {"id": 11, "parts": [1, 4]},
        {"id": 12, "parts": [4, 3]},
        {"id": 13, "parts": [1, 2]},
        {"id": 14, "parts": [3, 1]},
    ]

    def test_only_rows_spanning_both_objects(self):
        self.assertEqual(direct_members(self.groups, (1, 3), self.rows), [10, 14])
        self.assertEqual(direct_members(self.groups, (3, 2), self.rows), [10, 14])
        self.assertEqual(direct_members(self.groups, (4, 2), self.rows), [11])

    def test_no_contact_through_an_intermediate_or_inside_one_object(self):
        rows = [r for r in self.rows if r["id"] not in (10, 14)]
        self.assertEqual(direct_members(self.groups, (1, 3), rows), [])  # 1-4-3 is not direct
        self.assertEqual(direct_members(self.groups, (1, 2), self.rows), [])

    def test_unknown_query_part(self):
        with self.assertRaises(ValueError):
            direct_members(self.groups, (1, 99), self.rows)


if __name__ == "__main__":
    unittest.main()
