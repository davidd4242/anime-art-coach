"""Unit tests for direct contact order preservation guard."""

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.semantic_order_guard import validate_orders


def _row(rid, parts, banks, front=None, include_back=True):
    item = {
        "id": rid,
        "parts": list(parts),
        "banks": [list(pt) for pt in banks],
        "front": front,
    }
    if include_back:
        item["back"] = None if front is None else (parts[1] if front == parts[0] else parts[0])
    return item


def _fixture():
    original = np.zeros((6, 6), np.uint16)
    original[:, 0:2] = 1
    original[:, 2:4] = 2
    original[:, 4:6] = 3

    revised = original.copy()
    revised[3:5, 4:6] = 4

    before = [
        _row(1, [1, 2], [[1, 1], [2, 1]], front=1),
        _row(2, [1, 2], [[1, 5], [2, 5]], front=2),
        _row(3, [2, 3], [[3, 1], [4, 1]], front=None),
        _row(4, [2, 3], [[3, 5], [4, 5]], front=None),
        _row(5, [2, 3], [[3, 3], [4, 3]], front=2),
        _row(6, [2, 3], [[3, 4], [4, 4]], front=None),
    ]
    after = [
        _row(1, [1, 2], [[1, 1], [2, 1]], front=1),
        _row(2, [1, 2], [[1, 5], [2, 5]], front=2),
        _row(3, [2, 3], [[3, 1], [4, 1]], front=3),
        _row(4, [2, 3], [[3, 5], [4, 5]], front=None),
        _row(7, [2, 4], [[3, 3], [4, 3]], front=4),
    ]
    return before, after, original, revised


class SemanticOrderGuardTest(unittest.TestCase):
    def test_valid_transitions_opposite_locations_and_immutability(self):
        before, after, original, revised = _fixture()
        before_snap = copy.deepcopy(before)
        after_snap = copy.deepcopy(after)
        orig_snap = original.copy()
        rev_snap = revised.copy()

        stats = validate_orders(before, after, original, revised)
        self.assertEqual(
            stats,
            {"known": 3, "retained": 2, "retired": 1, "resolved": 1, "new_contacts": 1},
        )
        for value in stats.values():
            self.assertIs(type(value), int)
        self.assertEqual(before, before_snap)
        self.assertEqual(after, after_snap)
        np.testing.assert_array_equal(original, orig_snap)
        np.testing.assert_array_equal(revised, rev_snap)

    def test_opposite_orders_for_same_pair_at_distinct_locations_and_minimal_rows(self):
        _, _, original, revised = _fixture()
        before = [
            _row(1, [1, 2], [[1, 0], [2, 0]], front=1, include_back=False),
            _row(2, [1, 2], [[1, 5], [2, 5]], front=None, include_back=False),
        ]
        after = [
            _row(1, [2, 1], [[2, 0], [1, 0]], front=1, include_back=False),
            _row(2, [1, 2], [[1, 5], [2, 5]], front=2, include_back=False),
            _row(8, [1, 2], [[1, 2], [2, 2]], front=2, include_back=False),
        ]
        stats = validate_orders(before, after, original, revised)
        self.assertEqual(
            stats,
            {"known": 1, "retained": 1, "retired": 0, "resolved": 1, "new_contacts": 1},
        )

    def test_missing_old_records_rejected(self):
        for drop_id in (1, 4):
            with self.subTest(drop_id=drop_id):
                before, after, original, revised = _fixture()
                after = [r for r in after if r["id"] != drop_id]
                with self.assertRaises(ValueError):
                    validate_orders(before, after, original, revised)

    def test_known_order_reverse_downgrade_or_moved_banks_rejected(self):
        cases = {
            "reversed": lambda after: after[0].update(front=2, back=1),
            "downgraded": lambda after: after[0].update(front=None, back=None),
            "moved_banks": lambda after: after[0].update(banks=[[1, 2], [2, 2]]),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                before, after, original, revised = _fixture()
                mutate(after)
                with self.assertRaises(ValueError):
                    validate_orders(before, after, original, revised)

    def test_illegal_id_reuse_and_duplicates_rejected(self):
        cases = {
            "reuse_retired_known_id": lambda b, a: a.append(_row(5, [2, 4], [[3, 3], [4, 3]], front=4)),
            "reuse_retired_unknown_id": lambda b, a: a.append(_row(6, [2, 4], [[3, 4], [4, 4]], front=None)),
            "retarget_unchanged_unknown_id": lambda b, a: a[3].update(banks=[[3, 2], [4, 2]]),
            "duplicate_after_id": lambda b, a: a.append(_row(7, [2, 4], [[3, 4], [4, 4]], front=2)),
            "duplicate_before_id": lambda b, a: b.append(_row(1, [1, 2], [[1, 2], [2, 2]], front=1)),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                before, after, original, revised = _fixture()
                mutate(before, after)
                with self.assertRaises(ValueError):
                    validate_orders(before, after, original, revised)

    def test_invalid_rows_and_owner_arrays_rejected(self):
        before, after, original, revised = _fixture()
        row_cases = {
            "front_not_in_parts": _row(9, [2, 4], [[3, 4], [4, 4]], front=9, include_back=False),
            "bool_front": {"id": 9, "parts": [1, 2], "banks": [[1, 2], [2, 2]], "front": True},
            "bank_owner_mismatch": _row(9, [2, 4], [[3, 1], [4, 1]], front=2),
            "back_mismatch": {"id": 9, "parts": [2, 4], "banks": [[3, 4], [4, 4]], "front": 4, "back": 4},
            "out_of_bounds": _row(9, [2, 4], [[3, 4], [6, 4]], front=None),
        }
        for name, bad_row in row_cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_orders(before, [*after, bad_row], original, revised)

        array_cases = {
            "shape_mismatch": (original, revised[:, :5]),
            "float_dtype": (original.astype(np.float32), revised),
            "bool_dtype": (original.astype(bool), revised.astype(bool)),
            "not_2d": (original[None], revised[None]),
            "empty": (np.zeros((0, 6), np.uint16), np.zeros((0, 6), np.uint16)),
        }
        for name, (orig_bad, rev_bad) in array_cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                validate_orders([], [], orig_bad, rev_bad)


if __name__ == "__main__":
    unittest.main()
