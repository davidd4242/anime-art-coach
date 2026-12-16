"""Strict review-ballot checks with synthetic payloads only."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.review_ballot import BallotError, loads, validate


def decision(ident, **change):
    item = {
        "id": ident,
        "surface": "hair",
        "light": "lit",
        "issue": "spot",
        "confidence": "high",
        "reason": "孤立色点，周围发束无同色延续",
    }
    item.update(change)
    return item


def ballot(*items, **change):
    data = {"schema": 1, "batch_id": "b-1", "decisions": list(items)}
    data.update(change)
    return data


class ReviewBallotTest(unittest.TestCase):
    def test_valid_ballot_is_copied_in_expected_order(self):
        payload = ballot(decision("c2", issue="intent", confidence="low"), decision("c1"))
        frozen = copy.deepcopy(payload)
        result = validate(payload, "b-1", ["c1", "c2"])
        self.assertEqual(list(result), ["c1", "c2"])
        self.assertEqual(result["c2"]["issue"], "intent")
        self.assertEqual(payload, frozen)
        result["c1"]["issue"] = "bleed"
        self.assertEqual(payload["decisions"][1]["issue"], "spot")
        self.assertEqual(validate(ballot(), "b-1", []), {})

    def test_scope_and_type_attacks_are_refused(self):
        good = decision("c1")
        cases = [
            ballot(good, batch_id="b-2"),
            ballot(good, schema=True),
            ballot(good, schema="1"),
            ballot(good, schema=1.0),
            ballot(good, write=True),
            ballot(decision("c1", write=True)),
            ballot(good, good),
            ballot(good, decision("c9")),
            ballot(),
            ballot(decisions=(good,)),
            ballot(decision(" c1")),
            ballot(decision("")),
            ballot(decision(1)),
            [good],
            None,
        ]
        for payload in cases:
            with self.subTest(payload=payload), self.assertRaises(BallotError):
                validate(payload, "b-1", ["c1"])
        for ids in (("c1",), ["c1", "c1"], [" "], [None]):
            with self.subTest(ids=ids), self.assertRaises(BallotError):
                validate(ballot(good), "b-1", ids)
        with self.assertRaises(BallotError):
            validate(ballot(good), "", ["c1"])

    def test_field_values_are_strict(self):
        bad = [
            {"surface": "Hair"},
            {"light": "dark"},
            {"issue": "none"},
            {"confidence": 0.9},
            {"confidence": "HIGH"},
            {"reason": ""},
            {"reason": "   "},
            {"reason": "两行\n理由"},
            {"reason": "x" * 301},
            {"reason": "零宽\u200b字符"},
            {"reason": "..."},
            {"reason": "a\u2028b"},
            {"id": "c\x001"},
            {"reason": 3},
        ]
        for change in bad:
            with self.subTest(change=change), self.assertRaises(BallotError):
                validate(ballot(decision("c1", **change)), "b-1", ["c1"])
        self.assertIn("c1", validate(ballot(decision("c1", reason="x" * 300)), "b-1", ["c1"]))

    def test_loads_refuses_ambiguous_json(self):
        text = json.dumps(ballot(decision("c1")), ensure_ascii=False)
        self.assertEqual(validate(loads(text), "b-1", ["c1"])["c1"]["surface"], "hair")
        for raw in (
            '{"schema":1,"schema":1}',
            '{"a":{"b":1,"b":2}}',
            '{"x":NaN}',
            '{"x":-Infinity}',
            '{"x":1e999}',
            "[]",
            "﻿{}",
            "{",
            "[" * 100000 + "]" * 100000,
        ):
            with self.subTest(raw=raw[:30]), self.assertRaises(BallotError):
                loads(raw)
        with self.assertRaises(BallotError):
            loads(text.encode())


if __name__ == "__main__":
    unittest.main()
