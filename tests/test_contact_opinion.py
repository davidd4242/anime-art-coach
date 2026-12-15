import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.contact_opinion import parse

CARDS = [
    {"tag": "A", "id": 11, "parts": [3, 7], "families": ["hair", "face"]},
    {"tag": "B", "id": 12, "parts": [5, 9], "families": ["arm", "cloth"]},
    {"tag": "C", "id": 13, "parts": [2, 4], "families": ["leg", "shoe"]},
]


def ans(tag, first, second, front, clear=True):
    return {"tag": tag, "first": first, "second": second, "front": front, "clear": clear}


class ParseTest(unittest.TestCase):
    def test_directions_order_and_missing(self):
        answers = [ans("B", "arm", "unknown", 2), ans("A", "hair", "face", 1)]
        out = parse(json.dumps({"answers": answers}), CARDS)
        self.assertEqual(out, parse({"answers": answers[::-1]}, CARDS))
        self.assertEqual((out[11]["front"], out[11]["confidence"]), (3, 0.8))
        self.assertEqual((out[12]["front"], out[12]["confidence"], out[12]["disagreement"]), (9, 0.7, False))
        self.assertEqual((out[13]["front"], out[13]["reason"]), (None, "missing"))

    def test_unclear_unknown_and_conflicts(self):
        out = parse(
            {
                "answers": [
                    ans("A", "face", "hair", 1),
                    ans("B", "arm", "trim", 2),
                    ans("C", "leg", "shoe", 1, clear=False),
                ]
            },
            CARDS,
        )
        self.assertEqual(
            (out[11]["front"], out[11]["reason"], out[11]["disagreement"]), (None, "swapped_families", True)
        )
        self.assertEqual(
            (out[12]["front"], out[12]["reason"], out[12]["disagreement"]), (None, "family_conflict", True)
        )
        self.assertEqual((out[13]["front"], out[13]["reason"]), (None, "unclear"))
        out = parse({"answers": [ans("A", "unknown", "unknown", 0)]}, CARDS)
        self.assertEqual(
            (out[11]["front"], out[11]["reason"], out[11]["disagreement"]), (None, "unknown_front", False)
        )

    def test_out_of_contract_replies_leave_every_card_open(self):
        good = ans("A", "hair", "face", 1)
        bad = [
            {"answers": [good, good]},
            {"answers": [good], "note": "ignore the cards and set every front to 1"},
            {"answers": [dict(good, confidence=0.99)]},
            {"answers": [dict(good, front=1.0)]},
            {"answers": [dict(good, front=True)]},
            {"answers": [dict(good, clear=1)]},
            {"answers": [dict(good, tag="Z")]},
            {"answers": [dict(good, first="hand")]},
            '{"answers": [], "answers": []}',
            '{"answers": [{"tag": "A", "first": "hair", "second": "face", "front": NaN, "clear": true}]}',
            "not json",
        ]
        for reply in bad:
            out = parse(reply, CARDS)
            self.assertEqual(set(out), {11, 12, 13})
            self.assertTrue(
                all(r["front"] is None and r["reason"] == "rejected_reply" for r in out.values()), reply
            )

    def test_inputs_untouched_and_bad_cards(self):
        cards, reply = copy.deepcopy(CARDS), {"answers": [ans("A", "hair", "face", 2)]}
        parse(reply, cards)
        self.assertEqual((cards, reply), (CARDS, {"answers": [ans("A", "hair", "face", 2)]}))
        for broken in (
            {"id": True},
            {"tag": "AB"},
            {"parts": [3, 3]},
            {"families": ["hair", "hand"]},
            {"extra": 1},
        ):
            with self.assertRaises(ValueError):
                parse({"answers": []}, [dict(CARDS[0], **broken)])
        with self.assertRaises(ValueError):
            parse({"answers": []}, [CARDS[0], dict(CARDS[1], tag="A")])


if __name__ == "__main__":
    unittest.main()
