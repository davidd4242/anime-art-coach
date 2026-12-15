"""Strict reading of one batched visual answer about local contact order.

``parse(reply, cards)`` returns ``{card id: {front, confidence, reason, disagreement}}`` for every
card. ``reply`` is the JSON text or the decoded object of one answer:
``{"answers": [{"tag", "first", "second", "front", "clear"}]}``. Only those fields are accepted.

A reply with an extra field, a duplicate or unknown tag, a float or bool where an integer is
expected, a score, or a type outside the vocabulary is rejected as a whole, and every card stays
undecided. A missing, unclear or front-0 answer leaves its card undecided. A clear answer whose
named types contradict the card's known types is flagged as a disagreement but gives no direction.
``unknown`` on either side is never counted as counter-evidence. Malformed cards are a caller
error and raise ``ValueError``.
"""

from __future__ import annotations

import json

TYPES = frozenset(("hair", "face", "arm", "leg", "cloth", "trim", "shoe", "extra", "unknown"))
TAGS = tuple("ABCDEFGH")
_ANSWER = frozenset(("tag", "first", "second", "front", "clear"))


def _int(v):
    return type(v) is int


def _cards(cards):
    if not isinstance(cards, list) or len(cards) > len(TAGS):
        raise ValueError("cards must be a list of at most 8 items")
    out, ids = {}, set()
    for c in cards:
        if not isinstance(c, dict) or set(c) != {"tag", "id", "parts", "families"}:
            raise ValueError("card fields must be tag, id, parts, families")
        tag, cid, parts, fams = c["tag"], c["id"], c["parts"], c["families"]
        if (
            not isinstance(tag, str)
            or tag not in TAGS
            or tag in out
            or not _int(cid)
            or cid <= 0
            or cid in ids
        ):
            raise ValueError("card tag or id is invalid or repeated")
        if (
            not isinstance(parts, list)
            or len(parts) != 2
            or not all(_int(p) and p > 0 for p in parts)
            or parts[0] == parts[1]
            or not isinstance(fams, list)
            or len(fams) != 2
            or not all(isinstance(t, str) and t in TYPES for t in fams)
        ):
            raise ValueError("card parts or families are invalid")
        out[tag] = c
        ids.add(cid)
    return out


def _answers(reply, tags):
    """The decoded answers by tag, or None when anything in the reply is out of contract."""

    def unique(pairs):
        keys = [k for k, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate key")
        return dict(pairs)

    def constant(name):
        raise ValueError("non-finite number " + name)

    try:
        if isinstance(reply, (str, bytes)):
            reply = json.loads(reply, object_pairs_hook=unique, parse_constant=constant)
    except (ValueError, TypeError):
        return None
    if not isinstance(reply, dict) or set(reply) != {"answers"} or not isinstance(reply["answers"], list):
        return None
    found = {}
    for a in reply["answers"]:
        if not isinstance(a, dict) or set(a) != _ANSWER:
            return None
        if not isinstance(a["tag"], str) or a["tag"] not in tags or a["tag"] in found:
            return None
        if not all(isinstance(a[k], str) and a[k] in TYPES for k in ("first", "second")):
            return None
        if not _int(a["front"]) or a["front"] not in (0, 1, 2) or type(a["clear"]) is not bool:
            return None
        found[a["tag"]] = a
    return found


def _open(reason, disagreement=False):
    return {"front": None, "confidence": 0.0, "reason": reason, "disagreement": disagreement}


def _read(card, a):
    if a is None:
        return _open("missing")
    if not a["clear"]:
        return _open("unclear")
    said, known = (a["first"], a["second"]), card["families"]
    conflict = [s != "unknown" and k != "unknown" and s != k for s, k in zip(said, known)]
    if any(conflict):
        swapped = said == (known[1], known[0]) and known[0] != known[1]
        return _open("swapped_families" if swapped else "family_conflict", True)
    if a["front"] == 0:
        return _open("unknown_front")
    confirmed = sum(s == k != "unknown" for s, k in zip(said, known))
    return {
        "front": card["parts"][a["front"] - 1],
        "confidence": (0.6, 0.7, 0.8)[confirmed],
        "reason": "visual_front",
        "disagreement": False,
    }


def parse(reply, cards):
    by_tag = _cards(cards)
    answers = _answers(reply, by_tag)
    if answers is None:
        return {c["id"]: _open("rejected_reply") for c in by_tag.values()}
    return {c["id"]: _read(c, answers.get(tag)) for tag, c in by_tag.items()}
