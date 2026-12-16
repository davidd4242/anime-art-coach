"""R25 review ballots: strict checks on a visual-review verdict file.

A ballot only records what a reviewer saw. It never grants a write: the returned
records carry no permission field, and callers still apply their own safety gates.
Anything outside the single schema (extra keys, other batches, missing or extra ids,
loose types, control characters) is refused rather than repaired.
"""

from __future__ import annotations

import copy
import json
import math
import unicodedata

SCHEMA = 1
FIELDS = ("id", "surface", "light", "issue", "confidence", "reason")
CHOICES = {
    "surface": frozenset({"hair", "skin", "fabric", "accessory", "background", "unknown"}),
    "light": frozenset({"lit", "shade", "transition", "reflection", "unknown"}),
    "issue": frozenset({"spot", "bleed", "shadow", "intent", "uncertain"}),
    "confidence": frozenset({"high", "medium", "low"}),
}
MAX_REASON = 300
MAX_ID = 200
_TOP = frozenset({"schema", "batch_id", "decisions"})


class BallotError(ValueError):
    """The ballot is malformed, incomplete or reaches beyond its batch."""


def _text(value, where, limit):
    if type(value) is not str:
        raise BallotError(f"{where} must be a string")
    if not value.strip() or len(value) > limit:
        raise BallotError(f"{where} must hold 1..{limit} characters, not only blanks")
    for char in value:
        kind = unicodedata.category(char)
        if kind[0] == "C" or kind in ("Zl", "Zp"):
            raise BallotError(f"{where} contains a control, format or line-break character")
    return value


def _ident(value, where):
    _text(value, where, MAX_ID)
    if value != value.strip():
        raise BallotError(f"{where} has surrounding whitespace")
    return value


def _decision(item, where):
    if type(item) is not dict or set(item) != set(FIELDS):
        raise BallotError(f"{where} must have exactly the fields {FIELDS}")
    for field, allowed in CHOICES.items():
        if type(item[field]) is not str or item[field] not in allowed:
            raise BallotError(f"{where}.{field} must be one of {sorted(allowed)}")
    reason = _text(item["reason"], f"{where}.reason", MAX_REASON)
    if not any(char.isalnum() for char in reason):
        raise BallotError(f"{where}.reason must be readable text")
    return {field: item[field] for field in FIELDS}


def validate(payload, batch_id, ids) -> dict[str, dict]:
    """Return {id: decision} for exactly ``ids``; raise BallotError otherwise."""
    batch_id = _ident(batch_id, "expected batch_id")
    if type(ids) is not list:
        raise BallotError("ids must be a list")
    expected = [_ident(value, f"ids[{n}]") for n, value in enumerate(ids)]
    if len(set(expected)) != len(expected):
        raise BallotError("expected ids repeat")
    if type(payload) is not dict or set(payload) != _TOP:
        raise BallotError(f"ballot must be an object with exactly {sorted(_TOP)}")
    if type(payload["schema"]) is not int or payload["schema"] != SCHEMA:
        raise BallotError(f"schema must be the integer {SCHEMA}")
    if type(payload["batch_id"]) is not str or payload["batch_id"] != batch_id:
        raise BallotError("ballot belongs to another batch")
    decisions = payload["decisions"]
    if type(decisions) is not list:
        raise BallotError("decisions must be a list")
    found = {}
    for n, item in enumerate(decisions):
        record = _decision(item, f"decisions[{n}]")
        key = _ident(record["id"], f"decisions[{n}].id")
        if key in found:
            raise BallotError(f"decisions[{n}] repeats an id")
        found[key] = record
    missing, extra = set(expected) - found.keys(), found.keys() - set(expected)
    if missing or extra:
        raise BallotError(
            f"decisions must cover the batch exactly: {len(missing)} missing, {len(extra)} unexpected"
        )
    return {key: copy.deepcopy(found[key]) for key in expected}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BallotError("duplicate JSON key")
        result[key] = value
    return result


def _constant(name):
    raise BallotError(f"non-finite number {name}")


def _float(text):
    value = float(text)
    if not math.isfinite(value):
        raise BallotError("non-finite number")
    return value


def loads(text) -> dict:
    """Parse ballot JSON, refusing duplicate keys, NaN/Infinity and overflowing numbers."""
    if type(text) is not str:
        raise BallotError("ballot text must be str")
    try:
        data = json.loads(text, object_pairs_hook=_unique, parse_constant=_constant, parse_float=_float)
    except BallotError:
        raise
    except (ValueError, RecursionError) as exc:
        raise BallotError(f"invalid JSON: {exc}") from None
    if type(data) is not dict:
        raise BallotError("ballot JSON must be an object")
    return data
