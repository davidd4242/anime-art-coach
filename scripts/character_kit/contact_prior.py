"""Leave-pair-out order prior from other contacts of the same two materials in one image.

``estimate(parts, families, examples, groups=None)`` reads reliable directed examples (rows from
``contact_examples.select``) between *other* objects whose families are the queried two, and
reports which side tends to be in front. Weak evidence only: it never edits or decides alone.

- The queried pair and every fragment grouped with either side are excluded entirely.
- Each object pair (after mapping fragments to their representative) votes once, with its best
  weight; repeated rows and repeated positions add nothing. Independence is the smaller of the
  number of voting object pairs and the number of distinct grid cells they occupy.
- An object pair seen in both directions votes both ways. Opposite evidence lowers confidence
  sharply and a minority share of one third or more abstains.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

CAP = 0.6  # a prior never reaches the confidence of a measured seam
ABSTAIN_SHARE = 1 / 3


def _id(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError("ids must be positive integers")
    return int(value)


def _two(values, check, what):
    if not isinstance(values, (list, tuple)) or len(values) != 2:
        raise ValueError(f"{what} must have two entries")
    return [check(v) for v in values]


def _family(value):
    if not isinstance(value, str) or not value:
        raise ValueError("families must be non-empty strings")
    return value


def _answer(front, confidence, reason, pairs):
    return {"front": front, "confidence": round(confidence, 4), "reason": reason, "pairs": pairs}


def estimate(parts, families, examples, groups=None):
    a, b = _two(parts, _id, "parts")
    fa, fb = _two(families, _family, "families")
    if a == b:
        raise ValueError("parts must differ")
    groups = groups or {}

    def rep(k):
        return _id(groups.get(k, k))

    query = {rep(a), rep(b)}
    if fa == fb:
        return _answer(None, 0.0, "same_family", 0)
    votes = {}  # object pair -> {side: best weight}
    cells = {}  # object pair -> grid cells
    assigned = {}
    for row in examples or ():
        x, y = _two(row.get("parts"), _id, "example parts")
        kinds = _two(row.get("families"), _family, "example families")
        front = _id(row.get("front"))
        weight = row.get("weight")
        if isinstance(weight, bool) or not isinstance(weight, Real) or not 0 <= weight <= 1:
            raise ValueError("example weight must lie in [0, 1]")
        if front not in (x, y) or not math.isfinite(weight):
            raise ValueError("example front must be one of its parts")
        if sorted(kinds) != sorted((fa, fb)) or weight == 0:
            continue
        key = tuple(sorted((rep(x), rep(y))))
        if key[0] == key[1] or query & set(key):
            continue  # same object, or touches the queried pair or its fragments
        for representative, material in zip((rep(x), rep(y)), kinds, strict=True):
            if assigned.setdefault(representative, material) != material:
                # Reordering two ids without reordering the corresponding
                # classes must not masquerade as a second agreeing example.
                return _answer(None, 0.0, "conflict", 0)
        side = a if kinds[(x, y).index(front)] == fa else b
        best = votes.setdefault(key, {})
        best[side] = max(best.get(side, 0.0), float(weight))
        cells.setdefault(key, set()).add(str(row.get("grid")))
    if not votes:
        return _answer(None, 0.0, "no_examples", 0)
    keys = sorted(votes)
    score = {s: math.fsum(votes[k].get(s, 0.0) for k in keys) for s in (a, b)}
    total = score[a] + score[b]
    independent = min(len(keys), len(set().union(*(cells[k] for k in keys))))
    minority = min(score.values()) / total
    if minority >= ABSTAIN_SHARE:
        return _answer(None, 0.0, "conflict", independent)
    front = a if score[a] > score[b] else b
    mean = abs(score[a] - score[b]) / len(keys)
    confidence = CAP * mean * (1 - 0.5**independent) * (1 - 2 * minority)
    reason = "single_pair" if independent == 1 else "opposed" if minority else "consensus"
    return _answer(front, confidence, reason, independent)
