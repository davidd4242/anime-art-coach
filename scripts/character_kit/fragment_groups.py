"""Explain which visible fragments are one object, without letting chains merge layers.

``group_surfaces(labels, links, contacts)`` maps every original id to a stable representative
(the smallest member id). Two fragments are linked only when the measured links all report a
strong, ink-free, same-colour continuation between them and both carry the same mergeable
material. Merging is complete-link: a group absorbs another only if no cross pair is vetoed
(a weak or barred measurement, a conflicting duplicate, a different material, or an old
contact that drew one in front of the other) and the union would not sit both in front of and
behind one third surface. So A-B and B-C never pull A and C together when A-C says no.

``direct_members(groups, parts, rows)`` lists ids of rows whose own two parts lie in the two
queried objects. A row through an intermediate object, or inside one object, never counts.

Pure and order independent: candidates are aggregated per pair and visited in a fixed order.
"""

from __future__ import annotations

import math
from collections import defaultdict
from numbers import Integral, Real

from .visible_parts import ARM, CLOTH, FAMILIES, LEG, SHOE

# Separate hair locks, faces and independent ornaments stay apart by default.
MERGEABLE = frozenset({ARM, LEG, CLOTH, SHOE})
MIN_CONFIDENCE = 0.8
MIN_CONTINUITY = 0.8
MAX_BARRIER = 0.15
MAX_GAP = 8.0
MIN_SUPPORT = 8
# fragment_links.REASONS: every other code (weak_contact, no_support, barriers) is a veto.
CONTINUOUS = "continuous_surface"


def _int(value, what):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{what} must be an integer")  # noqa: TRY004 - consistent invalid-evidence errors
    return int(value)


def _unit(link, key, upper=None):
    value = link.get(key)
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"link {key} must be a finite non-negative number")
    if upper is not None and value > upper:
        raise ValueError(f"link {key} must lie in [0, {upper}]")
    return float(value)


def _pair(parts, what):
    if not isinstance(parts, (list, tuple)) or len(parts) != 2:
        raise ValueError(f"{what} parts must be two ids")
    a, b = (_int(p, f"{what} part") for p in parts)
    if a == b:
        raise ValueError(f"{what} parts must differ")
    return min(a, b), max(a, b)


def _labels(labels):
    if not isinstance(labels, dict):
        raise ValueError("labels must be a dict")  # noqa: TRY004 - consistent invalid-evidence errors
    out = {}
    for key, value in labels.items():
        k, m = _int(key, "label id"), _int(value, "material")
        if k <= 0 or not 0 <= m < len(FAMILIES):
            raise ValueError("labels need positive ids and known materials")
        out[k] = m
    return out


def _judge(link, materials):
    """(pair, strong, confidence) for one measured link; malformed input raises."""
    if not isinstance(link, dict):
        raise ValueError("links must be dicts")  # noqa: TRY004 - consistent invalid-evidence errors
    pair = _pair(link.get("parts"), "link")
    if any(p not in materials for p in pair):
        raise ValueError("link references an unknown id")
    material = _int(link.get("material"), "link material")
    support = _int(link.get("support"), "link support")
    continuity, barrier, confidence = (_unit(link, k, 1.0) for k in ("continuity", "barrier", "confidence"))
    gap = _unit(link, "gap")
    if not isinstance(link.get("reason"), str):
        raise ValueError("link reason must be a string")  # noqa: TRY004 - consistent invalid-evidence errors
    same = materials[pair[0]] == materials[pair[1]] == material
    strong = (
        link["reason"] == CONTINUOUS
        and same
        and material in MERGEABLE
        and support >= MIN_SUPPORT
        and continuity >= MIN_CONTINUITY
        and barrier <= MAX_BARRIER
        and gap <= MAX_GAP
        and confidence >= MIN_CONFIDENCE
    )
    return pair, strong, confidence


def group_surfaces(labels, links, contacts):
    materials = _labels(labels)
    strong, score = {}, {}
    for link in links or ():
        pair, ok, confidence = _judge(link, materials)
        strong[pair] = strong.get(pair, True) and ok  # one dissenting duplicate vetoes the pair
        score[pair] = min(score.get(pair, 1.0), confidence)
    vetoed = {pair for pair, ok in strong.items() if not ok}
    over, under = defaultdict(set), defaultdict(set)
    for row in contacts or ():
        parts, front = row.get("parts"), row.get("front")
        if front is None:
            continue
        pair = _pair(parts, "contact")
        front = _int(front, "contact front")
        if front not in pair:
            continue
        back = pair[1] if front == pair[0] else pair[0]
        vetoed.add(pair)  # one drawn in front of the other: two layers, not one object
        if not row.get("review"):
            over[front].add(back)
            under[back].add(front)
    order = sorted((-score[p], *p) for p, ok in strong.items() if ok and p not in vetoed)
    root = {k: k for k in materials}
    members = {k: {k} for k in materials}
    for _, a, b in order:
        ra, rb = root[a], root[b]
        if ra == rb:
            continue
        left, right = members[ra], members[rb]
        if any((min(x, y), max(x, y)) in vetoed for x in left for y in right):
            continue
        # The witness itself may already consist of several fragments. If
        # C and D were linked first, A>C and D>B still forbid linking A-B.
        over_l = {root.get(z, z) for x in left for z in over[x]}
        under_l = {root.get(z, z) for x in left for z in under[x]}
        over_r = {root.get(z, z) for x in right for z in over[x]}
        under_r = {root.get(z, z) for x in right for z in under[x]}
        if (over_l & under_r) or (under_l & over_r):
            continue  # the union would be both in front of and behind one surface
        union = left | right
        keep = min(union)
        for k in union:
            root[k] = keep
        del members[ra], members[rb]
        members[keep] = union
    return {k: root[k] for k in sorted(materials)}


def direct_members(groups, parts, rows):
    """Ids of rows whose own edge joins the two queried objects; no intermediate hops."""
    a, b = (_int(p, "query part") for p in parts)
    if a not in groups or b not in groups:
        raise ValueError("query parts must be grouped ids")
    ga, gb = groups[a], groups[b]
    if ga == gb:
        return []
    found = set()
    for row in rows:
        x, y = _pair(row.get("parts"), "row")
        if {groups.get(x, x), groups.get(y, y)} == {ga, gb}:
            found.add(_int(row.get("id"), "row id"))
    return sorted(found)
