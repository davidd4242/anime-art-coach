"""Deterministic, stdlib-only candidate scheduler for small-budget visual review.

Selects up to ``budget`` (1..8) proposals from ``semantic_proposals.Proposal``
candidates without reading images or ground truth:

1. Pool-relative scoring normalizes each generator kind independently so raw
   scores from different generators are never compared directly. Effective rank
   counts distinct non-redundant leaders ahead of an item so dense near-duplicate
   clusters cannot drown out distant candidates.
2. Coverage seeding reserves one ``contact`` and one mislabel candidate
   (``shared_label`` or ``island``) whenever mutually independent candidates
   exist and ``budget >= 2``, and also covers ``conflict`` when ``budget >= 3``.
3. Greedy marginal-gain fill balances spatial diversity, kind balance, distinct
   interfaces of the same part, and suppression of near-duplicates or repeated
   questions on the same disputed object. Fewer than ``budget`` items may be
   returned when remaining candidates are redundant.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_KIND_ORDER = {
    "shared_label": 0,
    "contact": 1,
    "island": 2,
    "conflict": 3,
}
_SEED_LIMIT = 16


@dataclass(frozen=True)
class _Entry:
    proposal: object
    kind: str
    priority: float
    cx: float
    cy: float
    primary: int | None
    parts: frozenset[int]
    interface: frozenset[int]
    contact: int
    tie_key: tuple
    base_score: float = 1.0


def _safe_float(value: object) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(out):
        return 0.0
    if math.isinf(out):
        return 1e300 if out > 0 else -1e300
    return out


def _kind_rank(kind: str) -> tuple[int, str]:
    return (_KIND_ORDER.get(kind, len(_KIND_ORDER)), kind)


def _center(proposal: object) -> tuple[float, float]:
    anchors = proposal.anchors
    if anchors:
        count = len(anchors)
        return (
            sum(_safe_float(pt[0]) for pt in anchors) / count,
            sum(_safe_float(pt[1]) for pt in anchors) / count,
        )
    l, t, r, b = proposal.box
    return (
        0.5 * (_safe_float(l) + _safe_float(r)),
        0.5 * (_safe_float(t) + _safe_float(b)),
    )


def _wrap(proposal: object) -> _Entry:
    kind = str(proposal.kind)
    priority = _safe_float(proposal.priority)
    anchors = tuple((_safe_float(pt[0]), _safe_float(pt[1])) for pt in proposal.anchors)
    box = tuple(_safe_float(v) for v in proposal.box)
    owners = tuple(int(v) for v in proposal.owners)
    neighbour = int(getattr(proposal, "neighbour", 0))
    contact = int(getattr(proposal, "contact", 0))
    cx, cy = _center(proposal)

    parts = frozenset(v for v in (*owners, neighbour) if v)
    primary = owners[0] if (kind != "contact" and owners and owners[0]) else None
    if kind == "contact":
        interface = frozenset(v for v in owners if v)
    elif primary is not None:
        other = neighbour or next((v for v in owners[1:] if v and v != primary), 0)
        interface = frozenset((primary, other)) if (other and other != primary) else frozenset((primary,))
    else:
        interface = parts

    tie_key = (kind, owners, neighbour, contact, anchors, box, priority)
    return _Entry(
        proposal=proposal,
        kind=kind,
        priority=priority,
        cx=cx,
        cy=cy,
        primary=primary,
        parts=parts,
        interface=interface,
        contact=contact,
        tie_key=tie_key,
    )


def _dist_norm(a: _Entry, b: _Entry, scale: float) -> float:
    return math.hypot(a.cx - b.cx, a.cy - b.cy) / scale


def _is_redundant(a: _Entry, b: _Entry, scale: float) -> bool:
    d = _dist_norm(a, b, scale)
    if d < 0.025:
        return True
    shared = a.parts & b.parts
    if d < 0.045 and (a.kind == b.kind or bool(shared)):
        return True

    same_interface = bool(a.interface) and a.interface == b.interface
    if a.kind == "contact" and b.kind == "contact":
        if a.contact and a.contact == b.contact:
            return True
        return same_interface and d < 0.08

    if a.kind != "contact" and b.kind != "contact":
        same_primary = a.primary is not None and a.primary == b.primary
        if same_primary and (a.kind == "island" or b.kind == "island"):
            return True
        if (
            same_primary
            and (same_interface or a.interface <= b.interface or b.interface <= a.interface)
            and d < 0.12
        ):
            return True
        if same_primary and d < 0.06:
            return True
        if same_interface and d < 0.08:
            return True
    return False


def _compat(a: _Entry, b: _Entry, scale: float) -> float:
    shared = a.parts & b.parts
    if not shared:
        return 1.0
    same_interface = bool(a.interface) and a.interface == b.interface
    if a.kind == "contact" and b.kind == "contact":
        return 0.68 if same_interface else 0.86

    if a.kind != "contact" and b.kind != "contact":
        same_primary = a.primary is not None and a.primary == b.primary
        if same_primary:
            if same_interface and len(a.interface) >= 2:
                return 0.30
            return 0.62
        if same_interface:
            return 0.55
        if (a.primary is not None and a.primary in b.parts) or (
            b.primary is not None and b.primary in a.parts
        ):
            return 0.85
        return 0.94

    if same_interface:
        return 0.50 if _dist_norm(a, b, scale) < 0.12 else 0.78
    return 0.90


def _spatial_factor(item: _Entry, others: Sequence[_Entry], scale: float) -> float:
    if not others:
        return 1.0
    d_min = min(_dist_norm(item, old, scale) for old in others)
    return 0.35 + 0.65 * (1.0 - math.exp(-d_min / 0.14))


def _entity_factor(item: _Entry, others: Sequence[_Entry], scale: float) -> float:
    if not others:
        return 1.0
    worst = 1.0
    reused = 0
    for old in others:
        c = _compat(item, old, scale)
        worst = min(worst, c)
        if c < 0.90:
            reused += 1
    return worst * (0.94 ** max(0, reused - 1))


def _entry_rank_key(item: _Entry) -> tuple:
    return (-item.base_score, _kind_rank(item.kind), item.tie_key)


def _score_pool(raw_entries: list[_Entry], scale: float) -> list[_Entry]:
    ordered = sorted(raw_entries, key=lambda e: (-e.priority, e.tie_key))
    if len(ordered) <= 1:
        return ordered
    hi = ordered[0].priority
    lo = ordered[-1].priority
    span = hi - lo

    leaders: list[_Entry] = []
    scored: list[_Entry] = []
    for entry in ordered:
        is_dup = any(_is_redundant(entry, leader, scale) for leader in leaders)
        eff_rank = len(leaders)
        if not is_dup:
            leaders.append(entry)
        rank_score = 1.0 / (1.0 + 0.25 * eff_rank)
        rel_prio = (entry.priority - lo) / span if (math.isfinite(span) and span > 0.0) else 1.0
        base = 0.85 * rank_score + 0.15 * rel_prio
        scored.append(
            _Entry(
                proposal=entry.proposal,
                kind=entry.kind,
                priority=entry.priority,
                cx=entry.cx,
                cy=entry.cy,
                primary=entry.primary,
                parts=entry.parts,
                interface=entry.interface,
                contact=entry.contact,
                tie_key=entry.tie_key,
                base_score=base,
            )
        )
    return scored


def _group_representatives(entries: list[_Entry], scale: float, limit: int = _SEED_LIMIT) -> list[_Entry]:
    reps: list[_Entry] = []
    rest: list[_Entry] = []
    for item in entries:
        if len(reps) < limit and not any(_is_redundant(item, old, scale) for old in reps):
            reps.append(item)
        else:
            rest.append(item)
    if len(reps) < limit:
        reps.extend(rest[: limit - len(reps)])
    return reps


def _seed_key(group: tuple[_Entry, ...], scale: float) -> tuple:
    total = 0.0
    for idx, item in enumerate(group):
        others = group[:idx] + group[idx + 1 :]
        sf = _spatial_factor(item, others, scale)
        ef = _entity_factor(item, others, scale)
        total += item.base_score * (0.5 + 0.5 * sf * ef)
    ordered = tuple(sorted(group, key=_entry_rank_key))
    return (-total, tuple(_entry_rank_key(item) for item in ordered))


def _best_pair(group_a: list[_Entry], group_b: list[_Entry], scale: float) -> list[_Entry]:
    if not group_a or not group_b:
        return []
    reps_a = _group_representatives(group_a, scale)
    reps_b = _group_representatives(group_b, scale)
    best_key = None
    best_group: tuple[_Entry, ...] | None = None

    for a in reps_a:
        for b in reps_b:
            if _is_redundant(a, b, scale):
                continue
            cand = (a, b)
            key = _seed_key(cand, scale)
            if best_key is None or key < best_key:
                best_key = key
                best_group = cand

    if best_group is None and (len(group_a) > len(reps_a) or len(group_b) > len(reps_b)):
        for a in group_a:
            for b in group_b:
                if _is_redundant(a, b, scale):
                    continue
                cand = (a, b)
                key = _seed_key(cand, scale)
                if best_key is None or key < best_key:
                    best_key = key
                    best_group = cand
                break
            if best_group is not None:
                break

    return sorted(best_group, key=_entry_rank_key) if best_group is not None else []


def _best_triple(
    group_a: list[_Entry],
    group_b: list[_Entry],
    group_c: list[_Entry],
    scale: float,
) -> list[_Entry]:
    if not (group_a and group_b and group_c):
        return []
    reps_a = _group_representatives(group_a, scale)
    reps_b = _group_representatives(group_b, scale)
    reps_c = _group_representatives(group_c, scale)
    best_key = None
    best_group: tuple[_Entry, ...] | None = None

    for a in reps_a:
        for b in reps_b:
            if _is_redundant(a, b, scale):
                continue
            for c in reps_c:
                if _is_redundant(a, c, scale) or _is_redundant(b, c, scale):
                    continue
                cand = (a, b, c)
                key = _seed_key(cand, scale)
                if best_key is None or key < best_key:
                    best_key = key
                    best_group = cand

    if best_group is None and (
        len(group_a) > len(reps_a) or len(group_b) > len(reps_b) or len(group_c) > len(reps_c)
    ):
        for a in group_a:
            for b in group_b:
                if _is_redundant(a, b, scale):
                    continue
                for c in group_c:
                    if _is_redundant(a, c, scale) or _is_redundant(b, c, scale):
                        continue
                    return sorted((a, b, c), key=_entry_rank_key)

    return sorted(best_group, key=_entry_rank_key) if best_group is not None else []


def _coverage_seed(pools: dict[str, list[_Entry]], budget: int, scale: float) -> list[_Entry]:
    if budget < 2:
        return []
    seam = pools.get("contact", [])
    mislabel = sorted(
        [*pools.get("shared_label", []), *pools.get("island", [])],
        key=_entry_rank_key,
    )
    conflict = pools.get("conflict", [])

    if budget >= 3 and seam and mislabel and conflict:
        triple = _best_triple(seam, mislabel, conflict, scale)
        if triple:
            return triple

    if seam and mislabel:
        pair = _best_pair(seam, mislabel, scale)
        if pair:
            return pair

    if budget >= 3 and conflict:
        options: list[list[_Entry]] = []
        if seam:
            pair = _best_pair(seam, conflict, scale)
            if pair:
                options.append(pair)
        if mislabel:
            pair = _best_pair(mislabel, conflict, scale)
            if pair:
                options.append(pair)
        if options:
            return min(options, key=lambda pair: _seed_key(tuple(pair), scale))

    return []


def _marginal_score(item: _Entry, selected: Sequence[_Entry], scale: float) -> float:
    if not selected:
        return item.base_score
    same_kind = sum(1 for old in selected if old.kind == item.kind)
    kind_factor = 1.0 / (1.0 + 0.35 * same_kind)
    sf = _spatial_factor(item, selected, scale)
    ef = _entity_factor(item, selected, scale)
    return item.base_score * kind_factor * sf * ef


def pick(candidates: Sequence | Iterable, budget: int, size: tuple[float, float]) -> list:
    """Select up to ``budget`` diverse, high-marginal-gain proposals."""
    if type(budget) is not int or not 1 <= budget <= 8:
        raise ValueError("budget must be an integer between 1 and 8")
    try:
        width_raw, height_raw = size
        width, height = float(width_raw), float(height_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("size must be a positive (width, height) pair") from exc
    if not (math.isfinite(width) and math.isfinite(height) and width > 0.0 and height > 0.0):
        raise ValueError("size must be a positive (width, height) pair")

    raw_items = list(candidates)
    if not raw_items:
        return []

    scale = max(width, height)
    grouped: dict[str, list[_Entry]] = defaultdict(list)
    for proposal in raw_items:
        entry = _wrap(proposal)
        grouped[entry.kind].append(entry)

    pools: dict[str, list[_Entry]] = {}
    all_entries: list[_Entry] = []
    for kind in sorted(grouped, key=_kind_rank):
        scored = _score_pool(grouped[kind], scale)
        pools[kind] = scored
        all_entries.extend(scored)
    all_entries.sort(key=_entry_rank_key)

    selected = _coverage_seed(pools, budget, scale)
    picked_ids = {id(entry) for entry in selected}

    while len(selected) < budget:
        best_entry: _Entry | None = None
        best_key = None
        for entry in all_entries:
            if id(entry) in picked_ids:
                continue
            if any(_is_redundant(entry, old, scale) for old in selected):
                continue
            score = _marginal_score(entry, selected, scale)
            key = (-score, _kind_rank(entry.kind), entry.tie_key)
            if best_key is None or key < best_key:
                best_key = key
                best_entry = entry
        if best_entry is None:
            break
        selected.append(best_entry)
        picked_ids.add(id(best_entry))

    return [entry.proposal for entry in selected]
