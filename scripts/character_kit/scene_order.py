"""Per-contact front/back verdicts from measured contacts, with the whole-image VLM view as a prior.

``resolve(rows, labels, profile)`` takes ``contact_scan.scan_edges`` rows (one per spatially separate
contact of a part pair, ``parts = [a, b]``) and returns one verdict per row, in the same order.

Model
-----
Every source adds signed log-odds ``L`` that part ``a`` is in front (negative: ``b``):

* depth: ``step`` is the slope-corrected inverse-depth step A - B (larger = nearer). It counts only
  with enough paired samples, sign consensus, ``|step| >= max(0.02, noise)`` (a smooth ramp leaves a
  small step inside the per-sample scatter) and a z-score on the median's standard error
  ``1.2533 * noise / sqrt(paired)``. Strength ``min(3.5, z / 2) * (2 * consensus - 1)`` is scaled by
  edge reliability: a drawn line (``ink``) or a real colour edge (``delta_e`` with few ``same``
  pixels) marks a true contour; a blurred, same-coloured, unlined boundary barely counts.
* host: an attached piece is in front of its independently supported host (small patches, trims).
* curve: local tangent continuity of a contour that passes over the other part.
* sibling: other contacts of the same pair whose own evidence is strong and unanimous give weak
  support. Opposite strong siblings cancel, so over/under crossings stay local.
* prior: the VLM category relation (clear 1.2, uncertain 0.5; a self-contradicting profile gives 0).
* previous: the old local verdict is sticky.

Decisions: no physical contact (``samples`` below 3) gives nothing. The prior alone never decides,
so the image-wide category order is not stamped onto every contact. Local support beats the prior
only when strong, and then the conflict is recorded. A previous verdict stays unless strong local
evidence on a non-blurred edge contradicts it; the correction is flagged as a conflict.
"""

from __future__ import annotations

import math
from collections import defaultdict
from numbers import Integral

_CATEGORIES = {"hair", "face", "arm", "leg", "cloth", "trim", "shoe", "extra", "unknown"}
_MIN_SAMPLES = 3
_MIN_PAIRED = 6
_MIN_CONSENSUS = 0.65
_MIN_STEP = 0.02
_MIN_Z = 2.5
_DEPTH_CAP = 3.5
_W_HOST, _W_CURVE, _W_SIBLING, _W_PREVIOUS = 2.5, 1.5, 0.6, 1.0
_PRIOR = {"clear": 1.2, "uncertain": 0.5}
_MAX_LAYERS = 10
_STRONG = 2.5
_DECIDE = 1.5
_SUPPORT = 0.5
_NOTABLE = 0.5
_ORDER = ("depth", "host", "curve", "sibling", "prior", "previous")


def _num(row, key):
    try:
        value = float(row.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return value if math.isfinite(value) else 0.0


def _sign(x):
    return (x > 0) - (x < 0)


def _parts(row):
    parts = row.get("parts")
    if not isinstance(parts, (list, tuple)) or len(parts) != 2:
        raise ValueError("each row needs parts [a, b]")
    if (
        any(isinstance(p, bool) or not isinstance(p, Integral) or p <= 0 for p in parts)
        or parts[0] == parts[1]
    ):
        raise ValueError(f"parts must be two distinct positive ids, got {parts!r}")
    return int(parts[0]), int(parts[1])


def _toward(a, b, part):
    """+1 if ``part`` is a, -1 if b, 0 otherwise."""
    if isinstance(part, bool) or not isinstance(part, Integral):
        return 0
    return 1 if part == a else -1 if part == b else 0


def _category(labels, part):
    name = labels.get(part, labels.get(str(part), "unknown")) if isinstance(labels, dict) else "unknown"
    return name if name in _CATEGORIES else "unknown"


def _prior_table(profile):
    layers = profile.get("layers") if isinstance(profile, dict) else None
    table = {}
    for layer in (layers if isinstance(layers, list) else [])[:_MAX_LAYERS]:
        if not isinstance(layer, dict):
            continue
        front, back = layer.get("front"), layer.get("back")
        if front not in _CATEGORIES or back not in _CATEGORIES or front == back or "unknown" in (front, back):
            continue
        weight = _PRIOR.get(layer.get("strength"), _PRIOR["uncertain"])
        table[front, back] = max(table.get((front, back), 0.0), weight)
    return table


def _edge(row):
    ink = min(max(_num(row, "ink"), 0.0), 1.0)
    same = min(max(_num(row, "same"), 0.0), 1.0)
    colour = min(max((_num(row, "delta_e") - 2.0) / 10.0, 0.0), 1.0) * (1.0 - same)
    blurred = same >= 0.85 and _num(row, "delta_e") < 3.0 and ink < 0.2
    return max(ink, colour), blurred


def _depth(row, reliability):
    paired, step = int(_num(row, "paired")), _num(row, "step")
    noise, consensus = abs(_num(row, "noise")), _num(row, "consensus")
    if paired < _MIN_PAIRED:
        return 0.0
    if abs(step) < max(_MIN_STEP, noise) or consensus < _MIN_CONSENSUS:
        return 0.0
    z = abs(step) / (1.2533 * max(noise, 1e-3) / math.sqrt(paired))
    if z < _MIN_Z:
        return 0.0
    return (
        _sign(step) * min(_DEPTH_CAP, 0.5 * z) * (2.0 * min(consensus, 1.0) - 1.0) * (0.6 + 0.4 * reliability)
    )


def _verdict(front, total, reason, terms, direction, conflict, scale=1.0):
    sources = [k for k in _ORDER if terms.get(k) and (direction == 0 or _sign(terms[k]) == direction)]
    confidence = 0.0 if front is None else scale / (1.0 + math.exp(-abs(total)))
    return {
        "front": front,
        "confidence": round(min(max(confidence, 0.0), 1.0), 4),
        "reason": reason,
        "sources": sources,
        "conflict": bool(conflict),
    }


def _decide(row, a, b, edge, terms):
    _reliability, blurred = edge
    if _num(row, "samples") < _MIN_SAMPLES:
        return _verdict(None, 0.0, "no_contact", {}, 0, False)
    local = sum(terms.get(k, 0.0) for k in ("depth", "host", "curve"))
    support = local + terms.get("sibling", 0.0)
    prior = terms.get("prior", 0.0)
    total = support + prior
    prev = _toward(a, b, row.get("previous"))
    signs = {_sign(v) for v in terms.values() if abs(v) >= _NOTABLE} | ({prev} if prev else set())
    split = len(signs - {0}) > 1
    pick = {1: a, -1: b}
    if prev:
        terms = dict(terms, previous=prev * _W_PREVIOUS)
        if _sign(local) == -prev and abs(local) >= _STRONG and _sign(total) == -prev and not blurred:
            return _verdict(pick[-prev], total, "corrected_previous", terms, -prev, True, 0.85)
        kept = (total + prev * _W_PREVIOUS) * prev
        if _sign(support) == -prev and abs(support) >= _NOTABLE:
            return _verdict(pick[prev], max(kept, 0.0), "kept_previous_contested", terms, prev, True, 0.7)
        reason = "confirmed_previous" if _sign(local) == prev and abs(local) >= _NOTABLE else "kept_previous"
        return _verdict(pick[prev], max(kept, 0.0), reason, terms, prev, split)
    if blurred and abs(local) < _STRONG:
        return _verdict(None, 0.0, "ambiguous_edge", terms, 0, split)
    if abs(support) < _SUPPORT:
        return _verdict(None, 0.0, "prior_only" if prior else "no_local_evidence", terms, 0, split)
    if _sign(prior) == -_sign(support) and (abs(local) < _STRONG or abs(total) < _DECIDE):
        return _verdict(None, 0.0, "prior_conflict", terms, 0, True)
    if abs(total) < _DECIDE or _sign(total) != _sign(support):
        return _verdict(None, 0.0, "weak_evidence", terms, 0, split)
    direction = _sign(total)
    if _sign(prior) == -direction:
        reason = "local_overrides_prior"
    elif abs(local) < _NOTABLE:
        reason = "pair_consistency"
    else:
        reason = "local_and_prior" if prior else "local"
    return _verdict(pick[direction], total, reason, terms, direction, split, 0.85 if split else 1.0)


def resolve(rows, labels, profile):
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("rows must be a list of dicts from scan_edges")
    table = _prior_table(profile)
    base = []
    for row in rows:
        a, b = _parts(row)
        edge = _edge(row)
        terms = {
            "depth": _depth(row, edge[0]),
            "host": -_toward(a, b, row.get("host")) * _W_HOST,
            "curve": _toward(a, b, row.get("curve")) * _W_CURVE,
        }
        base.append((a, b, edge, {k: v for k, v in terms.items() if v}))
    strong = defaultdict(list)  # (low, high) -> [(index, sign toward low)]
    for idx, (a, b, _, terms) in enumerate(base):
        own = sum(terms.values())
        if abs(own) >= _STRONG:
            strong[min(a, b), max(a, b)].append((idx, _sign(own) * (1 if a < b else -1)))
    out = []
    for idx, (row, (a, b, edge, terms)) in enumerate(zip(rows, base)):
        terms = dict(terms)
        others = {s for j, s in strong[min(a, b), max(a, b)] if j != idx}
        if len(others) == 1 and edge[0] >= 0.3:
            terms["sibling"] = others.pop() * (1 if a < b else -1) * _W_SIBLING
        ca, cb = _category(labels, a), _category(labels, b)
        forward, backward = table.get((ca, cb), 0.0), table.get((cb, ca), 0.0)
        if ca != cb and bool(forward) != bool(backward):
            terms["prior"] = forward - backward
        out.append(_decide(row, a, b, edge, terms))
    return out
