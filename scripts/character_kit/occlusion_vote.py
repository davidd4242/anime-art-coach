"""Fuse independent local front/back evidence at one contact into a single, order-free verdict.

``adjudicate(parts, previous, measurements, cue, layers) -> dict``

* ``parts`` = ``[a, b]``; ``previous`` is the old front id or ``None``.
* ``measurements``: ``scene_contacts.analyse`` rows of this pair at this one junction. Only their
  own measured fields are read: the depth step (via ``scene_order._depth`` / ``_edge``) and a host
  whose ``evidence.host_source`` is physical. Inherited fields (``evidence.previous``, ``curve``, a
  reference-only host) and the row's ``verdict`` (which already folds in previous, sibling and
  prior) are ignored, so an old conclusion never comes back as new evidence.
* ``cue``: one ``occlusion_cues.measure`` result (independent of the depth model) or ``None``. A
  two-scale vote weighs ``2.5 * confidence`` (always below the strong bar on its own); a weak vote
  still counts, so it can contest. A lineless ``material_t_termination`` is capped below the
  decision bar: a cel-shadow terminator meeting an outline looks the same, so it supports or
  contests but never decides alone. ``competing_evidence`` / ``competing_scales`` abstentions are
  the cue's own internal conflict and count as one.
* ``layers``: the image-wide category prior. It is accepted but never used: with no labels here it
  cannot be mapped to ids, and a prior alone must not decide a contact anyway.

Each source (``depth``, ``host``, ``cue``) is counted once, however many rows repeat it: depth is
the strongest row value when every notable row agrees, host is the single physical host. Sets and
maxima make the result independent of row order and duplication. Sources that disagree, inside a
source or between sources, give no front (``measurement_conflict``).

Against ``previous`` the new evidence is judged on its own: agreeing evidence confirms it; an
opposite verdict replaces it only with at least two agreeing independent sources and a strong
total, otherwise a clear opposite reading returns it to undecided and a weak one is recorded as a
contest. With no new evidence the old front is kept at a flat 0.5, never strengthened.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

from .scene_order import _depth, _edge

_MIN_SAMPLES = 3
_W_HOST = 2.5
_W_CUE = 2.5
_MIN_CUE_SCALES = 2
_MATERIAL_CAP = 1.4
_CUE_COMPETING = ("competing_evidence", "competing_scales")
_NOTABLE = 0.5
_DECIDE = 1.5
_STRONG = 2.5
_KEPT, _CONTESTED, _OVERTURN = 0.5, 0.35, 0.85
_ORDER = ("depth", "host", "cue")
_PHYSICAL = ("physical", "both")


def _pid(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _sign(x):
    return (x > 0) - (x < 0)


def _out(front, confidence, reason, conflict, sources):
    return {
        "front": front,
        "confidence": round(min(max(float(confidence), 0.0), 1.0), 4),
        "reason": reason,
        "conflict": bool(conflict),
        "sources": [k for k in (*_ORDER, "previous") if k in sources],
    }


def _check(parts, previous, measurements, cue):
    if not isinstance(parts, (list, tuple)) or len(parts) != 2:
        raise ValueError("parts must be [a, b]")
    a, b = (_pid(p) for p in parts)
    if a is None or b is None or a <= 0 or b <= 0 or a == b:
        raise ValueError(f"parts must be two distinct positive ids, got {parts!r}")
    if previous is not None and _pid(previous) not in (a, b):
        raise ValueError(f"previous must be None or one of {parts!r}")
    if not isinstance(measurements, list) or any(not isinstance(r, dict) for r in measurements):
        raise ValueError("measurements must be a list of dicts")
    if cue is not None and not isinstance(cue, dict):
        raise ValueError("cue must be a dict or None")
    return a, b, None if previous is None else int(previous)


def _orient(row, a, b):
    """+1 if the row's own a-side is our a, -1 if it is our b."""
    pair = row.get("parts")
    ids = [_pid(p) for p in pair] if isinstance(pair, (list, tuple)) and len(pair) == 2 else []
    if sorted(ids, key=lambda v: (v is None, v)) != sorted((a, b)):
        raise ValueError(f"measurement parts {pair!r} do not match {[a, b]!r}")
    return 1 if ids[0] == a else -1


def _sources(a, b, rows, cue):
    """Signed (toward a) term per independent source, the names in conflict, and edge blur."""
    depths, hosts, blurred = set(), set(), True
    for row in rows:
        reliability, soft = _edge(row)
        blurred &= soft
        d = _orient(row, a, b) * _depth(row, reliability)
        if abs(d) >= _NOTABLE:
            depths.add(round(d, 6))
        ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
        host = _pid(ev.get("host"))
        if ev.get("host_source") in _PHYSICAL and host in (a, b):
            hosts.add(host)
    terms, clash = {}, set()
    if depths:
        if len({_sign(d) for d in depths}) > 1:
            clash.add("depth")
        else:
            terms["depth"] = max(depths, key=abs)
    if len(hosts) > 1:
        clash.add("host")
    elif hosts:
        terms["host"] = (-1 if hosts.pop() == a else 1) * _W_HOST  # the attached piece is in front
    if cue is not None:
        front, conf, scales = _pid(cue.get("front")), cue.get("confidence"), _pid(cue.get("scales"))
        if cue.get("reason") in _CUE_COMPETING:
            clash.add("cue")
        elif (
            front in (a, b)
            and isinstance(conf, Real)
            and math.isfinite(conf)
            and (scales or 0) >= _MIN_CUE_SCALES
        ):
            weight = _W_CUE * min(max(float(conf), 0.0), 1.0)
            if cue.get("reason") in ("material_t_termination", "colour_step_ends", "ink_branch_continuity"):
                weight = min(weight, _MATERIAL_CAP)
            if weight >= _NOTABLE:
                terms["cue"] = (1 if front == a else -1) * weight
    if len({_sign(v) for v in terms.values()}) > 1:
        clash |= set(terms)
    return terms, clash, blurred


def adjudicate(parts, previous, measurements, cue=None, layers=None):
    a, b, prev = _check(parts, previous, measurements, cue)
    del layers  # image-wide prior: deliberately unused (see module docstring)
    for row in measurements:
        _orient(row, a, b)  # every row must belong to this pair
    rows = [r for r in measurements if _num_samples(r) >= _MIN_SAMPLES]
    if not rows:
        return _out(None, 0.0, "no_contact", False, ())
    terms, clash, blurred = _sources(a, b, rows, cue)
    if clash:
        return _out(None, 0.0, "measurement_conflict", True, clash)
    total = sum(terms.values())
    if not terms:
        if prev is not None:
            return _out(prev, _KEPT, "kept_previous", False, ("previous",))
        return _out(None, 0.0, "no_local_evidence", False, ())
    front = a if total > 0 else b
    sure = 1.0 / (1.0 + math.exp(-abs(total)))
    # A soft, unlined, same-coloured boundary can carry painted shading: depth alone must be strong.
    soft = blurred and set(terms) == {"depth"} and abs(total) < _STRONG
    reliable = abs(total) >= _DECIDE and not soft
    if prev is None:
        if reliable:
            return _out(front, sure, "local", False, terms)
        return _out(None, 0.0, "ambiguous_edge" if soft else "weak_evidence", False, terms)
    if front == prev:
        if reliable:
            return _out(front, sure, "confirmed_previous", False, terms)
        return _out(prev, _KEPT, "kept_previous", False, ("previous",))
    if abs(total) >= _STRONG and len(terms) >= 2:
        return _out(front, _OVERTURN * sure, "overturned_previous", True, terms)
    if reliable:
        return _out(None, 0.0, "reverted_unknown", True, terms)
    return _out(prev, _CONTESTED, "kept_previous_contested", True, ("previous",))


def _num_samples(row):
    value = row.get("samples", 0)
    return (
        float(value)
        if isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        else 0.0
    )
