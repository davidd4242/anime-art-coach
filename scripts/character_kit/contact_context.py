"""Advise a front for one confirmed, still undecided direct contact from deduplicated source families.

``combine(parts, extent, peers, profile, vision, local) -> dict``; each input is
``{"front": a | b | None, "confidence": 0..1}`` or ``None``:
extent (shape), peers (other contacts in the same picture), profile (image-wide category prior),
vision (one local VLM look), local (measured at this seam).

* profile and vision come from one model: they form a single family. vision (local) speaks for it;
  profile only when vision is silent; if they disagree the model is dropped and ``conflict`` set.
* Votes under ``_WEAK`` confidence are ignored (neither support nor opposition).
* A front is advised only with a local basis (shape, measure or vision) **and** at least one other
  independent family. peers and profile can only support, never decide.
* Any opposing vote at or above ``_STRONG`` rejects (``strong_conflict``). Ties give nothing.
Advice only: inputs are never modified, nothing is read or written.
"""

from __future__ import annotations

import math
from numbers import Integral, Real

_WEAK, _STRONG = 0.35, 0.65
_WEIGHT = {"shape": 1.0, "measure": 1.0, "vision": 0.8, "peers": 0.6, "prior": 0.6}
_LOCAL = {"shape", "measure", "vision"}
_ORDER = tuple(_WEIGHT)


def _pid(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _vote(item, a, b, name):
    if item is None:
        return None
    if not isinstance(item, dict):
        raise ValueError(f"{name} must be a dict or None")  # noqa: TRY004 - consistently reject malformed evidence
    front, conf = item.get("front"), item.get("confidence")
    if front is not None and _pid(front) not in (a, b):
        raise ValueError(f"{name}.front must be one of the parts or None")
    if isinstance(conf, bool) or not isinstance(conf, Real) or not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError(f"{name}.confidence must be in [0, 1]")
    return None if front is None or conf < _WEAK else (int(front), float(conf))


def _out(front, confidence, reason, sources, conflict):
    return {
        "front": front,
        "confidence": round(min(max(confidence, 0.0), 1.0), 4),
        "reason": reason,
        "sources": [k for k in _ORDER if k in sources],
        "conflict": bool(conflict),
    }


def combine(parts, extent, peers, profile, vision, local):
    if not isinstance(parts, (list, tuple)) or len(parts) != 2:
        raise ValueError("parts must be [a, b]")
    a, b = (_pid(p) for p in parts)
    if a is None or b is None or a <= 0 or b <= 0 or a == b:
        raise ValueError(f"parts must be two distinct positive ids, got {parts!r}")
    fams = {
        "shape": _vote(extent, a, b, "extent"),
        "measure": _vote(local, a, b, "local"),
        "peers": _vote(peers, a, b, "peers"),
    }
    seen, prior = _vote(vision, a, b, "vision"), _vote(profile, a, b, "profile")
    model_clash = bool(seen and prior and seen[0] != prior[0])
    if not model_clash:
        fams["vision" if seen else "prior"] = seen or prior
    fams = {k: v for k, v in fams.items() if v is not None}
    if not fams:
        return _out(None, 0.0, "model_self_conflict" if model_clash else "no_evidence", (), model_clash)
    score = {a: 0.0, b: 0.0}
    for name, (front, conf) in fams.items():
        score[front] += _WEIGHT[name] * conf
    if score[a] == score[b]:
        return _out(None, 0.0, "tied", fams, True)
    front = a if score[a] > score[b] else b
    pro = {k for k, (f, _) in fams.items() if f == front}
    con = {k: c for k, (f, c) in fams.items() if f != front}
    conflict = model_clash or bool(con)
    if any(c >= _STRONG for c in con.values()):
        return _out(None, 0.0, "strong_conflict", fams, True)
    if not pro & _LOCAL:
        return _out(None, 0.0, "no_local_basis", pro, conflict)
    if len(pro) < 2:
        return _out(None, 0.0, "single_source", pro, conflict)
    sure = 1.0 - math.prod(1.0 - _WEIGHT[k] * fams[k][1] for k in pro)
    sure *= 1.0 - max((_WEIGHT[k] * c for k, c in con.items()), default=0.0)
    return _out(front, sure, "adopted", pro, conflict)
