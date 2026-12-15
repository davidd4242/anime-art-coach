"""Map a fitted three-arm junction back to which of two contact parts is in front.

The two through arms trace the occluding contour of the front surface; the stem belongs to what is
hidden behind it. At every sample of each through arm we step along the arm's own local normal
(from neighbouring samples, so curvature and rotation are followed), leave the line's ink, and read
the visible owner over about one pen width beyond it. A probe is dropped if it meets background (0),
mixed owners, the crop edge, or a second ink line. Each sample point gives at most one vote per side.
* Far side (away from the stem): both through arms must see the same visible part -> ``front``.
* Near side (stem side): at least one arm must see the other listed part; the other arm may see a
  third object or the same back part (a back-object line ending at the contour).
Anything else (too few votes, split majorities, front on both sides, ...) abstains.
"""

from __future__ import annotations

import math

import numpy as np

_MIN_VOTES = 3
_SUPPORT = 0.75
_STEP = 0.5
_EDGE_SLACK = 1.0  # px of re-entered ink after the exit still counted as the same (aliased) line
_MIN_STEM_SIDE = math.sin(math.radians(20.0))
_MIN_NORMAL_ALIGN = 0.3


def _abstain(reason, **extra):
    return {"front": None, "reason": reason, "confidence": 0.0, **extra}


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-9 else None


def _probe(owners, ink, p, nrm, half_width, pen_width):
    """Owner label just beyond the line's ink along ``nrm``, or None if not cleanly visible."""
    h, w = owners.shape
    reach, span = half_width + 1.5 * pen_width + 2.0, max(1.0, 0.75 * pen_width)
    d, exit_at, labels = 0.0, None, []
    while True:
        if exit_at is None and d > reach:
            return None
        x, y = round(p[0] + nrm[0] * d), round(p[1] + nrm[1] * d)
        if not (0 <= x < w and 0 <= y < h):
            return None
        if ink[y, x]:
            if exit_at is not None and d - exit_at > _EDGE_SLACK:
                return None  # another ink line before this side was read
            exit_at, labels = None, []  # still on this line's jagged edge
        else:
            exit_at = d if exit_at is None else exit_at
            labels.append(int(owners[y, x]))
            if d - exit_at >= span:
                break
        d += _STEP
    return labels[0] if labels[0] != 0 and labels.count(labels[0]) == len(labels) else None


def _side_votes(owners, ink, centre, arm, side_normal, pen_width):
    pts = centre + arm[:, :2]
    n = len(pts)
    votes = {1: [], -1: []}
    for k in range(n):
        tangent = _unit(pts[min(k + 2, n - 1)] - pts[max(k - 2, 0)])
        if tangent is None:
            continue
        nrm = np.array([-tangent[1], tangent[0]])
        if abs(float(nrm @ side_normal)) < _MIN_NORMAL_ALIGN:
            continue
        nrm = nrm if nrm @ side_normal > 0 else -nrm
        for side in (1, -1):
            label = _probe(owners, ink, pts[k], side * nrm, 0.5 * max(float(arm[k, 2]), 0.0), pen_width)
            if label is not None:
                votes[side].append(label)
    return votes


def _majority(labels):
    if len(labels) < _MIN_VOTES:
        return None, 0.0
    values, counts = np.unique(np.asarray(labels), return_counts=True)
    k = int(np.argmax(counts))
    support = float(counts[k]) / len(labels)
    return (int(values[k]) if support >= _SUPPORT else None), support


def infer_banks(owners, ink, centre, arms, fit, parts, pen_width):
    if not isinstance(owners, np.ndarray) or owners.ndim != 2 or owners.dtype != np.uint16:
        raise ValueError("owners must be a 2-D uint16 array")
    if not isinstance(ink, np.ndarray) or ink.dtype != np.bool_ or ink.shape != owners.shape:
        raise ValueError("ink must be a bool array shaped like owners")
    pw = float(pen_width)
    c = np.asarray(centre, dtype=float)
    if (
        isinstance(pen_width, bool)
        or not math.isfinite(pw)
        or pw <= 0
        or c.shape != (2,)
        or not np.isfinite(c).all()
    ):
        raise ValueError("pen_width must be positive and centre a finite (x, y)")
    parts = list(parts)
    if (
        len(parts) != 2
        or any(isinstance(p, bool) or not isinstance(p, (int, np.integer)) or p <= 0 for p in parts)
        or parts[0] == parts[1]
    ):
        raise ValueError("parts must be two distinct positive integer labels")
    parts = [int(p) for p in parts]
    arms = [np.asarray(a, dtype=float) for a in arms]
    if len(arms) != 3 or any(a.ndim != 2 or a.shape[1] != 3 or len(a) == 0 for a in arms):
        raise ValueError("arms must be three N x 3 arrays")
    if not isinstance(fit, dict):
        raise ValueError("fit must be the dict returned by fit_junction")  # noqa: TRY004 - JSON data contract
    if fit.get("through") is None:
        return _abstain("no through pair")
    i, j = (int(v) for v in fit["through"])
    if sorted((i, j)) not in ([0, 1], [0, 2], [1, 2]) or fit.get("stem") != 3 - i - j:
        raise ValueError("fit through/stem are inconsistent")
    if not all(np.isfinite(a).all() for a in arms):
        return _abstain("non-finite arms")
    dirs = [_unit(a[:, :2].mean(axis=0)) for a in arms]
    if any(d is None for d in dirs) or _unit(dirs[i] - dirs[j]) is None:
        return _abstain("degenerate arms")
    along = _unit(dirs[i] - dirs[j])
    side_normal = np.array([-along[1], along[0]])
    lean = float(side_normal @ dirs[3 - i - j])
    if abs(lean) < _MIN_STEM_SIDE:
        return _abstain("stem along through line")
    side_normal = side_normal if lean > 0 else -side_normal
    vi, vj = (_side_votes(owners, ink, c, arms[k], side_normal, pw) for k in (i, j))
    counts = [len(vi[-1]), len(vj[-1]), len(vi[1]), len(vj[1])]
    evidence = {"far_votes": min(counts[:2]), "near_votes": min(counts[2:])}
    if min(counts) < _MIN_VOTES:
        return _abstain("too few visible samples", **evidence)
    (far_i, s1), (far_j, s2), (near_i, s3), (near_j, s4) = (
        _majority(v) for v in (vi[-1], vj[-1], vi[1], vj[1])
    )
    evidence["support"] = round(min(s1, s2, s3, s4), 4)
    if None in (far_i, far_j, near_i, near_j):
        return _abstain("conflicting samples", **evidence)
    if far_i != far_j:
        return _abstain("far side split", **evidence)
    front = far_i
    if front not in parts:
        return _abstain("far side not a contact part", **evidence)
    back = parts[1] if front == parts[0] else parts[0]
    if front in (near_i, near_j):
        return _abstain("front on both sides", **evidence)
    if back not in (near_i, near_j):
        return _abstain("back part not seen", **evidence)
    fit_conf = float(fit.get("confidence", 0.0))
    fit_conf = min(max(fit_conf, 0.0), 1.0) if math.isfinite(fit_conf) else 0.0
    plenty = min(1.0, min(counts) / (2.0 * _MIN_VOTES))
    confidence = fit_conf * min(s1, s2, s3, s4) * (0.5 + 0.5 * plenty)
    reason = "back line ends at contour" if near_i == near_j else "back part beside third object"
    return {"front": front, "reason": reason, "confidence": round(confidence, 4), **evidence}
