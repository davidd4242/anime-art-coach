"""Geometric evidence for which two arms of a three-way stroke junction pass straight through.

``fit_junction(arms, pen_width)`` returns ``{"through", "stem", "confidence", "reason"}``.

Math
----
All positions and widths are divided by ``pen_width`` first, so every threshold below is in pen
units. The given origin is never used: everything is built from the samples themselves, so the
answer is invariant to translation, rotation and uniform scaling (positions, widths and
``pen_width`` scaled together). Arms are only compared pairwise and ranked by cost, so permuting
the input permutes the indices of the answer and nothing else.

1. Per-arm robust quadratic. Take the PCA axis ``e`` of the arm (oriented so the later, farther
   samples have larger projection) and its left normal ``n = R90 e``. In that frame fit
   ``v = a + b u + c u^2`` by Huber IRLS (k = 1.5, scale = 1.4826 MAD with a 0.03 pen floor) with a
   5 % relative ridge on ``c``. At the near end ``u0 = min u`` this gives the near point ``q``, the
   outward unit tangent ``t ~ e + v'(u0) n`` and the signed curvature
   ``kappa = 2c / (1 + v'(u0)^2)^(3/2)`` (positive = turning left while walking outward).
   The robust scale is the arm's noise estimate.

2. A pair (i, j) is one stroke if walking *in* along j and *out* along i is smooth. Walking a
   curve backwards flips the sign of curvature, so on the j side the walking curvature is
   ``-kappa_j``. With the chord ``L = |q_i - q_j|`` across the junction:
   * turn: heading change from ``-t_j`` to ``t_i`` minus the turn the curvature predicts,
     ``(kappa_i - kappa_j) / 2 * L`` (clamped to 20 degrees);
   * curvature continuity: ``kappa_i + kappa_j ~ 0``;
   * extrapolated position: walking in from ``q_j`` the circle of curvature ``-kappa_j`` puts the
     other near point at lateral offset ``-kappa_j L^2 / 2``; the miss
     ``|n_d . (q_i - q_j) + kappa_j L^2 / 2|`` is symmetrised over both directions;
   * one curve: a single robust quadratic over both arms in the frame whose axis is
     ``(t_i - t_j)/|t_i - t_j|`` (each arm must lie on its own side of the chord midpoint); only the
     residual in excess of the arms' own noise counts;
   * width: ``ln`` of the ratio of near-end widths.
   ``cost = sum (term / sigma)^2``.

3. Decision. Abstain if an arm is too short or degenerate, too noisy, if two arms leave in nearly
   the same direction, if no pair passes the cost and turn limits (``symmetric Y`` when the three
   pair turns are all alike), if the runner-up pair is also acceptable or too close in cost
   (``ambiguous continuation``), or if the stem or a through arm narrows towards the junction
   (a natural taper rather than an occlusion). Otherwise the cheapest pair is ``through`` and the
   remaining arm is the occluded ``stem`` candidate. Confidence multiplies the absolute fit
   ``exp(-best / 18)``, the separation ``1 - exp(-(second - best) / 12)`` and a noise factor.
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np

_MIN_POINTS = 4
_MIN_EXTENT = 1.0  # pen widths along the arm
_MAX_NOISE = 0.35  # pen widths, robust residual scale of a single arm
_NOISE_FLOOR = 0.03
_OVERLAP = math.radians(15.0)
_MAX_TURN = math.radians(25.0)
_MAX_PREDICTED_TURN = math.radians(20.0)
_KAPPA_CLAMP = 0.15  # 1 / pen width
_SIG_ANGLE = math.radians(12.0)
_SIG_CURV = 0.12
_SIG_RESID = 0.25
_SIG_WIDTH = 0.35
_ACCEPT = 9.0
_MARGIN = 6.0
_TAPER = 0.55
_SYMMETRY = math.radians(20.0)


def _abstain(reason):
    return {"through": None, "stem": None, "confidence": 0.0, "reason": reason}


def _rot90(v):
    return np.array([-v[1], v[0]])


def _robust_quadratic(u, v, ridge=0.05):
    """Huber IRLS fit of v = a + b u + c u^2; returns (beta, robust residual scale)."""
    x = np.column_stack([np.ones_like(u), u, u * u])
    wts = np.ones_like(u)
    beta, scale = np.zeros(3), _NOISE_FLOOR
    for _ in range(25):
        xtw = x.T * wts
        a = xtw @ x
        a[2, 2] *= 1.0 + ridge
        a += np.eye(3) * 1e-9 * max(float(np.trace(a)), 1.0)
        beta = np.linalg.lstsq(a, xtw @ v, rcond=None)[0]
        r = v - x @ beta
        scale = max(1.4826 * float(np.median(np.abs(r))), _NOISE_FLOOR)
        new = np.minimum(1.0, 1.5 * scale / np.maximum(np.abs(r), 1e-12))
        if np.allclose(new, wts, atol=1e-7):
            break
        wts = new
    return beta, scale


def _fit_arm(xy, width):
    m = xy.mean(axis=0)
    d = xy - m
    e = np.linalg.eigh(d.T @ d)[1][:, 1]
    u = d @ e
    half = len(u) // 2
    if u[half:].mean() < u[:half].mean():
        e, u = -e, -u
    n = _rot90(e)
    v = d @ n
    beta, noise = _robust_quadratic(u, v)
    u0 = float(u.min())
    slope = float(beta[1] + 2.0 * beta[2] * u0)
    tangent = e + slope * n
    near_width = float(np.median(width[:3]))
    return {
        "xy": xy,
        "q": m + u0 * e + float(beta[0] + beta[1] * u0 + beta[2] * u0 * u0) * n,
        "t": tangent / np.linalg.norm(tangent),
        "kappa": float(2.0 * beta[2] / (1.0 + slope * slope) ** 1.5),
        "noise": noise,
        "extent": float(u.max() - u0),
        "near_width": near_width,
        "taper": near_width / float(np.median(width)),
    }


def _pair_cost(fa, fb):
    """Continuity cost of walking in along arm b and out along arm a, and the residual turn."""
    ta, tb = fa["t"], fb["t"]
    gap = fa["q"] - fb["q"]
    length = float(np.hypot(gap[0], gap[1]))
    ka, kb = (float(np.clip(f["kappa"], -_KAPPA_CLAMP, _KAPPA_CLAMP)) for f in (fa, fb))
    heading = math.atan2(float(-tb[0] * ta[1] + tb[1] * ta[0]), float(-tb @ ta))
    predicted = float(np.clip(0.5 * (ka - kb) * length, -_MAX_PREDICTED_TURN, _MAX_PREDICTED_TURN))
    turn = abs(heading - predicted)
    axis = (ta - tb) / np.linalg.norm(ta - tb)
    normal = _rot90(axis)
    mid = 0.5 * (fa["q"] + fb["q"])
    da, db = fa["xy"] - mid, fb["xy"] - mid
    ua, ub = da @ axis, db @ axis
    if np.mean(ua > 0) < 0.8 or np.mean(ub < 0) < 0.8:
        return math.inf, turn
    _, resid = _robust_quadratic(np.concatenate([ua, ub]), np.concatenate([da @ normal, db @ normal]))
    excess = math.sqrt(max(resid * resid - max(fa["noise"], fb["noise"]) ** 2, 0.0))
    off_b = abs(float(_rot90(-tb) @ gap) + 0.5 * length * length * kb)
    off_a = abs(float(_rot90(-ta) @ -gap) + 0.5 * length * length * ka)
    offset = 0.5 * (off_a + off_b)
    width = math.log(fa["near_width"] / fb["near_width"])
    cost = (
        (turn / _SIG_ANGLE) ** 2
        + ((ka + kb) / _SIG_CURV) ** 2
        + (excess / _SIG_RESID) ** 2
        + (offset / (0.3 + 0.06 * length)) ** 2
        + (width / _SIG_WIDTH) ** 2
    )
    return cost, turn


def fit_junction(arms, pen_width):
    if isinstance(pen_width, (bool, np.bool_)):
        raise ValueError("pen_width must be a positive number")  # noqa: TRY004 - use the same invalid-data exception for JSON and NumPy
    pw = float(pen_width)
    if not math.isfinite(pw) or pw <= 0:
        raise ValueError("pen_width must be a positive finite number")
    if isinstance(arms, (str, bytes)) or len(arms) != 3:
        raise ValueError("arms must be a sequence of exactly 3 arrays")
    data = []
    for k, arm in enumerate(arms):
        a = np.asarray(arm, dtype=float)
        if a.ndim != 2 or a.shape[1] != 3:
            raise ValueError(f"arm {k} must be an N x 3 array (x, y, width)")
        data.append(a)
    if min(len(a) for a in data) < _MIN_POINTS:
        return _abstain("too few points")
    if not all(np.isfinite(a).all() for a in data):
        return _abstain("non-finite samples")
    fits = [_fit_arm(a[:, :2] / pw, np.maximum(a[:, 2] / pw, 0.05)) for a in data]
    if min(f["extent"] for f in fits) < _MIN_EXTENT:
        return _abstain("degenerate arm")
    max_noise = max(f["noise"] for f in fits)
    if max_noise > _MAX_NOISE:
        return _abstain("noisy samples")
    for i, j in combinations(range(3), 2):
        if math.acos(float(np.clip(fits[i]["t"] @ fits[j]["t"], -1.0, 1.0))) < _OVERLAP:
            return _abstain("overlapping arms")
    scored = sorted((*_pair_cost(fits[i], fits[j]), (i, j)) for i, j in combinations(range(3), 2))
    (best, best_turn, pair), (second, _, _) = scored[0], scored[1]
    if best > _ACCEPT or best_turn > _MAX_TURN:
        turns = [s[1] for s in scored]
        return _abstain("symmetric Y" if max(turns) - min(turns) < _SYMMETRY else "no continuous pair")
    if second <= _ACCEPT or second - best < _MARGIN:
        return _abstain("ambiguous continuation")
    i, j = pair
    stem = 3 - i - j
    if fits[stem]["taper"] < _TAPER:
        return _abstain("stem tapers")
    if min(fits[i]["taper"], fits[j]["taper"]) < _TAPER:
        return _abstain("through arm tapers")
    separation = 1.0 - math.exp(-(second - best) / (2.0 * _MARGIN)) if math.isfinite(second) else 1.0
    confidence = math.exp(-best / (2.0 * _ACCEPT)) * separation / (1.0 + (max_noise / 0.2) ** 2)
    return {
        "through": [int(i), int(j)],
        "stem": int(stem),
        "confidence": round(float(min(max(confidence, 0.0), 1.0)), 4),
        "reason": "continuous pair",
    }
