"""Place a fixed budget of cubic spans using points withheld from each fit.

For a loop the clock sets the relative density of periodic spline knots.
For open paired edges the same knot vector controls both banks. Neither
choice can enlarge the editable matte.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d


def periodic(clock, count):
    """Periodic cubic basis. clock increases by count over one revolution."""
    j = np.floor(clock).astype(int)
    t = clock - j
    basis = np.zeros((len(t), count), float)
    basis[np.arange(len(t))[:, None], (j[:, None] + np.arange(-1, 3)) % count] = (
        np.column_stack([(1 - t) ** 3, 4 - 6 * t * t + 3 * t**3, 1 + 3 * t + 3 * t * t - 3 * t**3, t**3]) / 6
    )
    return basis


def _clock(points, bend):
    """Measure arc length, with optional extra resolution near sustained bends."""
    steps = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    dt = steps / max(1e-12, steps.sum())
    if bend:
        tangent = gaussian_filter1d(points, min(3.5, len(points) * 0.025), order=1, mode="wrap", axis=0)
        tangent /= np.maximum(1e-9, np.linalg.norm(tangent, axis=1, keepdims=True))
        turn = np.linalg.norm(tangent - np.roll(tangent, 1, axis=0), axis=1)
        dt += turn / max(1, turn.sum())
    return np.cumsum(dt) / max(1e-12, dt.sum())


def _knots(t, banks, count, bend):
    if not bend:
        return np.linspace(t[0], t[-1], count + 1)
    # Measure the slope change of *both* rails. A widening lock may have
    # no change in centreline direction. Use a physical-length chord so
    # that a single jittery pixel cannot monopolise the control budget.
    length = t[-1] - t[0]
    reach = max(2.0, min(0.09 * length, 0.55 * length / count))
    score = np.zeros_like(t)
    for v in banks.T:
        left = (v - np.interp(t - reach, t, v)) / reach
        right = (np.interp(t + reach, t, v) - v) / reach
        score = np.maximum(score, abs(np.arctan(left) - np.arctan(right)))
    score[(t < t[0] + reach) | (t > t[-1] - reach)] = 0
    # Integrate the bending density with an arc-length floor. Even a
    # long straight stretch must have support and a positive width.
    score = np.clip((score - 0.12) / 0.7, 0, 1)
    dt = np.diff(t) * (1.0 + 2.5 * (score[1:] + score[:-1]))
    density = np.r_[0, np.cumsum(dt)]
    return np.interp(np.linspace(0, density[-1], count + 1), density, t)


def _basis(t, knots):
    return BSpline.design_matrix(t, np.r_[[t[0]] * 3, knots, [t[-1]] * 3], 3).toarray()


def _compare(values, count, t=None):
    """Three interleaved fits. Endpoints remain constrained on open curves."""
    n = len(values)
    closed = t is None
    if n < max(20, 4 * (count + 3)) or count < 2:
        return closed, None
    scores = [[], []]
    indexes = np.arange(n)
    for split in range(3):
        train = indexes % 3 != split
        if not closed:
            train[[0, -1]] = True
        for bend in (False, True):
            if closed:
                phase = _clock(values[train], bend)
                at = indexes[train]
                clock = np.interp(
                    indexes, np.r_[at[-1] - n, at, at[0] + n], np.r_[phase[-1] - 1, phase, phase[0] + 1]
                )
                basis = periodic(clock * count, count)
            else:
                knots = _knots(t[train], values[train], count, bend)
                basis = _basis(t, knots)
            coeff, _, rank, _ = np.linalg.lstsq(basis[train], values[train], rcond=None)
            if rank != basis.shape[1]:
                return closed, None
            prediction = np.einsum("ij,jk->ik", basis[~train], coeff)
            scores[bend].extend(np.linalg.norm(prediction - values[~train], axis=1))
    flat, turn = (float(np.percentile(v, 95)) for v in scores)
    # Small ties go to the simpler equal-spacing assumption for rails.
    bend = turn + 0.025 < flat if not closed else turn <= flat + 0.025
    return bend, {
        "kind": "loop" if closed else "banks",
        "segments": int(count),
        "model": "turn" if bend else "even",
        "samples": n,
        "even_p95": round(flat, 4),
        "turn_p95": round(turn, 4),
    }


def loop(points, count):
    bend, info = _compare(points, count)
    layouts = [(periodic(_clock(points, bend) * count, count), info)]
    if info is not None:
        other = dict(info, model="even" if bend else "turn", fallback="coverage")
        layouts.append((periodic(_clock(points, not bend) * count, count), other))
    return layouts


def banks(t, pair, count):
    bend, info = _compare(pair, count, t)
    knots = _knots(t, pair, count, bend)
    return knots, info
