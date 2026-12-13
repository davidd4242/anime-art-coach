"""Robust least-squares cubics for strand and shadow coordinates."""

from __future__ import annotations

import curve_choice
import numpy as np
from scipy.interpolate import BSpline


def smooth(t, samples, spans, *, weights=None, regularize=0.03, robust=2, breaks=None):
    """Fit all samples at once. Sharing the knots gives a common parameter."""
    t = np.asarray(t, dtype=float)
    values = np.asarray(samples, dtype=float)
    if t.ndim != 1 or len(t) != len(values) or np.ptp(t) <= 0:
        raise ValueError("Expected a nonempty interval")
    spans = max(1, min(int(spans), len(t) - 3))
    if breaks is None:
        breaks = np.linspace(t.min(), t.max(), spans + 1)
    elif (
        len(breaks) != spans + 1
        or breaks[0] != t.min()
        or breaks[-1] != t.max()
        or not np.all(np.diff(breaks) > 0)
    ):
        raise ValueError("Knots must span the complete interval in increasing order")
    knots = np.r_[[t.min()] * 3, breaks, [t.max()] * 3]
    matrix = BSpline.design_matrix(t, knots, 3).toarray()
    y = values.reshape(len(values), -1)
    penalty = np.diff(np.eye(matrix.shape[1]), n=2, axis=0)
    base = np.ones(len(t)) if weights is None else np.asarray(weights, float)
    w = base
    for i in range(robust + 1):
        gram = matrix.T * w
        system = np.einsum("ij,jk->ik", gram, matrix) + regularize * (
            np.einsum("ij,ik->jk", penalty, penalty)
        )
        coeff = np.linalg.solve(system + 1e-9 * np.eye(system.shape[0]), np.einsum("ij,jk->ik", gram, y))
        if i < robust:
            residual = np.linalg.norm(y - np.einsum("ij,jk->ik", matrix, coeff), axis=1)
            scale = max(0.15, 1.75 * np.median(residual))
            w = base * np.minimum(1, scale / np.maximum(residual, 1e-9))
    return BSpline(knots, coeff.reshape((-1,) + values.shape[1:]), 3)


def cubics(fit):
    """Convert a clamped parametric spline to exact cubic Bezier segments."""
    t = np.unique(fit.t)
    p = fit(t)
    d = fit(t, nu=1)
    step = np.diff(t)[:, None] / 3
    return np.stack([p[:-1], p[:-1] + d[:-1] * step, p[1:] - d[1:] * step, p[1:]], axis=1)


def ribbon(left, right, y, *, choices=None):
    """Use a single length parameter and the fewest stable whole-lock spans."""
    if len(y) < 8:
        return None
    sides = np.column_stack([left, right])
    for spans in (1, 2, 3, 4, 6, 8, 12, 16):
        if spans > len(y) // 2:
            break
        breaks, choice = curve_choice.banks(np.asarray(y, dtype=float), sides, spans)
        fit = smooth(y, sides, spans, regularize=0.006, breaks=breaks)
        error = np.abs(fit(y) - sides)
        # An isolated error at a tapered end should not force extra
        # segments over the whole length. Keep both accuracy bounds.
        anchored = False
        if np.max(error) > 0.93 and np.percentile(error, 95) <= 0.43 and np.max(error[[0, -1]]) > 0.93:
            w = np.ones(len(y))
            w[[0, -1]] = min(10, 1 + len(y) / 32)
            fit = smooth(y, sides, spans, regularize=0.006, breaks=breaks, weights=w)
            error = np.abs(fit(y) - sides)
            anchored = True
        if np.percentile(error, 95) > 0.43 or np.max(error) > 0.93:
            continue
        controls = cubics(fit)
        if np.min(controls[:, :, 1] - controls[:, :, 0]) < 0.55:
            continue
        k = np.unique(fit.t)
        height = np.linspace(k[:-1], k[1:], 4, axis=1)
        if choices is not None:
            if choice is None:
                choice = {"kind": "banks", "segments": spans, "model": "single", "samples": len(y)}
            choices.append(
                dict(
                    choice,
                    endpoint_weighting=anchored,
                    maximum_error=round(float(error.max()), 4),
                    fit_p95=round(float(np.percentile(error, 95)), 4),
                )
            )
        return np.stack([controls[:, :, 0], height], axis=2), np.stack([controls[:, :, 1], height], axis=2)
