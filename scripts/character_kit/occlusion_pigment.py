"""A colour edge under a continuous border, including uninked cell shading.

At a measured seam, compare two parallel lines of colour samples on each
side. Demand a resolved step continuing toward the seam at two offsets
on just one side. Reject an X, a sloping wash and any crossing that could
not be sampled on both materials without leaving those materials.
"""

from __future__ import annotations

import numpy as np

from . import contact_scan


def _strips(owners, lab, ink, anchors, tangents, normals, part, pen):
    # Sample dense rays, not only the four outer endpoints. A third object
    # midway invalidates that support even if the endpoints have one colour.
    distances = np.arange(0.72, 4.6 * pen + 0.6, 0.8)
    widths = np.linspace(-3.5 * pen, 3.5 * pen, max(11, round(9 * pen) | 1))
    bases = anchors[:, None, :] + tangents[:, None, :] * widths[None, :, None]
    xy = np.rint(bases[:, :, None, :] + normals[:, None, None, :] * distances[None, None, :, None]).astype(
        int
    )
    h, w = owners.shape
    x, y = xy[..., 0], xy[..., 1]
    good = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ix = (y.clip(0, h - 1), x.clip(0, w - 1))
    good &= owners[ix] == part
    reached = np.logical_and.accumulate(good, axis=2)
    ok = reached[:, :, -1].mean(axis=1) > 0.9
    pigment = lab[ix]
    width = widths / pen
    contrasts = []
    valid = []
    for factor in (2.0, 4.0):
        k = int(np.argmin(abs(distances - pen * factor)))
        samples = pigment[:, :, k]
        left, right = width < -1.0, width > 1.0
        # A shadow, fold or dyed boundary must form a step between two
        # fairly uniform plateaus. Single white flecks do not qualify.
        lhs, rhs = np.median(samples[:, left], axis=1), np.median(samples[:, right], axis=1)
        amplitude = np.linalg.norm(rhs - lhs, axis=1)
        scatter = np.median(np.linalg.norm(samples[:, left] - lhs[:, None, :], axis=2), axis=1)
        scatter += np.median(np.linalg.norm(samples[:, right] - rhs[:, None, :], axis=2), axis=1)
        middle = ink[ix][:, :, k]
        stable = (middle[:, left].mean(axis=1) < 0.3) & (middle[:, right].mean(axis=1) < 0.3)
        contrasts.append(rhs - lhs)
        valid.append(stable & (amplitude > 12) & (amplitude > 3.0 * scatter + 4))
    c, d = contrasts
    agree = np.sum(c * d, axis=1) > 0.8 * np.linalg.norm(c, axis=1) * np.linalg.norm(d, axis=1)
    step = valid[0] & valid[1] & agree
    quiet = np.maximum(np.linalg.norm(c, axis=1), np.linalg.norm(d, axis=1)) < 4.0
    return ok, step, quiet


def measure(owners, lab, ink, pair, edge, pen):
    span = float(np.clip(pen, 1, 6))
    if len(edge) < max(10, 7 * span):
        return None
    ordered = edge[np.argsort(edge[:, 1], kind="stable")]
    k = np.linspace(0, len(edge) - 1, min(64, len(edge))).astype(int)
    normals = np.column_stack(contact_scan._local_normals(*ordered.T, k, max(3, 3 * span)))
    points = 0.5 * (ordered[k, :2] + ordered[k, 2:])
    tangent = np.column_stack((-normals[:, 1], normals[:, 0]))
    lgood, lstep, lquiet = _strips(owners, lab, ink, points, tangent, -normals, pair[0], span)
    rgood, rstep, rquiet = _strips(owners, lab, ink, points, tangent, normals, pair[1], span)
    both = lgood & rgood
    votes = [np.count_nonzero(both & rstep & lquiet), np.count_nonzero(both & lstep & rquiet)]
    support = max(votes)
    if min(votes) > 0 or support < max(2, round(span)) or (both & lstep & rstep).any():
        return None
    return {
        "front": int(pair[int(np.argmax(votes))]),
        "support": int(support),
        "scales": 2,
        "confidence": round(min(0.89, 0.65 + 0.045 * support), 3),
        "reason": "colour_step_ends",
    }
