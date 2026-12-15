"""Cubic continuity hypotheses through observed occluders, never through the canvas."""

from __future__ import annotations

import itertools

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import reading_paint as paint
from . import visible_parts as vp


def _unit(v):
    return v / max(1e-9, float(np.linalg.norm(v)))


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def terminal(points, span):
    """End position, outgoing tangent and curvature from a stretch of observed shaft."""
    z = np.asarray(points, dtype=float)[::-1]
    if len(z) < 3:
        return None
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(z, axis=0), axis=1))]
    n = min(len(z), max(3, np.searchsorted(dist, span) + 1))
    if dist[n - 1] < max(3, 0.27 * span):
        return None
    s = -dist[:n] / dist[n - 1]
    # Fixed end and a quadratic fit to avoid following the final pixel stair.
    basis = np.column_stack((s, s * s))
    v, b = np.linalg.lstsq(basis, z[:n] - z[0], rcond=None)[0]
    if np.linalg.norm(v) < 0.35 * dist[n - 1]:
        return None
    k = 2 * _cross(v, b) / np.linalg.norm(v) ** 3
    return z[0], _unit(v), float(k)


def cubic(start, end):
    """Hermite directions with bounded handles matched to observed signed curvature."""
    p, u, k = start
    q, outward, k2 = end
    v = -outward
    delta = q - p
    span = float(np.linalg.norm(delta))
    if span < 2 or min(np.dot(u, delta), np.dot(v, delta)) < 0.50 * span or np.dot(u, v) < -0.08:
        return None
    # Search a small, fixed two-dimensional handle space. No additional
    # control nodes are inserted to follow pixel noise.
    lengths = span * np.asarray([0.18, 0.25, 1 / 3, 0.42, 0.50])
    a, b = np.meshgrid(lengths, lengths)
    k0 = (2 / 3) * (_cross(u, delta) - b * _cross(u, v)) / a**2
    k1 = (2 / 3) * (_cross(delta, v) - a * _cross(u, v)) / b**2
    score = (span * k0 - np.clip(span * k, -2, 2)) ** 2 + (span * k1 + np.clip(span * k2, -2, 2)) ** 2
    score += 1.2 * ((3 * a / span - 1) ** 2 + (3 * b / span - 1) ** 2) + 0.08 * (
        (span * k0) ** 2 + (span * k1) ** 2
    )
    i = np.unravel_index(score.argmin(), score.shape)
    if score[i] > 14:
        return None
    controls = np.array([p, p + a[i] * u, q - b[i] * v, q])
    if np.min(np.einsum("ij,j->i", np.diff(controls, axis=0), _unit(delta))) < -0.001:
        return None
    return controls, round(float(score[i]), 4)


def sample(curve, t):
    t = np.asarray(t)[..., None]
    s = 1 - t
    a, b, c, d = curve
    return s**3 * a + 3 * t * s * s * b + 3 * t * t * s * c + t**3 * d


def _portion(curve, l, r):
    a, b, c, d = curve

    def tangent(t):
        return (1 - t) ** 2 * (b - a) + 2 * (1 - t) * t * (c - b) + t * t * (d - c)

    p, q = sample(curve, [l, r])
    return np.array([p, p + (r - l) * tangent(l), q - (r - l) * tangent(r), q])


def raster_points(curve):
    points = np.asarray(curve, dtype=float)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("Expected a finite cubic")
    n = max(12, 1 + int(np.ceil(3 * np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)))))
    return np.rint(sample(points, np.linspace(0, 1, n))).astype(int)


def hidden_span(curve, owners, family, visible_class):
    """Clip to one continuous foreground interval with real banks and no intervening gap."""
    path = raster_points(curve)
    x, y = path.T
    h, w = owners.shape
    if (x < 0).any() or (x >= w).any() or (y < 0).any() or (y >= h).any():
        return None
    surface = family[y, x]
    ids = owners[y, x]
    if not np.all(ids) or np.any(np.isin(surface, [vp.OUT, vp.UNKNOWN])):
        return None
    mask = surface != visible_class
    if mask[0] or mask[-1] or mask.mean() < 0.23:
        return None
    covered = np.flatnonzero(mask)
    i, j = covered[0], covered[-1]
    cover = int(ids[i])
    if j - i < 10 or not np.all(ids[i : j + 1] == cover):
        return None
    # A crossing between unrelated surfaces requires a separate explanation.
    if surface[i] not in (vp.ARM, vp.CLOTH, vp.TRIM, vp.HAIR, vp.SHOE):
        return None
    sub = np.round(_portion(curve, (i + 1) / (len(x) - 1), (j - 1) / (len(x) - 1)), 4)
    clipped = raster_points(sub)
    if not np.all(owners[clipped[:, 1], clipped[:, 0]] == cover):
        return None
    return {
        "front": cover,
        "behind": [int(ids[i - 1]), int(ids[j + 1])],
        "endpoints": path[[0, -1]].tolist(),
        "hidden_cubic": sub.tolist(),
        "crossings": path[[i, j]].tolist(),
        "fraction": round(float(mask.mean()), 4),
    }


def _colour(raw, owner, tone, xy, radius):
    x, y = np.rint(xy).astype(int)
    h, w = owner.shape
    if not (0 <= x < w and 0 <= y < h and owner[y, x]):
        return None
    sl = np.s_[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    same = (owner[sl] == owner[y, x]) & (raw[sl][:, :, 3] > 225) & (tone[sl] != paint.LINE)
    if not same.any():
        return None
    rgb = np.uint8(np.median(raw[sl][same, :3], axis=0))[None, None]
    return cv2.cvtColor(rgb.astype("f") / 255, cv2.COLOR_RGB2Lab)[0, 0]


def _hair_ends(view, geometry, family, owners, span):
    ends = []
    for track in geometry["tracks"]:
        points = np.asarray(track["axis"], dtype=float)
        if len(points) < 3 or track["median_width"] < 1.5:
            continue
        for reverse in (False, True):
            piece = points[::-1] if reverse else points
            for shift in range(min(3, len(piece) - 2)):
                tip = terminal(piece[: len(piece) - shift], min(span, max(12, 1.9 * track["median_width"])))
                if tip is None:
                    continue
                x, y = np.rint(tip[0]).astype(int)
                if not (0 <= x < view.size[0] and 0 <= y < view.size[1] and family[y, x] == vp.HAIR):
                    continue
                if view["lock_id"][y, x] != track["id"]:
                    continue
                color = _colour(
                    view.raw, owners, view["paint"], tip[0], max(2, round(0.13 * track["median_width"]))
                )
                if color is not None:
                    ends.append((tip, track["id"], track["median_width"], color))
                break
    return ends


def _hair(view, geometry, family, owners):
    span = 0.04 * max(view.size)
    ends = _hair_ends(view, geometry, family, owners, span)
    if len(ends) < 2:
        return []
    tree = cKDTree([r[0][0] for r in ends])
    proposals = []
    for a, b in sorted(tree.query_pairs(3.8 * span)):
        left, i, wa, c0 = ends[a]
        right, j, wb, c1 = ends[b]
        ratio = min(wa, wb) / max(wa, wb)
        diff = c0 - c1
        length = np.linalg.norm(left[0] - right[0])
        if (
            i == j
            or ratio < 0.35
            or length < 0.075 * span
            or abs(diff[0]) > 36
            or np.linalg.norm(diff[1:]) > 18
        ):
            continue
        fit = cubic(left, right)
        if fit is None:
            continue
        control, bend = fit
        arc = hidden_span(control, owners, family, vp.HAIR)
        if arc is None:
            continue
        risk = float(length / span * 0.14 + (1 - ratio) * 0.8 + np.linalg.norm(diff[1:]) * 0.04 + bend * 0.10)
        arc.update(
            kind="hair",
            tracks=[i, j],
            width_ratio=round(ratio, 3),
            colour_gap_lab=np.round(diff.astype(float), 2).tolist(),
            bend_cost=bend,
            visible_tangents=[np.round(r[1], 4).tolist() for r in (left, right)],
        )
        proposals.append((risk, a, b, arc))
    # Require mutual best pairing; near ties at a split stay unresolved.
    by_tip = {}
    for risk, a, b, _ in proposals:
        for key in [a, b]:
            by_tip.setdefault(key, []).append(risk)

    def unique(key, risk):
        options = sorted(by_tip[key])
        return options[0] == risk and (len(options) == 1 or options[1] - risk > 0.10)

    return [arc for risk, a, b, arc in proposals if unique(a, risk) and unique(b, risk)]


def _limbs(view, bones, family, owners):
    # Use only directly projected segments with exposed skin on both sides.
    # No skeleton estimate can create an invisible finger or a missing arm.
    for bone in bones:
        if not bone["direct"]:
            continue
        target = vp.ARM if bone["bone"].endswith(("arm", "forearm")) else vp.LEG
        p, q = np.asarray([bone["start"], bone["end"]], float)
        n = max(4, round(np.linalg.norm(q - p)))
        axis = np.linspace(p, q, n)
        x, y = np.rint(axis).astype(int).T
        if min(x) < 0 or min(y) < 0 or max(x) >= view.size[0] or max(y) >= view.size[1]:
            continue
        visible = family[y, x] == target
        cuts = np.flatnonzero(visible[1:] != visible[:-1]) + 1
        for i, j in itertools.pairwise(cuts):
            pad = max(3, round(bone["radius"] * 0.2))
            if visible[i] or j - i < 4 or j - i > 0.55 * n or i < pad or j + pad >= n:
                continue
            if not visible[i - pad : i].all() or not visible[j : j + pad].all():
                continue
            left = terminal(axis[:i], max(pad, 5))
            right = terminal(axis[j:][::-1], max(pad, 5))
            if not left or not right:
                continue
            a, b = (_colour(view.raw, owners, view["paint"], tip[0], pad) for tip in (left, right))
            if a is None or b is None or np.linalg.norm(a[1:] - b[1:]) > 12 or abs(a[0] - b[0]) > 32:
                continue
            fit = cubic(left, right)
            if fit:
                trace = hidden_span(fit[0], owners, family, target)
                if trace:
                    yield dict(trace, kind="limb", bone=bone["bone"], bend_cost=fit[1])


def _interrupted(view, geometry, family, owners):
    """An observed shaft can disappear behind a narrow ornament and reappear with the same ID."""
    for record in geometry["tracks"]:
        axis = np.asarray(record["axis"], float)
        if len(axis) < 6:
            continue
        x, y = np.rint(axis).astype(int).T
        if min(x) < 0 or min(y) < 0 or max(x) >= view.size[0] or max(y) >= view.size[1]:
            continue
        observed = (family[y, x] == vp.HAIR) & (view["lock_id"][y, x] == record["id"])
        for i, j in itertools.pairwise(np.flatnonzero(observed)):
            if (
                i < 2
                or j > len(axis) - 3
                or not (observed[i - 2 : i + 1].all() and observed[j : j + 3].all())
            ):
                continue
            if np.linalg.norm(axis[i] - axis[j]) > 0.1 * max(view.size):
                continue
            span = min(0.03 * max(view.size), max(10, record["median_width"]))
            start = terminal(axis[: i + 1], span)
            end = terminal(axis[j:][::-1], span)
            if start is None or end is None:
                continue
            fit = cubic(start, end)
            if fit is None:
                continue
            trace = hidden_span(fit[0], owners, family, vp.HAIR)
            if not trace:
                continue
            a, b = (
                _colour(view.raw, owners, view["paint"], p[0], max(2, round(0.15 * span)))
                for p in (start, end)
            )
            if a is None or b is None or abs(a[0] - b[0]) > 32 or np.linalg.norm(a[1:] - b[1:]) > 13:
                continue
            yield dict(
                trace,
                kind="hair",
                tracks=[record["id"]],
                bend_cost=fit[1],
                colour_gap_lab=np.round((a - b).astype(float), 2).tolist(),
            )


def build(view, geometry, family, owners, bones):
    rows = _hair(view, geometry, family, owners)
    rows.extend(_interrupted(view, geometry, family, owners))
    rows.extend(_limbs(view, bones, family, owners))
    drawn = []
    depth = view["inverse_depth"]
    for r in rows:
        path = raster_points(r["hidden_cubic"])
        profile = depth[path[:, 1], path[:, 0]]
        banks = [float(depth[y, x]) for x, y in r["endpoints"]]
        # Depth can veto a strong conflict. It cannot generate a hidden line.
        delta = (float(np.median(profile)) - min(banks)) / 65535.0
        if delta < -0.065 or abs(banks[0] - banks[1]) > 0.25 * 65535:
            continue
        r.update(
            id=len(drawn) + 1,
            state="hypothesis",
            depth_gap=round(delta, 4),
            authorizes_edit=False,
            grid=view.grid.locate(*r["crossings"][0]),
        )
        drawn.append(r)
    return drawn
