"""Whole-stroke fitting, independent of the original per-pixel permission matte."""

from __future__ import annotations

import curve_choice
import cv2
import numpy as np
from flow_spline import cubics, smooth
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from svg_curves import commands, fit_loop, point, ribbon_path
from svg_repair import document, render


def guide_axis(points):
    if points is None or len(points) < 2:
        return None
    p = np.array(points, float)
    t = np.r_[0.0, np.cumsum(np.linalg.norm(p[1:] - p[:-1], axis=1))]
    if t[-1] < 3:
        return None
    model = smooth(t, p, min(9, max(1, round(t[-1] / 42))))
    t1 = np.linspace(0, t[-1], min(4096, round(t[-1]) * 2))
    pos = model(t1)
    deriv = model(t1, 1)
    normal = np.column_stack([-deriv[:, 1], deriv[:, 0]])
    normal /= np.maximum(1.0e-8, np.linalg.norm(normal, axis=1, keepdims=True))
    return pos, normal, cKDTree(pos)


def curvefit(points, ncontrol, guide=None, margin=0.57, *, basis=None):
    p = points
    n = len(p)
    k = ncontrol

    def unit(a):
        return a / np.maximum(1e-9, np.linalg.norm(a, axis=1, keepdims=True))

    tangent = unit(gaussian_filter1d(p, min(3.5, n * 0.025), order=1, mode="wrap", axis=0))
    tight = unit(gaussian_filter1d(p, 1.0, order=1, mode="wrap", axis=0))
    normal = np.stack([tight[:, 1], -tight[:, 0]], 1)
    if basis is None:
        basis, _ = curve_choice.loop(points, k)[0]
    matrix = np.kron(basis, np.eye(2))
    d = np.roll(np.eye(k * 2), 2, 0) + np.roll(np.eye(k * 2), -2, 0) - 2 * np.eye(k * 2)
    system = (
        np.einsum("ji,jk->ik", matrix, matrix) + 0.0001 * np.einsum("ji,jk->ik", d, d) + np.eye(2 * k) * 1e-8
    )
    if guide is not None:
        # Penalise the normal component of velocity along an aligned bank.
        # The weight falls to zero at tips, turns away and occlusions.
        _centre, N, tree = guide
        distance, idx = tree.query(p)
        gnormal = N[idx]
        strength = np.clip((0.65 - abs((gnormal * tangent).sum(1))) / 0.5, 0, 1)
        diff = np.roll(basis, -1, axis=0) - np.roll(basis, 1, axis=0)
        strength *= np.minimum(1, max(6.0, np.ptp(p, axis=0).max() * 0.4) / np.maximum(distance, 1.0))
        reg = (diff[:, :, None] * gnormal[:, None, :]).reshape(n, -1) * strength[:, None]
        system += 0.90 * np.einsum("ji,jk->ik", reg, reg)
    target = p + normal * margin
    rhs = np.einsum("ji,j->i", matrix, target.ravel())
    extra = np.zeros_like(p)
    # Correct inward excursions in the normal direction without chasing
    # each exterior stair step or creating a knot for every one.
    for _ in range(7):
        coeff = np.linalg.solve(system, rhs + np.einsum("ji,j->i", matrix, extra.ravel())).reshape(-1, 2)
        fitted = np.einsum("ij,jk->ik", basis, coeff)
        residual = ((fitted - p) * normal).sum(1)
        adj = (0.27 - residual).clip(0, 2.5)
        extra += adj[:, None] * normal * 0.9
        if np.max(adj) < 0.1:
            break
    before = np.roll(coeff, 1, axis=0)
    nxt = np.roll(coeff, -1, axis=0)
    anchors = (before + 4 * coeff + nxt) / 6
    return np.stack(
        [anchors, (2 * coeff + nxt) / 3, (coeff + 2 * nxt) / 3, np.roll(anchors, -1, axis=0)], axis=1
    )


def crosses(curves):
    """Reject a fold-back on either side of a narrow branch."""
    t = np.linspace(0, 1, 13, endpoint=False)
    u = 1 - t
    weights = np.stack([u**3, 3 * t * u**2, 3 * u * t * t, t**3], 1)
    starts = np.einsum("ij,kjl->kil", weights, curves).reshape(-1, 2)
    ends = np.roll(starts, -1, axis=0)
    lo = np.minimum(starts, ends)
    hi = np.maximum(starts, ends)
    possible = (lo[:, None, 0] <= hi[None, :, 0]) & (lo[:, None, 1] <= hi[None, :, 1])
    i, j = np.where(np.triu(possible & possible.T, 2))
    if not len(i):
        return False

    def side(a, b, c):
        d = b - a
        e = c - a
        return d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]

    a, b, c, d = starts[i], ends[i], starts[j], ends[j]
    both = (side(a, b, c) * side(a, b, d) < -1e-10) & (side(c, d, a) * side(c, d, b) < -1e-10)
    return bool(np.any(both))


def curve_path(c):
    return "M" + point(c[0, 0]) + commands(c) + "Z"


def _loop(mask, guide, choices):
    """Minimise knot count and excess area while retaining every required sample."""
    if mask.sum() < 24:
        return None
    rings = find_contours(np.pad(mask, 1), 0.5, fully_connected="high")
    paths = []
    for v in rings:
        loop = v[:-1, ::-1] - 0.5
        area = cv2.contourArea(np.float32(loop), oriented=True)
        if area < 0:
            # Tiny pinholes remain in the permission matte. Preserve larger holes in both.
            if abs(area) >= 6:
                paths.append(curve_path(fit_loop(loop)))
            continue
        if area < 12 or len(loop) < 14:
            paths.append(curve_path(fit_loop(loop)))
            continue
        # Test each candidate with its entire allowed overshoot. A tight
        # bounding box clips an excursion before scoring, so a short,
        # infeasible loop can displace a valid longer one and then fail
        # only at the final full-crop check.
        lo = np.floor(loop.min(0) - 6).astype(int).clip(0)
        hi = np.minimum(np.ceil(loop.max(0) + 6).astype(int), mask.shape[::-1])
        window = np.s_[lo[1] : hi[1], lo[0] : hi[0]]
        local = loop - lo
        shape = mask[window].shape
        region = np.zeros((2 * shape[0], 2 * shape[1]), np.uint8)
        cv2.fillPoly(region, [np.int32(local * 2)], 1)
        hit = mask[window] & (region[1::2, 1::2] > 0)
        if not hit.any():
            return None
        best = None
        gap = cv2.distanceTransform(np.uint8(~hit), cv2.DIST_L2, 5)
        matrices = {}
        for margin in (0.60, 1.12, 1.70):
            previous = 0
            for spacing in (55, 44, 35, 28, 22, 18, 14):
                k = int(np.clip(round(5 + len(loop) / spacing), 6, 60))
                if k == previous:
                    continue
                previous = k
                if k not in matrices:
                    matrices[k] = curve_choice.loop(loop, k)
                # A statistically good fit can still miss the point of a
                # hair tip. Try the other layout at the same complexity
                # before allocating another ring of controls.
                for basis, choice in matrices[k]:
                    c = curvefit(loop, k, guide, margin, basis=basis)
                    sample = render(
                        document(shape, '<path d="' + curve_path(c - lo) + '" fill-rule="evenodd"/>')
                    )[:, :, 3]
                    if sample[hit].min() < 0.46 or crosses(c):
                        continue
                    if gap[sample > 0.1].max(initial=0) > 5.5:
                        continue
                    score = k + 18 * (sample.sum() / hit.sum() - 1)
                    if best is None or score < best[0]:
                        best = (score, c, choice)
                    break
                else:
                    continue
                break
        if best is None:
            return None
        paths.append(curve_path(best[1]))
        if best[2]:
            choices.append(best[2])
    result = "".join(paths)
    if not result:
        return None
    alpha = render(document(mask.shape, '<path d="' + result + '" fill-rule="evenodd"/>'))[..., 3]
    if alpha[mask].min() < 0.40 or alpha.sum() > mask.sum() * 2.3:
        return None
    # Limit any underpainting to the immediate vicinity of the target.
    delta = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
    if delta[alpha > 0.1].max(initial=0) > 5.5:
        return None
    return result, alpha


def shadow_edge(lab, ids, part, box, mask):
    """Trace and choose a source luminance contour over the whole shaded bank."""
    l, t, r, b = box
    pad = max(6, round(0.034 * min(ids.shape)))
    x, y = max(0, l - pad), max(0, t - pad)
    sl = np.s_[y : b + pad, x : r + pad]
    own = ids[sl] == part
    if own.sum() < 32:
        return None
    level = lab[sl][..., 0]
    lower, upper = np.percentile(level[own], [12, 76])
    if upper - lower < 3:
        return None
    filtered = cv2.GaussianBlur(level, (0, 0), max(0.7, min(ids.shape) * 0.00064))
    yy, xx = np.where(mask)
    step = max(1, len(xx) // 240)
    test = np.column_stack([xx[::step] + l - x, yy[::step] + t - y])
    best = None
    for threshold in np.linspace(lower, upper, 6):
        for points in find_contours(filtered, threshold, mask=own):
            if len(points) < max(10, 0.40 * max(r - l, b - t)):
                continue
            edge = points[:, ::-1] + 0.5
            d, idx = cKDTree(edge).query(test)
            score = np.percentile(d, 65)
            if best is None or score < best[0]:
                i, j = max(0, int(idx.min()) - pad), min(len(edge), int(idx.max()) + pad + 1)
                best = score, edge[i:j]
    if not best or best[0] > 0.12 * max(r - l, b - t) or len(best[1]) < 6:
        return None
    raw = best[1]
    sample = np.linspace(0, len(raw) - 1, min(44, len(raw))).astype(int)
    return (raw[sample] + [x, y]).round(3).tolist()


def trace(jobs, lab, ids, locks, tracks):
    """Bind every repair to an observed material axis before cutting the crop."""
    axes = {r["id"]: r["axis"] for r in tracks}
    for action, box, item, _ in jobs:
        if action in ("gradient", "foreign_pigment"):
            continue
        if item.info.get("flow_axis"):
            continue
        if action in ("shadow_gap", "shadow_tint") or (
            action == "spill" and item.info.get("material") in ("ribbon", "frill")
        ):
            axis = shadow_edge(lab, ids, item.part_id, box, item.mask())
        elif item.info.get("material") == "hair":
            l, t, r, b = box
            labels = locks[t:b, l:r][item.mask()]
            k = item.info.get("lock")
            if not k and np.any(labels):
                k = int(np.bincount(labels[labels > 0]).argmax())
            axis = axes.get(k)
        else:
            continue
        if axis is not None and len(axis) >= 2:
            item.info["flow_axis"] = axis


def onrails(mask, guide, shared=False, *, choices=None):
    transpose = mask.shape[1] > mask.shape[0]
    m = mask.T if transpose else mask
    rows = np.flatnonzero(m.any(axis=1))
    if len(rows) < 12 or np.max(np.diff(rows)) > 1:
        return
    marked = m[rows]
    left = np.argmax(marked, 1)
    right = m.shape[1] - np.argmax(marked[:, ::-1], 1)
    if not shared and np.percentile(right - left - marked.sum(1), 94) > max(
        2, 0.28 * np.median(right - left)
    ):
        return
    if not shared and np.sum(right - left - marked.sum(1) >= 2) > max(4, 0.08 * len(rows)):
        return
    t = rows + 0.5
    pair = np.column_stack([left, right]).astype(float)
    reverse = -1 if transpose else 1
    reference = np.zeros(len(rows))
    if guide is not None:
        pos, _, tree = guide
        centres = np.column_stack([pair.mean(1), t])[:, ::reverse]
        distance, idx = tree.query(centres)
        aligned = pos[idx, ::reverse]
        if np.ptp(aligned[:, 1]) > 0.55 * len(rows) and np.median(distance) < max(30.0, np.ptp(t) * 0.5):
            # Transfer broad curvature alone, preserving each bank's offset.
            z = smooth(t, aligned[:, 0], 2, regularize=0.1)(t)
            diff = z - smooth(t, pair.mean(1), 2, regularize=0.1)(t)
            affine = np.polyval(np.polyfit(t, diff, 1), t)
            reference = 0.38 * np.clip(diff - affine, -1.6, 1.6)
    desired = pair + reference[:, None] + [-0.37, 0.37]
    for knots in sorted({1, 2, 3, 4, 6, 9, 12, min(24, round(len(t) / 6))}):
        if knots > 1 + len(t) / 4:
            continue
        breaks, choice = curve_choice.banks(t, desired, knots)
        fit = smooth(t, desired, knots, regularize=0.03, breaks=breaks)
        residual = (pair - fit(t)) * [-1.0, 1.0]
        basis = BSpline.design_matrix(t, fit.t, 3).toarray()
        update = (
            np.maximum(residual + 0.10, 0)[:, None, :]
            * basis[:, :, None]
            / np.sum(basis**2, 1)[:, None, None]
        ).max(axis=0)
        fit.c += update * [-1.0, 1.0]
        c = cubics(fit)
        if (c[:, :, 1] - c[:, :, 0]).min() < 0.6:
            continue
        y = np.linspace(fit.t[3:-4], fit.t[4:-3], 4, axis=1)
        a = np.stack([c[:, :, 0], y], axis=2)[:, :, ::reverse]
        b = np.stack([c[:, :, 1], y], axis=2)[:, :, ::reverse]
        d = ribbon_path(a, b)
        alpha = render(document(mask.shape, f'<path d="{d}" fill-rule="evenodd"/>'))[..., 3]
        if alpha[mask].min() < 0.45 or alpha.sum() > (2.45 if shared else 2.0) * mask.sum():
            continue
        if cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)[alpha > 0.25].max(initial=0) > (
            8.8 if shared else 4.0
        ):
            continue
        if (alpha.sum() / mask.sum()) > 1.45 and knots < (3 if shared else 5):
            continue
        if choices is not None and choice:
            choices.append(choice)
        return d, alpha


def fit_mask(mask, axis, *, shared=False, choices=None):
    """Select a low-knot support with bounded bleed. The matte still owns every edit."""
    if not mask.any() or mask.sum() < 24:
        return None
    guide = guide_axis(axis)
    loops, banks = [], []
    loop = _loop(mask, guide, loops)
    rails = onrails(mask, guide, shared, choices=banks)
    # Tiny isolated flecks and short gaps can split a single pigment
    # response. A second pass fills *only* the carrier beneath the matte.
    if loop is None and rails is None:
        bridge = cv2.morphologyEx(np.uint8(mask), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        if not np.array_equal(mask, bridge) and bridge.sum() < 1.3 * mask.sum():
            loops, banks = [], []
            loop = _loop(bridge, guide, loops)
            rails = onrails(bridge, guide, shared, choices=banks)

    def score(pair):
        return pair[0].count("C") + 15 * (pair[1].sum() / mask.sum() - 1)

    result = min((v for v in (loop, rails) if v is not None), key=score, default=None)
    if result is not None and choices is not None:
        choices.extend(loops if result is loop else banks)
    return result


def axis_in_crop(info, origin):
    pts = info.get("flow_axis")
    return None if pts is None else np.asarray(pts) - origin


def follow_shadow(mask, axis, bank, depth, *, choices=None):
    """Link nearby brush fragments only along the same visible shadow boundary.

    The reconstructed support lies under the original matte. No linking
    sample is added to that matte or permitted to change the image.
    """
    if axis is None:
        return None
    count, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    if not 2 < count < 8:
        return None
    guide = guide_axis(axis)
    if guide is None:
        return None
    points, _, tree = guide
    indices = list(range(1, count))
    first = int(np.argmax(stats[1:, 4])) + 1
    indices.remove(first)
    cover = np.uint8(ids == first)
    span = max(np.ptp(np.where(mask)[0]), np.ptp(np.where(mask)[1]))
    while indices:
        near = np.argwhere(cover)
        positions = cKDTree(near)
        links = []
        for i in indices:
            group = np.argwhere(ids == i)
            d, j = positions.query(group)
            k = int(d.argmin())
            links.append((d[k], i, group[k, ::-1], near[j[k], ::-1]))
        distance, i, start, end = min(links, key=lambda row: row[0])
        if distance > min(18, max(12, 0.085 * span)):
            return None
        sample = np.linspace(start, end, max(9, round(distance * 2)))
        deviation, idx = tree.query(sample)
        if deviation.max() > min(12, max(4, 0.06 * span)):
            return None
        # Two nearby points on opposite arms of a hook can be far apart
        # when walking along the actual shadow.
        arc = points[int(idx.min()) : int(idx.max()) + 1]
        if np.linalg.norm(np.diff(arc, axis=0), axis=1).sum() > 2 * distance + 2:
            return None
        x, y = np.rint(sample).astype(int).T
        if not bank[y, x].all() or np.ptp(depth[y, x]) > 0.04:
            return None
        cv2.line(cover, tuple(start), tuple(end), 1, 2)
        indices.remove(i)
        cover[ids == i] = 1
    body = cover > 0
    if body.sum() > 1.20 * mask.sum():
        return None
    fit = fit_mask(body, axis, choices=choices)
    if fit is None or fit[0].count("M") != 1:
        return None
    return fit
