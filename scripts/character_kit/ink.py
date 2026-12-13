"""Subpixel pen cleanup along sparse Béziers inside an existing illustration."""

from __future__ import annotations

from pathlib import Path

import cv2
import flow_spline
import numpy as np
from scipy.ndimage import gaussian_filter1d
from skimage.morphology import skeletonize
from svg_curves import commands, point

from . import brush
from .observe import rgba
from .retouch import carry_guard, guard_for


def chains(line, minimum):
    """Walk the ridge graph between junctions. Stop before tips and intersections."""
    y, x = np.where(skeletonize(line))
    graph = set(zip(x.tolist(), y.tolist(), strict=True))
    near = {}
    for i, j in graph:
        neighbors = []
        for a, b in ((0, 1), (0, -1), (-1, 0), (1, 0), (-1, 1), (1, -1), (1, 1), (-1, -1)):
            if (i + a, j + b) not in graph:
                continue
            if a * b and ((i + a, j) in graph or (i, j + b) in graph):
                continue
            neighbors.append((i + a, j + b))
        near[(i, j)] = neighbors
    opened = {k for k in graph if len(near[k]) <= 2}
    for start in sorted(opened):
        if start not in opened or all(n in opened for n in near[start]) and len(near[start]) == 2:
            continue
        pix = []
        node = start
        while node in opened:
            pix.append(node)
            opened.remove(node)
            nxt = next((n for n in near[node] if n in opened), None)
            if nxt is None:
                break
            node = nxt
        if len(pix) >= minimum:
            yield np.float64(pix)


def stencil(coords, w):
    x, y = coords.T
    ix, iy = np.floor(coords).astype(int).T
    a, b = x - ix, y - iy
    loc = (iy * w + ix)[:, None] + np.array([0, 1, w, w + 1])
    factors = np.column_stack([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b])
    return loc, factors


def sample(gray, points):
    ids, weights = stencil(points, gray.shape[1])
    return (gray.ravel()[ids] * weights).sum(1)


def normals(xy):
    df = np.gradient(xy, axis=0)
    return np.column_stack((-df[:, 1], df[:, 0])) / np.maximum(1.0e-6, np.linalg.norm(df, axis=1)[:, None])


def fit_curve(pts, gray, step):
    stable = gaussian_filter1d(pts, 1.4, axis=0, mode="nearest")
    n = normals(stable)
    l, r, m = [sample(gray, pts + s * n) for s in (-step, step, 0)]
    shift = (l - r) * 0.5 * step / np.maximum(l + r - 2 * m, 3)
    corrected = pts + np.clip(shift, -0.55, 0.55)[:, None] * n
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stable, axis=0), axis=1))]
    if d[-1] < 8:
        return None
    # Fit the entire run, adding knots only when justified by its curvature.
    for length in (65.0, 38.0, 22.0, 12.0):
        nseg = max(1, int(np.ceil(d[-1] / length)))
        fit = flow_spline.smooth(d, corrected, nseg, regularize=0.0004)
        dist = np.linalg.norm(corrected - fit(d), axis=1)
        if np.percentile(dist, 90) > 0.55 or np.max(dist) > 1.2:
            continue
        xy = fit(np.linspace(0, d[-1], max(9, round(d[-1] * 1.5))))
        inside = (xy >= 2.1).all(1) & (xy < np.asarray(gray.shape[::-1]) - 2.1).all(1)
        if not inside.all():
            return None
        return xy, flow_spline.cubics(fit)
    return None


def _luma(raw):
    return cv2.cvtColor(np.float32(raw[:, :, :3]), cv2.COLOR_RGB2GRAY)


def _profiles(raw, protect):
    h, w = raw.shape[:2]
    scale = max(0.65, max(h, w) / 1936)
    light = cv2.cvtColor(np.float32(raw[:, :, :3]) / 255, cv2.COLOR_RGB2Lab)[:, :, 0]
    valid = (raw[:, :, 3] > 235) & ~protect
    ridge, _ = brush.directions(light, np.uint8(valid), scale)
    gray = _luma(raw)
    picks = ridge[0]
    picks[:3] = picks[-3:] = False
    picks[:, :3] = picks[:, -3:] = False
    step = min(1.65, max(0.86, 0.98 * scale))
    kept = []
    segments = []
    raw_count = 0
    for seq in chains(picks, max(14, round(scale * 19))):
        proposed = fit_curve(seq, gray, step)
        if proposed is None:
            continue
        xy, cubics = proposed
        normal = normals(xy)
        switch = np.sum(normal[2:] * normal[:-2], axis=1) < 0.93
        offsets = step * normal
        coords = [xy - offsets, xy + offsets, xy]
        l, r, m = [sample(gray, p) for p in coords]
        good = (np.minimum(l, r) > m + 3) & (np.abs(l - r) < 0.83 * (l + r - 2 * m))
        good[1:-1] &= ~switch
        good[:4] = good[-4:] = False
        for p in coords:
            idx, _ = stencil(p, w)
            good &= np.all(valid.ravel()[idx], axis=1)
        if good.sum() < 8:
            continue
        # Do not draw a false connection across a gap or corner.
        entries = np.flatnonzero(np.diff(np.pad(np.int8(good), 1))).reshape(-1, 2)
        contributed = False
        for a, b in entries:
            if b - a < 8:
                continue
            kept.append([z[a:b] for z in coords])
            contributed = True
        if contributed:
            segments.append(cubics + 0.5)
            raw_count += len(seq)
    return kept, segments, raw_count


def _high(x):
    return x - gaussian_filter1d(x, 2.9, mode="reflect")


def evaluate(raw, runs):
    gray = _luma(raw)
    residual = []
    strength = []
    for a, b, c in runs:
        l, r, m = [sample(gray, p) for p in (a, b, c)]
        # Remove slowly changing differences between the two material banks.
        residual.append(_high(l - r))
        strength.append((l + r) * 0.5 - m)
    if not residual:
        return np.empty(0), 0.0, 0.0
    err = np.concatenate(residual)
    return err, float(np.sqrt(np.mean(err**2))), float(np.mean(np.concatenate(strength)))


def refine(raw, protected, amount=0.85):
    """Derive a narrow ink-coverage correction, never a warp of the subject."""
    if not 0 <= amount <= 1 or protected.shape != raw.shape[:2]:
        raise ValueError("Invalid pen options")
    h, w = protected.shape
    runs, segments, count = _profiles(raw, protected)
    residual, rms, contrast = evaluate(raw, runs)
    result = raw.copy()
    best = rms
    best_contrast = contrast
    if runs and amount:
        xy = np.concatenate([a for a, b, c in runs])
        yz = np.concatenate([b for a, b, c in runs])
        ix, wx = stencil(xy, w)
        iy, wy = stencil(yz, w)
        ids = np.hstack((ix, iy))
        weights = np.hstack((wx, -wy))
        unique, codes = np.unique(ids, return_inverse=True)
        codes = codes.reshape(ids.shape)
        denom = np.bincount(codes.ravel(), weights=np.abs(weights).ravel())
        adjustment = np.zeros(len(unique))
        for _ in range(4):
            trial = raw.copy()
            d = np.bincount(codes.ravel(), weights=(weights * residual[:, None]).ravel())
            adjustment = np.clip(adjustment - 0.57 * d / (0.18 + denom), -13, 13)
            values = raw.reshape(-1, 4)[unique, :3].astype("f")
            rgb = np.uint8(np.clip(np.rint(values + amount * adjustment[:, None]), 0, 255))
            trial.reshape(-1, 4)[unique, :3] = rgb
            residual, err, quality = evaluate(trial, runs)
            if err < best and quality >= 0.975 * contrast:
                result = trial
                best = err
                best_contrast = quality
    paths = []
    for controls in segments:
        paths.append(f'<path d="M{point(controls[0, 0])}{commands(controls)}"/>')
    vector = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
        '<g stroke="#363042" stroke-width="1" stroke-linecap="round" fill="none">'
        + "".join(paths)
        + "</g></svg>"
    )
    report = {
        "curves": len(paths),
        "cubics": sum(len(c) for c in segments),
        "ridge_samples": count,
        "profiles": len(residual),
        "amount": amount,
        "roughness_before": round(rms, 5),
        "roughness_after": round(best, 5),
        "contrast_before": round(contrast, 5),
        "contrast_after": round(best_contrast, 5),
        "unit": "RMS of high-frequency bank-lightness difference along accepted cubic pen traces, 0-255. Not a silhouette distance.",
    }
    return result, vector, report


def clean(source, output, guard=None, amount=0.85):
    raw = np.array(rgba(source))
    out = Path(output)
    mask = guard_for(source, guard) if guard is not None else np.zeros(raw.shape[:2], bool)
    result, svg, report = refine(raw, mask, amount)
    out.mkdir(parents=True, exist_ok=False)
    (out / "ink.svg").write_text(svg, encoding="utf-8")
    return carry_guard(raw, source, result, mask, out, report)
