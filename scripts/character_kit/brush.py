"""Measure pen strokes and shadow transitions on the original unflattened RGB."""

from __future__ import annotations

import cv2
import numpy as np

from .surfaces import NAMES


def _bilinear(zone, dx, dy):
    h, w = zone.shape
    xx = dx + np.arange(w, dtype="f")[None, :]
    yy = dy + np.arange(h, dtype="f")[:, None]
    return cv2.remap(zone, xx.astype("f"), yy.astype("f"), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def directions(L, zone, scale):
    # The principal Hessian direction points across a dark ridge, even at
    # a centre where the first derivative is zero. Compare both banks.
    G = cv2.GaussianBlur(L, (0, 0), max(0.55, 0.64 * scale))
    gxx = cv2.Sobel(G, -1, 2, 0, scale=0.25)
    gxy = cv2.Sobel(G, -1, 1, 1, scale=0.25)
    gyy = cv2.Sobel(G, -1, 0, 2, scale=0.25)
    angle = 0.5 * np.arctan2(2 * gxy, gxx - gyy)
    u, v = np.cos(angle), np.sin(angle)
    r = max(0.92, 1.12 * scale)
    minimum = (G <= _bilinear(G, r * u, r * v)) & (G < _bilinear(G, -r * u, -r * v))
    back = _bilinear(G, 2.9 * r * u, 2.9 * r * v)
    fore = _bilinear(G, -2.9 * r * u, -2.9 * r * v)
    contrast = np.minimum(back, fore) - G
    valid = cv2.erode(np.uint8(zone > 0), np.ones((5, 5), np.uint8)) > 0
    lines = minimum & valid & (contrast >= 4.5) & (L < 93)
    # A step is measured only normal to itself. A maximum over a square
    # neighbourhood would drastically undersample long even cast edges.
    gx = cv2.Sobel(G, -1, 1, 0, scale=0.125)
    gy = cv2.Sobel(G, -1, 0, 1, scale=0.125)
    grad = cv2.magnitude(gx, gy)
    x, y = gx / np.maximum(0.0001, grad), gy / np.maximum(0.0001, grad)
    step = valid & (grad > max(0.63, 0.95 / scale))
    step &= (grad >= _bilinear(grad, r * x, r * y)) & (grad > _bilinear(grad, -r * x, -r * y))
    return (lines, u, v), (step, x, y)


def _sample(native, zone, candidates, offsets):
    """Project only the profile positions to the native image, never scale the artwork."""
    pick, u, v = candidates
    j, i = np.where(pick)
    stride = max(1, int(np.ceil(len(i) / 45000)))
    i, j = i[::stride], j[::stride]
    x = i[:, None].astype("f") + u[j, i, None] * offsets
    y = j[:, None].astype("f") + v[j, i, None] * offsets
    h, w = zone.shape
    a, b = native.shape[1] / w, native.shape[0] / h
    ix = np.int32(np.rint(x)).clip(0, w - 1)
    iy = np.int32(np.rint(y)).clip(0, h - 1)
    same = zone[iy, ix] == zone[j, i, None]
    mapped_x = (x + 0.5) * a - 0.5
    mapped_y = (y + 0.5) * b - 0.5
    # Sample the original in strips. Avoid remap's signed 16-bit image limit.
    L = np.empty_like(x)
    valid = np.empty(x.shape, bool)
    for start in range(0, len(j), 4096):
        k = slice(start, start + 4096)
        sx, sy = mapped_x[k], mapped_y[k]
        l = np.floor(sx).astype(int)
        t = np.floor(sy).astype(int)
        fx, fy = (sx - l).astype("f")[:, :, None], (sy - t).astype("f")[:, :, None]
        l = np.clip(l, 0, native.shape[1] - 2)
        t = np.clip(t, 0, native.shape[0] - 2)
        sample = (1 - fy) * ((1 - fx) * native[t, l] + fx * native[t, l + 1]) + fy * (
            (1 - fx) * native[t + 1, l] + fx * native[t + 1, l + 1]
        )
        valid[k] = (
            (sample[:, :, 3] > 235)
            & (sx >= 0)
            & (sy >= 0)
            & (sx < native.shape[1] - 1)
            & (sy < native.shape[0] - 1)
        )
        L[k] = cv2.cvtColor(sample[:, :, :3] / 255, cv2.COLOR_RGB2Lab)[:, :, 0]
    return L, valid, same, j, i, np.sqrt(a * b)


def _crossing(arr, t, cut):
    reached = arr >= cut[:, None]
    q = reached.argmax(1)
    pre = np.maximum(0, q - 1)
    ii = np.arange(len(arr))
    a = arr[ii, pre]
    b = arr[ii, q]
    k = np.clip((cut - a) / np.maximum(1e-5, b - a), 0, 1)
    return np.where(reached.any(1), t[pre] + k * (t[q] - t[pre]), np.nan)


def _lines(native, zone, candidates, scale):
    r = max(3.0, 4.65 * scale)
    t = np.linspace(-r, r, 41, dtype="f")
    prof, valid, same, j, i, ratio = _sample(native, zone, candidates, t)
    k = np.argmin(prof, axis=1)
    lo = np.minimum(prof[:, :7].mean(1), prof[:, -7:].mean(1))
    centre = np.min(prof, 1)
    mid = centre + (lo - centre) * 0.5
    m = np.arange(len(t))[None, :]
    left = _crossing(np.where(m <= k[:, None], prof, -1)[:, ::-1], -t[::-1], mid)
    right = _crossing(np.where(m >= k[:, None], prof, -1), t, mid)
    width = left + right
    ok = valid.all(1) & (np.abs(t[k]) < max(1.4, 1.75 * scale)) & (lo - centre >= 6)
    ok &= (width < 1.52 * r) & (width * ratio >= 0.48) & (same.mean(1) > 0.55)
    return np.column_stack(
        (i[ok], j[ok], zone[j[ok], i[ok]], width[ok] * ratio, width[ok] / scale, (lo - centre)[ok])
    )


def _shadows(native, zone, candidates, scale):
    r = max(6.0, 11.7 * scale)
    t = np.linspace(-r, r, 61, dtype="f")
    prof, valid, same, j, i, ratio = _sample(native, zone, candidates, t)
    bottom = np.median(prof[:, :6], 1)
    top = np.median(prof[:, -6:], 1)
    diff = top - bottom
    ok = valid.all(1) & same.all(1) & (diff >= 5.5) & (diff < 56)
    ok &= diff > 0.63 * np.sum(np.abs(np.diff(prof, axis=1)), axis=1)
    ok &= (prof.min(1) > bottom - 2.8) & (prof.max(1) < top + 2.8)
    a = _crossing(prof, t, bottom + 0.1 * diff)
    b = _crossing(prof, t, top - 0.1 * diff)
    width = b - a
    ok &= (width > 0) & (a <= 0.8) & (b >= -0.8)
    return np.column_stack((i[ok], j[ok], zone[j[ok], i[ok]], width[ok] * ratio, width[ok] / scale, diff[ok]))


def _summary(rows, kind):
    result = {"n": len(rows)}
    if len(rows) < 6:
        result["support"] = "insufficient"
        return result
    for idx, name in ((3, "native_px"), (4, "px_at_1936"), (5, "contrast_L")):
        result[name] = np.percentile(rows[:, idx], [25, 50, 75]).round(3).tolist()
    if kind == "step":
        steps = rows[:, 4]
        result.update(
            hard=float(np.round((steps <= 3).mean(), 4)), soft=float(np.round((steps >= 7).mean(), 4))
        )
    else:
        precise = bool(np.median(rows[:, 3]) >= 2 and np.percentile(rows[:, 3], 25) >= 1.55)
        result["support"] = "sampled" if precise else "near_sampling_limit"
        result["use_as_pen_target"] = precise and len(rows) >= 40
    return result


def measure(native, raw, zone):
    if min(native.shape[:2]) < 2:
        raise ValueError("Need an image with at least two rows and columns")
    scale = max(zone.shape) / 1936
    L = cv2.cvtColor(np.float32(raw[:, :, :3]) / 255, cv2.COLOR_RGB2Lab)[:, :, 0]
    lines, steps = directions(L, zone, scale)
    ink = _lines(native, zone, lines, scale)
    shadows = _shadows(native, zone, steps, scale)
    report = {}
    for n, key in enumerate(NAMES[1:], 1):
        pen = ink[ink[:, 2] == n]
        edge = shadows[shadows[:, 2] == n]
        if not len(pen) and not len(edge):
            continue
        report[key] = {"ink": _summary(pen, "ink"), "shadow": _summary(edge, "step")}
    return report, ink, shadows
