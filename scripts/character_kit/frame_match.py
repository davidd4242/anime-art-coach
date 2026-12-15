"""Register an axis-aligned detail view; return alternatives instead of guessing a repeated motif."""

from __future__ import annotations

import cv2
import numpy as np

from . import colourspace


def _resize(image, size):
    return cv2.resize(
        image, size, interpolation=cv2.INTER_AREA if size[0] < image.shape[1] else cv2.INTER_LINEAR
    )


def _on_paper(raw, matte):
    """Composite only partial coverage, so hidden RGB never participates in a match."""
    alpha = raw[:, :, 3]
    result = raw[:, :, :3].copy()
    result[alpha == 0] = matte
    mix = (alpha != 0) & (alpha != 255)
    w = colourspace.unit(alpha[mix])[:, None]
    fg = colourspace.decode(result[mix])
    paper = colourspace.decode(np.array(matte, "u1"))
    result[mix] = np.rint(255 * colourspace.encode(fg * w + (1 - w) * paper))
    return result


def _matte(shot):
    if shot[:, :, 3].min() < 245:
        return (145, 145, 145)
    edge = np.concatenate([shot[0], shot[-1], shot[:, 0], shot[:, -1]])[:, :3]
    bins, counts = np.unique(edge // 8, axis=0, return_counts=True)
    # A pale foreground can cover more border pixels than a dark viewer.
    # Prefer a repeated near-black neutral over that foreground colour.
    dark = (bins.max(1) < 9) & (np.ptp(bins, axis=1) <= 1) & (counts >= 0.05 * len(edge))
    if dark.any():
        i = (counts * dark).argmax()
        return tuple(map(int, np.median(edge[np.all(edge // 8 == bins[i], axis=1)], axis=0)))
    i = counts.argmax()
    if counts[i] < 0.095 * len(edge):
        return (145, 145, 145)
    return tuple(map(int, np.median(edge[np.all(edge // 8 == bins[i], axis=1)], axis=0)))


def _clipped_loop(seed):
    """A zoomed screenshot may show disconnected arcs crossing opposite borders."""
    h, w = seed.shape
    if not ((seed[:, 0].any() and seed[:, -1].any()) or (seed[0].any() and seed[-1].any())):
        return None
    y, x = np.nonzero(seed)
    if len(x) < max(24, min(h, w)) or len(x) > 0.12 * w * h:
        return None
    middle, axes, angle = cv2.fitEllipse(np.float32(np.column_stack([x, y])))
    cx, cy = middle
    if not (0 < cx < w and 0 < cy < h and 0.1 * min(w, h) < min(axes) and max(axes) < 2 * max(w, h)):
        return None
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    u, v = (c * (x - cx) + s * (y - cy)) / (axes[0] / 2), (c * (y - cy) - s * (x - cx)) / (axes[1] / 2)
    if np.percentile(np.abs(np.hypot(u, v) - 1), 90) > 0.14:
        return None
    if np.count_nonzero(np.histogram(np.arctan2(v, u), 24, (-np.pi, np.pi))[0]) < 15:
        return None
    # Limit the hypothesis to the observed span, never extrapolate off screen.
    fill = np.zeros_like(seed)
    cv2.fillConvexPoly(fill, cv2.convexHull(np.int32(np.column_stack([x, y]))), 1)
    hull = cv2.distanceTransform(fill, cv2.DIST_L2, 5)
    return {
        "box": [int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1)],
        "mask": hull > max(2, 0.09 * hull.max()),
        "ink": seed != 0,
        "clipped": True,
    }


def _ring(image, delta=None):
    """Find a single large, thin colour loop. Validate overdraw after registration."""
    h, w = image.shape[:2]
    span = min(w, h)
    if span < 24:
        return []
    radius = max(1, round(span * 0.008))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    hue, sat, value = cv2.split(hsv)
    vivid = (sat > 116) & (value > 95)
    if delta is not None:
        vivid &= delta > 40
    loops = []
    # Overlapping hue sectors also accept rings drawn in a non-primary colour.
    for centre in range(0, 180, 20):
        gap = cv2.absdiff(hue, centre)
        seed = np.uint8(vivid & ((gap < 15) | (gap > 165)))
        if seed.sum() < span * 0.35:
            continue
        clipped = _clipped_loop(seed)
        if clipped:
            if not any(_iou(clipped["box"], item["box"]) > 0.76 for item in loops):
                loops.append(clipped)
            continue
        closed = cv2.morphologyEx(seed, cv2.MORPH_CLOSE, kernel)
        for path in cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            l, t, a, b = cv2.boundingRect(path)
            if min(a, b) < max(12, 0.08 * span) or max(a, b) > min(a, b) * 8 or len(path) < 15:
                continue
            # A free hand circle can have a small opening. Its convex hull
            # is used only for finding the interior, never as an edit mask.
            hull = cv2.convexHull(path)
            area = cv2.contourArea(hull)
            if area < 0.43 * a * b or area > 0.87 * w * h:
                continue
            fill = np.zeros_like(seed)
            cv2.fillConvexPoly(fill, hull, 1)
            centre_xy = (l + a / 2, t + b / 2)
            inside = (fill != 0) & (seed != 0)
            density = inside.sum() / area
            if not (0.012 < density < 0.53):
                continue
            yy, xx = np.nonzero(inside)
            angle = np.arctan2((yy - centre_xy[1]) / b, (xx - centre_xy[0]) / a)
            bins = np.histogram(angle, 24, (-np.pi, np.pi))[0]
            if np.count_nonzero(bins) < 19:
                continue
            distance = cv2.distanceTransform(fill, cv2.DIST_L2, 5)
            if np.mean(distance[inside] > distance.max() * 0.46) > 0.13:
                continue
            if any(_iou((l, t, l + a, t + b), r["box"]) > 0.76 for r in loops):
                continue
            interior = distance > max(1.5, min(distance.max() * 0.38, 2.1 * inside.sum() / max(len(path), 1)))
            if not interior.any():
                continue
            loops.append({"box": [l, t, l + a, t + b], "mask": interior, "ink": inside})
    return loops


def _iou(b, c):
    i = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
    return i / max(1, (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i)


def _peaks(scene, template, count=2):
    """Retain distant competitors, including identical copies of the best match."""
    h, w = template.shape[:2]
    if h > scene.shape[0] or w > scene.shape[1] or min(h, w) < 5 or template.std() < 2:
        return []
    scores = cv2.matchTemplate(scene, template, cv2.TM_CCOEFF_NORMED)
    result = []
    for _ in range(count):
        _, v, _, (x, y) = cv2.minMaxLoc(scores)
        if v < 0.24:
            break
        result.append((float(v), x, y, w, h))
        scores[max(0, y - h // 3) : y + h // 3 + 1, max(0, x - w // 3) : x + w // 3 + 1] = -1
    return result


def _fit(source, template, initial):
    """Refine scale then translations on local windows using only pixel observations."""
    height, width = source.shape
    h, w = template.shape
    _, l, t, a, b = initial
    best = (-1, 0, 0, 0, 0)
    for relative in (0.04, 0.012, 0.003, 0.0):
        cx, cy = l + a / 2, t + b / 2
        sizes = set()
        if relative:
            for j in range(-3, 4):
                u = max(6, round(a * (1 + j * relative)))
                sizes.add((u, round(u * h / w)))
        else:
            sizes = {(a + i, b + j) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for u, v in sorted(sizes):
            if min(u, v) < 6 or u > width or v > height or abs(np.log((u / v) / (w / h))) > 0.065:
                continue
            pad = max(3, round(max(u, v) * relative * 2.3))
            x0, y0 = max(0, int(cx - u / 2) - pad), max(0, int(cy - v / 2) - pad)
            scene = source[y0 : int(cy + v / 2) + pad + 1, x0 : int(cx + u / 2) + pad + 1]
            peaks = _peaks(scene, _resize(template, (u, v)), 1)
            if peaks and peaks[0][0] > best[0]:
                score, x, y, _, _ = peaks[0]
                best = score, x0 + x, y0 + y, u, v
        if best[0] < 0:
            return None
        _, l, t, a, b = best
    return best


def _proposals(scene, template):
    """Scale pyramid plus a native 1:1 hypothesis, no supplied target coordinates."""
    height, width = scene.shape
    h, w = template.shape
    scale = min(1.0, 1080 / max(height, width))
    reduced = _resize(scene, (max(1, round(width * scale)), max(1, round(height * scale))))
    sy, sx = np.array(reduced.shape) / np.array(scene.shape)
    largest = min(width / w, height / h)
    smallest = min(largest, max(0.055, 12 / (scale * min(h, w))))
    sizes = {1.0, largest, 0.25, 0.5, 0.75, 1.25, 1.5, 2.0, 3.0, 4.0}
    sizes.update(np.geomspace(smallest, largest, max(2, int(np.ceil(np.log(largest / smallest) / 0.07)) + 1)))
    seen = set()
    coarse = []
    for n in sorted(sizes):
        dims = (round(w * n * sx), round(h * n * sy))
        if dims in seen or min(dims) < 6 or n > largest:
            continue
        seen.add(dims)
        for score, x, y, u, v in _peaks(reduced, _resize(template, dims)):
            coarse.append((score, round(x / sx), round(y / sy), round(u / sx), round(v / sy)))
    shortlist = []
    for item in sorted(coarse, reverse=True):
        score, x, y, u, v = item
        if score < max(0.34, shortlist[0][0] - 0.19 if shortlist else 0):
            break
        if any(_iou([x, y, x + u, y + v], (l, t, l + a, t + b)) > 0.52 for _, l, t, a, b in shortlist):
            continue
        shortlist.append(item)
        if len(shortlist) >= 5:
            break
    return shortlist


def _validate(source, target, fit, marked):
    score, l, t, w, h = fit
    sample = _resize(source[t : t + h, l : l + w], target.shape[1::-1])
    diff = np.max(cv2.absdiff(sample, target), axis=2)
    loops = _ring(target, diff) if marked else []
    ignore = np.zeros(diff.shape, "u1")
    for row in loops:
        ignore[row["ink"]] = 1
    keep = cv2.dilate(ignore, np.ones((5, 5), "u1")) == 0
    if keep.mean() < 0.5:
        return None
    # Robust colour check plus support from local detail. A flat background
    # alone, even one covering most of the patch, cannot identify the target.
    grey = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    edges = cv2.morphologyEx(grey, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))
    detail = keep & (edges > 9)
    if detail.sum() < max(22, round(0.001 * diff.size)):
        return None
    error = float(np.mean(np.minimum(diff[keep], 80)))
    edge_error = float(np.mean(np.minimum(diff[detail], 80)))
    if score < 0.66 or error > 20 or edge_error > 42:
        return None
    evidence = score - 0.003 * error - 0.002 * edge_error
    return {
        "box": [l, t, l + w, t + h],
        "correlation": round(score, 5),
        "colour_error": round(error, 3),
        "detail_error": round(edge_error, 3),
        "quality": round(evidence, 5),
        "loops": loops,
    }


def match(raw, shot, *, marked=False):
    """Return a safe state, serializable candidates, and the single valid ring if present."""
    if shot.dtype != np.uint8 or shot.ndim != 3 or shot.shape[2] != 4 or min(shot.shape[:2]) < 16:
        raise ValueError("Use a colour screenshot of at least 16 pixels per side")
    matte = _matte(shot)
    target = _on_paper(shot, matte)
    grey = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    if grey.std() < 3 or np.ptp(grey) < 16:
        return "insufficient_detail", [], None
    scene = _on_paper(raw, matte)
    base = cv2.cvtColor(scene, cv2.COLOR_RGB2GRAY)
    if marked:
        loops = _ring(target)
        if loops:
            # Exclude the annotator's ink from the registration copy only.
            ann = np.uint8(np.logical_or.reduce([q["ink"] for q in loops]))
            grey = cv2.inpaint(grey, cv2.dilate(ann, np.ones((3, 3), "u1")), 3, cv2.INPAINT_TELEA)
    candidates = []
    for guess in _proposals(base, grey):
        fit = _fit(base, grey, guess)
        if fit is None:
            continue
        candidate = _validate(scene, target, fit, marked)
        if candidate:
            candidates.append(candidate)
    candidates.sort(key=lambda q: -q["quality"])
    if not candidates or candidates[0]["quality"] < 0.69:
        return "no_match", [], None
    loops = candidates[0]["loops"]
    rows = [{k: v for k, v in item.items() if k != "loops"} for item in candidates]
    best = rows[0]
    if any(r["quality"] >= best["quality"] - 0.045 and _iou(r["box"], best["box"]) < 0.78 for r in rows[1:]):
        return "multiple_matches", rows, None
    if marked and len(loops) != 1:
        return "multiple_rings" if loops else "unverified_ring", rows, None
    return "matched", rows, loops[0] if loops else None


def locate(raw, shot, *, marked=False, window=None):
    """Keep viewport coordinates distinct from the full screenshot and the source."""
    h, w = shot.shape[:2]
    if window is not None:
        l, t, r, b = window
        if not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError("Screenshot window is out of range")
        windows = [list(window)]
    else:
        windows = [[0, 0, w, h]]
        # Do not treat a phone toolbar as part of the drawing. Only offer
        # an inset if a broad, dark, uniform band is present at the top.
        if h > 1.7 * w and w >= 180 and shot[:, :, 3].min() == 255:
            band = shot[: h // 5, :, :3]
            uniform = np.mean(band.max(axis=2) < 64, axis=1) > 0.97
            if uniform.mean() > 0.12:
                windows.insert(0, [0, round(0.175 * h), w, round(0.88 * h)])
    for win in windows:
        l, t, r, b = win
        state, rows, loop = match(raw, shot[t:b, l:r], marked=marked)
        if state not in ("no_match", "insufficient_detail"):
            break
    return (
        state,
        {
            "window": win,
            "size": [w, h],
            "matches": rows,
            "ring": None
            if loop is None
            else {"box_in_window": loop["box"], "clipped": loop.get("clipped", False)},
        },
        loop,
    )
