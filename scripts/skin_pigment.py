"""Correct colour outside the observed skin palette without restyling the shadow edge."""

from __future__ import annotations

import cv2
import numpy as np
from colour_field import ease, patches


def _close(x, r):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
    return cv2.morphologyEx(x, cv2.MORPH_CLOSE, kernel)


def _sample_palette(lab, valid):
    values = lab[valid]
    if len(values) < 128:
        return None
    anchors = np.percentile(values[:, 0], [10, 80])
    if anchors[1] - anchors[0] < 7.0:
        return None
    bands = [values[np.abs(values[:, 0] - v) < 1.6, 1:] for v in anchors]
    if min(map(len, bands)) < 36:
        return None
    dark, light = [np.median(v, 0) for v in bands]
    if max(np.linalg.norm(dark), np.linalg.norm(light)) > 32 or np.linalg.norm(dark - light) > 31:
        return None
    return anchors, dark, light


def _colour(z, zone, radius, upper):
    model = _sample_palette(z, zone)
    if model is None:
        return
    anchors, dark, light = model
    low, high = anchors
    l, a, _ = z.transpose(2, 0, 1)
    f = np.clip((l - low) / (high - low), -0.3, 1.0)
    expected = dark + (light - dark) * f[..., None]
    delta = z[..., 1:] - expected
    error = np.linalg.norm(delta, axis=2)
    # Keep a normal monotone step. A thin, redder-than-either-bank rim is
    # removed only if it departs from the locally observed colour relation.
    excess = delta[..., 0]
    chroma_excess = excess + 0.35 * delta[..., 1]
    weight = ease((error - 2.3) / 2.3) * ease((chroma_excess - 1.0) / 2.2)
    weight *= zone & (l > 54)
    if not upper:
        # Knee crease strokes have a much larger colour contrast than a skin
        # contaminant. Keep the whole line, including its antialiased flanks.
        outline = cv2.dilate(np.uint8(a > dark[0] + 16), np.ones((5, 5), np.uint8)) != 0
        weight *= ~outline
    cap = _close(l, radius)
    median_l = (
        cv2.medianBlur(np.uint8(np.clip((l - 43) * 4, 0, 255)), 2 * radius + 1).astype(np.float32) * 0.25 + 43
    )
    repaired = z.copy()
    # Never blur the source. Limit the luminance of a red spike to the
    # range of the adjacent surface, preserving where the shadow turns.
    repaired[..., 0] += np.minimum(np.maximum(0, cap - l), np.maximum(0, median_l - l)) * ease(
        (excess - 1.5) / 4
    )
    if not upper:
        repaired[..., 0] = np.maximum(l, np.minimum(repaired[..., 0], low))
    t = np.clip((repaired[..., 0] - low) / (high - low), -0.22, 1.12)
    repaired[..., 1:] = dark + (light - dark) * t[..., None]
    # Only propagate a rim correction from a chromatic overshoot. A smooth
    # transition between two normal colours is valid at any slope.
    spike = a + _close(-a, radius)
    support = (spike > 2) & (a - repaired[..., 1] > 6) & zone & (weight > 0.04)
    distance = cv2.distanceTransform(np.uint8(~support), cv2.DIST_L2, 5)
    weight *= ease((2.65 * radius - distance) / radius)
    info = {
        "source_L_banks": anchors.round(3).tolist(),
        "shadow_ab": dark.astype(float).round(3).tolist(),
        "light_ab": light.astype(float).round(3).tolist(),
        "purpose": "off-palette shadow edge",
        "zone": "thigh" if upper else "knee",
    }
    return repaired, weight, info


def _white_gap(z, zone, u, width):
    """Find a thin bright lane *between* shadow banks below a knee."""
    l, a, _ = z.transpose(2, 0, 1)
    radius = max(4, round(0.077 * width))
    base = -_close(-l, radius)
    difference = l - base
    shoulder = _close(a, radius)
    # Restrict to two-sided brightness overshoot in the shadow. Keep pin lights.
    eligible = (u > 0.06 * width) & (u < 0.69 * width) & zone
    candidates = (difference > 1.5) & eligible & (l > 86) & (shoulder > a + 0.5)
    n, components, stats, _ = cv2.connectedComponentsWithStats(np.uint8(candidates))
    strength = np.zeros_like(l)
    for i in range(1, n):
        _, _, w, h, size = stats[i]
        if size < 0.0032 * width**2 or max(w, h) < 0.13 * width or max(w, h) > 0.52 * width:
            continue
        sample = components == i
        if np.percentile(difference[sample], 90) < 3.1:
            continue
        # Confirm an actual second dark bank. A matte highlight against one
        # dark edge or the contour of a neighbouring leg cannot qualify.
        yy, xx = np.where(sample)
        dy = max(3, round(0.088 * width))
        hi = np.maximum(yy - dy, 0)
        lo = np.minimum(yy + dy, len(l) - 1)
        observed = zone[hi, xx] & zone[lo, xx]
        darker = (np.maximum(l[hi, xx], l[lo, xx]) < l[yy, xx] - 1.5) & observed
        if darker.mean() < 0.25 or ((l[hi, xx] < l[yy, xx] - 4.0) & observed).mean() < 0.42:
            continue
        grown = cv2.dilate(
            np.uint8(sample), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        )
        strength[grown > 0] = 1
    strength *= (
        ease((difference - 0.15) / 0.75)
        * ease((u - 0.04 * width) / (0.09 * width))
        * ease((0.74 * width - u) / (0.09 * width))
    )
    strength *= zone * ease((l - 81) / 7.0)
    target = z.copy()
    target[..., 0] = base
    target[..., 1] = np.maximum(a, shoulder)
    return target, strength


def detect(fields, rgb, lab, ids, parts, ink, allowed, pose, grid):
    knees = [p["xy"] for n, p in pose["joints"].items() if n.endswith("_knee") and p["status"] == "projected"]
    if not knees:
        return
    for p in parts:
        if p["part"] != "leg":
            continue
        x, y, r, b = p["box"]
        _, cy = min(knees, key=lambda a: abs((x + r) * 0.5 - a[0]))
        if not y < cy < b:
            continue
        sl = np.s_[y:b, x:r]
        area = ids[sl] == p["id"]
        width = float(np.percentile(area.sum(1), 90))
        if width < 26 or b - y < 1.5 * width:
            continue
        inside = cv2.distanceTransform(np.pad(np.uint8(area), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        safe = area & (inside >= 2) & (ink[sl] < 0.09) & allowed[sl]
        if np.sum(safe) < width * 24:
            continue
        # Extend calibrated values only for measuring local extrema. Output
        # support always stays inside the approved native skin mask.
        _, nearest = cv2.distanceTransformWithLabels(
            np.uint8(~safe), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        look = np.zeros((int(nearest.max()) + 1, 3), np.float32)
        look[nearest[safe]] = lab[sl][safe]
        z = look[nearest]
        rows = np.arange(len(z))[:, None]
        u = rows + y - cy
        checked = ease((inside - 1.5) / 3.0) * safe
        gap, power = _white_gap(z, safe, u, width)
        radius = max(3, round(0.030 * width))
        patches(
            fields,
            "shadow_gap",
            p["id"],
            "leg",
            grid,
            (x, y),
            rgb[sl],
            gap,
            power * checked,
            {"zone": "knee", "purpose": "bright overshoot inside the knee shadow"},
            radius=radius,
            minimum=16,
        )
        for upper, region in [
            (True, rows < min(1.13 * width, (cy - y) * 0.85)),
            (False, np.abs(u) < 0.78 * width),
        ]:
            calibration = _colour(z, safe & region, radius, upper)
            if calibration is None:
                continue
            tone, w, info = calibration
            patches(
                fields,
                "shadow_tint",
                p["id"],
                "leg",
                grid,
                (x, y),
                rgb[sl],
                tone,
                w * checked,
                info,
                radius=radius * 2,
                minimum=max(12, round(0.00045 * width**2)),
            )
