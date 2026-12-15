"""Resolve visible strokes against the original samples. No painting or resampling."""

from __future__ import annotations

import cv2
import numpy as np

from . import visible_parts as vp


def _shift(a, dx, dy, pad):
    return a[pad + dy : len(a) - pad + dy, pad + dx : a.shape[1] - pad + dx]


def compare_banks(light, chroma, owners, valid, pad, span):
    """Search four undirected normals for two-sided valleys and peaks.

    A one-sided lightness step is not an ink stroke. Bright marks require
    *continuous* support on both sides of their own visible surface.
    """
    middle = np.s_[pad:-pad, pad:-pad]
    L = light[middle]
    C = chroma[middle]
    ids = owners[middle]
    avail = valid[middle]
    ink = np.zeros_like(L)
    sheen = np.zeros_like(L)
    glint = np.zeros_like(L)
    colour_line = np.zeros_like(L)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        advance = np.sqrt(dx * dx + dy * dy)
        # Deliberately include the one-pixel profile at every resolution.
        distances = sorted(
            {max(1, round(r / advance)) for r in (1, span, 1.65 * span, 2.8 * span, 4.5 * span, 6.7 * span)}
        )
        same = avail & (ids > 0)
        opaque = avail.copy()
        for r in range(1, distances[-1] + 1):
            x, y = r * dx, r * dy
            opaque &= _shift(valid, x, y, pad) & _shift(valid, -x, -y, pad)
            same &= opaque & (_shift(owners, x, y, pad) == ids) & (_shift(owners, -x, -y, pad) == ids)
            if r not in distances:
                continue
            a, b = _shift(light, x, y, pad), _shift(light, -x, -y, pad)
            ca, cb = _shift(chroma, x, y, pad), _shift(chroma, -x, -y, pad)
            reach = r * advance / span
            if reach <= 3.3:
                valley = np.minimum(a, b) - L
                # Prefer the local response. Far-away contours supply no
                # evidence of ink for a broad, evenly coloured cast shadow.
                penalty = max(1.0, (reach / 1.65) ** 2)
                np.maximum(ink, np.where(opaque, valley / penalty, 0), out=ink)
                tint = C - np.maximum(ca, cb)
                np.maximum(
                    colour_line, np.where(opaque & (valley > -0.7), tint / penalty, 0), out=colour_line
                )
            # A narrow glint often loses saturation even where its L* gain
            # is small. Do not mistake a saturated stripe for reflected light.
            peak = L - np.maximum(a, b)
            white = np.minimum(L - a + 0.23 * (ca - C), L - b + 0.23 * (cb - C))
            signal = np.minimum(white, peak * 1.7)
            if reach <= 3.35:
                np.maximum(sheen, np.where(same, signal, 0.0), out=sheen)
            if reach >= 1.85:
                # Use a second, more distant sample. The darkest outline
                # along a white panel is an unreliable brightness baseline.
                np.maximum(glint, np.where(same & (abs(a - b) < 22), signal, 0.0), out=glint)
    return ink, colour_line, sheen, glint


def straight_alpha(light, alpha, support, owners, span, pad):
    """A coloured outline on alpha has only one visible bank. Ignore hidden RGB."""
    radius = max(1, round(span))
    contact = cv2.erode(np.uint8(alpha >= 0.9), vp.disk(radius)) == 0
    possible = contact & (alpha > 0.35) & (light < 88) & (owners > 0)
    y, x = np.nonzero(possible[pad:-pad, pad:-pad])
    out = np.zeros_like(possible[pad:-pad, pad:-pad])
    if not len(x):
        return out
    v, u = y + pad, x + pad
    active = np.zeros(len(x), bool)
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        for sign in (-1, 1):
            j, i = sign * dy, sign * dx
            # Support must be on the *opposite* side of an actual alpha
            # boundary. A brighter island beyond a gap supplies no evidence.
            visible = alpha[v - j * radius, u - i * radius] < 0.90
            for t in range(1, max(2, round(span * 1.9)) + 1):
                pos = (v + j * t, u + i * t)
                visible &= support[pos] & (owners[pos] == owners[v, u])
                active |= visible & (alpha[pos] >= 0.9) & (light[pos] - light[v, u] > 6.0)
    out[y, x] = active
    return out


def measurements(raw, ids, materials, span, pad):
    lab = cv2.cvtColor(raw[:, :, :3].astype("f") / 255.0, cv2.COLOR_RGB2Lab)
    light = lab[:, :, 0]
    chroma = cv2.magnitude(lab[:, :, 1], lab[:, :, 2])
    alpha = raw[:, :, 3].astype("f") / 255
    valid = (alpha >= 0.75) & (materials > 0) & (materials != vp.UNKNOWN)
    ink, tint, peak, outer = compare_banks(light, chroma, ids, valid, pad, span)
    contour = straight_alpha(light, alpha, valid, ids, span, pad)
    # Fill dark pen-width troughs on a measurement copy. If a white plane
    # only stood out because of nearby ink, it now has negligible relief.
    without_ink = cv2.morphologyEx(np.where(valid, light, 100.0), cv2.MORPH_CLOSE, vp.disk(0.67 * span))
    surface = cv2.morphologyEx(without_ink, cv2.MORPH_OPEN, vp.disk(3.25 * span))
    relief = light - surface
    sl = np.s_[pad:-pad, pad:-pad]
    return lab[sl], chroma[sl], valid[sl], ink, tint, peak, outer, contour, relief[sl]
