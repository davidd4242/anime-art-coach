"""Structural evidence for trim: paired pendants, pleats and nested ornaments."""

from __future__ import annotations

import cv2
import numpy as np

from . import material_regions as ev
from . import visible_parts as vp


def _neck(light, level, x, y, r):
    """Find a thin run entering the top of a light object, allowing a slanted cord."""
    t = np.arange(round(1.15 * r), round(2.25 * r) + 1)
    rows = y - t
    if rows.min() < 0:
        return None
    # The cord must continue on its own, with distinct sides over much of its length.
    width = max(2, round(0.43 * r))
    best, end = 0, None
    for slope in np.linspace(-0.45, 0.45, 11):
        mid = x + np.rint(slope * t).astype(int)
        if mid.min() < width or mid.max() + width >= light.shape[1]:
            continue
        centre = level[rows, mid].astype("i2")
        run = light[rows, mid].copy()
        for bank in [mid - width, mid + width]:
            run &= ~light[rows, bank] | (centre > level[rows, bank] + 14.0)
        if run.mean() > best:
            best, end = run.mean(), (mid[-1], rows[-1])
    return end if best >= 0.58 else None


def suspended(f):
    # An articulated pompom may be the same colour as a ruffle. Require a
    # separate neck *and* another supported object of comparable size and tint.
    garment = np.isin(f.family, [vp.CLOTH, vp.TRIM])
    level = f.lab[..., 0]
    pale = f.visible & (level > 152) & (f.chroma < 26)
    # Use boundaries against the local cloth. A pale blue sleeve may be as
    # light and desaturated as a pink-white pendant, even in its shadows.
    edge = cv2.morphologyEx(f.lab, cv2.MORPH_GRADIENT, vp.disk(1))
    barrier = (edge[..., 0] > 52) | (np.hypot(edge[..., 1].astype("f"), edge[..., 2].astype("f")) > 8)
    radius = max(3, round(f.span * 0.006))
    dist = cv2.distanceTransform(np.uint8(pale & garment & ~barrier), cv2.DIST_L2, 5)
    # Leave room for cropped portraits. The neck and paired-object checks
    # below distinguish an ornament from a large patch of light fabric.
    peaks = (dist >= radius) & (dist <= 0.065 * f.span) & (dist == cv2.dilate(dist, vp.disk(radius)))
    candidates = []
    for sl, m, _ in vp.islands(peaks):
        i, j = np.unravel_index(np.argmax(dist[sl] * m), m.shape)
        x, y = sl[1].start + j, sl[0].start + i
        r = float(dist[y, x])
        neck = _neck(pale, level, x, y, r)
        if neck is None:
            continue
        gap = round(1.7 * r)
        if min(x, y, f.shape[1] - x - 1, f.shape[0] - y - 1) < gap:
            continue
        win = np.s_[y - gap : y + gap + 1, x - gap : x + gap + 1]
        yy, xx = np.ogrid[-gap : gap + 1, -gap : gap + 1]
        rho = np.hypot(xx, yy) / r
        inside = rho <= 0.90
        outer = (rho > 1.2) & (rho < 1.52)
        if np.mean(garment[win][inside]) < 0.80:
            continue
        colour = f.lab[win][inside]
        med = np.median(colour, axis=0)
        delta = f.lab[win].astype("f") - med
        similar = (np.abs(delta[..., 0]) < 32) & (np.hypot(delta[..., 1], delta[..., 2]) < 8)
        if np.ptp(colour[:, 0]) < 13 or np.mean((pale[win] & similar)[outer]) > 0.47:
            continue
        candidates.append((x, y, r, neck, win, rho, med))
    for x, y, r, neck, win, rho, colour in candidates:
        if not any(
            1.35 * r < np.hypot(x - u, y - v) < 30 * r
            and 0.7 < rr / r < 1.4
            and np.hypot(neck[0] - top[0], neck[1] - top[1]) > r
            and abs(other[0] - colour[0]) < 25
            and np.linalg.norm(other[1:] - colour[1:]) < 9
            for u, v, rr, top, _, _, other in candidates
        ):
            continue
        # Radius supplies a search bound. Respect the observed silhouette,
        # including the saddle between neighbouring objects.
        area = pale[win] & garment[win] & (rho < 1.25) & ~f.ink[win] & ~barrier[win]
        _, cc = cv2.connectedComponents(np.uint8(area), connectivity=4)
        key = cc[y - win[0].start, x - win[1].start]
        if key:
            f.propose(win, cc == key, vp.TRIM, ev.CORD | ev.REPEAT | ev.ATTACHED, accept=True, look=ev.SOFT)


def pleats(f, marks):
    """Locate a broad pleated, fabric-like panel resting above the hair.

    Measure periodic folds in the eye frame, so a tilted head is permitted.
    A high-key fringe, a single bow or a bright band lacks the two-sided
    silhouette and repeated shade troughs of an articulated textile panel.
    """
    eyes = marks.get("face", {}).get("eyes", [])
    if len(eyes) != 2 or not all(e.get("box") for e in eyes):
        return
    a, b = sorted([np.array(e["box"]).reshape(2, 2).mean(axis=0) * f.scale for e in eyes], key=lambda p: p[0])
    d = np.linalg.norm(b - a)
    if d < 8 or d > 0.4 * f.span:
        return
    dx, dy = (b - a) / d
    mid = (a + b) * 0.5
    y, x = np.ogrid[: f.shape[0], : f.shape[1]]
    s = ((x - mid[0]) * dx + (y - mid[1]) * dy) / d
    up = ((x - mid[0]) * dy - (y - mid[1]) * dx) / d
    high = np.isin(f.family, [vp.TRIM, vp.CLOTH]) & (np.abs(s) < 2) & (up > 0.78) & (up < 3.3)
    neutral = (f.chroma < 23) & (f.lab[..., 0] > 145)
    join = max(1, round(0.05 * d))
    # Opening breaks the narrow link from a ruffle through an ornament to
    # a braid. Closing here would silently join two pale, unrelated objects.
    surface = cv2.morphologyEx(np.uint8(high & neutral), cv2.MORPH_OPEN, vp.disk(max(1, join - 1)))
    for sl, m, _ in vp.islands(surface, max(25, 0.17 * d * d), margin=join * 3):
        inside = (m | ev.rim(m, 1)) & high[sl] & neutral[sl]
        if inside.sum() < 0.16 * d * d:
            continue
        extent = s[sl][inside]
        left, right = np.quantile(extent, [0.02, 0.98])
        # With a wink the two lid centres can have different heights. Also
        # check straddling in image space before discarding a tilted panel.
        across = (np.nonzero(inside)[1] + sl[1].start - mid[0]) / d
        straddles = (left < -0.42 and right > 0.42) or (
            np.mean(across < 0) > 0.25 and np.mean(across > 0) > 0.25
        )
        if not straddles or right - left < 1.1:
            continue
        halo = ev.rim(m, 2 * join)
        if not halo.any():
            continue
        against_hair = halo & (f.family[sl] == vp.HAIR)
        if against_hair.sum() < 0.12 * d * join or not (halo & (f.family[sl] == vp.OUT)).any():
            continue
        # Look for repeated luminance troughs or ink ridges at distinct
        # positions. Quantile profiles reject isolated bright sparkles.
        bins = max(15, round((right - left) * 16))
        level = f.lab[sl][..., 0]
        shaded = inside & ((level < np.quantile(level[inside], 0.75) - 14) | f.ink[sl])
        hist = np.histogram(s[sl][shaded], bins, (left, right))[0]
        pop = np.histogram(extent, bins, (left, right))[0]
        signal = hist / np.maximum(1, pop)
        peaks = (signal[1:-1] > signal[:-2] + 0.04) & (signal[1:-1] > signal[2:] + 0.04)
        if peaks.sum() < 3 or np.mean(pop > 0) < 0.83:
            continue
        f.propose(sl, inside, vp.CLOTH, ev.FOLD | ev.ATTACHED, accept=True, look=ev.FABRIC)


def nested(f):
    """Enclosures with repeated internal contours, around a distinct centre."""
    radius = max(2, round(0.0035 * f.span))
    inside = (f.family == vp.CLOTH) & f.visible
    # A compact island surrounded by a separate accessory carrier may be
    # the centre of an attachment, rather than part of the garment behind.
    for sl, m, (_, _, w, h, n) in vp.islands(inside, max(8, radius**2), margin=radius * 3):
        if max(w, h) > 0.074 * f.span or max(w, h) > 2.7 * min(w, h) or n < 0.25 * w * h:
            continue
        ring = ev.rim(m, radius)
        if not ring.any() or np.mean(f.family[sl][ring] == vp.TRIM) < 0.69:
            continue
        # Ignore the enclosing rim itself. A hole in a bow shows a textile
        # behind it, and its outer contour belongs to the bow.
        area = cv2.erode(np.uint8(m), vp.disk(max(1, radius // 2))) > 0
        if area.sum() < max(8, 0.24 * n):
            continue
        gradient = cv2.morphologyEx(f.lab[sl][..., 0], cv2.MORPH_GRADIENT, vp.disk(1))
        ink = (gradient > 29) | f.ink[sl]
        density = ink[area].mean()
        if density < 0.10 or np.ptp(f.lab[sl][area, 0]) < 30:
            continue
        contours, _ = cv2.findContours(np.uint8(area & ink), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        rings = sum(cv2.contourArea(c) > max(2, n * 0.035) for c in contours)
        # Several interior contours plus their own chromatic relief, never
        # just the colour of a white cuff or the negative space of a loop.
        relief = np.ptp(f.chroma[sl][area]) > 19 and np.quantile(f.chroma[sl][area], 0.8) > 18
        f.propose(sl, m, vp.TRIM, ev.ENCLOSED | ev.ATTACHED, accept=rings >= 2 and density > 0.21 and relief)


def appearance(f):
    """Conservative optical cues. Hue alone cannot imply metal, glass or cloth."""
    select = (f.family == vp.TRIM) & f.visible
    r = max(2, round(0.0045 * f.span))
    level = f.lab[..., 0]
    local = cv2.morphologyEx(level, cv2.MORPH_GRADIENT, vp.disk(r))
    gold = (f.lab[..., 2] > 148) & (f.chroma > 24)
    glint = cv2.dilate(np.uint8(select & (level > 226)), vp.disk(r)) > 0
    bright = select & glint & (local > 85)
    f.look[bright & gold] = ev.METALLIC
    f.look[bright & ~gold & (f.chroma > 34)] = ev.GLASS
