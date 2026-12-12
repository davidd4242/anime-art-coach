"""Evidence for one *designated* eye window. No painting or gaze reconstruction."""

from __future__ import annotations

import cv2
import numpy as np


def _ellipse(signal):
    """Match a filled iris against the surrounding sclera. Ignore the occluded top."""
    h, w = signal.shape
    best = (-np.inf, None)
    # Permit foreshortening, off-centre glances and cropping by the upper lid.
    for rx in sorted(
        {round(f * w) for f in (0.075, 0.095, 0.115, 0.14, 0.165, 0.19, 0.21, 0.235, 0.26, 0.29, 0.33, 0.36)}
    ):
        for ratio in (0.62, 0.79, 0.95, 1.12, 1.30, 1.52, 1.75):
            ry = round(rx * ratio)
            if ry < 0.106 * h or ry > 0.50 * h or ry < 3:
                continue
            a, b = int(np.ceil(rx * 1.40)), int(np.ceil(ry * 1.34))
            yy, xx = np.mgrid[-b : b + 1, -a : a + 1]
            x, y = xx / rx, yy / ry
            rad = np.hypot(x, y)
            inner = (rad <= 0.92) & (y > -0.60)
            outer = (rad > 1.08) & (rad < 1.38) & (y > -0.38)
            template = np.float32(inner / inner.sum() - outer / outer.sum())
            diff = cv2.filter2D(signal, -1, template, borderType=cv2.BORDER_REPLICATE)
            # Keep the centre in the eye, even when an eyelash reaches the crop edge.
            u, v = max(rx, int(0.15 * w)), max(ry // 2, int(0.16 * h))
            sub = diff[v : min(int(0.87 * h), h - round(0.75 * ry)), u : w - u]
            if not sub.size:
                continue
            _, peak, _, (i, j) = cv2.minMaxLoc(sub)
            cx, cy = i + u, j + v
            score = (
                peak
                + 0.15 * min(1, rx / (w * 0.23))
                + 0.10 * min(1, ry / (h * 0.28))
                - 0.08 * abs(cx / w - 0.5)
                - 0.05 * abs(cy / h - 0.52)
            )
            if score > best[0]:
                best = (score, (cx, cy, rx, ry))
    return best


def _painted(rgb):
    """Report local pixel coordinates. Unknown or closed eyes receive no pupil."""
    h, w = rgb.shape[:2]
    empty = np.zeros((h, w), np.uint8)
    if min(w, h) < 16 or w / h > 3.4 or h / w > 2:
        return {"status": "review", "reason": "window geometry"}, empty
    working = cv2.resize(
        rgb, (96, round(96 * h / w)), interpolation=cv2.INTER_AREA if w > 96 else cv2.INTER_LINEAR
    )
    lum = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)
    sat = np.ptp(working, axis=2)
    signal = np.clip((0.88 - lum) * 1.35 + np.maximum(sat - 0.10, 0) * 1.45, 0, 1)
    signal = cv2.GaussianBlur(signal, (0, 0), 0.85)
    score, fit = _ellipse(signal)
    if fit is None or score < 0.31:
        return {"status": "review", "reason": "weak iris boundary"}, empty
    cx, cy, rx, ry = fit
    sy, sx = h / working.shape[0], w / working.shape[1]
    cx, cy = (cx + 0.5) * sx, (cy + 0.5) * sy
    rx, ry = rx * sx, ry * sy
    yy, xx = np.indices((h, w), np.float32)
    u, v = (xx + 0.5 - cx) / rx, (yy + 0.5 - cy) / ry
    rad = np.hypot(u, v)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sat = np.ptp(rgb, axis=2)
    body = rad < 0.91
    if body.sum() < 20:
        return {"status": "review", "reason": "too small"}, empty
    top = body & (v < -0.18)
    bottom = body & (v > 0.18)
    upper, lower = [float(np.median(lum[m])) for m in (top, bottom)]
    sides = [(rad > 1.10) & (rad < 1.42) & (abs(v) < 0.65) & (u * sign > 0) for sign in [-1, 1]]
    if not all(m.any() for m in sides):
        return {"status": "review", "reason": "clipped sides"}, empty
    flank = min(float(np.median(lum[m])) for m in sides)
    # Require a vertical extent of pigment. A curved lash can be highly
    # saturated and still have no iris underneath. Measure in source pixels.
    core = lum < 0.55
    distance = cv2.distanceTransform(np.pad(np.uint8(core), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    thickness = float(distance[body].max()) / w
    high_sat = (sat > 0.26) & (lum < 0.81)
    painted = body & (core | high_sat)
    vertical = float(np.max(np.sum(painted, axis=0))) / w
    density = painted.sum() / body.sum()
    # The inner pigment can be solid, outlined or highly reflective. Allow
    # contrast against either light bank to support an iris, not necessarily
    # a dark pupil inside that iris.
    if min(rx, ry) < 4 or flank < 0.4 or upper > flank - 0.055 or ry / h < 0.098:
        return {"status": "review", "reason": "weak surrounding contrast"}, empty
    reliable = (
        score > 0.69
        and density > 0.54
        and vertical > 0.16
        and (thickness > 0.06 or np.median(sat[body]) > 0.24)
    )
    broad = ry / h > 0.18 and vertical > 0.23 and density > 0.34 and score > 0.46
    if not (reliable or broad) or (np.mean(core[bottom]) < 0.08 and np.median(sat[bottom]) < 0.20):
        return {"status": "review", "reason": "thin, closed or cropped"}, empty
    # Warm skin or blush under an arched lash can look like a second colour
    # field. Require some darker pigment beyond the centre in that case.
    warm = (rgb[..., 0] > 0.79) & (rgb[..., 0] > rgb[..., 1] + 0.12) & (rgb[..., 1] > rgb[..., 2] + 0.035)
    if np.mean(warm[bottom]) > 0.70 and np.mean(core[bottom]) < 0.16:
        return {"status": "review", "reason": "lash over a warm wash"}, empty
    if (min(cx, w - cx) < 0.24 * w and ry < 0.23 * h) or (rx < 0.135 * w and ry < 0.15 * h):
        return {"status": "review", "reason": "off-centre or obstructed"}, empty
    if lower < upper - 0.15 and np.percentile(sat[body], 80) < 0.16:
        return {"status": "review", "reason": "weak interior"}, empty
    score = round(float(score), 3)
    out = empty.copy()
    aperture = (rad <= 1) & (v > -0.78) & ((sat > 0.105) | (lum < 0.84))
    out[aperture] = 1
    out[aperture & (v < 0) & (lum < (upper + lower) / 2)] = 2
    out[aperture & (v > 0.12) & (lum > upper + 0.08)] = 3
    # Search for vertical pigment or a darker inner rim bounded by lighter banks.
    blur = cv2.GaussianBlur(lum, (0, 0), max(0.55, rx * 0.04))
    offset = max(1, round(0.40 * rx))
    flank_mean = (np.roll(blur, offset, axis=1) + np.roll(blur, -offset, axis=1)) * 0.5
    valley = flank_mean - blur
    centre = (abs(u) < 0.48) & (v > -0.45) & (v < 0.39) & (rad < 0.57)
    evidence = centre & (valley > 0.043) & (lum < 0.56)
    pupil = None
    if (
        evidence.sum() >= max(4, 0.02 * np.sum(body))
        and lower - upper > 0.105
        and ry > 0.55 * rx
        and ry / h >= 0.135
        and thickness > 0.035
    ):
        sx0 = np.sum(np.clip(valley, 0, 0.3) * evidence, axis=0)
        xi = float(np.average(np.arange(w) + 0.5, weights=sx0))
        region = evidence & (abs(xx + 0.5 - xi) < 0.275 * rx)
        if region.sum() >= 3 and np.ptp(yy[region]) >= 0.32 * ry:
            yi = float(np.mean(yy[region] + 0.5))
            pupil = [round(xi, 2), round(yi, 2)]
            out[region] = 4
    fine = cv2.GaussianBlur(lum, (0, 0), max(1, rx * 0.14))
    shiny = (rad < 0.90) & (lum > 0.88) & (lum - fine > 0.075) & (sat < 0.24)
    # A flat white patch next to the iris is usually exposed sclera.
    shiny = cv2.morphologyEx(np.uint8(shiny), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(shiny))
    spots = 0
    for n in range(1, count):
        if max(3, 0.00125 * body.sum()) <= stats[n, 4] <= 0.10 * body.sum():
            seed = labels == n
            if np.median(lum[seed]) < 0.83 or np.max(lum[seed]) < 0.90:
                continue
            out[seed & (lum > 0.82)] = 5
            spots += 1
    return {
        "status": "iris",
        "iris": [round(cx, 2), round(cy, 2), round(rx, 2), round(ry, 2)],
        "pupil": pupil,
        "peak": score,
        "upper": round(upper, 3),
        "lower": round(lower, 3),
        "spots": spots,
    }, out


def _line_eye(rgb):
    """Look for an outlined iris only when the ink contains a closed, round interior.

    This branch never infers a pupil or a light source. It only marks existing ink.
    """
    h, w = rgb.shape[:2]
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if np.median(luma) < 0.73 or np.mean(np.ptp(rgb, axis=-1) > 0.18) > 0.13:
        return None
    ink = np.uint8(luma < np.clip(np.median(luma) * 0.80, 0.40, 0.76))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for i, c in enumerate(contours):
        if len(c) < 10 or hierarchy[0, i, 3] < 0:
            continue
        x, y, b, d = cv2.boundingRect(c)
        cx, cy = x + b / 2, y + d / 2
        if not (
            0.11 * w < b < 0.65 * w
            and 0.15 * h < d < 0.82 * h
            and 0.23 * w < cx < 0.77 * w
            and 0.22 * h < cy < 0.84 * h
        ):
            continue
        if not (0.52 < b / d < 1.48 and cv2.contourArea(c) > 0.50 * b * d):
            continue
        area = cv2.contourArea(c)
        circularity = 4 * np.pi * area / max(cv2.arcLength(c, True) ** 2, 1)
        if circularity > 0.38:
            candidates.append((area, c, [cx, cy, b / 2, d / 2]))
    if not candidates:
        return None
    _, c, fit = max(candidates, key=lambda q: q[0])
    layer = np.zeros_like(ink)
    cv2.drawContours(layer, [c], -1, 1, max(2, round(w * 0.045)))
    layer *= ink
    return {"status": "iris", "iris": fit, "pupil": None, "kind": "outline", "spots": 0}, layer


def analyze_eye(rgb):
    """Study one verified eye box in display RGB, not a general face detector."""
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    record, mask = _painted(rgb)
    if record["status"] == "iris":
        record["kind"] = "paint"
    elif record["reason"] != "window geometry":
        outlined = _line_eye(rgb)
        if outlined:
            return outlined
    return record, mask


ZONE_NAMES = ("unassigned", "iris", "upper_dark", "lower_light", "pupil_candidate", "catchlight")
ZONE_COLORS = np.uint8(
    [[0, 0, 0], [206, 149, 76], [76, 119, 226], [37, 169, 148], [154, 49, 156], [246, 64, 86]]
)


def _overlap(a, b):
    x0, y0, r0, b0 = a
    x1, y1, r1, b1 = b
    shared = max(0, min(r0, r1) - max(x0, x1)) * max(0, min(b0, b1) - max(y0, y1))
    return shared / min((r0 - x0) * (b0 - y0), (r1 - x1) * (b1 - y1))


def _visible_rgb(source, alpha, sl):
    rgb = source[sl]
    if alpha is not None:
        coverage = alpha[sl].astype(np.float32)[..., None] / 255
        rgb = rgb * coverage + (1 - coverage)
    return rgb


def stability(source, alpha, box, candidate):
    """Jitter context only. Preserve the central window measurement and never invent a point."""
    from studio_grid import slices

    l, t, r, b = box
    width, height = r - l, b - t
    views = {tuple(box): candidate}
    for fx, fy in ((0.05, 0.05), (-0.06, -0.06), (0.035, -0.04), (-0.04, 0.05), (0, 0.1), (0.08, 0)):
        dx, dy = round(width * fx), round(height * fy)
        view = (max(0, l - dx), max(0, t - dy), min(source.shape[1], r + dx), min(source.shape[0], b + dy))
        if view in views:
            continue
        rec, _ = analyze_eye(_visible_rgb(source, alpha, slices(view)))
        xy = rec.get("pupil")
        views[view] = [xy[0] + view[0], xy[1] + view[1]] if xy is not None else None
    points = np.array([v for v in views.values() if v is not None])
    if len(points) == 0:
        return {"state": "unresolved", "votes": 0, "views": len(views)}
    median = np.median(points, axis=0)
    radii = np.linalg.norm(points - median, axis=1)
    spread = float(np.percentile(radii, 90))
    tolerance = max(1.5, min(width, height) * 0.035)
    stable = (
        candidate is not None
        and len(points) >= max(4, 0.70 * len(views))
        and spread <= tolerance
        and np.linalg.norm(np.array(candidate) - median) <= tolerance
    )
    return {
        "state": "stable" if stable else "inspect",
        "votes": len(points),
        "views": len(views),
        "spread_p90_px": round(spread, 3),
        "tolerance_px": round(tolerance, 3),
    }


def study_windows(source, grid, manual, parts, directory, padding, alpha=None, detected=()):
    """Measure the eye itself; keep the padded surround only for visual review."""
    import json

    from PIL import Image
    from studio_grid import expand, slices

    # A guide covers the whole painted feature, often including brows or
    # hair. Use the lid box for measurement when available. Explicit eye
    # measurements take precedence. All three selections remain protected.
    windows = {grid.box(addr): {"origin": "manual", "part_id": None} for addr in manual}
    locked = np.zeros(source.shape[:2], bool)

    def existing(region):
        match = max(windows, key=lambda box: _overlap(box, region), default=None)
        return match if match is not None and _overlap(match, region) > 0.5 else None

    for part in parts:
        if part["part"] != "eye":
            continue
        region = tuple(part["box"])
        locked[slices(region)] = True
        box = existing(region) or region
        entry = windows.setdefault(box, {"origin": "guide"})
        entry.update(guide_box=region, part_id=part["id"])
    for detection in detected:
        region = tuple(detection["box"])
        locked[slices(region)] = True
        match = existing(region)
        if match is not None and windows[match]["origin"] == "manual":
            windows[match]["locator"] = detection
        elif match is not None and windows[match]["origin"] == "guide":
            entry = windows.pop(match)
            entry.update(origin="automatic", locator=detection)
            windows[region] = entry
        elif match is None:
            windows[region] = {"origin": "automatic", "part_id": None, "locator": detection}
    records = []
    for index, (box, metadata) in enumerate(windows.items(), 1):
        l, t, r, b = box
        sl = slices(box)
        locked[sl] = True
        rgb = _visible_rgb(source, alpha, sl)
        if metadata.get("locator", {}).get("closed_or_narrow"):
            rec = {"status": "review", "reason": "closed or narrow lid aperture"}
            mask = np.zeros(rgb.shape[:2], np.uint8)
        else:
            rec, mask = analyze_eye(rgb)
        rec.update(metadata)
        folder = directory / "eyes" / f"{index:03d}"
        folder.mkdir(parents=True)
        crop = expand(box, (grid.width, grid.height), padding)
        x0, y0, _, _ = crop
        roi = slices((l - x0, t - y0, r - x0, b - y0))
        area = slices(crop)
        original = np.uint8(np.rint(source[area] * 255))
        overlay = original.copy()
        if rec.get("pupil") is not None:
            x, y = rec["pupil"]
            rec["pupil_xy"] = [round(l + x, 2), round(t + y, 2)]
            rec["pupil_cell"] = grid.locate(int(x) + l, int(y) + t)
        if metadata.get("locator", {}).get("closed_or_narrow"):
            rec["stability"] = {"state": "unresolved", "reason": "closed_or_narrow", "views": 0, "votes": 0}
        else:
            rec["stability"] = stability(source, alpha, box, rec.get("pupil_xy"))
        support = mask > 0
        overlay[roi][support] = np.rint(0.54 * original[roi][support] + 0.46 * ZONE_COLORS[mask[support]])
        for filename, image in (("source", original), ("overlay", overlay)):
            if alpha is not None:
                image = np.dstack((image, alpha[area]))
            Image.fromarray(image).save(folder / (filename + ".png"))
        Image.fromarray(mask).save(folder / "zones.png")
        rec.update(
            box=box,
            crop=crop,
            grid=grid.locate((l + r) // 2, (t + b) // 2),
            folder=f"eyes/{index:03d}",
            pixels={name: int((mask == i).sum()) for i, name in enumerate(ZONE_NAMES)},
        )
        records.append(rec)
    if records:
        packet = {
            "coordinates": "box and crop in source coordinates; iris [cx,cy,rx,ry] and pupil in box pixels; pupil_xy in source",
            "zones": ZONE_NAMES,
            "colors": ZONE_COLORS.tolist(),
            "eyes": records,
        }
        (directory / "eyes.json").write_text(
            json.dumps(packet, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return locked, records
