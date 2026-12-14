"""Measure a drawing's own palette and make strictly local vector glazes.

All measurements precede all corrections. Work on the original component, retain the
underlying shading and never sample a face as a region to repaint.
"""

from __future__ import annotations

from dataclasses import dataclass

import colour_field
import cv2
import flow_brush
import foreign_pigment
import hair_flow
import hair_gradient
import hair_islands
import hair_junction
import hair_material
import numpy as np
import skin_pigment
from colorfix import from_lab, to_lab
from svg_curves import coverage, outline
from svg_repair import Skip, color, document, render

BASIC = ("spill", "spot", "skin", "transition", "gradient")
ACTIONS = BASIC + colour_field.ACTIONS
SKIN = ("leg", "arm", "face", "neck")
PALE = ("hair", "ribbon", "frill")


def _rgb(lab):
    return from_lab(np.float32(lab).reshape(1, 1, 3))[0, 0]


def _median(values):
    return np.median(values, axis=0)


def _vector(v):
    return np.round(np.float64(v), 3).tolist()


def _ease(x):
    a = np.clip(x, 0, 1)
    return a * a * (3 - 2 * a)


@dataclass
class Glaze:
    part_id: int
    action: str
    box: tuple
    opacity: np.ndarray
    tint: np.ndarray
    info: dict
    address: str

    def mask(self):
        return self.opacity > 0

    def job(self):
        return self.action, self.box, self, self.address


def paint(patch, glaze, local):
    l, t, r, b = local
    mask = np.zeros_like(patch.ink)
    mask[t:b, l:r] = glaze.opacity
    mask *= (patch.parts == glaze.part_id) & patch.allowed & patch.target & (patch.ink < 0.08)
    if np.sum(mask > 0.01) < 5:
        raise Skip("no unclaimed pixels in the same colour field")
    context = flow_brush.axis_in_crop(glaze.info, (glaze.box[0] - l, glaze.box[1] - t))
    fabric = glaze.action == "spill" and glaze.info.get("material") in ("ribbon", "frill")
    # Join only single-pixel gaps in the carrier of a uniform fabric wash.
    # The original opacity and the exclusion of metal and ink are unchanged.
    support = mask > 0
    if fabric:
        closed = cv2.morphologyEx(np.uint8(support), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        if closed.sum() < 1.3 * support.sum():
            support = closed
    choices = []
    fit = flow_brush.fit_mask(support, context, choices=choices) if context is not None or fabric else None
    path = outline(mask > 0) if fit is None else fit[0]
    svg = document(mask.shape, f'<path fill-rule="evenodd" fill="{color(glaze.tint)}" d="{path}"/>')
    image = render(svg)
    opacity = coverage(patch.rgb, image, mask)
    return (
        svg,
        image[..., :3],
        opacity,
        dict(
            glaze.info,
            part_id=glaze.part_id,
            glaze_rgb=color(glaze.tint),
            flow_fitted=fit is not None,
            curve_choices=choices,
        ),
    )


def _add(jobs, part, action, offset, weights, tint, info, grid):
    # Anchor on a real supported pixel, including for crescent-shaped regions.
    l, t, w, h = cv2.boundingRect(np.uint8(weights > 0))
    if w * h < 12:
        return
    crop = np.float32(weights[t : t + h, l : l + w]).copy()
    yy, xx = np.nonzero(crop)
    i = np.argmin((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    x, y = int(l + offset[0]), int(t + offset[1])
    address = grid.locate(x + int(xx[i]), y + int(yy[i]))
    jobs.append(Glaze(int(part), action, (x, y, x + w, y + h), crop, tint, info, address))


def _band(pixels, lo, hi, values):
    if len(pixels) < 32:
        return None
    a, b = np.percentile(pixels[:, 0], [lo, hi])
    use = values[(pixels[:, 0] >= a) & (pixels[:, 0] <= b)]
    return _median(use) if len(use) >= 8 else None


def measure(lab, ids, parts, ink, confident, *, after=None):
    """Use the same source pixels for membership and light bands in both measurements."""
    report = []
    for p in parts:
        name = p["part"]
        if name not in (*SKIN, "hair", "sleeve", "frill", "ribbon", "dress", "top", "skirt"):
            continue
        x, y, r, b = p["box"]
        sl = np.s_[y:b, x:r]
        solid = (ids[sl] == p["id"]) & (ink[sl] < 0.04) & confident[sl]
        valid = cv2.erode(np.uint8(solid), np.ones((5, 5), np.uint8), borderValue=0) > 0
        samples = lab[sl][valid]
        if len(samples) < 64:
            continue
        typ = "skin" if name in SKIN else "hair" if name == "hair" else "fabric"
        actual = samples if after is None else after[sl][valid]
        if typ == "skin":
            pick = (
                (samples[:, 0] > 20) & (samples[:, 1] > -5) & (samples[:, 1] < 34) & (abs(samples[:, 2]) < 36)
            )
            groups = [("skin", pick)]
        else:
            neutral = np.hypot(samples[:, 1], samples[:, 2]) < 15
            groups = [(typ + "_pale", neutral), (typ + "_colour", ~neutral)]
        for material, pick in groups:
            pixels = samples[pick]
            values = actual[pick]
            if len(pixels) < 96:
                continue
            row = {"part_id": p["id"], "part": name, "material": material, "samples": len(pixels)}
            for label, lo, hi in [("shadow", 8, 24), ("mid", 35, 55), ("lit", 55, 80), ("peak", 90, 97)]:
                val = _band(pixels, lo, hi, values)
                if val is not None:
                    row[label] = _vector(val)
            if "lit" in row:
                report.append(row)
    return report


def complexion(jobs, rgb, lab, ids, parts, ink, permitted, confident, grid, measurements):
    """Use the face as a colour witness, preserving its features and existing shade."""
    unit = min(grid.width, grid.height)
    threshold = max(160, int(0.0015 * unit**2))
    panels = [r for r in measurements if r["material"] == "skin" and r["samples"] >= threshold]
    faces = [r for r in panels if r["part"] == "face"]
    if len(faces) != 1 or len(panels) < 3:
        return {"status": "review", "reason": "need a single face and two independent skin regions"}
    face = np.array(faces[0]["lit"])
    reference = _median(np.array([p["lit"] for p in panels] + [face.tolist()]))
    reference = 0.65 * face + 0.35 * reference
    info = {
        "status": "measured",
        "face_part": faces[0]["part_id"],
        "reference_lab": _vector(reference),
        "regions": [],
    }
    if np.linalg.norm(reference[1:]) < 2 or reference[0] < 37:
        info.update(status="review", reason="weak or dark face reference")
        return info
    hue = reference[1:] / np.linalg.norm(reference[1:])
    target = reference.copy()
    target[0] -= 4.0
    target[1:] += hue * 5.0
    pigment = _rgb(target)
    by_id = {p["id"]: p for p in parts}
    for rec in panels:
        p = by_id[rec["part_id"]]
        if p["part"] not in ("leg", "arm"):
            continue
        before = np.array(rec["lit"])
        gap = float((reference[1:] - before[1:]) @ hue)
        exposure = float(before[0] - reference[0])
        stat = {"part_id": p["id"], "light_gap": round(exposure, 3), "chroma_deficit": round(gap, 3)}
        info["regions"].append(stat)
        if exposure < 0.65 or gap < 1.15 or gap > 13 or exposure > 12:
            stat["decision"] = "retain"
            continue
        x, y, r, b = p["box"]
        sl = np.s_[y:b, x:r]
        surface = (ids[sl] == p["id"]) & confident[sl] & permitted[sl] & (ink[sl] < 0.055)
        dist = cv2.distanceTransform(np.pad(np.uint8(surface), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        z = lab[sl]
        delta = reference[1:] - z[..., 1:]
        faded = np.sum(delta * hue, axis=2)
        light = z[..., 0] - reference[0]
        # Limit the adjustment in light fields only. A narrow white glint keeps
        # its contrast and the light terminator fades to zero before shadow.
        intensity = _ease((light + 0.3) / 2.6) * _ease((faded + 0.04) / 2.9)
        radius = max(2, round(0.0045 * unit))
        value = z[..., 0]
        narrow = value - cv2.morphologyEx(
            value, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        )
        intensity *= 1 - _ease((narrow - 0.75) / 2.3)
        intensity *= _ease(dist / max(4, 0.011 * unit))
        diff = np.max(np.abs(rgb[sl] - pigment), axis=2)
        weight = np.minimum(
            intensity * np.clip(0.10 + gap * 0.037, 0.12, 0.32), 10 / (255 * np.maximum(diff, 0.01))
        )
        weight = np.where((weight >= 0.018) & surface, weight, 0)
        if np.count_nonzero(weight) < threshold * 0.15:
            stat["decision"] = "review"
            continue
        stat["decision"] = "tint"
        _add(
            jobs,
            p["id"],
            "skin",
            (x, y),
            weight,
            pigment,
            {
                "material": p["part"],
                "source_lab": _vector(before),
                "reference_lab": _vector(reference),
                "purpose": "reduce excessive loss of chroma on lit skin",
            },
            grid,
        )
    return info


def _mean_near(mask, values, rad):
    kernel = (2 * rad + 1, 2 * rad + 1)
    data = np.float32(mask)
    count = cv2.boxFilter(data, -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
    low = cv2.boxFilter(values * data[..., None], -1, kernel, normalize=False, borderType=cv2.BORDER_CONSTANT)
    low /= np.maximum(count[..., None], 1)
    return low, count


def _patches(grid, seed, power, minimum, join=2):
    """Find connected evidence before feathering. Never join through another material."""
    count, index, stats, _ = cv2.connectedComponentsWithStats(np.uint8(seed))
    if count < 2:
        return
    take = stats[:, 4] >= minimum
    take[0] = False
    solid = take[index]
    if not solid.any():
        return
    halo = cv2.dilate(np.uint8(solid), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * join + 1,) * 2))
    count, ids, stats, _ = cv2.connectedComponentsWithStats(halo)
    for i in np.argsort(-stats[:, 4]):
        if not i:
            continue
        x, y, w, h, _area = map(int, stats[i])
        sl = np.s_[y : y + h, x : x + w]
        hit = solid[sl] & (ids[sl] == i)
        if hit.sum() < minimum:
            continue
        yield x, y, sl, hit, float(np.sum(power[sl][hit]))


def spill(jobs, lab, ids, parts, ink, permitted, grid, locks):
    """Look for an adjacent, different pigment invading a pale substrate."""
    short = min(grid.width, grid.height)
    radius = max(9, round(0.019 * short))
    minimum = max(9, round(0.000006 * short**2))
    pending = []
    number = int(locks.max()) + 1
    lock_tones = np.zeros((number, 3), np.float32)
    # A red streak crossing a pale bundle shares its coarse part label. Use
    # each visible track as a separate source of evidence before recolouring.
    yy, xx = np.nonzero((locks > 0) & (ink < 0.08))
    if len(xx):
        group = locks[yy, xx]
        order = np.argsort(group)
        value = lab[yy[order], xx[order]]
        counts = np.bincount(group, minlength=number)
        for i, (a, b) in enumerate(zip(np.cumsum(counts) - counts, np.cumsum(counts))):
            if b - a >= 32:
                lock_tones[i] = _median(value[a:b])
    for p in parts:
        if p["part"] not in PALE or p["pixels"] < 12 * minimum:
            continue
        x, y, r, b = p["box"]
        left = max(0, x - radius)
        top = max(0, y - radius)
        area = np.s_[top : b + radius, left : r + radius]
        z = lab[area]
        own = ids[area] == p["id"]
        light = z[..., 0]
        chroma = cv2.magnitude(z[..., 1], z[..., 2])
        flat = own & (ink[area] < 0.075)
        hair = p["part"] == "hair"
        if hair:
            tracks = locks[area]
            tone = lock_tones[tracks]
            stable = (tone[..., 0] > 70) & (np.hypot(tone[..., 1], tone[..., 2]) < 20) & (tracks > 0)
            flat &= stable
        donors = flat & (light > 66) & (chroma < (15 if hair else 11.5))
        if np.sum(donors) < max(minimum * 4, own.sum() * 0.12):
            continue
        other = (ids[area] != 0) & ~own & (chroma > 34) & (ink[area] < 0.16)
        if other.sum() < minimum:
            continue
        # Compare the direction of the excess colour against the foreign side.
        # Nearby pink is not sufficient if the off-colour continues as a stripe.
        neutral, n = _mean_near(donors, z, radius)
        foreign, m = _mean_near(other, z, radius)
        if hair:
            # Use a lock's own cool mids when the cloth casts a coloured halo.
            w = np.minimum(0.33, n[stable] / (radius * radius) * 0.28)[:, None]
            neutral[stable] = w * neutral[stable] + (1 - w) * tone[stable]
        axis = foreign[..., 1:] - neutral[..., 1:]
        size = cv2.magnitude(axis[..., 0], axis[..., 1])
        axis /= np.maximum(size[..., None], 1.0)
        offset = z[..., 1:] - neutral[..., 1:]
        excess = np.sum(offset * axis, axis=2)
        magnitude = cv2.magnitude(offset[..., 0], offset[..., 1])
        compatible = (size > 25) & (excess > (0.68 if hair else 0.83) * magnitude)
        # Reject a fully saturated neighbour or an abrupt change of base colour.
        max_ratio = 0.91 if hair else 0.57
        near = (m >= radius**2 * 0.11) & (n >= radius**2 * 0.30)
        if hair:
            near = (m >= radius**2 * 0.11) & (n >= radius**2 * 0.07)
            near |= stable & (tone[..., 2] < -4) & (m >= radius**2 * 0.48)
        valid = near & compatible & flat & permitted[area] & (light >= 61)
        valid &= (excess < size * max_ratio) & (excess > 2.7) & (chroma < (55 if hair else 37))
        ramp = _ease((excess - 2.7) / 6.5) * _ease((mass_ratio(m, radius) - 0.025) / 0.16)
        ramp *= _ease((max_ratio + 0.04 - excess / np.maximum(size, 1)) / 0.21)
        for dx, dy, sl, hit, score in _patches(
            grid, valid & ramp.astype(bool), ramp, minimum, max(2, radius // 6)
        ):
            if score < minimum * 0.55:
                continue
            peak = np.percentile(excess[sl][hit], 85)
            if peak < 5.1:
                continue
            reference = _median(neutral[sl][hit])
            actual = _median(z[sl][hit])
            if abs(reference[0] - actual[0]) > 32:
                continue
            # Retain some bounced colour and the value change on the darker side.
            ref = reference.copy()
            ref[0] = np.clip(reference[0], actual[0] - 2.0, actual[0] + 14.0)
            pigment = _rgb(ref)
            change = np.max(abs(from_lab(z[sl]) - pigment), axis=2)
            weight = np.minimum(0.71 * ramp[sl], 35 / (255 * np.maximum(0.001, change)))
            distance = cv2.distanceTransform(np.pad(np.uint8(hit), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            if distance.max() < max(2, 0.0016 * short) or hit.sum() < minimum * 2:
                continue
            weight *= hit * _ease(distance / max(2.2, short * 0.0019))
            if p["part"] == "hair" and np.ptp(z[sl][hit, 0]) > 35:
                continue
            info = {
                "material": p["part"],
                "source_lab": _vector(actual),
                "reference_lab": _vector(ref),
                "excess_chroma_p85": round(float(peak), 2),
                "purpose": "nearby foreign pigment on pale material",
            }
            pending.append((score, (p["id"], "spill", (left + dx, top + dy), weight, pigment, info, grid)))
    for _, spec in sorted(pending, key=lambda p: -p[0])[:24]:
        _add(jobs, *spec)


def mass_ratio(count, radius):
    return count / float((2 * radius + 1) ** 2)


def _opposite_banks(lab, ids, ink, depth, locks, ys, xs, radius):
    """A spot has agreeing neighbours on both sides in several directions."""
    h, w = ids.shape
    part = ids[ys, xs]
    own = locks[ys, xs]
    tone = lab[ys, xs]
    z = depth[ys, xs]
    votes = np.zeros(len(xs), np.int32)
    total = np.zeros_like(tone)
    for angle in np.arange(8) * (np.pi / 8):
        dx, dy = round(radius * np.cos(angle)), round(radius * np.sin(angle))
        x1, x2 = (xs - dx).clip(0, w - 1), (xs + dx).clip(0, w - 1)
        y1, y2 = (ys - dy).clip(0, h - 1), (ys + dy).clip(0, h - 1)
        ok = (ids[y1, x1] == part) & (ids[y2, x2] == part)
        ok &= (ink[y1, x1] < 0.065) & (ink[y2, x2] < 0.065)
        ok &= (np.abs(depth[y1, x1] - z) < 0.038) & (np.abs(depth[y2, x2] - z) < 0.038)
        ok &= (own == 0) | ((locks[y1, x1] == own) & (locks[y2, x2] == own))
        near = lab[y1, x1]
        far = lab[y2, x2]
        prediction = 0.5 * (near + far)
        discrepancy = np.sum((prediction - tone) ** 2, 1)
        ok &= np.sum((near - far) ** 2, 1) < np.minimum(30, 2.70 + 0.115 * discrepancy)
        ok &= (discrepancy > 6.25) & (discrepancy < 980)
        votes += ok
        total += np.where(ok[:, None], prediction, 0.0)
    estimate = total / np.maximum(votes, 1)[:, None]
    distance = np.linalg.norm(estimate - tone, axis=1)
    return estimate, votes, distance


def spots(jobs, lab, ids, parts, ink, depth, permitted, grid, locks):
    """Use multi-scale, same-material support for small value or chroma islands."""
    short = min(grid.width, grid.height)
    allowed = np.isin(
        ids, [p["id"] for p in parts if p["part"] in (*PALE, "sleeve", "dress", "top", "skirt")]
    )
    # No blanket denoising. Reject high-frequency ink and known light streaks.
    value = lab[..., 0]
    ker = np.ones((3, 3), np.uint8)
    quiet = (cv2.dilate(value, ker) - cv2.erode(value, ker)) < 6.0
    safe = allowed & permitted & quiet & (ink < 0.07)
    valid = (value > 29) & (value < 99.4)
    names = {p["id"]: p["part"] for p in parts}
    seen = np.zeros_like(safe)
    entries = []
    for radius in sorted({max(4, round(short * r)) for r in (0.003, 0.0065, 0.012)}):
        # Keep a small buffer for a continuous transition around the patch.
        avg = cv2.blur(lab, (2 * radius + 1,) * 2)
        dev = np.sum((lab - avg) ** 2, axis=2)
        ys, xs = np.nonzero(safe & valid & (dev > 2.4))
        if not len(xs):
            continue
        guess, votes, diff = _opposite_banks(lab, ids, ink, depth, locks, ys, xs, radius)
        active = (votes >= 4) & (diff > 3.1) & (diff < 28)
        if not active.any():
            continue
        strength = np.zeros_like(value)
        strength[ys[active], xs[active]] = (diff[active] * votes[active]) / 8
        chosen = np.zeros_like(lab)
        chosen[ys[active], xs[active]] = guess[active]
        minimum = max(8, round(0.07 * radius**2))
        for x, y, sl, hit, score in _patches(grid, strength > 0, strength, minimum, max(1, radius // 6)):
            height, width = hit.shape
            if max(width, height) > 3.6 * radius or max(width, height) > 3.1 * min(width, height):
                continue
            targets = chosen[sl][hit]
            actual = lab[sl][hit]
            delta = targets - actual
            median = _median(delta)
            magnitude = float(np.linalg.norm(median))
            if magnitude < 3.4 or np.median(np.linalg.norm(delta - median, axis=1)) > 0.48 * magnitude:
                continue
            part_id = int(np.bincount(ids[sl][hit]).argmax())
            if part_id not in names or (ids[sl][hit] == part_id).mean() < 0.92:
                continue
            name = names[part_id]
            # Long one-dimensional details, metallic points and saturated
            # decoration can satisfy a value-only test. Keep them intact.
            chroma = np.hypot(actual[:, 1], actual[:, 2])
            if np.median(chroma) > 22 and name not in ("sleeve", "hair"):
                continue
            if median[0] < 0 and np.median(actual[:, 0]) > 96:
                continue
            if np.std(targets[:, 0]) > 4.6:
                continue
            y0, x0 = np.where(hit)
            thickness = cv2.distanceTransform(np.pad(np.uint8(hit), 1), cv2.DIST_L2, 5).max()
            occupancy = len(x0) / float((np.ptp(y0) + 1) * (np.ptp(x0) + 1))
            if thickness < max(2.2, radius * 0.21) or occupancy < 0.53:
                continue
            # Trace a ring outside the *whole* candidate. Triangular creases
            # can pass a two-bank test but continue to a seam on the long axis.
            yy, xx = y + y0, x + x0
            cy, cx = np.median(yy), np.median(xx)
            angles = np.linspace(0, np.pi * 2, 24, endpoint=False)
            v = (
                np.rint(cy + np.sin(angles) * max(0.68 * height, 0.9 * radius))
                .astype(int)
                .clip(0, grid.height - 1)
            )
            u = (
                np.rint(cx + np.cos(angles) * max(0.68 * width, 0.9 * radius))
                .astype(int)
                .clip(0, grid.width - 1)
            )
            match = (
                (ids[v, u] == part_id)
                & (ink[v, u] < 0.08)
                & (np.linalg.norm(lab[v, u] - _median(targets), axis=1) < max(3, 0.33 * magnitude))
            )
            if (
                match.mean() < 0.94
                or np.cov(np.stack((yy, xx))).trace() < 1
                or np.linalg.eigvalsh(np.cov(np.stack((yy, xx))))[0] < 0.16 * thickness**2
            ):
                continue
            ring = cv2.dilate(np.uint8(hit), np.ones((5, 5), np.uint8)) > 0
            if np.any(ring & (ink[sl] > 0.14)) or (name == "frill" and median[0] > 0):
                continue
            if seen[sl][hit].mean() > 0.22:
                continue
            seen[sl] |= hit
            pigment = _rgb(_median(targets))
            region = safe[sl] & (ids[sl] == part_id)
            blur = cv2.GaussianBlur(
                np.float32(hit), (0, 0), max(0.78, 0.16 * radius), borderType=cv2.BORDER_CONSTANT
            )
            distance = (lab[sl] - _median(targets)) @ (-median / magnitude)
            opacity = 0.73 * blur * _ease((distance - 0.45) / max(magnitude * 0.66, 1.8))
            opacity *= np.clip(1.45 - distance / (2.1 * magnitude), 0, 1)
            opacity *= region
            opacity = np.minimum(
                opacity, 19 / np.maximum(1, 255 * np.max(abs(from_lab(lab[sl]) - pigment), axis=2))
            )
            opacity[opacity < 0.02] = 0
            if np.count_nonzero(opacity > 0.08) < minimum:
                continue
            record = {
                "material": name,
                "radius": radius,
                "source_lab": _vector(_median(actual)),
                "reference_lab": _vector(_median(targets)),
                "lab_gap": round(magnitude, 3),
                "purpose": "small island with matching opposite banks",
            }
            entries.append((score, (part_id, "spot", (x, y), opacity, pigment, record, grid)))
    for _, spec in sorted(entries, key=lambda t: -t[0])[:20]:
        _add(jobs, *spec)


def _pair(values, x, y, dx, dy):
    h, w = values.shape[:2]
    a = values[(y - dy).clip(0, h - 1), (x - dx).clip(0, w - 1)]
    b = values[(y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)]
    return a, b


def _flow_steps(lab, depth, ink, locks, records, permitted, short):
    """Predict across a SHORT longitudinal break. Reject lateral lock boundaries."""
    from scipy.ndimage import find_objects, gaussian_filter1d

    power = np.zeros(locks.shape, np.float32)
    estimate = np.zeros_like(lab)
    extents = find_objects(locks)
    for row in records:
        if row["part"] != "hair" or row["median_width"] < max(10, 0.005 * short) or len(row["axis"]) < 7:
            continue
        k = row["id"]
        sl = extents[k - 1]
        if sl is None:
            continue
        y, x = np.where((locks[sl] == k) & (ink[sl] < 0.065) & permitted[sl])
        y, x = y + sl[0].start, x + sl[1].start
        axis = np.asarray(row["axis"])
        vertical = np.ptp(axis[:, 1]) >= np.ptp(axis[:, 0])
        idx = int(vertical)
        if np.any(np.diff(axis[:, idx]) <= 0):
            continue
        width = row["median_width"]
        radius = max(4, min(round(short * 0.012), round(width * 0.54)))
        tangent = np.gradient(gaussian_filter1d(axis.astype(float), 1.25, axis=0), axis=0)
        tangent /= np.maximum(1.0, np.linalg.norm(tangent, axis=1))[:, None]
        xy = y if vertical else x
        dx, dy = [np.rint(np.interp(xy, axis[:, idx], v) * radius).astype(int) for v in tangent.T]
        ok = np.ones(y.shape, bool)
        for step in (1.0, 0.5):
            a, b = _pair(locks, x, y, np.rint(dx * step).astype(int), np.rint(dy * step).astype(int))
            ok &= (a == k) & (b == k)
        a, b = _pair(ink, x, y, dx, dy)
        ok &= (a < 0.08) & (b < 0.08)
        a, b = _pair(depth, x, y, dx, dy)
        ok &= abs(a - b) < 0.048
        # Perpendicular probes veto a transition into a tapered side tone or a line.
        nx, ny = -np.rint(dy * 0.38).astype(int), np.rint(dx * 0.38).astype(int)
        a, b = _pair(locks, x, y, nx, ny)
        ok &= (a == k) & (b == k)
        if not ok.any():
            continue
        x, y, dx, dy, nx, ny = [v[ok] for v in (x, y, dx, dy, nx, ny)]
        before, after = _pair(lab, x, y, dx, dy)
        left, right = _pair(lab, x, y, nx, ny)
        along = np.linalg.norm(before - after, axis=1)
        across = np.linalg.norm(left - right, axis=1)
        actual = lab[y, x]
        goal = 0.5 * (before + after)
        gap = np.linalg.norm(goal - actual, axis=1)
        # Correction follows the existing ramp between both ends. A different
        # colour (e.g. a highlight cutting across it) must not be flattened.
        line = after - before
        t = np.sum((actual - before) * line, 1) / np.maximum(1, along**2)
        residual = np.linalg.norm(actual - (before + t[:, None] * line), axis=1)
        ok = (along > 5) & (along < 24) & (across < 0.42 * along) & (residual < 2.35)
        ok &= (t > -0.14) & (t < 1.14) & (gap > 1.6)
        weight = _ease((gap - 1.6) / 3.6) * _ease((0.46 - across / np.maximum(along, 1)) / 0.34)
        weight *= _ease((2.40 - residual) / 0.94) * _ease((24 - along) / 6)
        power[y[ok], x[ok]] = weight[ok]
        estimate[y[ok], x[ok]] = goal[ok]
    return estimate, power


def transitions(jobs, lab, ids, ink, depth, permitted, grid, locks, records):
    short = min(grid.width, grid.height)
    estimate, power = _flow_steps(lab, depth, ink, locks, records, permitted, short)
    minimum = max(10, round(short**2 * 0.000017))
    candidates = []
    for x, y, sl, hit, score in _patches(grid, power > 0.075, power, minimum, 2):
        if score < minimum * 0.73:
            continue
        key = int(np.bincount(locks[sl][hit]).argmax())
        hit &= locks[sl] == key
        if hit.sum() < minimum:
            continue
        thickness = cv2.distanceTransform(np.pad(np.uint8(hit), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if thickness.max() < max(2, short * 0.0014):
            continue
        target = estimate[sl][hit]
        if np.median(np.linalg.norm(target - _median(target), axis=1)) > 3.8:
            continue
        pigment = _median(target)
        weights = 0.52 * power[sl] * _ease(thickness / max(3.0, 0.003 * short))
        # Fade when a common glaze would pull a pixel away from its own prediction.
        desired = estimate[sl] - lab[sl]
        delta = pigment - lab[sl]
        dot = np.sum(delta * desired, axis=2)
        weights *= np.clip(dot / np.maximum(np.sum(delta**2, axis=2), 0.01), 0, 1)
        weights[weights < 0.015] = 0
        if np.sum(weights > 0.05) < minimum * 0.4:
            continue
        info = {
            "material": "hair",
            "lock": key,
            "reference_lab": _vector(pigment),
            "source_lab": _vector(_median(lab[sl][hit])),
            "purpose": "short crosswise colour step on a continuous lock",
        }
        candidates.append(
            (score, (int(ids[sl][hit][0]), "transition", (x, y), weights, _rgb(pigment), info, grid))
        )
    for _, args in sorted(candidates, key=lambda t: -t[0])[:16]:
        _add(jobs, *args)


def pale_breaks(jobs, lab, ids, parts, ink, permitted, grid):
    """Find compact bleached interruptions bracketed by the same cool contour."""
    span = min(grid.width, grid.height)
    light = lab[..., 0]
    hair = np.isin(ids, [i["id"] for i in parts if i["part"] == "hair"])
    width = max(3, round(span * 0.003))
    shadow = hair & (light < 68)
    near = cv2.dilate(np.uint8(shadow), np.ones((1, 2 * width + 1), np.uint8)) > 0
    # A thin outer glint is easily mistaken for a white scuff.
    near &= cv2.distanceTransform(np.uint8(ids != 0), cv2.DIST_L2, 5) > 1.5 * width
    valid = hair & permitted & (ink < 0.06) & (light > 92) & (lab[..., 1] < 8.0)
    y, x = np.where(valid & near)
    if not len(x):
        return
    votes = np.zeros_like(light)
    predictions = np.zeros_like(lab)
    for r in np.unique(np.rint(span * np.array([0.004, 0.0065, 0.009, 0.0145])).astype(int)):
        for dx in np.unique(np.rint(r * np.linspace(-0.32, 0.32, 5)).astype(int)):
            a, b = _pair(lab, x, y, dx, r)
            u, v = _pair(ids, x, y, dx, r)
            first, second = _pair(ink, x, y, dx, r)
            drop = light[y, x] - np.maximum(a[:, 0], b[:, 0])
            support = (
                (u == ids[y, x])
                & (v == u)
                & (drop > 6)
                & (abs(a[:, 0] - b[:, 0]) < 31)
                & (np.minimum(a[:, 0], b[:, 0]) >= 43)
            )
            support &= (first < 0.2) & (second < 0.2) & (np.linalg.norm(a[:, 1:] - b[:, 1:], axis=1) < 24)
            support &= (np.abs(a[:, 1] - lab[y, x, 1]) < 22) & (np.abs(b[:, 1] - lab[y, x, 1]) < 22)
            support &= (a[:, 2] < 1.5) & (b[:, 2] < 1.5) & (a[:, 1] > 1.0) & (b[:, 1] > 1.0)
            i = y[support], x[support]
            votes[i] += 1
            predictions[i] += 0.5 * (a[support] + b[support])
    predictions /= np.maximum(1, votes[..., None])
    for x, y, sl, hit, score in _patches(
        grid, votes >= 2, votes, max(8, round(span * span * 0.000004)), max(1, width // 2)
    ):
        src = _median(lab[sl][hit])
        dst = _median(predictions[sl][hit])
        if src[0] < 97 or np.linalg.norm(src[1:]) > 2.25 or src[0] - dst[0] < 17:
            continue
        if np.mean(votes[sl][hit]) < 3 or hit.mean() < 0.145:
            continue
        major, minor = sorted(np.linalg.eigvalsh(np.cov(np.where(hit))), reverse=True)
        if minor < 0.09 * major or max(hit.shape) > 0.023 * span:
            continue
        part = int(np.bincount(ids[sl][hit]).argmax())
        values = cv2.GaussianBlur(
            np.float32(votes[sl] * hit), (0, 0), max(0.87, width * 0.32), borderType=cv2.BORDER_CONSTANT
        )
        weight = np.clip(values * 0.225, 0, 0.59) * _ease((light[sl] - 89) / 8.0)
        weight *= (ids[sl] == part) & valid[sl]
        weight[weight < 0.02] = 0
        _add(
            jobs,
            part,
            "spot",
            (x, y),
            weight,
            _rgb(dst),
            {
                "material": "hair",
                "source_lab": _vector(src),
                "reference_lab": _vector(dst),
                "purpose": "short washed-out patch between two matching paint banks",
            },
            grid,
        )


def edge_colour(jobs, ids, permitted, grid, locks, fringe):
    """Taper a coherent fringe along the contour, including where two locks meet."""
    if fringe is None or not fringe.any():
        return
    active = fringe & permitted & (locks > 0)
    short = min(ids.shape)
    components, cc, stats, _ = cv2.connectedComponentsWithStats(
        np.uint8(cv2.dilate(np.uint8(active), np.ones((5, 5), np.uint8)))
    )
    for i in range(1, components):
        x, y, w, h, _ = map(int, stats[i])
        sl = np.s_[y : y + h, x : x + w]
        use = active[sl] & (cc[sl] == i)
        if np.sum(use) < max(16, short**2 * 0.000009):
            continue
        yy, xx = np.where(use)
        axis = np.linalg.eigh(np.cov(np.stack((xx, yy))))[1][:, -1]
        t = xx * axis[0] + yy * axis[1]
        limit = max(2.0, min(0.011 * short, 0.29 * np.ptp(t)))
        taper = _ease(np.minimum(t - t.min(), t.max() - t) / limit)
        thickness = cv2.GaussianBlur(np.float32(use), (0, 0), max(0.65, short * 0.00055))
        strength = np.zeros_like(thickness)
        strength[yy, xx] = taper * 0.62 * (0.33 + 0.67 * thickness[yy, xx])
        strength[strength < 0.025] = 0
        for k in np.unique(ids[sl][use]):
            if k and np.sum((ids[sl] == k) & use) > 10:
                _add(
                    jobs,
                    k,
                    "spill",
                    (x, y),
                    strength * (ids[sl] == k),
                    np.zeros(3),
                    {"material": "hair", "fringe": True, "purpose": "constrained garment edge spill"},
                    grid,
                )


def restrict_hair(jobs, locks, tracks, lab, ids, depth, permitted, ink, grid):
    """Split by lock BEFORE mixing glaze colours. Unresolved strands are advisory only."""
    import strand_colour

    keyed = {r["id"]: r for r in tracks}
    clean = permitted & (ink < 0.08)
    for glaze in jobs:
        if glaze.info["material"] == "hair":
            x, y, r, b = glaze.box
            clean[y:b, x:r] &= ~glaze.mask()
    output = []
    deferred = []
    for glaze in jobs:
        if glaze.info["material"] != "hair":
            output.append(glaze)
            continue
        x, y, r, b = glaze.box
        region = locks[y:b, x:r]
        active = glaze.mask()
        total = 0
        for k in np.unique(region[active]):
            key = int(k)
            row = keyed.get(key)
            if not row or row["part_id"] != glaze.part_id or row["part"] != "hair":
                continue
            yy, xx = np.where(active & (region == key))
            if len(xx) < 9:
                continue
            xy = np.column_stack((xx + x, yy + y))
            evidence = strand_colour.sample(
                row,
                xy,
                locks,
                clean,
                lab,
                depth,
                min(ids.shape),
                "contact" if glaze.info.get("contact") else glaze.action,
            )
            if evidence is None:
                continue
            ref, meta = evidence
            value = _median(lab[yy + y, xx + x])
            if glaze.action == "transition":
                # Local two-bank prediction already follows the actual curvature
                # of this lock. Never use distant tint to override that interpolation.
                if len(meta["donors"]) != 2:
                    continue
                ref = np.float32(glaze.info["reference_lab"])
            elif glaze.action == "spill":
                if np.linalg.norm(ref[1:]) > np.linalg.norm(value[1:]) - 1.0:
                    continue
                if not glaze.info.get("fringe"):
                    ref[0] = np.clip(ref[0], value[0] - 3.0, value[0] + 14.0)
                elif len(meta["donors"]) < 2:
                    ref[0] = np.clip(ref[0], value[0] - 2.0, value[0] + 18.0)
            weight = glaze.opacity.copy()
            weight[region != key] = 0
            if glaze.action == "spot":
                # Feather a partial repair at a visible lock endpoint.
                weight *= _ease(
                    cv2.distanceTransform(np.pad(np.uint8(region == key), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    / max(2.0, min(ids.shape) * 0.002)
                )
            pigment = _rgb(ref)
            diff = np.max(np.abs(from_lab(lab[y:b, x:r]) - pigment), axis=2)
            cap = 39 if glaze.action == "spill" else 28 if glaze.action == "spot" else 9
            if glaze.info.get("fringe"):
                cap = 70 if len(meta["donors"]) == 2 else 42
            weight = np.minimum(weight, cap / np.maximum(1, diff * 255))
            info = dict(glaze.info, source_lab=_vector(value), reference_lab=_vector(ref), **meta)
            _add(output, glaze.part_id, glaze.action, (x, y), weight, pigment, info, grid)
            total += len(xx)
        if not total:
            deferred.append(
                {
                    "box": glaze.box,
                    "grid": glaze.address,
                    "action": glaze.action,
                    "reason": "insufficient evidence within a single visible lock",
                }
            )
    return output, deferred


def plan(
    rgb,
    ids,
    parts,
    depth,
    ink,
    grid,
    locks,
    tracks,
    blocked,
    hard,
    opaque,
    votes,
    fringe,
    surface,
    hair_override,
    *,
    receivers,
    stains,
    pose,
    safe,
    alpha,
    roles,
    colour_only,
    pale_insets=False,
    family=None,
    evidence=None,
    lab=None,
):
    """Separate permission to retouch pigment from permission to paint a new shadow."""
    lab = to_lab(rgb) if lab is None else lab
    # A plausible highlight must not become a base-colour donor. The
    # independent source-plane study is frozen before any local planning.
    reserved_strokes = np.zeros_like(opaque) if evidence is None else evidence.strokes != 0
    confident = (votes >= 2) & opaque
    skin_solid = confident & ~blocked
    # The monocular depth map can spread a discontinuity beyond an occluding
    # cuff. For known hair or pale fabric, require native evidence in its place.
    pale = np.isin(ids, [p["id"] for p in parts if p["part"] in PALE])
    cloth = pale & (locks == 0)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = np.ones((3, 3), np.uint8)
    quiet = cv2.dilate(gray, kernel) - cv2.erode(gray, kernel) < 0.15
    interlaced = np.isin(locks, [r["id"] for r in tracks if r.get("interlaced")])
    release = pale & confident & ~hard & ~interlaced & (ink < 0.08) & (~cloth | quiet)
    relations, dividers = surface
    allowed = (~blocked | release) & ~hard & opaque & ~dividers
    names = {p["id"]: p["part"] for p in parts}
    ramps = hair_gradient.find(
        ids,
        names,
        locks,
        relations,
        lab,
        ink,
        depth,
        opaque,
        ((~hard) | hair_override) & confident & ~interlaced & ~dividers & (roles != hair_material.GROUP),
        grid,
    )
    fields = []
    safe = safe & (roles != hair_material.GROUP) & ~reserved_strokes
    hair_islands.apply_receivers(fields, receivers, ids, names, rgb, grid, safe & opaque)
    hair_islands.forks(fields, rgb, lab, ids, names, alpha, safe & (alpha >= 150), grid)
    hair_islands.dye_lines(fields, rgb, ids, names, alpha, safe & opaque, grid, roles, family=family)
    hair_islands.tips(
        fields, rgb, lab, ids, names, locks, tracks, dividers, opaque, safe, grid, roles, family=family
    )
    unused = safe & opaque
    hair_islands.fork_colour(
        fields, rgb, lab, ids, names, locks, tracks, relations, dividers, ink, opaque, unused, roles, grid
    )
    for r in ramps + fields:
        x, y, end, b = r.box
        unused[y:b, x:end] &= ~r.mask()
    # A bounded stain with a well-supported local plane has a stronger
    # colour estimate than a broad warm-spill glaze. Give it one owner.
    screening = []
    isolated = foreign_pigment.assign(
        stains, ids, names, unused, roles, report=screening, separators=dividers | interlaced, alpha=alpha
    )
    for item in isolated:
        x, y, end, b = item.box
        unused[y:b, x:end] &= ~item.mask()
    fields.extend(isolated)
    shoulders = [
        j["xy"][1]
        for k, j in pose["joints"].items()
        if k.endswith("_shoulder") and j.get("status") == "projected"
    ]
    if shoulders:
        hair_junction.detect(fields, rgb, lab, ids, names, ink, alpha, unused, grid, min(shoulders))
    hair_islands.pale(
        fields,
        rgb,
        lab,
        ids,
        parts,
        names,
        locks,
        tracks,
        relations,
        dividers,
        ink,
        opaque,
        unused,
        pose,
        grid,
    )
    for field in fields:
        x, y, end, b = field.box
        unused[y:b, x:end] &= ~field.mask()
    hair_flow.plan(fields, rgb, lab, ids, names, opaque, ink, unused, grid, pose, locks, tracks, pale_insets)
    skin_pigment.detect(fields, rgb, lab, ids, parts, ink, ~blocked & unused, pose, grid)
    reserved = np.zeros_like(allowed)
    for ramp in ramps + fields:
        x, y, r, b = ramp.box
        reserved[y:b, x:r] |= ramp.mask()
    jobs = []
    stats = measure(lab, ids, parts, ink, confident)
    if not colour_only:
        skin = complexion(jobs, rgb, lab, ids, parts, ink, skin_solid, confident, grid, stats)
    else:
        skin = {"status": "measured", "tint": False, "scope": "local contaminants only"}
    allowed &= ~reserved & (roles != hair_material.GROUP)
    edge_colour(jobs, ids, allowed, grid, locks, fringe)
    pale_breaks(jobs, lab, ids, parts, ink, allowed, grid)
    contact_marks(jobs, lab, ids, parts, ink, allowed, grid, locks, tracks)
    spill(jobs, lab, ids, parts, ink, allowed, grid, locks)
    if not colour_only:
        transitions(jobs, lab, ids, ink, depth, allowed, grid, locks, tracks)
    spots(
        jobs, lab, ids, parts, ink, depth, ~blocked & ~reserved & (roles != hair_material.GROUP), grid, locks
    )
    selected, deferred = restrict_hair(
        jobs, locks, tracks, lab, ids, depth, allowed & ~reserved_strokes, ink, grid
    )
    data = {
        "gradients": [{"part_id": r.part_id, "box": r.box, "grid": r.address, **r.data} for r in ramps],
        "palette_before": stats,
        "preflight": screening,
        "skin": skin,
        "deferred": deferred,
        "proposals": [
            {
                "part_id": g.part_id,
                "box": g.box,
                "grid": g.address,
                "action": g.action,
                "pigment": color(g.tint),
                **g.info,
            }
            for g in selected
        ],
    }
    data["targeted"] = [
        {"action": g.action, "part_id": g.part_id, "box": g.box, "grid": g.address, **g.info} for g in fields
    ]
    jobs = [g.job() for g in ramps + fields + selected]
    flow_brush.trace(jobs, lab, ids, locks, tracks)
    return jobs, allowed | reserved, data


def finish(directory, report, ids, parts, src, result, ink, confident, records):
    """Export per-material comparison on identical, source-derived samples."""
    from PIL import Image

    report["palette_after"] = measure(
        to_lab(src), ids, parts, ink, confident, after=to_lab(result[..., :3].astype(np.float32) / 255.0)
    )
    mask = np.zeros(ids.shape, np.uint8)
    for rec in records:
        if rec["action"] not in ACTIONS or rec["status"] != "applied":
            continue
        l, t, r, b = rec["crop"]
        region = mask[t:b, l:r]
        with Image.open(directory / rec["folder"] / "opacity.png") as file:
            hit = np.asarray(file) > 0
        if region[hit].any() or np.any(ids[t:b, l:r][hit] != rec["part_id"]):
            raise ValueError("Colour layer crossed its own target")
        region[hit] = ACTIONS.index(rec["action"]) + 1
    Image.fromarray(mask).save(directory / "colour_id.png")
    return {label: int(np.sum(mask == i)) for i, label in enumerate(ACTIONS, 1)}


def contact_marks(jobs, lab, ids, parts, ink, permitted, grid, locks, tracks):
    """Taper a compact dark stamp under cloth. Preserve the near contact and long shadows."""
    from scipy.ndimage import find_objects

    cloth = np.isin(ids, [p["id"] for p in parts if p["part"] == "sleeve"])
    if not cloth.any() or not tracks:
        return
    short = min(ids.shape)
    scale = max(0.5, short / 2000)
    distance = cv2.distanceTransform(np.uint8(~cloth), cv2.DIST_L2, 5)
    reference = np.zeros((int(locks.max()) + 1, 3), np.float32)
    for item, sl in zip(tracks, find_objects(locks)):
        if (
            sl is None
            or item["part"] != "hair"
            or item["median_width"] < 12 * scale
            or item.get("interlaced")
        ):
            continue
        z = distance[sl]
        own = (locks[sl] == item["id"]) & permitted[sl] & (ink[sl] < 0.055)
        sample = own & (z >= 24 * scale) & (z <= 100 * scale)
        if np.sum(sample) < 100 * scale**2 or not np.any(own & (z < 20 * scale)):
            continue
        mid = _median(lab[sl][sample])
        if mid[0] > 75 and np.linalg.norm(mid[1:]) < 15:
            reference[item["id"]] = mid
    residual = reference[locks, 0] - lab[..., 0]
    compatible = (np.hypot(lab[..., 1], lab[..., 2]) < 16) & permitted & (ink < 0.05)
    pick = (distance > 3.6 * scale) & (distance < 31 * scale) & (residual > 3) & (residual < 16) & compatible
    for x, y, sl, hit, score in _patches(
        grid, pick, residual, max(10, round(25 * scale**2)), max(1, round(2 * scale))
    ):
        if max(hit.shape) > 36 * scale or score < 125 * scale**2 or hit.mean() < 0.22:
            continue
        k = int(np.bincount(locks[sl][hit]).argmax())
        hit &= locks[sl] == k
        if not hit.any() or np.median(residual[sl][hit]) < 4.45:
            continue
        strength = _ease((distance[sl] / scale - 4) / 10) * _ease((32 - distance[sl] / scale) / 12)
        weight = cv2.GaussianBlur(
            np.float32(hit), (0, 0), max(1.0, 2 * scale), borderType=cv2.BORDER_CONSTANT
        )
        weight *= 0.61 * strength * _ease((residual[sl] - 2.0) / 4.5)
        weight *= (locks[sl] == k) & compatible[sl]
        weight[weight < 0.035] = 0
        if np.sum(weight > 0.07) < 12 * scale**2:
            continue
        src = _median(lab[sl][hit])
        dest = reference[k]
        info = {
            "material": "hair",
            "lock": k,
            "source_lab": _vector(src),
            "reference_lab": _vector(dest),
            "purpose": "compact residual behind an overlapping sleeve",
            "contact": True,
        }
        _add(jobs, int(ids[sl][hit][0]), "spot", (x, y), weight, _rgb(dest), info, grid)
