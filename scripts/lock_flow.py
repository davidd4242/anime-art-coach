"""Follow hair ribbons across rows. A gap, fork or colour break can end a track."""

from __future__ import annotations

import cv2
import numpy as np
from colorfix import to_lab
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from studio_grid import badge


def separators(lab, mask, unit):
    """Use persistent lightness and colour transitions as well as ink troughs."""
    small = cv2.GaussianBlur(lab, (0, 0), max(0.55, 0.52 * unit))
    at = max(2, round(1.3 * unit))
    left, right = np.roll(small, at, axis=1), np.roll(small, -at, axis=1)
    shift = left - right
    gap = np.sqrt(shift[..., 0] ** 2 + 0.55 * (shift[..., 1] ** 2 + shift[..., 2] ** 2))
    dark = np.maximum(0, np.minimum(left[..., 0], right[..., 0]) - small[..., 0])
    score = (gap + 2.5 * dark) * mask
    score[:, :at] = 0
    score[:, -at:] = 0
    score = cv2.GaussianBlur(
        np.minimum(score, 30), (0, 0), max(0.55, unit * 0.4), sigmaY=max(1.0, unit * 1.2)
    )
    span = 2 * max(3, round(2.5 * unit)) + 1
    return (score >= 6.0) & (score == maximum_filter1d(score, span, axis=1)) & mask


def _spans(row, breaks, minimum):
    transitions = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), 1))).reshape(-1, 2)
    for a, b in transitions:
        if b - a < minimum:
            continue
        first = int(a)
        for x in np.flatnonzero(breaks[a:b]) + a:
            if min(x - first, b - x) >= minimum:
                yield first, int(x)
                first = int(x)
        yield first, int(b)


def _tracks(lab, mask, unit):
    cuts = separators(lab, mask, unit)
    active = []
    output = []
    minimum = max(3, round(unit * 2.2))
    for y, row in enumerate(mask):
        segments = []
        for l, r in _spans(row, cuts[y], minimum):
            color = np.median(lab[y, l : r : max(1, (r - l) // 12)], axis=0)
            segments.append((l, r, color))
        pairs = []
        for i, (l, r, c) in enumerate(segments):
            for k, (a, b, z, index) in enumerate(active):
                overlap = min(r, b) - max(l, a)
                if overlap <= 0:
                    continue
                fraction = overlap / max(r - l, b - a)
                diff = float(np.linalg.norm(c - z))
                # Short local lines or glints must not pull a neighbouring
                # bundle across a part boundary or into a contrasting stripe.
                if fraction >= 0.40 and diff < 24:
                    pairs.append((fraction - 0.009 * diff, i, k))
        used = set()
        joined = {}
        for _, i, k in sorted(pairs, reverse=True):
            if i not in joined and k not in used:
                used.add(k)
                joined[i] = active[k][3]
        active = []
        for i, (l, r, c) in enumerate(segments):
            if i not in joined:
                joined[i] = len(output)
                output.append([])
            output[joined[i]].append((l, r, y))
            active.append((l, r, c, joined[i]))
    return output


def trace_locks(rgb, ids, names, grid, *, profiles=False, boundary_rgb=None):
    """Track within a semantic part. Never join across a gap in coverage."""
    unit = max(1.0, min(grid.width, grid.height) / 590.0)
    height = max(15, round(13 * unit))
    locks = np.zeros(ids.shape, np.uint16)
    records = []
    for part in sorted(names):
        if names[part] not in ("hair", "bangs", "braid", "possible_hair"):
            continue
        x, y, w, h = cv2.boundingRect(np.uint8(ids == part))
        if max(w, h) < height:
            continue
        sl = np.s_[y : y + h, x : x + w]
        region = ids[sl] == part
        # A compact stain may create two false colour boundaries. Locate
        # separators on the reference, but always sample axis_rgb from rgb.
        lab = to_lab((rgb if boundary_rgb is None else boundary_rgb)[sl])
        transposed = w > 1.75 * h
        if transposed:
            lab, region = lab.transpose(1, 0, 2), region.T
        local = locks[sl].T if transposed else locks[sl]
        for track in _tracks(lab, region, unit):
            if len(track) < height:
                continue
            data = np.asarray(track)
            widths = data[:, 1] - data[:, 0]
            median = float(np.median(widths))
            if len(track) < 0.85 * median:
                continue
            number = len(records) + 1
            if number > 65535:
                raise ValueError("Too many lock segments for a 16-bit map")
            for l, r, row in track:
                local[row, l:r] = number
            center = gaussian_filter1d(data[:, :2].mean(1), max(0.8, unit * 1.3))
            horizontal = np.clip(np.rint(center), data[:, 0], data[:, 1] - 1).astype(int)
            axis = np.column_stack((horizontal, data[:, 2]))
            if transposed:
                axis = axis[:, ::-1]
            axis = axis + [x, y]
            idx = np.linspace(0, len(axis) - 1, max(3, 1 + round(len(axis) / (3.5 * unit)))).astype(int)
            ax, ay = map(int, axis[len(axis) // 2])
            values = rgb[axis[:, 1], axis[:, 0]]
            records.append(
                {
                    "id": number,
                    "part_id": int(part),
                    "part": names[part],
                    "pixels": int(widths.sum()),
                    "median_width": round(median, 1),
                    "axis": axis[idx].tolist(),
                    "grid": grid.locate(ax, ay),
                    "axis_rgb": np.rint(255 * np.median(values, axis=0)).astype(int).tolist(),
                }
            )
            if profiles:
                record = records[-1]
                record["width_profile"] = widths[idx].astype(int).tolist()
                record["scan_axis"] = "x" if transposed else "y"
                record["arc_length"] = round(
                    float(np.linalg.norm(np.diff(axis[idx], axis=0), axis=1).sum()), 1
                )
    return locks, records


def preview(plate, labels, records):
    width, height = plate.size
    rgb = np.array(plate)
    colors = np.uint8(
        [[22, 147, 153], [208, 123, 50], [126, 88, 180], [73, 117, 207], [200, 67, 103], [88, 148, 69]]
    )
    used = labels > 0
    rgb[used] = np.rint(0.67 * rgb[used] + 0.33 * colors[labels[used] % len(colors)])
    out = Image.fromarray(rgb)
    d = ImageDraw.Draw(out, "RGBA")
    pen = max(1, round(min(width, height) / 950))
    font = ImageFont.load_default(size=max(10, min(19, round(min(width, height) / 88))))
    marked = []
    for rec in sorted(records, key=lambda r: -r["pixels"]):
        color = tuple(int(v) for v in colors[rec["id"] % len(colors)])
        if rec["part"] == "possible_hair":
            color = (97, 83, 110)
        path = [tuple(p) for p in rec["axis"]]
        d.line(path, fill="white", width=pen + 2)
        d.line(path, fill=color, width=pen)
        x, y = path[len(path) // 2]
        if (
            len(marked) < 30
            and rec["pixels"] >= width * height * 0.0007
            and all(abs(x - i) > 65 or abs(y - j) > 42 for i, j in marked)
        ):
            badge(d, x, y, ("?" if rec["part"] == "possible_hair" else "H") + str(rec["id"]), font)
            marked.append((x, y))
    return out


def side_features(coverage, joints, ids, names, z):
    """Advisory only. Identify distant hanging silhouettes, never license new paint."""
    h, w = coverage.shape
    mask = np.zeros((h, w), np.uint8)
    if (
        not joints
        or not all(
            n in joints
            for n in (
                "left_shoulder",
                "right_shoulder",
                "left_hip",
                "right_hip",
                "left_knee",
                "right_knee",
                "left_ankle",
                "right_ankle",
            )
        )
        or coverage.mean() > 0.86
    ):
        return mask
    a = [
        joints[t]["xy"]
        for t in ("left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_knee", "right_knee")
    ]
    if any(joints[t]["status"] == "uncertain" for t in ("left_hip", "right_hip", "left_knee", "right_knee")):
        return mask
    center = np.mean(a[:2], 0)
    hip = np.mean(a[2:4], 0)
    knee = np.mean(a[4:], 0)
    span = np.linalg.norm(np.subtract(a[0], a[1]))
    if not (0.10 * h < span < 0.44 * h and center[1] + 0.65 * span < hip[1] < knee[1]):
        return mask
    ref = (
        coverage
        & (np.abs(np.arange(w)[None, :] - center[0]) < 0.28 * span)
        & (np.arange(h)[:, None] > center[1])
        & (np.arange(h)[:, None] < hip[1])
    )
    if ref.sum() < 0.01 * span * span:
        return mask
    plane = np.median(z[ref])
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    midx = np.interp(y, [center[1], hip[1]], [center[0], hip[0]]).astype(np.float32)
    outside = abs(x - midx)
    cutoff = np.interp(
        y,
        [center[1] - 0.55 * span, center[1], hip[1] - 0.65 * span, hip[1], knee[1]],
        [0.39, 0.39, 0.56, 0.62, 0.52],
    )
    clear = coverage & (outside > cutoff * span) & (y > center[1] - 0.55 * span) & (y < knee[1] + 1.38 * span)
    limbs = np.zeros_like(mask)
    for side in ("left", "right"):
        points = np.array([joints[side + "_" + k]["xy"] for k in ("hip", "knee", "ankle")])
        cv2.polylines(limbs, [np.int32(points)], False, 1, round(span * 0.55))
    avoid = np.isin(
        ids,
        [
            i
            for i, v in names.items()
            if v
            in (
                "hat",
                "eyewear",
                "leg",
                "arm",
                "sleeve",
                "hair",
                "braid",
                "face",
                "eye",
                "boot",
                "ornament",
                "garment",
                "shoe",
                "pants",
            )
        ],
    )
    distant = (z < plane - 0.055) | ((y > hip[1] + 0.36 * span) & (outside > 0.82 * span))
    zone = clear & (~avoid) & (limbs == 0) & distant
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(zone))
    for i in range(1, count):
        l, t, dx, dy, area = map(int, stats[i])
        if dy < 1.5 * span or area < 0.009 * span * span or area / dy > 0.49 * span or dy < 0.98 * dx:
            continue
        sl = np.s_[t : t + dy, l : l + dx]
        mask[sl][labels[sl] == i] = 1
    return mask


def advisory_parts(coverage, pose, ids, names, z, reviewed):
    """Extra long-hair candidates can veto cloth analysis but cannot authorize hair colour."""
    extra = side_features(coverage, pose["joints"], ids, names, z).astype(bool) & ~reviewed
    if not extra.any():
        return ids, names, extra
    active = ids.copy()
    types = dict(names)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(extra))
    offset = int(ids.max())
    keep = np.zeros_like(extra)
    for j in range(1, count):
        if stats[j, 4] < max(100, ids.size * 0.0015) or offset >= 65535:
            continue
        offset += 1
        mask = labels == j
        active[mask] = offset
        types[offset] = "possible_hair"
        keep |= mask
    return active, types, keep


def complete_sections(locks, records, ids, ink, depth):
    """Repair single-row tracking dropouts only between agreeing visible sections."""
    recovered = 0
    horizontal = np.zeros(int(locks.max()) + 1, bool)
    for row in records:
        horizontal[row["id"]] = row.get("scan_axis", "y") == "x"
    for order in (0, 1):
        view = locks if order == 0 else locks.T
        parts = ids if order == 0 else ids.T
        pen = ink if order == 0 else ink.T
        z = depth if order == 0 else depth.T
        above, mid, below = view[:-2], view[1:-1], view[2:]
        same = (mid == 0) & (above == below) & (above > 0) & (pen[1:-1] < 0.07)
        same &= (parts[:-2] == parts[1:-1]) & (parts[1:-1] == parts[2:]) & (parts[1:-1] != 0)
        same &= (horizontal[above] == bool(order)) & (abs(z[:-2] - z[2:]) < 0.18)
        mid[same] = above[same]
        recovered += int(same.sum())
    counts = np.bincount(locks.ravel(), minlength=len(records) + 1)
    for row in records:
        row["pixels"] = int(counts[row["id"]])
    return recovered


def crossing_guard(rgb, locks, records):
    """Detect repeated oblique crossings on a lock, including plaits and dense overlaps."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    scale = max(0.65, min(locks.shape) / 2000)
    blurred = cv2.GaussianBlur(gray, (0, 0), scale)
    grad = np.stack([cv2.Sobel(blurred, cv2.CV_32F, *order, scale=255 / 8) for order in ((1, 0), (0, 1))], 2)
    skip = []
    for row in records:
        axis = np.float64(row["axis"])
        if len(axis) < 6 or row["part"] != "hair":
            continue
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(axis, axis=0), axis=1))]
        along = np.arange(0.0, arc[-1], max(1.0, scale))
        if len(along) < 16:
            continue
        centers = np.stack([np.interp(along, arc, s) for s in axis.T], axis=1)
        tangent = np.gradient(centers, axis=0)
        tangent /= np.maximum(0.01, np.linalg.norm(tangent, axis=1, keepdims=True))
        normal = tangent[:, ::-1] * np.array([1.0, -1.0])
        section = (
            centers[:, None, :]
            + normal[:, None, :] * np.linspace(-0.44, 0.44, 13)[None, :, None] * row["median_width"]
        )
        x, y = np.rint(section).astype(int).transpose(2, 0, 1)
        x, y = x.clip(0, gray.shape[1] - 1), y.clip(0, gray.shape[0] - 1)
        v = grad[y, x]
        t = np.sum(v * tangent[:, None, :], axis=2)
        n = np.sum(v * normal[:, None, :], axis=2)
        skew = (abs(t) > max(1.55, 2.1 / scale)) & (abs(t) > 0.46 * abs(n)) & (locks[y, x] == row["id"])
        turns = np.flatnonzero(skew.sum(1) >= 3)
        events = int(np.sum(np.diff(turns) > 3))
        signs = np.sum(skew & (t * n < 0))
        dual = min(signs, skew.sum() - signs) / max(skew.sum(), 1)
        ratio = float(skew.mean())
        # Densely interwoven strands may not leave any entirely empty
        # section. Also count alternating gradient peaks along the centre.
        if ratio > 0.23 and dual > 0.16:
            from scipy.signal import find_peaks

            peaks, _ = find_peaks(np.mean(abs(t) * skew, axis=1), distance=4, prominence=1.25)
            events = max(events, len(peaks))
        crowded = bool(ratio > 0.066 and dual > 0.12 and events >= 4)
        row.update(crossing_rate=round(ratio, 4), crossing_count=events, interlaced=crowded)
        if crowded:
            skip.append(row["id"])
    return np.isin(locks, skip)
