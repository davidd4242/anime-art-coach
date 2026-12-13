"""Full native RGB/alpha positions and material-relative shadow analysis."""

from __future__ import annotations

import csv
import gzip
import re

import cv2
import numpy as np

from .observe import hex_value, materials, save, write


def colour_index(master, folder):
    """Lossless inverted index with linear offsets for EVERY nonzero-alpha pixel."""
    a = np.asarray(master).reshape(-1, 4)
    positions = np.flatnonzero(a[:, 3]).astype(np.uint32)
    pixels = a[positions]
    rgb = (pixels[:, 0].astype(np.uint32) << 16) | (pixels[:, 1].astype(np.uint32) << 8) | pixels[:, 2]
    order = np.argsort(rgb, kind="stable")
    codes, first, n = np.unique(rgb[order], return_index=True, return_counts=True)
    indices = positions[order]
    coverage = pixels[order, 3]
    offsets = np.r_[first, len(indices)]
    np.savez_compressed(
        folder / "color_positions.npz",
        codes=codes,
        offsets=offsets,
        positions=indices,
        alpha=coverage,
        size=master.size,
    )
    x, y = indices[first] % master.width, indices[first] // master.width
    with gzip.open(folder / "colors.csv.gz", "wt", encoding="utf-8-sig", newline="") as f:
        out = csv.writer(f)
        out.writerow(["hex", "pixels", "example_x", "example_y", "min_alpha", "max_alpha"])
        lo = np.minimum.reduceat(coverage, first)
        hi = np.maximum.reduceat(coverage, first)
        for k, count, px, py, l, h in zip(codes, n, x, y, lo, hi, strict=True):
            out.writerow([f"#{int(k):06X}", count, px, py, l, h])
    return {
        "unique_rgb": len(codes),
        "pixels": len(indices),
        "nonopaque": int((coverage < 255).sum()),
        "size": master.size,
        "includes": "source alpha 1..255; native sRGB codes, no matte",
    }


def locate_colour(path, colour, output):
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", colour):
        raise ValueError("Expected a six-digit RGB hex value")
    with np.load(path, allow_pickle=False) as lookup:
        codes = lookup["codes"]
        value = int(colour.lstrip("#"), 16)
        k = np.searchsorted(codes, value)
        if k >= len(codes) or codes[k] != value:
            raise ValueError("No visible pixels have this RGB value")
        l, r = lookup["offsets"][k : k + 2]
        width = int(lookup["size"][0])
        idx = lookup["positions"][l:r]
        alpha = lookup["alpha"][l:r]
        with open(output, "x", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x", "y", "alpha"])
            w.writerows(zip(idx % width, idx // width, alpha, strict=True))
        return int(r - l)


def palette(rgb, mask, limit, scale=(1, 1)):
    """Choose measured swatches, never invented cluster-centre colours."""
    y, x = np.nonzero(mask)
    if len(y) == 0:
        return []
    # Equal-sized colour bins are only a proposal. Suppress nearby colours in Lab.
    samples = rgb[y, x]
    code = (
        (samples[:, 0].astype(int) // 16) * 256 + (samples[:, 1].astype(int) // 16) * 16 + samples[:, 2] // 16
    )
    counts = np.bincount(code, minlength=4096)
    bins = np.argsort(-counts, kind="stable")[: limit * 8]
    out = []
    seen = []
    for i in bins:
        if counts[i] == 0:
            break
        use = np.flatnonzero(code == i)
        arr = samples[use]
        mid = np.median(arr, 0)
        lab = cv2.cvtColor(np.float32(mid[None, None]) / 255, cv2.COLOR_RGB2Lab)[0, 0]
        if any(np.linalg.norm(lab - v) < 6 for v in seen):
            continue
        j = use[np.argmin(np.sum((arr.astype(float) - mid) ** 2, axis=1))]
        seen.append(lab)
        out.append(
            {
                "hex": hex_value(samples[j]),
                "cluster_count": int(counts[i]),
                "xy": [int((x[j] + 0.5) * scale[0]), int((y[j] + 0.5) * scale[1])],
            }
        )
        if len(out) == limit:
            break
    return out


def _ramp_measures(L, labels, valid, ink):
    """Find monotone transitions within a single material using a normal scan."""
    h, w = L.shape
    work = cv2.GaussianBlur(L, (0, 0), 0.8)
    gx = cv2.Sobel(work, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(work, cv2.CV_32F, 0, 1, scale=0.125)
    amp = cv2.magnitude(gx, gy)
    peaks = valid & (amp > 1.1) & (amp >= cv2.dilate(amp, np.ones((3, 3), np.uint8)) - 0.01)
    y, x = np.where(peaks)
    step = max(1, len(y) // 24000)
    y, x = y[::step], x[::step]
    if not len(x):
        return [], np.zeros((h, w), np.uint8)
    radius = max(4, round(max(h, w) / 165))
    offsets = np.arange(-radius, radius + 1)
    sx = x[:, None] + np.rint(gx[y, x, None] / amp[y, x, None] * offsets).astype(int)
    sy = y[:, None] + np.rint(gy[y, x, None] / amp[y, x, None] * offsets).astype(int)
    inside = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h)
    sx = sx.clip(0, w - 1)
    sy = sy.clip(0, h - 1)
    z = L[sy, sx]
    seq = np.diff(z, axis=1)
    base = np.median(z[:, :3], 1)
    top = np.median(z[:, -3:], 1)
    d = top - base
    reliable = np.all(inside & valid[sy, sx] & (labels[sy, sx] == labels[y, x, None]), axis=1)
    reliable &= (d > 6.0) & (d < 52) & (d > 0.67 * np.sum(np.abs(seq), axis=1))
    reliable &= (np.min(z, axis=1) > base - 3.2) & (np.max(z, axis=1) < top + 3.2)
    reliable &= ink[sy, sx].max(1) < 0.66
    span = (z - base[:, None]) / np.maximum(d, 1)[:, None]
    left = (span >= 0.1).argmax(1)
    right = (span >= 0.9).argmax(1)
    width = right - left
    out = np.zeros((h, w), np.uint8)
    records = []
    for i in np.flatnonzero(reliable & (width > 0)):
        px = float(width[i] * 1936 / max(h, w))
        kind = 1 if px <= 3 else 3 if px >= 7 else 2
        out[y[i], x[i]] = kind
        records.append([int(x[i]), int(y[i]), int(labels[y[i], x[i]]), round(px, 2), kind])
    return records, out


def proportions(steps, mask):
    counts = np.bincount(steps[mask], minlength=4)[1:4]
    total = int(counts.sum())
    return {
        "samples": total,
        "hard": int(counts[0]),
        "mixed": int(counts[1]),
        "soft": int(counts[2]),
        "reading": "insufficient"
        if total < 6
        else "hard"
        if counts[0] > 0.60 * total
        else "soft"
        if counts[2] > 0.60 * total
        else "mixed",
    }


def measure(raw, maps, info, folder):
    rgb = raw[:, :, :3].copy()
    labels = maps["labels"]
    valid = (raw[:, :, 3] >= 230) & (labels > 0)
    if not valid.any():
        valid = raw[:, :, 3] >= 150
    if not valid.any():
        raise ValueError("No opaque material for style measurements")
    lab = cv2.cvtColor(np.float32(rgb) / 255, cv2.COLOR_RGB2Lab)
    L = lab[:, :, 0].copy()
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    trans, steps = _ramp_measures(L, labels, valid, maps["ink"])
    save(folder / "shadow_edges.png", steps)
    write(
        folder / "shadow_samples.json",
        {"columns": ["x", "y", "part", "width_at_1936", "hard_1_mix_2_soft_3"], "samples": trans},
    )
    # Estimate ink widths from enclosed value troughs and highlight accents
    # against a local surface. Alpha and neighbouring material are excluded.
    zones = materials(labels)
    zones["figure"] = valid
    result = {}
    for key, area in zones.items():
        m = area & valid
        if m.sum() < 40:
            continue
        coverage = cv2.GaussianBlur(np.float32(m), (0, 0), 4)
        mean = cv2.GaussianBlur(L * m, (0, 0), 4) / np.maximum(coverage, 1.0e-6)
        line = (maps["ink"] > 0.14) & m & (L < mean - 5)
        highlight = m & (L > mean + 5.5) & (L > 68)
        shade = m & (L < np.percentile(L[m], 25)) & ~line
        width = cv2.distanceTransform(np.uint8(line), cv2.DIST_L2, 5)
        peak = line & (width >= cv2.dilate(width, np.ones((3, 3), np.uint8)))
        deciles = np.percentile(L[m], [10, 50, 90])
        meta = {
            "pixels": int(m.sum()),
            "L10_L50_L90": deciles.round(2),
            "contrast_p90_p10": round(float(np.ptp(deciles)), 3),
            "brightness_L": round(float(L[m].mean()), 2),
            "saturation": round(float(hsv[m, 1].mean() / 255), 4),
            "highlight_fraction": round(float(highlight.sum() / m.sum()), 5),
            "ink_fraction": round(float(line.sum() / m.sum()), 5),
            "ink_width_proxy": round(float(np.median(width[peak]) * 2), 3) if peak.any() else None,
            "edges": proportions(steps, m),
            "palette": palette(rgb, m, 9 if key != "figure" else 20),
            "line_colours": palette(rgb, line, 3),
            "highlights": palette(rgb, highlight, 3),
            "shadows": palette(rgb, shade, 3),
        }
        result[key] = meta
    info["materials"] = result
    info["edge_key"] = {
        "unit": "pixels normalised to long side 1936",
        "hard_max": 3,
        "soft_min": 7,
        "other": "mixed",
    }
    return info
