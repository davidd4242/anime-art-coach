"""Estimate local colour changes from observed adjacent light and shadow planes."""

from __future__ import annotations

import cv2
import numpy as np
from colorfix import to_lab


def swatches(rgb, ids, names, depth, ink, protected):
    """Measure chroma gained per 10 L* lost. Reject boundaries and foreign pigments."""
    h, w = ids.shape
    stride = max(1, round(min(h, w) / 540))
    # Sampling the original prevents a thumbnail's blends from leaking across pigment boundaries.
    sample = np.s_[::stride, ::stride]
    lab = to_lab(rgb[sample].copy())
    groups = ids[sample]
    z = depth[sample]
    base = (ink[sample] < 0.08) & ~protected[sample] & (groups > 0)
    pairs = []
    for dy, dx in ((0, 4), (4, 0), (3, 3), (3, -3)):
        p = np.s_[0 : len(base) - dy, max(0, -dx) : base.shape[1] - max(0, dx)]
        q = np.s_[dy:, max(0, dx) : base.shape[1] - max(0, -dx)]
        valid = base[p] & base[q] & (groups[p] == groups[q]) & (np.abs(z[p] - z[q]) < 0.055)
        a, b = lab[p][valid], lab[q][valid]
        part = groups[p][valid]
        darker = a[:, 0] < b[:, 0]
        diff = (a - b) * np.where(darker, -1.0, 1.0)[:, None]
        d = diff[:, 0]
        shift = np.linalg.norm(diff[:, 1:], axis=1)
        consistent = (d >= 3) & (d < 21) & (shift <= 0.75 * d + 2)
        if not consistent.any():
            continue
        warm = np.linalg.norm((a[:, 1:] + b[:, 1:]) * 0.5, axis=1) > 15
        pairs.append(
            np.column_stack(
                (
                    part[consistent],
                    warm[consistent],
                    d[consistent],
                    -10 * diff[consistent, 1:] / d[consistent, None],
                )
            )
        )
    if not pairs:
        return {}
    samples = np.vstack(pairs)
    results = {}
    for part in sorted(np.unique(samples[:, 0]).astype(int)):
        group = samples[samples[:, 0] == part]
        for value in (0, 1):
            pts = group[group[:, 1] == value, 2:]
            if len(pts) < 24:
                continue
            med = np.median(pts, axis=0)
            mad = np.median(np.abs(pts[:, 1:] - med[1:]), axis=0)
            results[f"{part}-{'chromatic' if value else 'neutral'}"] = {
                "part": names.get(part, "unassigned"),
                "sample_pairs": len(pts),
                "median_L_drop": round(float(med[0]), 3),
                "shadow_ab_per_10L": np.round(np.clip(med[1:], -4, 4), 3).tolist(),
                "dispersion_ab": np.round(mad, 3).tolist(),
            }
    return results


def screening(lab, surface, line, normal, width, sample_fn):
    """Exclude a hue seam even if two pigments share a large annotated region."""
    cols = sample_fn(lab, line + normal * width * 0.38)
    valid = sample_fn(surface, line + normal * width * 0.38)
    if not valid.any():
        return np.zeros_like(surface)
    median = np.median(cols[valid, 1:], axis=0)
    delta = np.linalg.norm(lab[..., 1:] - median, axis=2)
    distance = np.linalg.norm(cols[valid, 1:] - median, axis=1)
    cap = np.clip(2.5 * float(np.percentile(distance, 80)) + 7, 10, 35)
    if np.linalg.norm(median) < 13:
        cap = min(cap, 15.0)
    return surface & (delta < cap)


def remove_islands(weights, width):
    mask = np.uint8(weights > 0.01)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return np.zeros_like(weights)
    good = stats[:, 4] >= max(6, round(width * 0.65), round(0.01 * stats[1:, 4].max()))
    good[0] = False
    return weights * good[labels]
