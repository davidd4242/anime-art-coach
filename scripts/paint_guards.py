"""Structural evidence for light/dark spot correction, independent of colour names."""

from __future__ import annotations

import cv2
import numpy as np


def structural_marks(value, surface, initial, radius, hair):
    """Keep broad steps and coherent hair ribbons while allowing isolated flecks.

    Compare opposite banks after smoothing at stroke scale. A narrow spike has
    similar banks, while one side of a cast shadow stays darker than the other.
    Both samples must come from the same visible plane.
    """
    step = max(2, round(0.78 * radius))
    # A blur applied before masking pulls dark ink (e.g. a hem) into the skin
    # five pixels away. Normalize by the blur of the same allowed surface.
    sigma = max(0.75, 0.24 * radius)
    weights = surface.astype(np.float32)
    mass = cv2.GaussianBlur(weights, (0, 0), sigma)
    smooth = cv2.GaussianBlur(weights * value, (0, 0), sigma) / np.maximum(mass, 1e-6)
    protected = np.zeros(value.shape, bool)
    y, x = np.nonzero(initial & surface)
    for dx, dy in (
        (step, 0),
        (0, step),
        (round(0.7 * step), round(0.7 * step)),
        (-round(0.7 * step), round(0.7 * step)),
    ):
        valid = (
            (x >= abs(dx)) & (y >= abs(dy)) & (x + abs(dx) < value.shape[1]) & (y + abs(dy) < value.shape[0])
        )
        j, i = y[valid], x[valid]
        left, right = (j - dy, i - dx), (j + dy, i + dx)
        valid_banks = surface[left] & surface[right] & (mass[left] >= 0.60) & (mass[right] >= 0.60)
        keep = valid_banks & (np.abs(smooth[left] - smooth[right]) > 0.055)
        protected[j[keep], i[keep]] = True
    step_pixels = int(protected.sum())
    if hair:
        # Measure entire connected runs. Tapered highlights may contain gaps.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(initial & surface))
        for k in range(1, count):
            l, t, w, h, area = map(int, stats[k])
            if max(h, w) < 2.5 * radius or area < 8:
                continue
            sl = np.s_[t : t + h, l : l + w]
            island = labels[sl] == k
            coords = np.column_stack(np.nonzero(island))
            eigen = np.linalg.eigvalsh(np.cov(coords.T))
            if eigen[1] > 5.0 * max(eigen[0], 0.4):
                protected[sl] |= island
    count = int(protected.sum())
    keep = cv2.dilate(np.uint8(protected), np.ones((3, 3), np.uint8)) > 0
    return keep, {"step_samples": step_pixels, "hair_samples": count - step_pixels}
