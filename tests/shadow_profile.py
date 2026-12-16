"""Independent checks on a frozen dark-to-light transect of a known clean reference."""

from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates
from skimage.color import rgb2lab


def _lightness(pixels):
    return rgb2lab(pixels[..., :3])[..., 0]


def _crossings(values, distance, dark, contrast):
    """Use the reference levels for both curves. Never fit a new scale to a flattened result."""
    positions = []
    for fraction in (0.1, 0.5, 0.9):
        level = dark + fraction * contrast
        hits = np.flatnonzero((values[:-1] < level) & (values[1:] >= level))
        if len(hits) != 1:
            return None
        i = hits[0]
        t = (level - values[i]) / (values[i + 1] - values[i])
        positions.append(float(distance[i] + t * (distance[i + 1] - distance[i])))
    return positions[1], positions[2] - positions[0]


def compare(clean, after, target, line, *, other=None):
    """Check a cross-section from inside the shade to its adjacent lit plateau."""
    if not (isinstance(line, list) and len(line) == 4 and all(type(n) is int for n in line)):
        raise ValueError("A shadow line requires four native integers")
    x, y, u, v = line
    height, width = target.shape
    length = math.hypot(u - x, v - y)
    if length < 8 or not (0 <= x < width and 0 <= u < width and 0 <= y < height and 0 <= v < height):
        raise ValueError("Choose a shadow profile inside the image, at least 8 pixels long")
    n = math.ceil(length * 4) + 1
    distance = np.linspace(0, length, n)
    axes = np.array([np.linspace(y, v, n), np.linspace(x, u, n)])
    yy, xx = np.rint(axes).astype(int)
    if not target[yy, xx].any() or (clean[yy, xx, 3] != 255).any():
        raise ValueError("The reference profile must cross the target and remain opaque")
    if other is not None and other[yy, xx].any():
        raise ValueError("A profile cannot cross a second defect")

    def sample(im):
        # Only sample the narrow region around the profile, not the full illustration.
        l, t = min(x, u), min(y, v)
        region = im[t : max(y, v) + 1, l : max(x, u) + 1]
        return map_coordinates(_lightness(region), axes - [[t], [l]], order=1, mode="nearest")

    original = sample(clean)
    result = sample(after)
    margin = max(3, n // 10)
    dark = float(np.median(original[:margin]))
    contrast = float(np.median(original[-margin:]) - dark)
    ref = _crossings(original, distance, dark, contrast)
    if contrast < 5 or ref is None:
        raise ValueError("Use one clear dark-to-light boundary with at least 5 L* contrast")
    tested = _crossings(result, distance, dark, contrast)
    low, high = float(np.median(result[:margin])), float(np.median(result[-margin:]))
    ratio = (high - low) / contrast
    plateau_error = max(abs(low - dark), abs(high - (dark + contrast)))
    error = float(np.percentile(np.abs(_lightness(after[target]) - _lightness(clean[target])), 95))
    shift = None if tested is None else abs(tested[0] - ref[0])
    width_error = None if tested is None else abs(tested[1] - ref[1])
    passed = (
        tested is not None
        and error <= 3
        and plateau_error <= 3
        and 0.85 <= ratio <= 1.15
        and shift <= 1.5
        and width_error <= max(1, 0.25 * ref[1])
    )
    return {
        "passed": bool(passed),
        "p95_lightness_error": error,
        "contrast_ratio": ratio,
        "plateau_error": plateau_error,
        "shift_px": shift,
        "reference_width_px": ref[1],
        "width_error_px": width_error,
    }
