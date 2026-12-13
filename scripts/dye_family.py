"""Identify a supported chromatic ground without changing the input colours."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Dye:
    order: tuple[int, int, int]
    colour: tuple[int, int, int]
    support: float
    samples: int
    exposure: float

    @property
    def high(self):
        return self.colour[self.order[0]]

    @property
    def low(self):
        return self.colour[self.order[1]]

    @property
    def contrast(self):
        return float(np.clip(0.70 * (self.high - self.low), 52, 85))

    def axes(self, rgb):
        return tuple(rgb[..., k] for k in self.order)

    def near(self, peak, trough, middle):
        # The secondary channel distinguishes, for example, blue from cyan
        # even when they share both a peak and a trough. Neutral pixels have
        # no hue, so compare the perpendicular error, not a hue angle.
        ratio = (self.colour[self.order[2]] - self.low) / (self.high - self.low)
        gap = peak - trough
        return np.abs((middle - trough) - ratio * gap) < np.maximum(16, 0.46 * gap)

    def mass(self, rgb):
        peak, trough, mid = self.axes(rgb)
        return (peak - trough > self.contrast) & (peak > 0.62 * self.high) & self.near(peak, trough, mid)

    def describe(self):
        return {
            "rgb": np.rint(np.array(self.colour) * self.exposure).astype(int).tolist(),
            "channels": list(self.order),
            "hue_support": self.support,
            "samples": self.samples,
            "contrast": round(self.contrast * self.exposure, 2),
            "exposure": round(self.exposure, 5),
        }


def measure(rgb, hair):
    """Estimate one recurring dye from the original, opaque hair interior.

    Multiple strong, unrelated hues are insufficient evidence for automatic
    removal of lines. More specialised surface tests can still run locally.
    """
    samples = rgb[hair]
    if len(samples) < 32:
        return None
    chroma = np.ptp(samples, axis=1)
    peak = samples.max(axis=1)
    # Only an extended, near-neutral head of hair can calibrate exposure.
    # One bright accessory or one glint must not normalise a dark drawing.
    pale = (chroma < 0.10 * peak) & (peak > 0.60)
    exposure = (
        float(np.clip(np.percentile(peak[pale], 98), 0.75, 1))
        if pale.sum() >= max(64, 0.05 * len(samples))
        else 1.0
    )
    mask = (chroma >= 0.24 * exposure) & (peak > 0.40 * exposure)
    pixels = samples[mask]
    if len(pixels) < max(32, 0.008 * len(samples)):
        return None
    hues = cv2.cvtColor(np.float32(pixels[:, None]), cv2.COLOR_RGB2HSV)[:, 0, 0]
    bins = np.floor((hues + 5) / 10).astype(int) % 36
    counts = np.bincount(bins, minlength=36)
    main = int(np.argmax(counts * 2 + np.roll(counts, 1) + np.roll(counts, -1)))
    chosen = np.abs((hues - 10 * main + 180) % 360 - 180) < 28
    share = float(chosen.mean())
    if share < 0.65 or chosen.sum() < 32:
        return None
    # A single median code can flip when a few pixels enter the parser
    # mask. Average the central half of each channel, with equal counts
    # removed from both tails (including ties).
    core = pixels[chosen]
    cut = len(core) // 4
    ordered = np.partition(core, (cut, len(core) - cut - 1), axis=0)
    sample = np.mean(ordered[cut:-cut], axis=0, dtype=np.float64) * (255 / exposure)
    hi, lo = int(sample.argmax()), int(sample.argmin())
    if sample[hi] - sample[lo] < 55:
        return None
    return Dye(
        (hi, lo, 3 - hi - lo), tuple(map(int, np.rint(sample))), round(share, 5), int(chosen.sum()), exposure
    )
