"""Repair and verify a near-opaque spill from explicit same-face and donor witnesses."""

from __future__ import annotations

import cv2
import numpy as np

from . import colour_trials, colourspace
from .colour_localize import _sample, ink_matte
from .pigment_scan import Frame, bounds, distance, grow, norm, surface


def _contrast(raw, target, active, clean):
    # A fully opaque spill can have the opposite contrast to the host.
    # Compare against actual intact host details, never against the dye.
    evidence = clean & (distance(~active) <= 8)
    if evidence.sum() < 6:
        return None
    tone = np.median(raw[evidence], axis=0)
    spread = float(np.median(norm(raw[evidence] - tone)))
    if spread > 4.0:
        return None
    lum = raw[..., 0]

    def high(a, m):
        w = cv2.GaussianBlur(m.astype("f"), (5, 5), 0.85)
        local = cv2.GaussianBlur(a * m, (5, 5), 0.85) / np.maximum(1.0e-5, w)
        return float(np.median(abs(a[m] - local[m])))

    prior = high(lum, evidence)
    post = high(target[..., 0], active)
    return {"host_noise": spread, "before_texture": prior, "after_texture": post}


def repair(rgba, permission, receiver, donor, *, locked=None):
    """Continue the observed host. Refuse low-support edits and mixed witness locations."""
    if (
        permission.shape != rgba.shape[:2]
        or permission.dtype != np.bool_
        or not permission.any()
        or (locked is not None and (locked.dtype != np.bool_ or locked.shape != permission.shape))
    ):
        raise ValueError("Use a nonempty permission mask and an optional lock at source size")
    x, y, w, h = cv2.boundingRect(np.uint8(permission))
    pad = max(24, int(np.ceil(max(w, h) * 0.25)))
    l, t, r, b = bounds(permission.shape, (x, y, x + w, y + h), pad)
    sl = np.s_[t:b, l:r]
    frame = Frame.read(rgba[sl], native_side=max(permission.shape))
    region = permission[sl] & frame.valid
    if not region.any():
        raise ValueError("No visible colour in the proposal")
    raw = frame.lab
    src = _sample(rgba, donor, 2)
    host = _sample(rgba, receiver, 2)
    vec = src - host
    sep = norm(vec)
    if sep < 18:
        raise ValueError("Inadequate separation of the two surfaces")
    fit = surface(frame, region, reference=host)
    if fit is None:
        raise ValueError("Insufficient host samples")
    field, _, anchors, sigma = fit
    if sigma > 3.0 or np.median(norm(field[region] - host)) > 9:
        raise ValueError("Inconsistent host pigment")
    lum = raw[..., 0]
    along = np.sum((raw - field) * vec, axis=-1) / (sep * sep)
    off = norm(raw - field - along[..., None] * vec)
    clean = anchors & ~grow(region) & ~frame.ink
    # Retain original pixel grain sampled on the receiving side.
    _, labels = cv2.distanceTransformWithLabels(
        np.uint8(~clean), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    if not clean.any():
        raise ValueError("No intact samples in the receiving bank")
    noise = raw - field
    lookup = np.zeros((int(labels.max()) + 1, 3), "f")
    lookup[labels[clean]] = np.clip(noise[clean], -1.5, 1.5)
    target = field + 0.47 * lookup[labels]
    # Small tone variation within a partially transparent residue is
    # separable only while the two banks retain a useful distance.
    opaque = region & (along > 0.58) & (off < 0.34 * sep)
    diluted = (
        np.median(along[region]) > 0.15
        and np.percentile(along[region], 90) > 0.40
        and np.median(off[region]) < 0.12 * sep
    )
    if opaque.sum() < 0.22 * region.sum() and not diluted:
        raise ValueError("No evidence of dominant overpaint")
    boundary = region & grow(lum < 15, 2)
    # Coverage on the ink side is estimated in linear light from actual
    # dark ink and the displaced paint, not from a hard black stencil.
    ink = (lum < 10) & frame.valid
    coverage = np.ones_like(lum)
    matte = ink_matte(rgba[sl][..., :3], ink, src, host)
    if matte is not None:
        black, total, _, error = matte
        fade = boundary & grow(ink, 1) & (error < 0.09)
        coverage[fade] = total[fade]
        light = colourspace.gamut(target)[0]
        light = coverage[..., None] * light + (1 - coverage[..., None]) * black
        pixels = np.uint8(np.rint(255 * colourspace.encode(light.clip(0.0, 1.0))))
    else:
        pixels = colour_trials._display(target)
    active = region & ~ink
    if locked is not None:
        active &= ~locked[sl]
    local, svg = colour_trials._paint(rgba[sl], pixels, active)
    result = rgba.copy()
    result[sl] = local
    changed = (local != rgba[sl]).any(2)
    if np.any(changed & ~active) or not np.array_equal(result[..., 3], rgba[..., 3]):
        raise ValueError("Invalid output scope")
    after = Frame.read(local).lab
    reliable = changed & ~boundary
    if reliable.sum() < 6:
        raise ValueError("Too few intact interior pixels")
    scores = _contrast(raw, after, reliable, clean)
    if scores is None:
        raise ValueError("Insufficient surface texture evidence")
    pre = norm(raw[reliable] - field[reliable])
    post = norm(after[reliable] - field[reliable])
    passed = (
        np.median(post) < min(4.0, 0.5 * np.median(pre))
        and np.percentile(post, 95) < np.percentile(pre, 95)
        and scores["after_texture"] < max(2.0, 3 * scores["before_texture"])
    )
    if not passed:
        raise ValueError("Local appearance check rejected the host continuation")
    return (
        result,
        dict(
            box=[l, t, r, b],
            changed=int(changed.sum()),
            kind="bleed",
            status="repaired",
            method="witness_matched",
            scope_verified=True,
            requested=int(permission.sum()),
            retained_ink_pixels=int((ink & grow(region)).sum()),
            median_before=float(np.median(pre)),
            median_after=float(np.median(post)),
            **scores,
        ),
        svg,
    )
