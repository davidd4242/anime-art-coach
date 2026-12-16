"""Locate diffuse desaturation on the dark side of a saturated fold.

This path searches larger scales than a flat colour island. An isolated
chroma depression must have a smooth interior, a coherent *coloured* dark
bank and evidence of a lighter face of the same hue. A highlight brightens
instead. For these large, soft marks require review of the proposed edge.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pigment_evidence import tight
from .pigment_scan import bounds, distance, norm


def _gaussian(x, sigma):
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _minima(frame):
    h, w = frame.valid.shape
    step = max(2, round(frame.pen * 2))
    length = round(36 * frame.pen)
    if min(h, w) < length * 1.5:
        return
    size = (w // step, h // step)
    reduce = lambda v: cv2.resize(v.astype("f"), size, interpolation=cv2.INTER_AREA)
    chroma = _gaussian(reduce(norm(frame.lab[..., 1:])), 1.4)
    valid = reduce(frame.valid) > 0.995
    radius = round(length / step)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    closed = cv2.morphologyEx(chroma, cv2.MORPH_CLOSE, kernel)
    basin = closed - chroma
    peaks = (chroma == cv2.erode(chroma, np.ones((9, 9), "u1"))) & valid
    peaks &= (basin > 17) & (chroma < 0.6 * closed)
    ys, xs = np.nonzero(peaks)
    for j in np.argsort(-basin[ys, xs], kind="stable"):
        y, x = ys[j], xs[j]
        yield int((x + 0.5) * w / size[0]), int((y + 0.5) * h / size[1]), length


def _body(part, centre, radius):
    x, y = centre
    yy, xx = np.indices(part.valid.shape, dtype="f")
    rho = np.hypot(xx - x, yy - y)
    lab = part.lab
    clean = part.valid & ~part.ink
    inner = rho < 0.21 * radius
    if not np.all(clean[inner]) or np.mean(part.edge[inner] > 5) > 0.05:
        return
    c = np.median(lab[inner], axis=0)
    ring = (rho > 0.79 * radius) & (rho < 1.32 * radius)
    support = ring & clean & (part.edge < 5)
    if support.sum() < 0.72 * ring.sum():
        return
    pigment = np.median(lab[support, 1:], axis=0)
    if norm(pigment) < 26:
        return
    unit = pigment / norm(pigment)
    cast = np.sum(lab[..., 1:] * unit, axis=-1)
    hue = lab[..., 1] * unit[1] - lab[..., 2] * unit[0]
    relative = lab[..., 0] - c[0]
    material = clean & (cast > 0.60 * norm(pigment)) & (np.abs(hue) < 0.31 * cast)
    if np.mean(material[support]) < 0.83:
        return
    # The reference is sampled on the shadow side only. Exclude bright
    # ridges even if their hue agrees perfectly with the receiving surface.
    base = support & material & (relative > -6) & (relative < 13)
    if base.sum() < 0.18 * support.sum():
        return
    ref = np.median(lab[base], axis=0)
    lit = support & material & (lab[..., 0] > ref[0] + 10)
    if lit.sum() < 0.12 * support.sum() or ref[0] < c[0] + 2:
        return
    delta = ref - c
    if norm(delta[1:]) < 18 or norm(c[1:]) > 0.55 * norm(ref[1:]):
        return
    # Measure progress towards the uncontaminated patch without forcing
    # either the bright falloff or the texture onto one flat colour.
    amount = np.sum((ref[1:] - lab[..., 1:]) * delta[1:], axis=-1) / np.sum(delta[1:] ** 2)
    perp = norm(lab[..., 1:] - ref[1:] + amount[..., None] * delta[1:])
    soft = clean & (rho < 1.43 * radius) & (perp < 8) & (lab[..., 0] < ref[0] + 6) & (relative > -6)
    proposal = (
        soft & (_gaussian(amount, max(1.0, part.pen)) > max(0.052, 3.0 / norm(delta[1:]))) & (amount > 0.03)
    )
    _, labels = cv2.connectedComponents(proposal.astype("u1"), connectivity=4)
    if labels[y, x] == 0:
        return
    body = labels == labels[y, x]
    if body.sum() < 0.36 * radius**2 or body.sum() > 2.8 * radius**2:
        return
    if (rho[body] > 1.33 * radius).mean() > 0.01:
        return
    core = body & (amount > 0.45)
    if not core.any() or (part.edge[core] > 6).mean() > 0.025:
        return
    if distance(core).max() < 0.17 * radius:
        return
    if (np.abs(amount[body] - 0.5) < 0.22).mean() < 0.11:
        return
    if np.median(norm(lab[base, 1:] - ref[1:])) > 3.3:
        return
    return body, {
        "dark_lab": ref.tolist(),
        "centre_lab": c.tolist(),
        "light_lab": np.median(lab[lit], axis=0).tolist(),
        "dilution": float(norm(delta[1:])),
        "samples": int(base.sum()),
    }


def detect(frame):
    found = []
    for x, y, radius in _minima(frame):
        if any((x - i) ** 2 + (y - j) ** 2 < radius**2 for i, j in found):
            continue
        box = bounds(frame.valid.shape, (x, y, x + 1, y + 1), int(radius * 1.6))
        part = frame.window(box)
        if not part.valid[y - box[1], x - box[0]]:
            continue
        result = _body(part, (x - box[0], y - box[1]), radius)
        if result is None:
            continue
        found.append((x, y))
        mask, evidence = result
        ext, region = tight(mask, box)
        yield {
            "box": list(ext),
            "mask": region,
            "core": region.copy(),
            "kind": "shadow",
            "confidence": None,
            "source": "diffuse_cast",
            "probabilities": {},
            "evidence": evidence,
            "donor_xy": None,
            "receiver_xy": None,
            "context": list(box),
            "review_only": True,
        }


def restore(frame, mask):
    """Return a low-frequency chroma correction and preserve the fold's texture."""
    lab = frame.lab
    if not mask.any():
        return
    thickness = distance(mask).max()
    if thickness < 5:
        return
    near = distance(~mask)
    inside = mask & (distance(mask) > 0.54 * thickness)
    c = np.median(lab[inside], axis=0)
    neighbor = (near > 2) & (near < max(10, 0.65 * thickness)) & frame.valid & ~frame.ink & (frame.edge < 5)
    neighbor &= (lab[..., 0] > c[0] - 7) & (lab[..., 0] < c[0] + 12)
    if neighbor.sum() < 30:
        return
    # Prefer the darker mode, even when the lit fold occupies more of the
    # ring. A uniformly bright surround gives no evidence of a dark bank.
    cut = np.percentile(lab[neighbor, 0], 35) + 4
    ref = np.median(lab[neighbor & (lab[..., 0] <= cut)], axis=0)
    clean = neighbor & (norm(lab - ref) < 7) & (lab[..., 0] <= cut)
    if np.mean(clean[neighbor]) < 0.58 or norm(ref[1:] - c[1:]) < 10:
        return
    # Weighted local planes, saturated faces only. Fade the *correction*,
    # never the shadow edge. High-frequency texture remains the source's.
    yy, xx = np.indices(mask.shape, dtype="f")
    X = np.stack(
        (
            np.ones_like(xx),
            (xx - xx[mask].mean()) / thickness,
            (yy - yy[mask].mean()) / thickness,
        ),
        axis=-1,
    )
    coeff = np.linalg.lstsq(X[clean].astype(float), lab[clean], rcond=None)[0]
    field = np.einsum("ijk,kl->ijl", X, coeff.astype("f"))
    weight = mask.astype("f")
    blurred = _gaussian((field - lab) * weight[..., None], max(1.0, frame.pen * 1.45))
    delta = blurred / np.maximum(0.01, _gaussian(weight, max(1.0, frame.pen * 1.45)))[..., None]
    correction = norm(delta[..., 1:])
    amount = np.clip((correction - 0.65) / 3, 0, 1) * np.clip(distance(mask) / 2.4, 0, 1)
    shift = delta * amount[..., None]
    # Only undo a value drift when it follows the same spatial falloff as
    # the chroma drift. Otherwise even a strong tint cannot relight a fold.
    x = correction[mask].astype(float)
    y = delta[mask, 0].astype(float)
    x -= x.mean()
    y -= y.mean()
    slope = np.sum(x * y) / max(0.001, np.sum(x * x))
    corr = np.sum(x * y) / max(0.001, norm(x) * norm(y))
    if abs(corr) > 0.82 and abs(slope) < 0.35 and x.std() > 3.0:
        shift[..., 0] = np.clip(shift[..., 0], slope * correction - 1, slope * correction + 1)
    else:
        shift[..., 0] = np.clip(shift[..., 0], -1.0, 1.0)
    out = lab.copy()
    out[mask] += shift[mask]
    return out
