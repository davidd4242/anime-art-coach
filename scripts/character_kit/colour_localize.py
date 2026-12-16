"""Turn a whole-image visual observation into a local proposal, never a write.

The observer identifies the suspect bounding box, one interior pixel and
an intact receiver sample. For a spill a donor point is required. This
path can recover a missed stain but cannot grant itself permission.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from . import colour_cards, colour_jobs, colourspace, observe
from .pigment_scan import Frame, bounds, norm


def _xy(pt, shape):
    h, w = shape
    if (
        not isinstance(pt, (list, tuple))
        or len(pt) != 2
        or not all(type(v) is int for v in pt)
        or not (0 <= pt[0] < w and 0 <= pt[1] < h)
    ):
        raise ValueError("Expected an interior native x,y pair")
    return tuple(pt)


def _sample(rgba, point, radius):
    x, y = point
    d = rgba[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    valid = d[..., 3] >= 235
    if rgba[y, x, 3] < 235 or valid.sum() < 3:
        raise ValueError("Witness is outside visible paint")
    pigment = cv2.cvtColor(d[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    return np.median(pigment[valid], axis=0)


def ink_matte(rgb, ink, donor, host):
    """Solve C = k*ink + r*receiver + d*donor in linear light on a keyline."""
    if not ink.any():
        return None
    black = np.median(colourspace.decode(rgb[ink]), axis=0)
    pair = colourspace.gamut(np.stack((host, donor)))[0] - black
    # When the colours differ only in value, opacity and ink are ambiguous.
    if np.linalg.cond(pair) > 15.0:
        return None
    q = colourspace.decode(rgb) - black
    coef = np.einsum("ijk,kl->ijl", q, np.linalg.pinv(pair.astype(float)))
    error = norm(q - np.einsum("ijk,kl->ijl", coef, pair))
    keep = np.maximum(0, coef)
    return black, np.clip(np.sum(keep, axis=2), 0, 1), keep[..., 1], error


def _seam(frame, box, seed, receiver, donor):
    """Track an ink minimum as a continuous path, including short occlusions."""
    a, b, c, d = box
    horizontal = (c - a) > 1.35 * (d - b) or (
        (d - b) <= 1.35 * (c - a) and abs(receiver[1] - seed[1]) > abs(receiver[0] - seed[0])
    )
    if horizontal:
        a, b, c, d = b, a, d, c
        seed = seed[::-1]
        receiver = receiver[::-1]
        donor = donor[::-1]
    sign = int(np.sign(seed[0] - receiver[0]))
    if not sign or (donor[0] - seed[0]) * sign <= 0:
        raise ValueError("Receiver and donor must identify opposite sides of the spill")
    lum = frame.lab[..., 0].T if horizontal else frame.lab[..., 0]
    ok = frame.valid.T if horizontal else frame.valid
    h, w = lum.shape
    left = max(0, a - 6)
    right = min(w, c + 6)
    xs = np.arange(left, right)
    data = lum[b:d, left:right]
    target = c - 1 if sign > 0 else a
    cost = np.minimum(45.0, data) + 0.6 * np.abs(xs - target)[None, :] + 60 * (~ok[b:d, left:right])
    cost[seed[1] - b] += 100 * ((xs - seed[0]) * sign <= 0)
    prior = cost[0]
    links = []
    # Limit transverse motion. Memory scales with the strip width,
    # not the square of its width.
    span = max(2, round(frame.pen * 2))
    shifts = np.arange(-span, span + 1)
    idx = np.arange(len(xs))
    for line in cost[1:]:
        padded = np.pad(prior, span, constant_values=np.inf)
        options = np.stack([padded[idx + i + span] + 2 * abs(i) + 0.7 * i * i for i in shifts])
        best = np.argmin(options, axis=0)
        links.append(idx + shifts[best])
        prior = options[best, idx] + line
    path = [int(np.argmin(prior))]
    for back in links[::-1]:
        path.append(int(back[path[-1]]))
    seam = xs[np.array(path[::-1])]
    value = lum[np.arange(b, d), seam]
    rows = np.arange(b, d)

    # The minimum of a broad black line may lie on either edge of its
    # plateau. Find the first supported shoulder on each side, even if
    # the actual nib is wider than the image-scale width estimate.
    def shoulder_at(sign):
        value = np.zeros(len(seam), dtype=lum.dtype)
        for step in range(1, max(5, round(4 * frame.pen)) + 1):
            column = np.clip(seam + sign * step, 0, w - 1)
            value = np.maximum(value, np.where(ok[rows, column], lum[rows, column], 0))
        return value

    shoulder = np.minimum(shoulder_at(-1), shoulder_at(1))
    if np.mean((value < 33.0) & (shoulder - value > 7)) < 0.42:
        raise ValueError("No continuous ink seam in this location")
    host = np.zeros((h, w), bool)
    host[b:d] = (np.arange(w)[None, :] - seam[:, None]) * sign < 0
    host &= lum > 10
    points = np.column_stack((seam, np.arange(b, d)))
    return (host.T, points[:, ::-1]) if horizontal else (host, points)


def locate(rgba, kind, box, point, receiver, donor=None):
    if kind not in ("spot", "bleed", "shadow") or (kind == "bleed") != (donor is not None):
        raise ValueError("Use a donor witness only for a spill")
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4 or not rgba.size:
        raise ValueError("Expected a nonempty 8-bit RGBA source")
    h, w = rgba.shape[:2]
    if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(type(v) is int for v in box):
        raise ValueError("Box needs four native integers")
    x, y, r, b = box
    point = _xy(point, (h, w))
    receiver = _xy(receiver, (h, w))
    if not (0 <= x <= point[0] < r <= w and 0 <= y <= point[1] < b <= h) or point == receiver:
        raise ValueError("Choose one visible point inside the requested box and a separate intact sample")
    if donor is not None:
        donor = _xy(donor, (h, w))
        if donor in (point, receiver):
            raise ValueError("Choose two distinct faces")
    l, t, u, v = bounds((h, w), box, max(24, math.ceil(0.25 * max(r - x, b - y))))
    frame = Frame.read(rgba[t:v, l:u], native_side=max(h, w))

    def local(p):
        return p[0] - l, p[1] - t

    sx, sy = local(point)
    observed = _sample(rgba, point, 2)
    base = _sample(rgba, receiver, 2)
    origin = observed if donor is None else _sample(rgba, donor, 2)
    channels = slice(1, 3) if kind == "shadow" else slice(0, 3)
    vec = (origin - base)[channels]
    scale = norm(vec)
    if scale < 6:
        raise ValueError("Insufficient evidence of a distinct pigment")
    offset = (frame.lab - base)[..., channels]
    strength = np.sum(offset * vec, axis=-1) / (scale * scale)
    off = norm(offset - strength[..., None] * vec)
    valid = frame.valid.copy()
    chosen = np.zeros_like(valid)
    chosen[y - t : b - t, x - l : r - l] = True
    valid &= chosen
    path = []
    if kind == "bleed":
        host, spine = _seam(frame, (x - l, y - t, r - l, b - t), (sx, sy), local(receiver), local(donor))
        valid &= host
        path = (spine + [l, t]).tolist()
        support = (
            valid & (strength > 0.09) & (strength < 1.45) & (off < np.maximum(5.5, 0.32 * strength * scale))
        )
        strong = valid & (strength > 0.50) & (off < 0.30 * scale)
        # Recover antialias colours only immediately adjacent to strong pigment.
        halo = cv2.dilate(np.uint8(strong), np.ones((3, 3), "u1")) > 0
        support |= valid & halo & (strength > 0.07) & (off < 0.24 * scale)
        # A subpixel fringe can be a mixture of the wrong pigment and
        # the ink instead of an interpolation between the two clean fills.
        near = cv2.dilate(np.uint8(frame.lab[..., 0] < 11), np.ones((3, 3), "u1")) > 0
        ink_like = norm(frame.lab[..., 1:] - origin[1:]) < norm(frame.lab[..., 1:] - base[1:])
        support |= valid & near & halo & ink_like
        matte = ink_matte(rgba[t:v, l:u, :3], frame.valid & (frame.lab[..., 0] < 10), origin, base)
        if matte is not None:
            _, total, dye, err = matte
            support |= valid & near & halo & (dye > 0.12 * total) & (err < 0.05)
        halo2 = cv2.dilate(np.uint8(support), np.ones((3, 3), "u1")) > 0
        support |= valid & halo2 & (strength > 0.032) & (off < 5.4)
        if matte is not None:
            # A tiny tinted fringe can straddle a diagonal keyline.
            # Its lightness includes ink, so compare pigment fractions.
            rim = cv2.dilate(np.uint8(near), np.ones((3, 3), "u1")) > 0
            support |= valid & halo2 & rim & (dye > 0.09 * total) & (total > 0.04) & (err < 0.035)
        # An overshooting antialias filter sometimes leaves a second,
        # lighter contour just outside the coloured one. Inspect at most
        # one adjacent pixel, never a continuing lighter shape.
        overshoot = valid & ~near & (strength < 0) & (strength > -0.16) & (off < 6)
        overshoot &= frame.lab[..., 0] > base[0] + 1.6
        support |= overshoot & halo2 & (cv2.blur(overshoot.astype("f"), (3, 3)) < 0.55)
    else:
        soft = kind == "shadow"
        smooth = cv2.GaussianBlur(strength, (0, 0), max(0.6, frame.pen * (1.25 if soft else 0.45)))
        valid &= ~frame.ink
        support = valid & (smooth > (0.042 if soft else 0.05)) & (off < max(6.0, 0.36 * scale))
        support &= np.abs(frame.lab[..., 0] - base[0]) < max(13, abs(observed[0] - base[0]) + 6)
        if soft:
            small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            support = valid & (cv2.morphologyEx(support.astype("u1"), cv2.MORPH_CLOSE, small) > 0)
        strong = support & (strength > 0.5)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(support), connectivity=4)
    own = int(labels[sy, sx])
    if not own or not (strong & (labels == own)).any():
        raise ValueError("Seed is not supported by local colour evidence")
    selected = labels == own
    if kind == "bleed":
        # Occluding fingers may interrupt the same crossed seam.
        line = np.zeros_like(valid, dtype="u1")
        line[spine[:, 1], spine[:, 0]] = 1
        close = cv2.distanceTransform(1 - line, cv2.DIST_L2, 5) <= max(5, frame.pen * 4)
        for i in np.unique(labels[strong & close]):
            if i and stats[i, 4] >= max(8, 0.04 * stats[own, 4]):
                selected |= labels == i
    if selected.sum() < 8 or selected.sum() > 0.87 * chosen.sum():
        raise ValueError("Ambiguous selection")
    result = np.zeros((h, w), bool)
    result[t:v, l:u] = selected
    if result[receiver[1], receiver[0]] or (donor and result[donor[1], donor[0]]):
        raise ValueError("Intact witnesses cannot lie in the proposed correction")
    return result, {
        "box": list(box),
        "point": point,
        "receiver": receiver,
        "donor": donor,
        "kind": kind,
        "context": [l, t, u, v],
        "axis": path,
        "pixels": int(result.sum()),
        "authorizes_edit": False,
    }


def prepare(source, output, **options):
    image, stamp = colour_jobs._load(source)
    mask, record = locate(image.rgba, **options)
    l, t, r, b = record["context"]
    with colour_jobs._fresh(output) as root:
        colour_jobs._binary(root / "proposal.png", mask)
        record.update(source_sha256=stamp, mask_sha256=observe.digest(root / "proposal.png"))
        record["record_sha256"] = colour_cards._digest(record)
        colourspace.save_srgb(root / "before.png", image.rgba[t:b, l:r])
        marked = colour_cards._paper(image.rgba[t:b, l:r])
        contour = cv2.morphologyEx(np.uint8(mask[t:b, l:r]), cv2.MORPH_GRADIENT, np.ones((3, 3), "u1"))
        marked[contour > 0] = (0, 177, 146)
        colourspace.save_srgb(root / "outline.png", np.dstack((marked, np.full(marked.shape[:2], 255, "u1"))))
        observe.write(root / "proposal.json", record)
    return record


def checked(rgba, stamp, directory):
    """Rebuild every pixel and field from the original. A ballot cannot supply this mask."""
    path = Path(directory)
    record = colour_cards.json_file(path / "proposal.json")
    required = ("kind", "box", "point", "receiver", "donor")
    if not isinstance(record, dict) or not all(k in record for k in required):
        raise ValueError("Expected a complete localized colour proposal")
    if record.get("source_sha256") != stamp or record.get("authorizes_edit") is not False:
        raise ValueError("Proposal source or permissions changed")
    mask, proof = locate(rgba, **{k: record[k] for k in required})
    png = path / "proposal.png"
    proof.update(source_sha256=stamp, mask_sha256=observe.digest(png))
    proof["record_sha256"] = colour_cards._digest(proof)
    if colour_cards._digest(record) != colour_cards._digest(proof) or not np.array_equal(
        mask, colour_jobs._mask(png, mask.shape)
    ):
        raise ValueError("Localized proposal changed or does not match its source")
    return mask, proof
