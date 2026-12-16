"""Check a spill hypothesis with cross-boundary profiles and face connectivity.

assess(lab, mask, valid, ink, pen, donor_xy, receiver_xy) -> dict
    {"state": "spill" | "separate" | "uncertain", "score": 0..1,
     "donor": HxW bool, "receiver": HxW bool, "reason": str}

A spill means the candidate is a partial mixture of the donor over the
receiver, c ~ R + alpha (D - R), touching the donor face (an ink line may sit
between), surrounded mostly by the receiver, with alpha falling from the
donor side towards the receiver along several parallel cross-sections.

- Faces: clean pixels (visible, not ink, outside an ink guard and outside the
  candidate grown by 1px) whose neighbour steps stay below EDGE_LIMIT, are
  closer to their own witness colour, and connect to that witness. The two
  faces are disjoint, never touch the candidate and never cross ink.
- separate: detached pattern, closed ink outline, antialias fringe (<= 2px),
  or most profiles show a parallel shadow, a foreign colour or an outlined band.
- uncertain: missing or unusable witnesses, low contrast, small faces,
  reversed direction, too few or mixed profiles. Never forced.
Inputs are not modified. Malformed inputs raise ValueError.
"""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

EDGE_LIMIT = 6.0  # largest ΔE76 between neighbours inside one face
MIN_CONTRAST = 4.0  # smallest ΔE76 between the two witness colours
MIN_FACE = 12
MIN_PROFILES, MAX_PROFILES = 3, 9
MIX_RANGE = (0.08, 1.15)  # median mixing ratio of a plausible spill
DECAY = 0.12  # alpha must fall by this much from donor side to receiver side
SPILL_SHARE, AGAINST_SHARE, REVERSED_SHARE = 0.67, 0.6, 0.5
AGAINST = ("detached", "parallel_shadow", "foreign_colour", "outlined_band")
DONOR, MASK, RECEIVER = 1, 2, 3


def _norm(a):
    return np.sqrt(np.sum(a * a, axis=-1))


def _u8(m):
    return np.ascontiguousarray(m, dtype=np.uint8)


def _grow(m, r):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(_u8(m), kernel) > 0


def _distance_to(m):
    return cv2.distanceTransform(_u8(~m), cv2.DIST_L2, 5)


def _check(lab, mask, valid, ink, pen):
    if not isinstance(lab, np.ndarray) or lab.dtype != np.float32 or lab.ndim != 3:
        raise ValueError("lab must be a float32 H x W x 3 array")
    if lab.shape[2] != 3 or 0 in lab.shape[:2] or not np.isfinite(lab).all():
        raise ValueError("lab must be a finite, nonempty H x W x 3 array")
    for m in (mask, valid, ink):
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.shape != lab.shape[:2]:
            raise ValueError("mask, valid and ink must be bool arrays of the lab size")
    if isinstance(pen, (bool, np.bool_)) or not isinstance(pen, (int, float, np.integer, np.floating)):
        raise ValueError("pen must be a number")  # noqa: TRY004 - observation contract
    if not np.isfinite(pen) or pen <= 0:
        raise ValueError("pen must be positive")
    return lab.shape[:2], float(pen)


def _witness(xy, shape):
    if xy is None:
        return None
    try:
        x, y = xy
    except (TypeError, ValueError):
        raise ValueError("A witness must be (x, y) or None") from None
    if not all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in (x, y)):
        raise ValueError("Witness coordinates must be integers")
    x, y = int(x), int(y)
    return (x, y) if 0 <= x < shape[1] and 0 <= y < shape[0] else False


def _disk(shape, xy, radius):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= radius * radius


def _edge(f, support):
    """Largest ΔE76 to a 4-neighbour; steps into ink or invalid pixels are ignored."""
    edge = np.zeros(support.shape, np.float64)
    down = np.where(support[1:] & support[:-1], _norm(f[1:] - f[:-1]), 0.0)
    side = np.where(support[:, 1:] & support[:, :-1], _norm(f[:, 1:] - f[:, :-1]), 0.0)
    for view, step in ((edge[1:], down), (edge[:-1], down), (edge[:, 1:], side), (edge[:, :-1], side)):
        np.maximum(view, step, out=view)
    return edge


def _face(region, xy, radius):
    _, labels = cv2.connectedComponents(_u8(region), connectivity=4)
    hits = np.bincount(labels[_disk(region.shape, xy, radius) & region], minlength=1)
    hits[0] = 0
    return labels == int(hits.argmax()) if hits.any() else np.zeros(region.shape, bool)


def _first_face(run, gap):
    hit = np.flatnonzero(run)
    return int(hit[0]) if hit.size and hit[0] <= gap else None


def _classify(codes, colours, inked, gap):
    """One cross-section ordered from the donor side to the receiver side."""
    inside = np.flatnonzero(codes == MASK)
    if inside.size == 0:
        return None
    i0, i1 = int(inside[0]), int(inside[-1])
    before, after = codes[:i0][::-1], codes[i1 + 1 :]
    j, k = _first_face(before, gap), _first_face(after, gap)
    if j is None or k is None or after[k] != RECEIVER:
        return None
    if before[j] == RECEIVER:
        return "detached"
    d_ref = np.median(colours[:i0][::-1][before == DONOR][:4], axis=0)
    r_ref = np.median(colours[i1 + 1 :][after == RECEIVER][:4], axis=0)
    axis = d_ref - r_ref
    sep2 = float(np.sum(axis * axis))
    if sep2 < MIN_CONTRAST**2:
        return None
    shift = colours[inside] - r_ref
    alpha = np.sum(shift * axis, axis=1) / sep2
    perp = _norm(shift - alpha[:, None] * axis)
    mixed = MIX_RANGE[0] <= np.median(alpha) <= MIX_RANGE[1]
    if not mixed or np.median(perp) > max(2.5, 0.3 * np.sqrt(sep2)):
        mean = np.median(shift, axis=0)
        dark = mean[0] < 0 and abs(mean[0]) >= 0.6 * float(_norm(mean))
        return "parallel_shadow" if dark else "foreign_colour"
    if inside.size < 3:
        return "flat"
    third = max(1, inside.size // 3)
    decay = float(np.median(alpha[:third]) - np.median(alpha[-third:]))
    if decay >= DECAY:
        return "spill"
    if decay <= -DECAY:
        return "reversed"
    return "outlined_band" if inked[i1 + 1 : i1 + 1 + k].any() else "flat"


def _profiles(codes, f, ink, mask, normal, pen, reach):
    tangent = np.array([-normal[1], normal[0]])
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    tv = xs * tangent[0] + ys * tangent[1]
    sv = xs * normal[0] + ys * normal[1]
    t0, t1 = float(tv.min()), float(tv.max())
    count = int(np.clip((t1 - t0) // max(pen, 1.0), MIN_PROFILES, MAX_PROFILES))
    s = np.arange(sv.min() - 2 * reach, sv.max() + 2 * reach, 0.5)
    gap = max(3, int(np.ceil(2 * pen)) + 2)
    for offset in t0 + (np.arange(count) + 0.5) * (t1 - t0) / count:
        px = np.rint(offset * tangent[0] + s * normal[0]).astype(int)
        py = np.rint(offset * tangent[1] + s * normal[1]).astype(int)
        ok = (px >= 0) & (py >= 0) & (px < w) & (py < h)
        px, py = px[ok], py[ok]
        if px.size < 2:
            continue
        keep = np.ones(px.size, bool)
        keep[1:] = (px[1:] != px[:-1]) | (py[1:] != py[:-1])
        px, py = px[keep], py[keep]
        yield _classify(codes[py, px], f[py, px], ink[py, px], gap)


def assess(lab, mask, valid, ink, pen, donor_xy, receiver_xy):
    shape, pen = _check(lab, mask, valid, ink, pen)
    none = np.zeros(shape, bool)

    def verdict(state, score, reason, donor=none, receiver=none):
        return {
            "state": state,
            "score": float(np.clip(score, 0.0, 1.0)),
            "donor": donor.copy(),
            "receiver": receiver.copy(),
            "reason": reason,
        }

    if not np.any(mask & valid & ~ink):
        return verdict("uncertain", 0.0, "no_candidate")
    points = _witness(donor_xy, shape), _witness(receiver_xy, shape)
    if None in points:
        return verdict("uncertain", 0.0, "missing_witness")
    if False in points or points[0] == points[1]:
        return verdict("uncertain", 0.0, "bad_witness")
    if any(mask[y, x] or not valid[y, x] or ink[y, x] for x, y in points):
        return verdict("uncertain", 0.0, "bad_witness")
    f = lab.astype(np.float64)
    guard = _grow(ink, max(1, round(0.5 * pen))) if ink.any() else none
    clean = valid & ~ink & ~guard & ~_grow(mask, 1)
    radius = max(2.0, pen)
    refs = []
    for xy in points:
        near = _disk(shape, xy, radius) & clean
        if np.count_nonzero(near) < 3:
            return verdict("uncertain", 0.0, "bad_witness")
        refs.append(np.median(f[near], axis=0))
    if float(_norm(refs[0] - refs[1])) < MIN_CONTRAST:
        return verdict("uncertain", 0.0, "no_contrast")
    flat = clean & (_edge(f, valid & ~ink) < EDGE_LIMIT)
    to_d, to_r = _norm(f - refs[0]), _norm(f - refs[1])
    donor = _face(flat & (to_d < to_r), points[0], radius)
    receiver = _face(flat & (to_r < to_d), points[1], radius)
    if donor.sum() < MIN_FACE or receiver.sum() < MIN_FACE:
        return verdict("uncertain", 0.0, "small_face", donor, receiver)
    faces = donor, receiver
    reach = max(3.0, 2 * pen + 2)
    if _distance_to(donor)[mask].min() > reach:
        return verdict("separate", 0.0, "detached_from_donor", *faces)
    if _distance_to(receiver)[mask].min() > reach:
        return verdict("uncertain", 0.0, "no_receiver_contact", *faces)
    n, labels = cv2.connectedComponents(_u8(~ink), connectivity=4)
    home = labels == int(np.bincount(labels[mask & ~ink], minlength=n).argmax())
    if not np.any(home & (donor | receiver)):
        return verdict("separate", 0.0, "closed_outline", *faces)
    if cv2.distanceTransform(_u8(mask), cv2.DIST_L2, 5).max() <= 1.0:
        return verdict("separate", 0.0, "antialias_fringe", *faces)
    ring = _grow(mask, int(np.ceil(reach))) & ~mask
    if np.count_nonzero(ring & receiver) <= np.count_nonzero(ring & donor):
        return verdict("uncertain", 0.0, "reversed_direction", *faces)
    near = _distance_to(mask) <= 2 * reach
    dy, dx = np.nonzero(donor & near)
    ry, rx = np.nonzero(receiver & near)
    normal = np.array([rx.mean() - dx.mean(), ry.mean() - dy.mean()]) if dx.size and rx.size else np.zeros(2)
    if float(_norm(normal)) < 1.0:
        normal = np.subtract(points[1], points[0]).astype(np.float64)
    normal = normal / float(_norm(normal))
    codes = np.zeros(shape, np.int8)
    codes[donor], codes[receiver], codes[mask & valid & ~ink] = DONOR, RECEIVER, MASK
    kinds = [k for k in _profiles(codes, f, ink, mask, normal, pen, reach) if k is not None]
    if len(kinds) < MIN_PROFILES:
        return verdict("uncertain", 0.0, "too_few_profiles", *faces)
    tally, total = Counter(kinds), len(kinds)
    support = tally["spill"] / total
    if support >= SPILL_SHARE:
        return verdict("spill", support, "consistent_profiles", *faces)
    if sum(tally[k] for k in AGAINST) / total >= AGAINST_SHARE:
        return verdict("separate", support, max(AGAINST, key=tally.__getitem__), *faces)
    if tally["reversed"] / total >= REVERSED_SHARE:
        return verdict("uncertain", support, "reversed_direction", *faces)
    return verdict("uncertain", support, "mixed_profiles", *faces)
