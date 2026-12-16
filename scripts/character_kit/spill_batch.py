"""Merge independent local colour repairs into one full image.

Only real changes relative to the source are composed. Two edits that ask
for different RGBA values at one pixel are both rejected, together with
every other edit they disagree with; the verdict does not depend on order.
Edits that agree on a shared pixel may both stand. All work is done per
box, so many small repairs never allocate full-image masks.
"""

from __future__ import annotations

import numpy as np


def _int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _source(source, locked):
    if (
        not isinstance(source, np.ndarray)
        or source.dtype != np.uint8
        or source.ndim != 3
        or source.shape[2] != 4
        or not source.size
    ):
        raise ValueError("source must be non-empty uint8 HxWx4")
    if locked is not None and (
        not isinstance(locked, np.ndarray) or locked.dtype != np.bool_ or locked.shape != source.shape[:2]
    ):
        raise ValueError("locked must be a full-size bool array or None")


def _edit(source, locked, item, seen):
    """Validate one edit and return (key, box, changed, paint) in local coordinates."""
    if not isinstance(item, (tuple, list)) or len(item) != 4:
        raise ValueError("Each edit is (key, box, paint, allow)")
    key, box, paint, allow = item
    if not isinstance(key, str) or not key:
        raise ValueError("Edit keys must be non-empty strings")
    if key in seen:
        raise ValueError(f"Duplicate edit key: {key}")
    seen.add(key)
    if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(_int(v) for v in box):
        raise ValueError(f"{key}: box must be four integers (l, t, r, b)")
    l, t, r, b = (int(v) for v in box)
    h, w = source.shape[:2]
    if not (0 <= l < r <= w and 0 <= t < b <= h):
        raise ValueError(f"{key}: box lies outside the image")
    if not isinstance(paint, np.ndarray) or paint.dtype != np.uint8 or paint.shape != (b - t, r - l, 4):
        raise ValueError(f"{key}: paint must be uint8 RGBA of the box size")
    if not isinstance(allow, np.ndarray) or allow.dtype != np.bool_ or allow.shape != (b - t, r - l):
        raise ValueError(f"{key}: allow must be bool of the box size")
    before = source[t:b, l:r]
    changed = np.any(paint != before, axis=2)
    if np.any(changed & ~allow):
        raise ValueError(f"{key}: changes pixels outside its permission")
    if np.any(changed & (paint[..., 3] != before[..., 3])):
        raise ValueError(f"{key}: changes alpha")
    if locked is not None and np.any(changed & locked[t:b, l:r]):
        raise ValueError(f"{key}: changes a locked pixel")
    return key, (l, t, r, b), changed, paint


def _disagree(a, b):
    """True when two edits change one pixel to different RGBA values."""
    (_, (la, ta, ra, ba), ca, pa), (_, (lb, tb, rb, bb), cb, pb) = a, b
    left, top, right, bottom = max(la, lb), max(ta, tb), min(ra, rb), min(ba, bb)
    if left >= right or top >= bottom:
        return False
    sa = np.s_[top - ta : bottom - ta, left - la : right - la]
    sb = np.s_[top - tb : bottom - tb, left - lb : right - lb]
    both = ca[sa] & cb[sb]
    return bool(np.any(both & np.any(pa[sa] != pb[sb], axis=2)))


def combine(source, edits, *, locked=None):
    """Compose the agreed edits. Returns (result, report); inputs are not modified.

    report = {"accepted": sorted keys, "conflicts": sorted keys, "changed": pixels}.
    An edit without real changes is accepted and contributes nothing.
    """
    _source(source, locked)
    if not isinstance(edits, (list, tuple)):
        raise ValueError("edits must be a list")  # noqa: TRY004
    seen = set()
    items = [_edit(source, locked, item, seen) for item in edits]
    # Pairwise test on the original set, so every party to a disagreement
    # leaves at once (A~C and B~C with A==B removes all three).
    rejected = set()
    for i, first in enumerate(items):
        if not first[2].any():
            continue
        for second in items[i + 1 :]:
            if second[2].any() and _disagree(first, second):
                rejected.update((first[0], second[0]))
    result = source.copy()
    for key, (l, t, r, b), changed, paint in items:
        if key not in rejected and changed.any():
            result[t:b, l:r][changed] = paint[changed]
    changed = int(np.count_nonzero(np.any(result != source, axis=2)))
    accepted = sorted(item[0] for item in items if item[0] not in rejected)
    return result, {"accepted": accepted, "conflicts": sorted(rejected), "changed": changed}
