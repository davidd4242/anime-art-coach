"""Estimate the lit colour of each contiguous visible pigment, without recolouring it."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import find_objects
from skimage.measure import label

from . import paint_surfaces
from . import reading_paint as paint
from . import visible_parts as parts

PALE, SKIN, WARM, COOL, GOLD, GREEN = range(1, 7)


def pigment_codes(lab, material):
    """Separate seams between solid pigments before estimating illumination.

    Only hue families with a broad angular margin are distinguished. The
    absolute skin palette is never fixed, and its warm shadows stay with it.
    """
    light, a, b = np.moveaxis(lab, 2, 0)
    chroma = cv2.magnitude(a, b)
    code = np.full(material.shape, WARM, "u1")
    code[-b > np.abs(a)] = COOL
    code[b > np.abs(a)] = GOLD
    code[-a >= np.abs(b)] = GREEN
    code[(chroma < 18) & (light > 60)] = PALE
    code[np.isin(material, [parts.FACE, parts.ARM, parts.LEG])] = SKIN
    return code


def pigment_ids(lab, material, owner, lock, solid):
    code = pigment_codes(lab, material)
    # Owner IDs already separate garments and skin. A different observed
    # strip of hair must not be allowed to set the reference of this one.
    band = np.where((material == parts.HAIR) & (lock != 0), 65536 + lock.astype("i4"), owner.astype("i4"))
    keys = band * 8 + code
    keys[~solid | (owner == 0)] = 0
    parent = np.where(keys > 0, band, 0)
    plateaus = paint_surfaces.plateaus(lab, parent)
    cc, _, inserts = plateaus[:3]
    keys[inserts[cc]] += int(keys.max()) + 1
    return label(keys, connectivity=1), code, parent, plateaus


def _lit_plane(x, y, light, use):
    """Robust upper quantile regression, regularised for narrow regions.

    The coordinates are centred and normalised. Reweight the asymmetric
    absolute residuals with a small quadratic band around zero.
    """
    samples = np.column_stack([np.ones(len(x)), x, y])
    idx = np.flatnonzero(use)
    idx = idx[:: max(1, (len(idx) + 8191) // 8192)]
    X = samples[idx]
    values = light[idx]
    coef = np.array([np.percentile(values, 80), 0.0, 0.0])
    for _ in range(8):
        error = values - np.einsum("ij,j->i", X, coef)
        weight = np.where(error > 0, 0.8, 0.2) / np.maximum(np.abs(error), 1.5)
        lhs = np.einsum("ni,n,nj->ij", X, weight, X)
        lhs[1, 1] += weight.sum() * 0.003
        lhs[2, 2] += weight.sum() * 0.003
        rhs = np.einsum("ij,i,i->j", X, weight, values)
        coef = np.linalg.solve(lhs, rhs)
    return np.einsum("ij,j->i", samples, coef)


def _matched_light(pixels, use, fallback):
    """Estimate a local lit quantile at neighbouring a*/b* values.

    This second reference discounts a brighter, differently coloured print.
    Bilinear lookup avoids bin seams on graded dyes.
    """
    u, v = np.clip(pixels[:, 1:] / 4 + 32, 0, 64).T
    L = np.rint(pixels[:, 0]).astype(int).clip(0, 100)
    x0, y0 = int(u.min()), int(v.min())
    u = u - x0
    v = v - y0
    w, h = int(u.max()) + 2, int(v.max()) + 2
    index = (np.rint(v).astype(int) * w + np.rint(u).astype(int)) * 101 + L
    count = np.bincount(index[use], minlength=w * h * 101).reshape(h, w, 101).astype("f")
    hist = cv2.GaussianBlur(count, (7, 7), 1.0, borderType=cv2.BORDER_CONSTANT)
    cdf = hist.cumsum(axis=2)
    mass = cdf[:, :, -1]
    peak = np.argmax(cdf >= 0.80 * mass[:, :, None], axis=2)
    values = np.where(mass >= 1.0, peak, fallback)
    x = u.astype(int)
    y = v.astype(int)
    tx = u - x
    ty = v - y
    return (1 - ty) * ((1 - tx) * values[y, x] + tx * values[y, x + 1]) + ty * (
        (1 - tx) * values[y + 1, x] + tx * values[y + 1, x + 1]
    )


def estimate(raw, planes):
    """Return a smooth lit lightness, threshold and evidence for each working pixel."""
    lab = cv2.cvtColor(raw[:, :, :3].astype("f") / 255.0, cv2.COLOR_RGB2Lab)
    light = lab[:, :, 0]
    owner = planes["part_id"]
    mat = planes["material"]
    solid = (raw[:, :, 3] >= 192) & (mat != parts.OUT) & (mat != parts.UNKNOWN)
    lab[~solid] = 0
    groups, codes, parent, plateaus = pigment_ids(lab, mat, owner, planes["lock_id"], solid)
    flat = np.zeros_like(light)
    threshold = np.zeros_like(light)
    sloped = np.zeros_like(light, bool)
    skin_a = np.zeros_like(light)
    match = np.zeros_like(light)
    floor = max(28, int(light.size * 0.000038))
    counts = np.bincount(groups.ravel())
    boxes = find_objects(groups)
    exclude = (planes["paint"] == paint.LINE) | (planes["paint"] == paint.HIGHLIGHT)
    for k in np.flatnonzero(counts >= floor):
        if not k:
            continue
        sl = boxes[k - 1]
        local = groups[sl] == k
        y, x = np.nonzero(local)
        use = ~exclude[sl][y, x]
        if use.sum() < max(16, 0.25 * len(x)):
            continue
        code = codes[sl][y[0], x[0]]
        values = light[sl][y, x]
        sample = values[use]
        q10, q50, q80, q92 = np.percentile(sample, [10, 50, 80, 92])
        lit = q80
        if code == SKIN:
            base = lab[sl][:, :, 1][y, x][use & (values >= q50)]
            skin_a[sl][local] = np.median(base)
            delta = 5.7
        elif code == PALE:
            delta = 4.5 if q80 > 94 else 6.5
        else:
            delta = 7.8
        span = max(np.ptp(x), np.ptp(y))
        if code not in (SKIN, PALE) and len(x) >= max(120, floor) and span >= 12 and q92 - q10 > 6:
            # A long dye gradient can cover many lightness levels. Limit
            # extrapolation to the pigment's own measured range.
            dx = (x - x.mean()) / max(0.15 * span, np.ptp(x), 1.0)
            dy = (y - y.mean()) / max(0.15 * span, np.ptp(y), 1.0)
            fit = _lit_plane(dx, dy, values, use)
            lit = np.clip(fit, q10, q92)
            if len(x) >= 256:
                comparable = _matched_light(lab[sl][y, x], use, q80)
                match[sl][local] = comparable
                lit = np.minimum(lit, comparable + 1.3)
            sloped[sl][local] = True
            delta = 5.6
        threshold[sl][local] = delta
        flat[sl][local] = lit
    votes = paint_surfaces.evidence(lab, parent, flat, threshold, match, plateaus)
    return {
        "lit": flat,
        "threshold": threshold,
        "sloped": sloped,
        "skin_a": skin_a,
        "steps": votes,
        "working_L": light,
    }
