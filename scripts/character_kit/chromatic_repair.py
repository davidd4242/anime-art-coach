"""Chroma-only estimate inside one material and one shade step.

estimate(lab, mask, valid, ink, pen, planes) keeps L* bit-exact and replaces a*/b* of the
candidate with a robust ridge fit (1, x, y, L*) of clean outside samples taken from the same
ink-bounded material and the same light/dark step of ``planes``. Fine a*/b* pigment grain that is
not explained by L* is carried over. Pixels without such evidence keep their values.
"""

from __future__ import annotations

import cv2
import numpy as np

MIN_SAMPLES = 10
LIGHT, DARK = 0.35, 0.65  # darkness limits of clean light / dark step samples
L_MARGIN = 5.0  # L* band around the candidate that a sample may come from
RIDGE = np.diag([0.0, 0.02, 0.02, 0.02])


def _check(lab, mask, valid, ink, pen, planes):
    if not isinstance(lab, np.ndarray) or lab.ndim != 3 or lab.shape[2] != 3:
        raise ValueError("lab must be an HxWx3 CIELAB array")
    if not np.issubdtype(lab.dtype, np.floating):
        raise ValueError("lab must be floating point")
    shape = lab.shape[:2]
    for name, a in (("mask", mask), ("valid", valid), ("ink", ink)):
        if not isinstance(a, np.ndarray) or a.dtype != np.bool_ or a.shape != shape:
            raise ValueError(f"{name} must be a bool array of shape {shape}")
    if isinstance(pen, (bool, np.bool_)) or not isinstance(pen, (int, float, np.integer, np.floating)):
        raise ValueError("pen must be a positive stroke width")  # noqa: TRY004 - observation contract
    if not np.isfinite(pen) or pen <= 0:
        raise ValueError("pen must be a positive finite stroke width")
    if not np.isfinite(lab[valid]).all():
        raise ValueError("lab has non-finite visible values")
    if not isinstance(planes, dict) or not isinstance(planes.get("supported"), (bool, np.bool_)):
        raise ValueError("planes must be a shade_planes.analyse result")  # noqa: TRY004 - observation contract
    if not planes["supported"]:
        return None
    dark = planes.get("darkness")
    if not isinstance(dark, np.ndarray) or dark.shape != shape or not np.isfinite(dark).all():
        raise ValueError("planes.darkness must be a finite HxW map")
    return np.clip(dark.astype(np.float32), 0.0, 1.0)


def _fit(features, ab):
    """Robust ridge fit of a*/b*; returns (coef 4x2, sigma, low, high) or None."""
    med = np.median(ab, axis=0)
    r = np.sqrt(np.sum((ab - med) ** 2, axis=1))
    keep = r <= max(6.0, 3.0 * 1.4826 * float(np.median(r)))  # drop leaked other dyes
    if keep.sum() < MIN_SAMPLES:
        return None
    design = np.concatenate([np.ones((len(ab), 1)), features], axis=1)[keep]
    sample = ab[keep]
    w = np.ones(len(sample))
    for _ in range(4):
        mat = np.einsum("im,in,i->mn", design, design, w) + RIDGE * w.sum()
        coef = np.linalg.solve(mat, np.einsum("ij,ik,i->jk", design, sample, w))
        err = np.sqrt(np.sum((sample - np.einsum("ij,jk->ik", design, coef)) ** 2, axis=1))
        w = 1.0 / (1.0 + (err / 2.5) ** 2)
    return coef, float(np.median(err)), sample.min(axis=0) - 2.0, sample.max(axis=0) + 2.0


def _smooth(values, domain, g):
    """Normalised Gaussian mean of ``values`` over ``domain`` only."""
    m = domain.astype(np.float32)
    den = np.maximum(cv2.GaussianBlur(m, (0, 0), g), 1e-6)
    return cv2.GaussianBlur(np.where(domain, values, 0.0).astype(np.float32), (0, 0), g) / den


def estimate(lab, mask, valid, ink, pen, planes) -> dict:
    """Return {supported, restored (HxWx3 float32 Lab), score 0..1, reason}; inputs untouched."""
    darkness = _check(lab, mask, valid, ink, pen, planes)
    pen = float(pen)
    out = np.array(lab, dtype=np.float32, copy=True)

    def answer(ok, score, reason):
        return {
            "supported": bool(ok),
            "restored": out,
            "score": float(np.clip(score, 0, 1)),
            "reason": reason,
        }

    work = mask & valid & ~ink
    if not mask.any():
        return answer(False, 0.0, "empty_mask")
    if not work.any():
        return answer(False, 0.0, "nothing_writable")
    reach = int(np.clip(round(5 * pen + 4), 6, 24))
    d = cv2.distanceTransform(np.uint8(~mask), cv2.DIST_L2, 5)
    ring = (d > 1.2) & (d <= reach) & valid & ~ink
    if ink.any():
        ring &= cv2.distanceTransform(np.uint8(~ink), cv2.DIST_L2, 5) > max(1.0, 0.5 * pen) + 0.5
    _, material = cv2.connectedComponents(np.uint8(~ink), connectivity=4)
    L = lab[..., 0].astype(np.float64)
    ab = lab[..., 1:].astype(np.float64)
    yy, xx = np.indices(mask.shape, dtype=np.float64)
    cy, cx = yy[mask].mean(), xx[mask].mean()
    if darkness is None:
        tiers = [(np.ones(mask.shape), np.ones(mask.shape, bool))]
    else:
        t = np.clip((darkness - LIGHT) / (DARK - LIGHT), 0.0, 1.0).astype(np.float64)
        tiers = [(1.0 - t, darkness < LIGHT), (t, darkness > DARK)]
    g = max(1.0, pen)
    acc = np.zeros(mask.shape + (2,))
    need = np.zeros(mask.shape)
    have = np.zeros(mask.shape)
    sigmas, used = [], 0
    for label in np.unique(material[work]):
        same = material == label
        for weight, clean in tiers:
            tgt = work & same & (weight > 0)
            if not tgt.any():
                continue
            need[tgt] += weight[tgt]
            lt = L[tgt]
            lo, hi = np.percentile(lt, 2) - L_MARGIN, np.percentile(lt, 98) + L_MARGIN
            smp = ring & same & clean & (L >= lo) & (L <= hi)
            if smp.sum() < MIN_SAMPLES:
                continue  # no clean evidence of this material and step
            lref = float(lt.mean())

            def feats(sel, lref=lref):
                return np.stack(
                    [(xx[sel] - cx) / reach, (yy[sel] - cy) / reach, (L[sel] - lref) / 10.0], axis=1
                )

            fit = _fit(feats(smp), ab[smp])
            if fit is None:
                continue
            coef, sigma, low, high = fit
            base = np.concatenate([np.ones((int(tgt.sum()), 1)), feats(tgt)], axis=1)
            pred = np.clip(np.einsum("ij,jk->ik", base, coef), low, high)
            # Keep the candidate's own fine grain, minus what L* already explains.
            dl = (L - _smooth(L, tgt, g))[tgt] / 10.0
            grain = np.stack(
                [(ab[..., k] - _smooth(ab[..., k], tgt, g))[tgt] - coef[3, k] * dl for k in (0, 1)], 1
            )
            limit = max(1.5, 3.0 * sigma)
            pred += np.clip(grain, -limit, limit)
            acc[tgt] += weight[tgt, None] * pred
            have[tgt] += weight[tgt]
            sigmas.append(sigma)
            used += int(smp.sum())
    done = work & (need > 0) & (have >= need - 1e-6)
    if not done.any():
        return answer(False, 0.0, "no_clean_samples")
    new_ab = acc[done] / have[done, None]
    sigma = float(np.median(sigmas))
    shift = np.sqrt(np.sum((new_ab - ab[done]) ** 2, axis=1))
    if float(np.median(shift)) < max(2.0, 2.5 * sigma):
        return answer(False, 0.0, "chroma_consistent")
    out[done, 1:] = new_ab.astype(np.float32)
    coverage = float(done.sum()) / float(work.sum())
    score = coverage * min(1.0, used / 40.0) / (1.0 + sigma / 2.0)
    if darkness is not None:
        score *= 0.5 + 0.5 * float(np.clip(planes.get("score") or 0.0, 0.0, 1.0))
    return answer(True, score, "restored" if coverage >= 0.999 else "partial")
