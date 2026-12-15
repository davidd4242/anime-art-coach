"""Transverse cuff contour evidence for distinguishing socks from leg shadows."""

from __future__ import annotations

import numpy as np


def _chains(cols, step_px, ds, max_gap):
    dp = {}
    for k, runs in enumerate(cols):
        for j, run in enumerate(runs):
            lo, hi, mid, _ = run
            cur = [(k, *run)]
            for pk in range(max(0, k - max_gap - 1), k):
                tol = (0.75 * (k - pk) * step_px + 2.0) * ds
                for pj, (plo, phi, pmid, _) in enumerate(cols[pk]):
                    if max(0.0, lo - phi, plo - hi) <= tol and abs(mid - pmid) <= tol + 0.035:
                        cand = dp[(pk, pj)] + [(k, *run)]
                        if (len(cand), cand[-1][0] - cand[0][0]) > (len(cur), cur[-1][0] - cur[0][0]):
                            cur = cand
            dp[(k, j)] = cur
    return sorted(dp.values(), key=lambda c: (len(c), c[-1][0] - c[0][0]), reverse=True)


def cuff_supported(ink, trim, along, across, occupied, start, radius) -> bool:
    """Return True if a coherent interior transverse contour spans occupied near start."""
    ink, trim, occ = (np.asarray(a, dtype=bool) for a in (ink, trim, occupied))
    along, across = np.asarray(along, dtype=float), np.asarray(across, dtype=float)
    start, r = float(start), float(radius)
    if (
        r <= 0
        or occ.ndim != 2
        or min(occ.shape) < 2
        or len({ink.shape, trim.shape, along.shape, across.shape, occ.shape}) != 1
    ):
        return False
    band = occ & np.isfinite(along) & np.isfinite(across) & (np.abs(along - start) <= 0.18)
    grad = np.hypot(*np.gradient(along))[band]
    grad = grad[np.isfinite(grad)]
    if int(band.sum()) < 12 or grad.size == 0 or (ds := float(np.median(grad))) <= 1e-6:
        return False
    ys, xs = np.nonzero(band)
    s_b, u_b = along[ys, xs], across[ys, xs]
    sid = np.floor((s_b - (start - 0.18)) / max(2.5 * ds, 0.025)).astype(int)
    z_b, widths = np.full(s_b.shape, -1.0), []
    for si in np.unique(sid):
        m = sid == si
        u_lo = float(u_b[m].min())
        if (span := float(u_b[m].max()) - u_lo) * r >= 6.0:
            edge = min(0.22, max(2.5 / (span * r), 0.10))
            z_b[m] = ((u_b[m] - u_lo) / span - edge) / (1.0 - 2.0 * edge)
            widths.append(span * (1.0 - 2.0 * edge) * r)
    cue = ink | trim
    is_cue = cue[ys, xs] & (z_b >= 0.0) & (z_b <= 1.0)
    if not widths or (w_in := float(np.median(widths))) < 5.0 or not np.any(is_cue):
        return False
    k_bins = int(np.clip(int(w_in // 2.0), 4, 18))
    max_h, run_gap = min(0.16, max(0.05, 0.65 * float(np.ptp(s_b)))), max(2.5 * ds, 0.015)
    ci, sc, uc = np.minimum(k_bins - 1, (z_b[is_cue] * k_bins).astype(int)), s_b[is_cue], u_b[is_cue]
    cols = [[] for _ in range(k_bins)]
    for k in range(k_bins):
        if np.any(m := ci == k):
            idx = np.argsort(sc[m])
            sv, uv = sc[m][idx], uc[m][idx]
            sp = np.flatnonzero(np.diff(sv) > run_gap) + 1
            cols[k] = [
                (float(ss[0]), float(ss[-1]), float(np.median(ss)), float(np.median(uu)))
                for ss, uu in zip(np.split(sv, sp), np.split(uv, sp), strict=True)
                if float(ss[-1] - ss[0]) <= max_h
            ]
    pad, (h, w) = max(1, int(0.15 * k_bins)), band.shape
    min_hits, min_span = max(4, int(np.ceil(0.75 * k_bins))), int(np.ceil(0.80 * k_bins))
    in_mask = np.zeros_like(band)
    in_mask[ys[is_cue], xs[is_cue]] = True
    for ch in _chains(cols, w_in / k_bins, ds, max(1, min(2, round(0.14 * k_bins)))):
        span_k = ch[-1][0] - ch[0][0] + 1
        if (
            len(ch) < min_hits
            or span_k < min_span
            or len(ch) / span_k < 0.80
            or ch[0][0] > pad
            or ch[-1][0] < k_bins - 1 - pad
        ):
            continue
        cs, cu = np.array([c[3] for c in ch]), np.array([c[4] for c in ch])
        u0 = cu - cu.mean()
        if abs(float(np.median(cs)) - start) > 0.10 or np.ptp(u0) < 1e-4:
            continue
        lin = np.polyfit(u0, cs, 1)
        poly = np.polyfit(u0, cs, 2) if len(ch) >= 5 else lin
        pred = np.polyval(poly, u0)
        if abs(lin[0]) > 0.85 * ds * r or float(np.sqrt(np.mean((cs - pred) ** 2))) > max(2.2 * ds, 0.018):
            continue
        if float(np.ptp(pred - np.polyval(lin, u0))) > max(0.35 * r * ds, 0.06):
            continue
        half_h = max(3.0 * ds, 0.5 * float(np.median([c[2] - c[1] for c in ch])) + 2.0 * ds)
        on_curve = band & cue & (np.abs(along - np.polyval(poly, across - cu.mean())) <= half_h)
        if int((on_in := in_mask & on_curve).sum()) < 4:
            continue
        p = np.pad(on_curve, 1)
        nbrs = sum(p[dy : dy + h, dx : dx + w] for dy in range(3) for dx in range(3) if dy != 1 or dx != 1)
        if float(np.mean(nbrs[on_in] >= 1)) >= 0.85 and float(np.mean(nbrs[on_in] >= 2)) >= 0.55:
            return True
    return False
