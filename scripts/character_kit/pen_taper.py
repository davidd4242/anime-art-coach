"""Detect active pen tapering vs. blunt truncation at occlusion junctions."""

import numpy as np


def taper_vote(ink, centre, normal, span) -> bool:
    """Return True only when clear far-to-near stroke tapering is observed."""
    mask, sp = np.asarray(ink, dtype=bool), float(span)
    if mask.ndim != 2 or mask.size == 0 or not np.isfinite(sp) or sp <= 0.0:
        return False
    cx, cy = (np.asarray(v, dtype=np.float64).ravel() for v in centre)
    nx, ny = (np.asarray(v, dtype=np.float64).ravel() for v in normal)
    if not (cx.size and cx.size == cy.size == nx.size == ny.size):
        return False
    norm = np.hypot(nx, ny)
    good = np.isfinite(cx) & np.isfinite(cy) & np.isfinite(norm) & (norm > 1e-6)
    if not np.any(good):
        return False
    cx, cy, nx, ny = cx[good], cy[good], nx[good] / norm[good], ny[good] / norm[good]
    tx, ty, (h, w) = -ny, nx, mask.shape
    n_pts, du, step = cx.size, 0.5, max(1.0, 0.3 * sp)
    dists = np.arange(1, 11, dtype=np.float64) * step
    max_w, half = 1.9 * sp + 1.5, int(np.ceil((1.9 * sp + 2.5) / du))
    n_u = 2 * half + 1
    u_offs = (np.arange(n_u, dtype=np.float64) - half) * du
    cols, rows = np.arange(n_u)[None, :], np.arange(n_pts)
    snap_m = min(half, round(max(1.0, min(step + 0.5, 0.7 * sp + 1.0)) / du))
    snap_d, max_shift = np.abs(np.arange(-snap_m, snap_m + 1)), max(1.25, 0.9 * step)

    for sign in (1.0, -1.0):
        widths = np.zeros((n_pts, 10), dtype=np.float64)
        valids, bars, oobs = (np.zeros((n_pts, 10), dtype=bool) for _ in range(3))
        u_trk, active = np.zeros(n_pts, dtype=np.float64), np.zeros(n_pts, dtype=bool)
        for k, d_k in enumerate(dists):
            ax, ay = cx + sign * d_k * nx + u_trk * tx, cy + sign * d_k * ny + u_trk * ty
            sx = np.floor(ax[:, None] + tx[:, None] * u_offs + 0.5).astype(np.intp)
            sy = np.floor(ay[:, None] + ty[:, None] * u_offs + 0.5).astype(np.intp)
            oob = (sx < 0) | (sx >= w) | (sy < 0) | (sy >= h)
            on = np.zeros_like(oob)
            on[~oob] = mask[sy[~oob], sx[~oob]]
            oobs[:, k] = oob[:, half]
            # Locally re-acquire slanted strokes without jumping to parallel lines.
            seed = np.full(n_pts, half, dtype=np.intp)
            need = np.flatnonzero(active & ~on[:, half])
            if need.size:
                win = on[need, half - snap_m : half + snap_m + 1]
                has = win.any(axis=1)
                if np.any(has):
                    seed[need[has]] = half - snap_m + np.where(win[has], snap_d, snap_m + 1).argmin(axis=1)
            # Measure only the contiguous run around seed along the tangent.
            hit, off = on[rows, seed], ~on
            rc, lc = off & (cols >= seed[:, None]), off & (cols <= seed[:, None])
            rh, lh = rc.any(axis=1), lc.any(axis=1)
            ri, li = (
                np.where(rh, rc.argmax(axis=1), n_u),
                np.where(lh, n_u - 1 - lc[:, ::-1].argmax(axis=1), -1),
            )
            rw, sh = np.where(hit, (ri - li - 1) * du, 0.0), (0.5 * (li + ri) - half) * du
            clip = oob[rows, np.clip(li, 0, n_u - 1)] | oob[rows, np.clip(ri, 0, n_u - 1)]
            wide = hit & (~lh | ~rh | (rw > max_w) | ((d_k <= 0.75 * sp) & (rw > 1.5 * sp)))
            ok = hit & lh & rh & ~clip & ~wide & (~active | (np.abs(sh) <= max_shift))
            widths[:, k], valids[:, k], bars[:, k] = rw, ok, wide
            u_trk, active = np.where(ok, u_trk + sh, u_trk), active | ok
        # Evaluate each candidate ray independently so empty sections never dilute tips.
        for i in np.flatnonzero(valids.sum(axis=1) >= 3):
            k0 = int(valids[i].argmax())
            if dists[k0] > max(3.5, 1.35 * sp) or np.sum(~valids[i, :k0] & ~bars[i, :k0]) > 1:
                continue
            tail = ~valids[i, k0:]
            ln = int(tail.argmax()) if tail.any() else 10 - k0
            if ln < 4 and not (ln == 3 and k0 + ln < 10 and oobs[i, k0 + ln]):
                continue
            p = widths[i, k0 : k0 + ln]
            wf = float(np.median(p[max(2, ln - 3) :]))
            if (
                wf >= max(1.5, 0.55 * sp)
                and p[0] <= 0.68 * wf
                and p[1] <= 0.85 * wf
                and p[0] + p[1] <= 1.44 * wf
                and wf - p[0] >= max(0.85, 0.28 * sp)
                and p[1] >= p[0] - 0.5
                and float(np.min(np.diff(p))) >= -max(0.75, 0.2 * wf)
                and float(np.max(p)) <= 1.3 * wf
            ):
                return True
    return False
