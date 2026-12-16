"""Follow faint tapering tails of an existing stained stroke using local geometry and structure tensor."""

from __future__ import annotations

import itertools
import math
from typing import Any

import cv2
import numpy as np

_CROSS4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_BOX8 = np.ones((3, 3), dtype=np.uint8)


def _norm(arr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(arr * arr, axis=-1))


def _disk(r: int) -> np.ndarray:
    k = 2 * max(1, int(r)) + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _empty(shape: tuple[int, int], reason: str, axis: list[list[int]] | None = None) -> dict[str, Any]:
    return {
        "extra": np.zeros(shape, dtype=bool),
        "score": 0.0,
        "axis": [] if axis is None else axis,
        "reason": reason,
    }


def _fit_host(
    lab: np.ndarray, mask: np.ndarray, valid: np.ndarray, ink: np.ndarray, pen: float
) -> tuple[np.ndarray, float] | None:
    """Fit a robust linear Lab plane to clean surrounding host pixels without BLAS matmul."""
    r_in = max(1, round(0.6 * pen))
    r_out = max(4, round(3.2 * pen))
    inner = cv2.dilate(mask.astype(np.uint8), _disk(r_in)) > 0
    ring = valid & ~ink & (cv2.dilate(mask.astype(np.uint8), _disk(r_out)) > 0) & ~inner
    if int(ring.sum()) < 10:
        ring = valid & ~ink & (cv2.dilate(mask.astype(np.uint8), _disk(r_out * 2)) > 0) & ~mask
    if int(ring.sum()) < 8:
        return None

    pts = lab[ring]
    cands = pts[:: max(1, len(pts) // 12)][:16]
    samp = pts[:: max(1, len(pts) // 128)]
    d2 = np.sum((samp[:, None, :] - cands[None, :, :]) ** 2, axis=2)
    mode = cands[int(np.sum(1.0 / (1.0 + d2 / 16.0), axis=0).argmax())]
    near_mode = ring & (_norm(lab - mode) < 8.0)
    use = near_mode if int(near_mode.sum()) >= 8 else ring

    yy, xx = np.indices(mask.shape, dtype=np.float64)
    cy, cx = float(yy[mask].mean()), float(xx[mask].mean())
    dx, dy = xx - cx, yy - cy
    ux, uy, uv = dx[use], dy[use], lab[use].astype(np.float64)
    w = 1.0 / (1.0 + (_norm(lab[use] - mode).astype(np.float64) / 3.0) ** 2)

    coef = np.zeros((3, 3), dtype=np.float64)
    for _ in range(2):
        sw = float(np.sum(w))
        if sw <= 1e-9:
            return None
        reg = 8.0 * sw
        m00, m01, m02 = sw, float(np.sum(w * ux)), float(np.sum(w * uy))
        m11 = float(np.sum(w * ux * ux)) + reg
        m12 = float(np.sum(w * ux * uy))
        m22 = float(np.sum(w * uy * uy)) + reg
        c00, c01, c02 = m11 * m22 - m12 * m12, m02 * m12 - m01 * m22, m01 * m12 - m02 * m11
        c11, c12, c22 = m00 * m22 - m02 * m02, m01 * m02 - m00 * m12, m00 * m11 - m01 * m01
        det = m00 * c00 + m01 * c01 + m02 * c02
        if abs(det) <= 1e-12:
            coef[0] = np.median(uv, axis=0)
            coef[1:] = 0.0
            break
        r0 = np.sum(w[:, None] * uv, axis=0)
        r1 = np.sum((w * ux)[:, None] * uv, axis=0)
        r2 = np.sum((w * uy)[:, None] * uv, axis=0)
        coef[0] = (c00 * r0 + c01 * r1 + c02 * r2) / det
        coef[1] = (c01 * r0 + c11 * r1 + c12 * r2) / det
        coef[2] = (c02 * r0 + c12 * r1 + c22 * r2) / det
        pred = coef[0] + ux[:, None] * coef[1] + uy[:, None] * coef[2]
        err = _norm(uv - pred)
        w = 1.0 / (1.0 + (err / 2.5) ** 2)

    field = (coef[0] + dx[:, :, None] * coef[1] + dy[:, :, None] * coef[2]).astype(np.float32)
    noise = float(np.median(_norm(lab[use] - field[use])))
    return field, noise


def _cell(val: float) -> int:
    return math.floor(val + 0.5)


def _geodesic_8(seed_mask: np.ndarray, domain: np.ndarray) -> np.ndarray:
    """8-connected geodesic step distance inside domain from seed_mask; -1 outside."""
    dist = np.full(domain.shape, -1, dtype=np.int32)
    front = (seed_mask & domain).astype(np.uint8)
    if not front.any():
        return dist
    dist[front > 0] = 0
    dom_u8 = domain.astype(np.uint8)
    reached = front.copy()
    step = 0
    while True:
        step += 1
        nxt = cv2.dilate(front, _BOX8) & dom_u8 & (reached == 0)
        if not nxt.any():
            break
        dist[nxt > 0] = step
        reached |= nxt
        front = nxt
    return dist


def _spine_and_tangents(
    core: np.ndarray, dt: np.ndarray, half_w: float
) -> tuple[np.ndarray, tuple[float, float], tuple[float, float], float] | None:
    """Extract centered centerline spine and outward unit tangents at both ends of core."""
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    if n_cc < 2:
        return None
    best_id = 1 + int(np.argmax(stats[1:, 4]))
    main = cc == best_id
    if int(main.sum()) < 6:
        return None

    # Seed from deepest interior pixel, then launch geodesic wavefront from full end cap
    # so neither endpoint is skewed onto a single corner pixel.
    s_idx = int(np.argmax(np.where(main, dt, -1.0)))
    seed0 = np.zeros(main.shape, dtype=bool)
    seed0[np.unravel_index(s_idx, main.shape)] = True
    d1 = _geodesic_8(seed0, main)
    d1_max = int(d1.max())
    if d1_max < 2:
        return None

    q0_yx = np.unravel_index(int(np.argmax(d1)), main.shape)
    cap_tol = min(max(1, round(half_w)), max(0, d1_max // 3))
    cap_all = main & (d1 >= d1_max - cap_tol)
    _, cap_cc = cv2.connectedComponents(cap_all.astype(np.uint8), connectivity=8)
    cap_id = int(cap_cc[q0_yx])
    end0_cap = (cap_cc == cap_id) if cap_id > 0 else (d1 == d1_max)

    d2 = _geodesic_8(end0_cap, main)
    arc_len = int(d2.max())
    if arc_len < max(4, round(2.0 * half_w)):
        return None

    bin_w = max(1, round(max(1.0, 0.7 * half_w)))
    edges = list(range(0, arc_len + 1, bin_w))
    if len(edges) >= 2 and arc_len + 1 - edges[-1] < bin_w:
        edges[-1] = arc_len + 1
    else:
        edges.append(arc_len + 1)
    pts = []
    for start, hi in itertools.pairwise(edges):
        sel = main & (d2 >= start) & (d2 < hi)
        if sel.any():
            sy, sx = np.nonzero(sel)
            pts.append((float(sx.mean()), float(sy.mean())))
    if len(pts) < 3:
        return None
    spine = np.asarray(pts, dtype=np.float32)

    def _end_tangent(sub: np.ndarray) -> tuple[float, float]:
        # sub[0] is the tip; fit linear trend and orient outward toward sub[0].
        t = np.arange(len(sub), dtype=np.float32)
        tc = t - float(t.mean())
        denom = float(np.sum(tc * tc))
        if denom > 1e-6:
            vx = float(np.sum(tc * (sub[:, 0] - float(sub[:, 0].mean())))) / denom
            vy = float(np.sum(tc * (sub[:, 1] - float(sub[:, 1].mean())))) / denom
        else:
            vx, vy = float(sub[0, 0] - sub[-1, 0]), float(sub[0, 1] - sub[-1, 1])
        # Outward points from interior (large t) toward tip (t=0), so negate (vx, vy).
        vx, vy = -vx, -vy
        if vx * float(sub[0, 0] - sub[-1, 0]) + vy * float(sub[0, 1] - sub[-1, 1]) < 0.0:
            vx, vy = -vx, -vy
        mag = float(np.hypot(vx, vy))
        return (vx / mag, vy / mag) if mag > 1e-6 else (1.0, 0.0)

    k = min(len(spine), max(3, round(6.0 / bin_w) + 1))
    tan0 = _end_tangent(spine[:k])
    tan1 = _end_tangent(spine[-k:][::-1])
    return spine, tan0, tan1, float(arc_len)


def _structure_tensor(
    strength: np.ndarray, ink: np.ndarray, half_w: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return minor-eigenvector tangent field (tx, ty), coherence, and major eigenvalue.

    Compresses stain amplitude and excludes ink via normalized blur so longitudinal
    core-to-tail steps or approaching ink lines are not misread as transverse edges.
    """
    sigma_d = float(np.clip(0.5 * half_w, 0.7, 1.8))
    sigma_i = float(np.clip(1.2 * half_w, 1.5, 4.0))
    comp = (strength / (strength + 0.18)).astype(np.float32)
    w_free = (~ink).astype(np.float32)
    w_blur = np.maximum(cv2.GaussianBlur(w_free, (0, 0), sigma_d), 1e-6)
    sm = cv2.GaussianBlur(comp * w_free, (0, 0), sigma_d) / w_blur
    gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3, scale=0.25)
    gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3, scale=0.25)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma_i)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma_i)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma_i)
    diff = jxx - jyy
    rad = np.sqrt(diff * diff + 4.0 * jxy * jxy)
    lam1 = 0.5 * (jxx + jyy + rad)
    lam2 = 0.5 * (jxx + jyy - rad)
    ang = 0.5 * np.arctan2(2.0 * jxy, diff) + 0.5 * np.pi
    tx, ty = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    coh = ((lam1 - lam2) / np.maximum(lam1 + lam2, 1e-6)).astype(np.float32)
    return tx, ty, coh, lam1.astype(np.float32)


def _step_blocked(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    ink: np.ndarray,
    valid: np.ndarray,
) -> tuple[bool, bool]:
    """Walk consecutive cells, including orthogonal neighbours of diagonal steps."""
    h, w = ink.shape
    last = None
    steps = max(1, math.ceil(2 * max(abs(x1 - x0), abs(y1 - y0))))
    for step in range(steps + 1):
        t = step / steps
        x, y = math.floor(x0 + t * (x1 - x0) + 0.5), math.floor(y0 + t * (y1 - y0) + 0.5)
        if not (0 <= x < w and 0 <= y < h):
            return True, False
        if ink[y, x] or not valid[y, x]:
            return True, bool(ink[y, x])
        if last:
            px, py = last
            if x != px and y != py and (ink[py, x] or ink[y, px] or not valid[py, x] or not valid[y, px]):
                return True, bool(ink[py, x] or ink[y, px])
        last = x, y
    return False, False


def _trace_end(
    start_xy: tuple[float, float],
    init_u: tuple[float, float],
    core: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    ink: np.ndarray,
    tail_ok: np.ndarray,
    alpha: np.ndarray,
    strength: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    coh: np.ndarray,
    lam1: np.ndarray,
    half_w: float,
    max_ext: int,
) -> tuple[np.ndarray, list[list[int]], list[float], bool]:
    """Trace one tapering stroke tail conservatively from start_xy along init_u."""
    h, w = mask.shape
    cx, cy = start_xy
    ux, uy = init_u
    ux0, uy0 = ux, uy
    out_mask = np.zeros((h, w), dtype=bool)
    pts: list[list[int]] = []
    aligns: list[float] = []
    blocked_ink = False

    # Step outward in half-pixel increments so exit never skips the first non-mask cell.
    exited = False
    for _ in range(math.ceil(2.0 * (half_w + 4.0))):
        nx, ny = cx + 0.5 * ux, cy + 0.5 * uy
        blk, hit_ink = _step_blocked(cx, cy, nx, ny, ink, valid)
        if blk:
            return out_mask, pts, aligns, hit_ink
        ix, iy = _cell(nx), _cell(ny)
        cx, cy = nx, ny
        if not mask[iy, ix]:
            exited = True
            break
    if not exited:
        return out_mask, pts, aligns, False

    exit_x, exit_y = cx, cy
    w_search = max(2, math.ceil(min(1.35 * half_w, 5.0)))
    max_width = max(3.5, 2.2 * half_w + 2.0)
    min_alpha_seen = 1.0
    history: list[tuple[float, float]] = [(cx - 0.5 * ux, cy - 0.5 * uy)]
    step_len = 0.75
    max_steps = max(1, math.ceil(max_ext / step_len))
    prev_slice = np.zeros((h, w), dtype=bool)

    for step in range(max_steps):
        nx, ny = (cx, cy) if step == 0 else (cx + step_len * ux, cy + step_len * uy)
        if step > 0:
            blk, hit_ink = _step_blocked(cx, cy, nx, ny, ink, valid)
            if blk:
                blocked_ink = hit_ink
                break
        ix, iy = _cell(nx), _cell(ny)
        if ix < 0 or ix >= w or iy < 0 or iy >= h or not valid[iy, ix] or mask[iy, ix]:
            break
        if ink[iy, ix]:
            blocked_ink = True
            break

        # Sample contiguous normal cross-section around (nx, ny), stopping at ink/host/mask.
        vx, vy = -uy, ux
        pos_pts: list[tuple[float, int, int, float]] = []
        for sign in (-1, 1):
            px_n, py_n = nx, ny
            for r in range(1 if sign == 1 else 0, w_search + 1):
                off = sign * r
                qx, qy = nx + off * vx, ny + off * vy
                if r > 0:
                    blk_n, _ = _step_blocked(px_n, py_n, qx, qy, ink, valid)
                    if blk_n:
                        break
                sx, sy = _cell(qx), _cell(qy)
                if sx < 0 or sx >= w or sy < 0 or sy >= h or ink[sy, sx] or not valid[sy, sx] or mask[sy, sx]:
                    break
                px_n, py_n = qx, qy
                if not tail_ok[sy, sx]:
                    if r == 0:
                        continue
                    break
                pos_pts.append((float(off), sx, sy, float(strength[sy, sx])))

        if not pos_pts:
            break
        # Require at least one valid pixel close to the predicted centerline (prevents jumping lines).
        near_center = [p for p in pos_pts if abs(p[0]) <= max(1.5, 0.85 * half_w)]
        if not near_center:
            break
        offs = [p[0] for p in pos_pts]
        if (max(offs) - min(offs)) + 1.0 > max_width:
            break

        w_sum = sum(max(1e-4, p[3]) for p in near_center)
        shift_r = sum(p[0] * max(1e-4, p[3]) for p in near_center) / w_sum
        shift_r = float(np.clip(shift_r, -0.85, 0.85))
        rx, ry = nx + shift_r * vx, ny + shift_r * vy
        blk_r, _ = _step_blocked(nx, ny, rx, ry, ink, valid)
        if blk_r:
            break
        rix, riy = _cell(rx), _cell(ry)
        if mask[riy, rix]:
            break

        curr_alpha = float(np.median([float(alpha[p[2], p[1]]) for p in near_center]))
        if min_alpha_seen < 0.35 and curr_alpha > min_alpha_seen + 0.35 and curr_alpha > 0.65:
            break
        min_alpha_seen = min(min_alpha_seen, curr_alpha)

        # Check structure tensor for crossing lines and smooth tangent steering.
        # Only abort on transverse tensor when lateral stain support also widens (real crossing),
        # never on a narrow ribbon's longitudinal amplitude drop or approaching ink wall.
        tc = float(coh[riy, rix])
        tl = float(lam1[riy, rix])
        ttx, tty = float(tx[riy, rix]), float(ty[riy, rix])
        tdot = ttx * ux + tty * uy
        if tdot < 0.0:
            ttx, tty, tdot = -ttx, -tty, -tdot
        lateral_wide = max(offs) >= w_search or min(offs) <= -w_search
        if lateral_wide and tc > 0.45 and tl > 2e-4 and tdot < 0.65:
            break

        curr_slice = np.zeros((h, w), dtype=bool)
        for off_p, sx, sy, _ in pos_pts:
            if abs(off_p - shift_r) <= max(1.5, 1.25 * half_w):
                curr_slice[sy, sx] = True
        if prev_slice.any() and curr_slice.any():
            prev_adj = cv2.dilate(prev_slice.astype(np.uint8), _CROSS4) > 0
            if not np.any(curr_slice & prev_adj):
                curr_adj = cv2.dilate(curr_slice.astype(np.uint8), _CROSS4) > 0
                out_mask |= tail_ok & prev_adj & curr_adj
        out_mask |= curr_slice
        prev_slice = curr_slice
        if not pts or pts[-1] != [rix, riy]:
            pts.append([rix, riy])
        history.append((rx, ry))

        # Update tangent smoothly via chord + structure tensor, clamped to small per-step & total turn.
        chx, chy = rx - history[max(0, len(history) - 5)][0], ry - history[max(0, len(history) - 5)][1]
        cmag = float(np.hypot(chx, chy))
        bx, by = (chx / cmag, chy / cmag) if cmag > 1e-4 else (ux, uy)
        if tc > 0.35 and tl > 1e-4 and tdot >= 0.72:
            wt = 0.40 * tc
            nx_u = (1.0 - wt) * (0.65 * ux + 0.35 * bx) + wt * ttx
            ny_u = (1.0 - wt) * (0.65 * uy + 0.35 * by) + wt * tty
            aligns.append(tdot)
        else:
            nx_u = 0.70 * ux + 0.30 * bx
            ny_u = 0.70 * uy + 0.30 * by
            aligns.append(max(0.0, bx * ux + by * uy))
        nmag = float(np.hypot(nx_u, ny_u))
        if nmag > 1e-6:
            nx_u, ny_u = nx_u / nmag, ny_u / nmag
            # Limit single-step turn (<= ~18 deg) and cumulative turn (<= ~65 deg).
            if nx_u * ux + ny_u * uy >= 0.95 and nx_u * ux0 + ny_u * uy0 >= 0.42:
                ux, uy = nx_u, ny_u

        cx, cy = rx, ry

    # If the traced start is 1 px offset from core's end face, safely bridge via adjacent
    # non-ink tail_ok pixels right at the exit without ever crossing ink or host.
    if out_mask.any():
        core_adj = cv2.dilate(core.astype(np.uint8), _CROSS4) > 0
        if not np.any(out_mask & core_adj):
            out_adj = cv2.dilate(out_mask.astype(np.uint8), _CROSS4) > 0
            yy, xx = np.indices((h, w), dtype=np.float32)
            near_exit = np.hypot(xx - exit_x, yy - exit_y) <= max(2.5, half_w + 1.5)
            out_mask |= tail_ok & core_adj & out_adj & near_exit

    return out_mask, pts, aligns, blocked_ink


def follow(
    lab: np.ndarray, mask: np.ndarray, valid: np.ndarray, ink: np.ndarray, pen: float
) -> dict[str, Any]:
    """Extend faint tapering ends of an existing stained stroke mask without crossing ink or host."""
    lab_f = np.asarray(lab, dtype=np.float32)
    mask_b = np.asarray(mask, dtype=bool)
    valid_b = np.asarray(valid, dtype=bool)
    ink_b = np.asarray(ink, dtype=bool)
    pen_v = float(pen)

    if lab_f.ndim != 3 or lab_f.shape[2] != 3:
        raise ValueError("lab must have shape (H, W, 3)")
    h, w = lab_f.shape[:2]
    if mask_b.shape != (h, w) or valid_b.shape != (h, w) or ink_b.shape != (h, w):
        raise ValueError("mask, valid, and ink must match lab spatial shape")
    if not np.isfinite(pen_v) or pen_v <= 0.0:
        raise ValueError("pen must be positive and finite")

    core = mask_b & valid_b & ~ink_b
    if int(core.sum()) < 6:
        return _empty((h, w), "empty_mask")

    host_fit = _fit_host(lab_f, mask_b, valid_b, ink_b, pen_v)
    if host_fit is None:
        return _empty((h, w), "insufficient_host")
    field, noise = host_fit

    err = lab_f - field
    shift = np.median(err[core], axis=0).astype(np.float32)
    amp = float(np.sqrt(np.sum(shift * shift)))
    if amp < max(4.0, 3.0 * noise):
        return _empty((h, w), "no_stain_contrast")

    dt = cv2.distanceTransform(core.astype(np.uint8), cv2.DIST_L2, 5)
    half_w = float(np.clip(np.percentile(dt[core], 85), 1.0, max(6.0, 3.0 * pen_v)))
    geom = _spine_and_tangents(core, dt, half_w)
    if geom is None:
        return _empty((h, w), "not_elongated")
    spine, tan0, tan1, arc_len = geom
    core_axis = [[_cell(float(p[0])), _cell(float(p[1]))] for p in spine]

    alpha = np.sum(err * shift, axis=2) / (amp * amp)
    trans = _norm(err - alpha[:, :, None] * shift)
    alpha_min = max(0.11, min(0.28, (2.2 + 0.8 * noise) / amp))
    trans_max = min(8.0, 2.8 + noise + 0.14 * amp)
    tail_ok = valid_b & ~ink_b & ~mask_b & (alpha >= alpha_min) & (alpha <= 1.35) & (trans <= trans_max)

    sigma_t = max(3.5, 0.28 * amp + noise)
    strength = np.where(
        valid_b & ~ink_b,
        np.clip(alpha, 0.0, 1.35) * np.exp(-0.5 * (trans / sigma_t) ** 2),
        0.0,
    ).astype(np.float32)
    tx, ty, coh, lam1 = _structure_tensor(strength, ink_b, half_w)

    max_ext = round(np.clip(max(8.0 * pen_v, 4.0 * half_w + 6.0), 10.0, min(28.0, 0.85 * arc_len + 6.0)))
    m0, p0, a0, b0 = _trace_end(
        (float(spine[0, 0]), float(spine[0, 1])),
        tan0,
        core,
        mask_b,
        valid_b,
        ink_b,
        tail_ok,
        alpha,
        strength,
        tx,
        ty,
        coh,
        lam1,
        half_w,
        max_ext,
    )
    m1, p1, a1, b1 = _trace_end(
        (float(spine[-1, 0]), float(spine[-1, 1])),
        tan1,
        core,
        mask_b,
        valid_b,
        ink_b,
        tail_ok,
        alpha,
        strength,
        tx,
        ty,
        coh,
        lam1,
        half_w,
        max_ext,
    )

    extra = (m0 | m1) & valid_b & ~ink_b & ~mask_b
    # Diagonal sampling can leave the last cross-section one grid corner
    # short of the body. Complete only a supported, uninked orthogonal step.
    # Never connect across a diagonal wall by switching to 8-connectivity.
    if extra.any():
        known = np.uint8(extra | core)
        lateral = cv2.dilate(known, np.ones((1, 3), "u1")) > 0
        vertical = cv2.dilate(known, np.ones((3, 1), "u1")) > 0
        near_trace = cv2.dilate(extra.astype("u1"), _CROSS4) > 0
        extra |= tail_ok & lateral & vertical & near_trace
        touch = extra & (cv2.dilate(core.astype(np.uint8), _CROSS4) > 0)
        if not touch.any():
            extra[:] = False
        else:
            _, cc = cv2.connectedComponents(extra.astype(np.uint8), connectivity=4)
            keep_ids = np.unique(cc[touch])
            keep_ids = keep_ids[keep_ids > 0]
            extra = np.isin(cc, keep_ids)

    raw_axis = list(reversed(p0)) + core_axis + p1
    axis: list[list[int]] = []
    for pt in raw_axis:
        clamped = [int(np.clip(pt[0], 0, w - 1)), int(np.clip(pt[1], 0, h - 1))]
        if not axis or axis[-1] != clamped:
            axis.append(clamped)

    steps = len(p0) + len(p1)
    if int(extra.sum()) < max(3, round(pen_v)) or steps < 2:
        reason = "blocked_by_ink" if (b0 or b1) else "no_tail_support"
        return _empty((h, w), reason, axis=axis)

    aligns = a0 + a1
    mean_align = float(np.mean(aligns)) if aligns else 0.75
    s_len = float(np.clip(steps / max(6.0, 3.0 * pen_v), 0.2, 1.0))
    s_align = float(np.clip((mean_align - 0.65) / 0.35, 0.0, 1.0))
    s_fit = float(np.clip(1.0 - float(np.median(trans[extra])) / max(trans_max, 1e-5), 0.1, 1.0))
    s_sig = float(np.clip(float(np.median(alpha[extra])) / 0.45, 0.25, 1.0))
    score = float(np.clip(0.30 * s_len + 0.25 * s_align + 0.25 * s_fit + 0.20 * s_sig, 0.0, 1.0))
    return {"extra": extra, "score": score, "axis": axis, "reason": "tail_extended"}
