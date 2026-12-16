"""Same-material light/shadow plane estimation strictly outside a candidate mask.

Single entry point ``analyse(lab, mask, valid, ink, pen) -> dict``.
Never reads ``lab[mask]``: all colour prototypes, direction, transition width,
and predicted ``darkness`` probabilities are inferred solely from unmasked,
ink-free, same-material context pixels. A valid shadow plane is neutral
structural evidence and never implies colour contamination by itself.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_LOG_RATIO = 2.0 * math.log(0.88 / 0.12)  # ~3.985 for 12%-88% logistic width


def _norm(a: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(a * a, axis=-1))


def _abstain(shape: tuple[int, int], reason: str) -> dict:
    return {
        "supported": False,
        "score": 0.0,
        "dark_lab": None,
        "light_lab": None,
        "darkness": np.zeros(shape, dtype=np.float32),
        "normal": None,
        "width": 0.0,
        "reason": reason,
    }


def _validate(lab, mask, valid, ink, pen):
    if (
        not isinstance(lab, np.ndarray)
        or lab.ndim != 3
        or lab.shape[2] != 3
        or not np.issubdtype(lab.dtype, np.floating)
    ):
        raise ValueError("lab must be an H x W x 3 floating CIELAB array")
    h, w = lab.shape[:2]
    for name, arr in (("mask", mask), ("valid", valid), ("ink", ink)):
        if not isinstance(arr, np.ndarray) or arr.shape != (h, w) or arr.dtype != np.bool_:
            raise ValueError(f"{name} must be an H x W bool array aligned with lab")
    if isinstance(pen, (bool, np.bool_)) or not math.isfinite(float(pen)) or float(pen) <= 0.0:
        raise ValueError("pen must be a positive finite float")
    return np.asarray(lab, dtype=np.float32), mask, valid, ink, float(pen)


def _otsu_split(values: np.ndarray) -> float:
    lo, hi = float(np.percentile(values, 5)), float(np.percentile(values, 95))
    if hi <= lo + 1e-4:
        return 0.5 * (lo + hi)
    grid = np.linspace(lo, hi, 41)
    best_thr, best_var = 0.5 * (lo + hi), -1.0
    for thr in grid:
        m0 = values <= thr
        w0 = float(m0.mean())
        w1 = 1.0 - w0
        if w0 < 0.06 or w1 < 0.06:
            continue
        diff = float(values[~m0].mean()) - float(values[m0].mean())
        var = w0 * w1 * diff * diff
        if var > best_var:
            best_var, best_thr = var, float(thr)
    return best_thr


def _robust_lab(pixels: np.ndarray) -> np.ndarray:
    med = np.median(pixels, axis=0)
    near = _norm(pixels - med) <= 8.0
    return np.median(pixels[near], axis=0) if int(near.sum()) >= 4 else med


def _largest_cc(mask: np.ndarray) -> tuple[np.ndarray, int]:
    n, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    if n <= 1:
        return np.zeros_like(mask), 0
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == best, int(stats[best, cv2.CC_STAT_AREA])


def _ink_bridges(a_mask: np.ndarray, b_mask: np.ndarray, ink_mask: np.ndarray) -> bool:
    """True if at least one 8-connected ink component directly borders both a_mask and b_mask."""
    if not ink_mask.any():
        return False
    _, ink_cc = cv2.connectedComponents(ink_mask.astype(np.uint8), connectivity=8)
    touch_a = {
        int(v)
        for v in np.unique(ink_cc[(cv2.dilate(a_mask.astype(np.uint8), _CROSS) > 0) & ink_mask])
        if v > 0
    }
    if not touch_a:
        return False
    touch_b = {
        int(v)
        for v in np.unique(ink_cc[(cv2.dilate(b_mask.astype(np.uint8), _CROSS) > 0) & ink_mask])
        if v > 0
    }
    return bool(touch_a & touch_b)


def _masked_blur(field: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m_f = mask.astype(np.float32)
    safe = np.where(mask, field, 0.0).astype(np.float32)
    den = cv2.GaussianBlur(m_f, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    num = cv2.GaussianBlur(safe, (0, 0), sigma, borderType=cv2.BORDER_CONSTANT)
    return np.where(den > 0.25, num / np.maximum(den, 1e-6), safe).astype(np.float32)


def _check_material(
    dark_lab: np.ndarray, light_lab: np.ndarray, valid: np.ndarray, light_bank: np.ndarray, pw: float
) -> str | None:
    d_vec = light_lab - dark_lab
    dl = float(d_vec[0])
    if dl < 6.5:
        return "low_contrast"
    cd = float(math.hypot(float(dark_lab[1]), float(dark_lab[2])))
    cl = float(math.hypot(float(light_lab[1]), float(light_lab[2])))
    dab = float(math.hypot(float(d_vec[1]), float(d_vec[2])))
    # Reject white paper background or bright alpha-matte fringe.
    if float(light_lab[0]) >= 95.0 and cl <= 4.0 and (cd >= 9.0 or dl >= 32.0):
        return "background_white_edge"
    if (~valid).any():
        d_inv = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 5)
        if float(light_lab[0]) >= 85.0 and float((d_inv[light_bank] <= max(3.0, 2.0 * pw)).mean()) >= 0.55:
            return "background_white_edge"
    if dab > max(18.0, 1.25 * dl + 8.0):
        return "foreign_material"
    if min(cd, cl) >= 8.0:
        cos_h = (float(dark_lab[1]) * float(light_lab[1]) + float(dark_lab[2]) * float(light_lab[2])) / (
            cd * cl
        )
        if cos_h < math.cos(math.radians(58.0)):
            return "foreign_hue"
    elif max(cd, cl) > 18.0:
        return "foreign_material"
    return None


def _estimate_width(s_vals: np.ndarray, t_vals: np.ndarray) -> float:
    bins = np.floor(s_vals).astype(np.int32)
    order = np.argsort(bins, kind="stable")
    b_s, t_s = bins[order], t_vals[order]
    splits = np.flatnonzero(np.diff(b_s)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(b_s)]))
    prof = []
    for st, en in zip(starts.tolist(), ends.tolist(), strict=True):
        if en - st >= 3:
            prof.append((float(b_s[st]) + 0.5, float(np.median(t_s[st:en]))))
    left = [p for p in prof if p[0] <= 0.0]
    right = [p for p in prof if p[0] >= 0.0]
    s_lo = next((c for c, tv in reversed(left) if tv <= 0.12), left[0][0] if left else -0.5)
    s_hi = next((c for c, tv in right if tv >= 0.88), right[-1][0] if right else 0.5)
    return max(1.0, float(s_hi - s_lo))


def _analyse_component(
    lab_f: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    ink: np.ndarray,
    comp: np.ndarray,
    d_mask: np.ndarray,
    ctx_r: float,
    pw: float,
):
    ctx_bounded = comp & (d_mask <= ctx_r)
    bounded = int(ctx_bounded.sum()) >= 24
    ctx = ctx_bounded if bounded else comp
    if int(ctx.sum()) < 24:
        return None, "insufficient_context"

    l_ctx = lab_f[ctx, 0]
    p05, p95 = np.percentile(l_ctx, [5, 95])
    if float(p95 - p05) < 6.0:
        return None, "uniform_surface"

    thr = _otsu_split(l_ctx)
    dark_seed = ctx & (lab_f[..., 0] <= thr)
    light_seed = ctx & (lab_f[..., 0] > thr)
    if int(dark_seed.sum()) < 12 or int(light_seed.sum()) < 12:
        return None, "insufficient_support"

    d_med_l = float(np.median(lab_f[dark_seed, 0]))
    l_med_l = float(np.median(lab_f[light_seed, 0]))
    dark_lab = _robust_lab(lab_f[dark_seed & (lab_f[..., 0] <= d_med_l)])
    light_lab = _robust_lab(lab_f[light_seed & (lab_f[..., 0] >= l_med_l)])

    d_vec = light_lab - dark_lab
    d_norm2 = float(np.sum(d_vec * d_vec))
    d_norm = math.sqrt(max(d_norm2, 1e-12))
    if float(d_vec[0]) < 6.5 or d_norm < 6.5:
        return None, "low_contrast"

    # Project ONLY obs-context pixels (never touches lab[mask]).
    safe_diff = np.where(ctx[..., None], lab_f - dark_lab, 0.0)
    t_raw = np.sum(safe_diff * d_vec, axis=-1) / d_norm2
    t_clip = np.clip(t_raw, 0.0, 1.0)
    perp = _norm(safe_diff - t_clip[..., None] * d_vec)
    in_fam = ctx & (t_raw >= -0.25) & (t_raw <= 1.25) & (perp <= max(5.5, 0.28 * d_norm))
    dark_bank = in_fam & (t_raw <= 0.30)
    light_bank = in_fam & (t_raw >= 0.70)
    min_bank = max(16, round(3.0 * pw * pw))
    if int(dark_bank.sum()) < min_bank or int(light_bank.sum()) < min_bank:
        return None, "insufficient_support"

    mat_err = _check_material(dark_lab, light_lab, valid, light_bank, pw)
    if mat_err is not None:
        return None, mat_err

    dark_cc, d_area = _largest_cc(dark_bank)
    light_cc, l_area = _largest_cc(light_bank)
    if d_area < 0.55 * int(dark_bank.sum()) or l_area < 0.55 * int(light_bank.sum()):
        return None, "fragmented_support"

    # Dark and light banks must share one connected same-material component in obs.
    _, fam_cc_map = cv2.connectedComponents(in_fam.astype(np.uint8), connectivity=4)
    d_lbl = int(np.bincount(fam_cc_map[dark_cc])[1:].argmax()) + 1
    l_lbl = int(np.bincount(fam_cc_map[light_cc])[1:].argmax()) + 1
    if d_lbl != l_lbl:
        local_ink = valid & ~mask & ink & (d_mask <= ctx_r) if bounded else (valid & ~mask & ink)
        if _ink_bridges(fam_cc_map == d_lbl, fam_cc_map == l_lbl, local_ink):
            return None, "ink_barrier"
        return None, "occluded_transition"
    fam_cc = fam_cc_map == d_lbl

    # Estimate dark -> light unit normal from smoothed transition gradient inside fam_cc.
    sigma = float(np.clip(pw, 1.5, 4.0))
    t_sm = _masked_blur(t_clip, fam_cc, sigma)
    interior = np.zeros_like(fam_cc)
    interior[1:-1, 1:-1] = (
        fam_cc[1:-1, 1:-1] & fam_cc[:-2, 1:-1] & fam_cc[2:, 1:-1] & fam_cc[1:-1, :-2] & fam_cc[1:-1, 2:]
    )
    if int(interior.sum()) < 12:
        return None, "insufficient_support"
    gx = np.zeros_like(t_sm)
    gy = np.zeros_like(t_sm)
    gx[:, 1:-1] = 0.5 * (t_sm[:, 2:] - t_sm[:, :-2])
    gy[1:-1, :] = 0.5 * (t_sm[2:, :] - t_sm[:-2, :])
    gx_i, gy_i = gx[interior], gy[interior]
    g_mag = np.hypot(gx_i, gy_i)
    vx, vy = float(np.sum(gx_i)), float(np.sum(gy_i))
    v_mag = math.hypot(vx, vy)
    g_sum = float(np.sum(g_mag))
    if v_mag < 1e-5 or g_sum < 1e-5:
        return None, "uniform_surface"
    coh = v_mag / g_sum
    if coh < 0.45:
        return None, "incoherent_direction"
    nx, ny = vx / v_mag, vy / v_mag

    h, w = mask.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    u = nx * xx + ny * yy
    v = -ny * xx + nx * yy

    # Boundary position u0 from gradient-weighted transition pixels.
    trans = interior & (t_sm >= 0.20) & (t_sm <= 0.80)
    if int(trans.sum()) >= 4:
        w_tr = np.maximum(np.hypot(gx[trans], gy[trans]), 1e-4)
        u0 = float(np.sum(u[trans] * w_tr) / np.sum(w_tr))
    else:
        u0 = 0.5 * (float(np.median(u[dark_cc])) + float(np.median(u[light_cc])))

    width = _estimate_width(u[fam_cc] - u0, t_clip[fam_cc])
    tau = max(0.35, width / _LOG_RATIO)
    darkness = (1.0 / (1.0 + np.exp(np.clip((u - u0) / tau, -30.0, 30.0)))).astype(np.float32)

    # Verify 1D plane fit quality on fam_cc.
    t_obs = t_clip[fam_cc]
    t_pred = 1.0 - darkness[fam_cc]
    var_t = float(np.var(t_obs))
    r2 = 1.0 - float(np.var(t_obs - t_pred)) / max(var_t, 1e-6)
    fit_err = float(np.median(np.abs(t_obs - t_pred)))
    if r2 < 0.48 or fit_err > 0.22:
        return None, "poor_plane_fit"

    # Verify the transition corridor outside mask is not blocked by ink or foreign occluders.
    v_fam = v[fam_cc]
    v_lo, v_hi = float(np.percentile(v_fam, 5)), float(np.percentile(v_fam, 95))
    band = (~mask) & (d_mask <= ctx_r) & (np.abs(u - u0) <= max(2.0, 1.2 * pw)) & (v >= v_lo) & (v <= v_hi)
    if int(band.sum()) < max(8, round(3.0 * pw)):
        return None, "occluded_transition"
    band_valid = int((band & valid).sum())
    if band_valid > 0 and int((band & ink).sum()) / band_valid >= 0.35:
        return None, "ink_barrier"
    clean_band = float((band & fam_cc).sum()) / max(1, int(band.sum()))
    if clean_band < 0.35:
        return None, "occluded_transition"

    s_c = 1.0 - math.exp(-max(0.0, float(d_vec[0]) - 5.0) / 14.0)
    score = round(float(np.clip(0.35 * r2 + 0.25 * coh + 0.25 * s_c + 0.15 * clean_band, 0.05, 0.99)), 4)
    return {
        "supported": True,
        "score": score,
        "dark_lab": [round(float(c), 4) for c in dark_lab],
        "light_lab": [round(float(c), 4) for c in light_lab],
        "darkness": darkness,
        "normal": [round(float(nx), 6), round(float(ny), 6)],
        "width": round(float(width), 3),
        "reason": "hard_shadow_plane" if width <= max(3.5, 1.5 * pw) else "soft_shadow_plane",
    }, None


def analyse(lab, mask, valid, ink, pen) -> dict:
    """Infer same-material shadow planes strictly from pixels outside ``mask``."""
    lab_f, mask, valid, ink, pw = _validate(lab, mask, valid, ink, pen)
    shape = mask.shape
    if not mask.any():
        return _abstain(shape, "empty_mask")

    # Never read lab[mask]: exclude mask before finiteness or any colour access.
    obs = valid & ~mask & ~ink
    if not obs.any():
        return _abstain(shape, "insufficient_context")
    finite_obs = np.zeros(shape, dtype=bool)
    finite_obs[obs] = np.isfinite(lab_f[obs]).all(axis=1)
    obs &= finite_obs
    if int(obs.sum()) < 24:
        return _abstain(shape, "insufficient_context")

    d_mask = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    mask_rad = max(6.0, math.sqrt(float(mask.sum()) / math.pi))
    ctx_r = max(24.0, 12.0 * pw, 2.5 * mask_rad)

    _n_cc, cc = cv2.connectedComponents(obs.astype(np.uint8), connectivity=4)
    touch = (cv2.dilate(mask.astype(np.uint8), _CROSS) > 0) & obs
    adj_ids = sorted({int(v) for v in np.unique(cc[touch]) if v > 0})
    if not adj_ids:
        return _abstain(shape, "occluded_mask")

    best = None
    reasons = []
    comp_info = []
    for cid in adj_ids:
        comp = cc == cid
        if int(comp.sum()) >= 12:
            comp_info.append((comp, float(np.median(lab_f[comp, 0]))))
        res, err = _analyse_component(lab_f, mask, valid, ink, comp, d_mask, ctx_r, pw)
        if res is not None:
            if best is None or res["score"] > best["score"]:
                best = res
        elif err is not None:
            reasons.append(err)

    if best is not None:
        return best
    if len(comp_info) >= 2:
        ink_avail = valid & ~mask & ink
        for i in range(len(comp_info)):
            for j in range(i + 1, len(comp_info)):
                if abs(comp_info[i][1] - comp_info[j][1]) >= 6.5:
                    if _ink_bridges(comp_info[i][0], comp_info[j][0], ink_avail):
                        return _abstain(shape, "ink_barrier")
                    reasons.append("occluded_transition")
    for prio in (
        "ink_barrier",
        "occluded_transition",
        "background_white_edge",
        "foreign_hue",
        "foreign_material",
        "incoherent_direction",
        "poor_plane_fit",
        "uniform_surface",
        "low_contrast",
    ):
        if prio in reasons:
            return _abstain(shape, prio)
    return _abstain(shape, reasons[0] if reasons else "insufficient_context")
