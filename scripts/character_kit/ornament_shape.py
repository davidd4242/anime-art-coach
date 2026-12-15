"""Local rotation-, hue- and brightness-invariant geometry cues for ornament vs cloth patches."""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage

__all__ = ["describe"]

_CROSS_3 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
_ENCLOSED_SECTORS = 12
_RADIAL_SECTORS = 12
_ORI_BINS = 12


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return float(value)


def _disk(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy <= r * r).astype(np.uint8)


def _validate(
    lab: np.ndarray,
    ink: np.ndarray,
    region: np.ndarray,
    pen: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    lab_arr = np.asarray(lab)
    ink_arr = np.asarray(ink)
    region_arr = np.asarray(region)

    if lab_arr.ndim != 3 or lab_arr.shape[2] != 3:
        raise ValueError(f"lab must have shape (H, W, 3), got {lab_arr.shape}")
    h, w = lab_arr.shape[:2]
    if h == 0 or w == 0:
        raise ValueError(f"Input arrays must be non-empty, got {(h, w)}")
    if not np.issubdtype(lab_arr.dtype, np.floating):
        raise ValueError(f"lab must be a floating-point array, got {lab_arr.dtype}")
    if not np.isfinite(lab_arr).all():
        raise ValueError("lab must contain only finite values")

    expected = (h, w)
    if ink_arr.shape != expected:
        raise ValueError(f"ink must have shape {expected}, got {ink_arr.shape}")
    if region_arr.shape != expected:
        raise ValueError(f"region must have shape {expected}, got {region_arr.shape}")
    if ink_arr.dtype != np.bool_:
        raise ValueError(f"ink must be a bool array, got {ink_arr.dtype}")
    if region_arr.dtype != np.bool_:
        raise ValueError(f"region must be a bool array, got {region_arr.dtype}")

    if isinstance(pen, (bool, np.bool_)):
        raise ValueError("pen must be a positive number, not bool")  # noqa: TRY004 - uniformly reject invalid evidence with ValueError
    pen_f = float(pen)
    if not math.isfinite(pen_f) or pen_f <= 0.0:
        raise ValueError(f"pen must be a finite positive number, got {pen!r}")

    return lab_arr.astype(np.float32, copy=False), ink_arr, region_arr, pen_f


def _enclosed_score(
    lab: np.ndarray,
    ink: np.ndarray,
    region: np.ndarray,
    pen: float,
    cy: float,
    cx: float,
) -> float:
    """Measure closed contour support around region from ink proximity and Lab boundary contrast."""
    h, w = region.shape
    eroded = cv2.erode(region.astype(np.uint8), _CROSS_3, borderType=cv2.BORDER_REPLICATE) > 0
    contour = region & ~eroded
    if not contour.any():
        return 0.0

    border = np.zeros((h, w), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True
    open_edge = region & border & ~contour

    r_ink = max(1, round(1.2 * pen))
    ink_near = (
        cv2.dilate(ink.astype(np.uint8), _disk(r_ink), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    )
    cy_idx, cx_idx = np.nonzero(contour)
    s_ink = ink_near[cy_idx, cx_idx].astype(np.float32)

    r_band = max(2, round(1.5 * pen))
    k = 2 * r_band + 1
    in_mask = (region & ~ink).astype(np.float32)
    if not in_mask.any():
        in_mask = region.astype(np.float32)
    out_mask = (~region & ~ink).astype(np.float32)
    if not out_mask.any():
        out_mask = (~region).astype(np.float32)

    in_cnt = cv2.boxFilter(in_mask, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    out_cnt = cv2.boxFilter(out_mask, cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
    in_sum = cv2.boxFilter(
        lab * in_mask[..., None], cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT
    )
    out_sum = cv2.boxFilter(
        lab * out_mask[..., None], cv2.CV_32F, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT
    )

    ic = in_cnt[cy_idx, cx_idx]
    oc = out_cnt[cy_idx, cx_idx]
    valid = (ic > 0.5) & (oc > 0.5)
    s_lab = np.zeros(cy_idx.size, dtype=np.float32)
    if valid.any():
        lab_in = in_sum[cy_idx[valid], cx_idx[valid]] / ic[valid, None]
        lab_out = out_sum[cy_idx[valid], cx_idx[valid]] / oc[valid, None]
        de = np.linalg.norm(lab_in - lab_out, axis=1)
        s_lab[valid] = 1.0 - np.exp(-np.maximum(0.0, de - 5.0) / 14.0)

    s_pix = np.maximum(s_ink, 0.55 * s_lab)

    oy_idx, ox_idx = np.nonzero(open_edge)
    all_y = np.concatenate((cy_idx, oy_idx))
    all_x = np.concatenate((cx_idx, ox_idx))
    all_s = np.concatenate((s_pix, np.zeros(oy_idx.size, dtype=np.float32)))

    perim_support = float(all_s.mean()) if all_s.size else 0.0

    angles = np.mod(np.arctan2(all_y - cy, all_x - cx), 2.0 * np.pi)
    sectors = np.minimum(
        (angles * (_ENCLOSED_SECTORS / (2.0 * np.pi))).astype(np.intp), _ENCLOSED_SECTORS - 1
    )
    sect_cnt = np.bincount(sectors, minlength=_ENCLOSED_SECTORS)
    sect_sum = np.bincount(sectors, weights=all_s, minlength=_ENCLOSED_SECTORS)
    sect_mean = np.where(sect_cnt > 0, sect_sum / np.maximum(sect_cnt, 1), 0.0)
    angular_support = float(sect_mean.mean())

    return _clamp(0.5 * angular_support + 0.5 * perim_support)


def _interior_fields(
    lab: np.ndarray,
    ink: np.ndarray,
    interior: np.ndarray,
    pen: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Build combined interior stroke weight, double-angle normal orientation, and stroke length."""
    ink_int = (ink & interior).astype(np.float32)
    sigma_ink = max(0.75, 0.50 * pen)
    sigma_t = max(0.90, 0.65 * pen)
    if ink_int.any():
        ink_f = cv2.GaussianBlur(
            ink_int, (0, 0), sigmaX=sigma_ink, sigmaY=sigma_ink, borderType=cv2.BORDER_CONSTANT
        )
        igx = cv2.Sobel(ink_f, cv2.CV_32F, 1, 0, ksize=3, scale=0.125, borderType=cv2.BORDER_CONSTANT)
        igy = cv2.Sobel(ink_f, cv2.CV_32F, 0, 1, ksize=3, scale=0.125, borderType=cv2.BORDER_CONSTANT)
        ixx = cv2.GaussianBlur(
            igx * igx, (0, 0), sigmaX=sigma_t, sigmaY=sigma_t, borderType=cv2.BORDER_CONSTANT
        )
        iyy = cv2.GaussianBlur(
            igy * igy, (0, 0), sigmaX=sigma_t, sigmaY=sigma_t, borderType=cv2.BORDER_CONSTANT
        )
        ixy = cv2.GaussianBlur(
            igx * igy, (0, 0), sigmaX=sigma_t, sigmaY=sigma_t, borderType=cv2.BORDER_CONSTANT
        )
        itr = ixx + iyy + 1e-8
        ic2 = (ixx - iyy) / itr
        is2 = (2.0 * ixy) / itr
    else:
        ic2 = np.zeros(interior.shape, dtype=np.float32)
        is2 = np.zeros(interior.shape, dtype=np.float32)
    w_ink = ink_int

    # Nearest-neighbor extrapolation from interior eliminates outer-boundary Lab contrast bleed.
    if np.all(interior):
        lab_ext = lab
    else:
        _, idx = ndimage.distance_transform_edt(~interior, return_indices=True)
        lab_ext = lab[idx[0], idx[1]]

    sigma_lab = max(0.70, min(1.80, 0.45 * pen))
    lab_s = cv2.GaussianBlur(
        lab_ext, (0, 0), sigmaX=sigma_lab, sigmaY=sigma_lab, borderType=cv2.BORDER_REPLICATE
    )
    gx = cv2.Sobel(lab_s, cv2.CV_32F, 1, 0, ksize=3, scale=0.125, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(lab_s, cv2.CV_32F, 0, 1, ksize=3, scale=0.125, borderType=cv2.BORDER_REPLICATE)

    # Di Zenzo multi-channel color structure tensor (hue- and brightness-invariant).
    lxx = np.sum(gx * gx, axis=2)
    lyy = np.sum(gy * gy, axis=2)
    lxy = np.sum(gx * gy, axis=2)

    lam1 = 0.5 * (lxx + lyy + np.hypot(lxx - lyy, 2.0 * lxy))
    g_lab = np.sqrt(np.maximum(lam1, 0.0))
    eff_sigma = math.sqrt(sigma_lab * sigma_lab + 0.35)
    de_est = (2.7 * eff_sigma) * g_lab
    w_lab = (1.0 - np.exp(-np.maximum(0.0, de_est - 4.0) / 16.0)).astype(np.float32)
    w_lab[~interior] = 0.0

    sigma_lt = max(0.70, 0.45 * pen)
    s_lxx = cv2.GaussianBlur(lxx, (0, 0), sigmaX=sigma_lt, sigmaY=sigma_lt, borderType=cv2.BORDER_REPLICATE)
    s_lyy = cv2.GaussianBlur(lyy, (0, 0), sigmaX=sigma_lt, sigmaY=sigma_lt, borderType=cv2.BORDER_REPLICATE)
    s_lxy = cv2.GaussianBlur(lxy, (0, 0), sigmaX=sigma_lt, sigmaY=sigma_lt, borderType=cv2.BORDER_REPLICATE)
    ltr = s_lxx + s_lyy + 1e-8
    lc2 = (s_lxx - s_lyy) / ltr
    ls2 = (2.0 * s_lxy) / ltr

    w_tot = np.maximum(w_ink, w_lab)
    use_ink = w_ink >= w_lab
    c2 = np.where(use_ink, ic2, lc2)
    s2 = np.where(use_ink, is2, ls2)

    l_ink = float(w_ink.sum()) / max(pen, 1.0)
    lab_edge_w = 2.2 * eff_sigma
    if ink_int.any():
        r_halo = max(1, round(1.5 * sigma_lab))
        ink_halo = (
            cv2.dilate(ink_int.astype(np.uint8), _disk(r_halo), borderType=cv2.BORDER_CONSTANT, borderValue=0)
            > 0
        )
        l_lab_extra = float(w_lab[~ink_halo].sum()) / lab_edge_w
    else:
        l_lab_extra = float(w_lab.sum()) / lab_edge_w

    return w_tot, c2, s2, l_ink + l_lab_extra


def _orientation_entropy(
    c2: np.ndarray,
    s2: np.ndarray,
    weights: np.ndarray,
    bins: int = _ORI_BINS,
) -> float:
    total = float(weights.sum())
    if total <= 1e-8:
        return 0.0
    theta = np.mod(0.5 * np.arctan2(s2, c2), np.pi)
    pos = theta * (bins / np.pi)
    b0 = np.floor(pos).astype(np.intp) % bins
    b1 = (b0 + 1) % bins
    frac = pos - np.floor(pos)
    hist = np.bincount(b0, weights=weights * (1.0 - frac), minlength=bins)
    hist = hist + np.bincount(b1, weights=weights * frac, minlength=bins)
    p = hist / max(float(hist.sum()), 1e-12)
    nz = p[p > 0.0]
    if nz.size <= 1:
        return 0.0
    return _clamp(float(-np.sum(nz * np.log(nz)) / math.log(bins)))


def describe(
    lab: np.ndarray,
    ink: np.ndarray,
    region: np.ndarray,
    pen: float,
) -> dict[str, float]:
    """Compute local geometric descriptors for a candidate part crop.

    Parameters
    ----------
    lab : np.ndarray
        Float32 CIELAB crop of shape (H, W, 3) centered on the candidate part with margin.
    ink : np.ndarray
        Boolean lineart mask of shape (H, W).
    region : np.ndarray
        Boolean visible mask of the candidate part of shape (H, W).
    pen : float
        Positive stroke width in pixels.

    Returns
    -------
    dict[str, float]
        Dictionary with keys ``radial``, ``fold``, ``enclosed``, and ``structure``,
        each a Python float in ``[0.0, 1.0]``.
    """
    lab_f, ink_b, region_b, pen_f = _validate(lab, ink, region, pen)

    area = int(np.count_nonzero(region_b))
    if area < 4:
        return {"radial": 0.0, "fold": 0.0, "enclosed": 0.0, "structure": 0.0}

    reg_y, reg_x = np.nonzero(region_b)
    cy = float(reg_y.mean())
    cx = float(reg_x.mean())
    radius = math.sqrt(area / math.pi)

    enclosed = _enclosed_score(lab_f, ink_b, region_b, pen_f, cy, cx)

    peel = max(1.5, 1.1 * pen_f)
    if np.all(region_b):
        interior = region_b.copy()
    else:
        dist_bg = ndimage.distance_transform_edt(region_b)
        interior = region_b & (dist_bg > peel)

    area_int = int(np.count_nonzero(interior))
    if area_int < 4:
        return {"radial": 0.0, "fold": 0.0, "enclosed": float(enclosed), "structure": 0.0}

    w_tot, c2, s2, l_eff = _interior_fields(lab_f, ink_b, interior, pen_f)

    r_int = math.sqrt(area_int / math.pi)
    rho = l_eff / max(r_int, 1.0)
    structure = _clamp(1.0 - math.exp(-rho / 4.5))

    ys, xs = np.nonzero(interior)
    w_int = w_tot[ys, xs].astype(np.float64)
    w_sum = float(w_int.sum())
    if w_sum <= 1e-6 or rho <= 1e-4:
        return {"radial": 0.0, "fold": 0.0, "enclosed": float(enclosed), "structure": float(structure)}

    c2_int = c2[ys, xs].astype(np.float64)
    s2_int = s2[ys, xs].astype(np.float64)
    coh_int = np.hypot(c2_int, s2_int)

    sum_c2 = float(np.dot(w_int, c2_int))
    sum_s2 = float(np.dot(w_int, s2_int))
    c_par = math.hypot(sum_c2, sum_s2) / w_sum

    c4_int = c2_int * c2_int - s2_int * s2_int
    s4_int = 2.0 * c2_int * s2_int
    c_4 = math.hypot(float(np.dot(w_int, c4_int)), float(np.dot(w_int, s4_int))) / w_sum

    # Fold: directional coherence + stroke density + transverse spread across dominant normal.
    coh_fold = _clamp((c_par - 0.18) / 0.77)
    density_fold = 1.0 - math.exp(-rho / 2.8)
    theta_dom = 0.5 * math.atan2(sum_s2, sum_c2)
    nx, ny = math.cos(theta_dom), math.sin(theta_dom)
    u_all = (xs - cx) * nx + (ys - cy) * ny
    std_all = float(np.std(u_all))
    if std_all > 1e-6:
        u_mean = float(np.dot(w_int, u_all)) / w_sum
        std_stroke = math.sqrt(max(0.0, float(np.dot(w_int, (u_all - u_mean) ** 2)) / w_sum))
        spread_ratio = std_stroke / std_all
    else:
        spread_ratio = 0.0
    spread_bonus = 0.45 + 0.55 * _clamp(spread_ratio / 0.55)
    fold = _clamp(coh_fold * density_fold * spread_bonus)

    # Radial: local stroke coherence + multi-directional spread + surround coverage + polar alignment.
    q_loc = float(np.dot(w_int, coh_int)) / w_sum
    q_gate = _clamp((q_loc - 0.15) / 0.50)
    h_ori = _orientation_entropy(c2_int, s2_int, w_int * coh_int, bins=_ORI_BINS)
    # Parallel warp and weft cancel in the second moment but reinforce
    # in the fourth. Remove this periodic energy before measuring relief.
    d_ori = h_ori * (1.0 - c_par) * (1.0 - _clamp(c_4))
    density_rad = 1.0 - math.exp(-rho / 3.2)

    dx = xs - cx
    dy = ys - cy
    dist_c = np.hypot(dx, dy)
    ann = dist_c >= max(1.0, 0.10 * radius)
    w_ann = w_int[ann]
    w_ann_sum = float(w_ann.sum())
    if w_ann_sum > 1e-6:
        phi = np.arctan2(dy[ann], dx[ann])
        phi_pos = np.mod(phi, 2.0 * np.pi)
        sect_idx = np.minimum(
            (phi_pos * (_RADIAL_SECTORS / (2.0 * np.pi))).astype(np.intp), _RADIAL_SECTORS - 1
        )
        sect_e = np.bincount(sect_idx, weights=w_ann, minlength=_RADIAL_SECTORS)
        mean_e = w_ann_sum / _RADIAL_SECTORS
        a_cov = float(np.mean(np.minimum(1.0, sect_e / (0.35 * mean_e + 1e-8))))

        cos2p = np.cos(2.0 * phi)
        sin2p = np.sin(2.0 * phi)
        c2_a = c2_int[ann]
        s2_a = s2_int[ann]
        zp_re = c2_a * cos2p + s2_a * sin2p
        zp_im = s2_a * cos2p - c2_a * sin2p
        m_pol = math.hypot(float(np.dot(w_ann, zp_re)), float(np.dot(w_ann, zp_im))) / w_ann_sum
        zp2_re = zp_re * zp_re - zp_im * zp_im
        m_pol4 = max(0.0, float(np.dot(w_ann, zp2_re)) / w_ann_sum)
        p_polar = _clamp(max(m_pol, m_pol4))
    else:
        a_cov = 0.0
        p_polar = 0.0

    radial = _clamp(density_rad * q_gate * d_ori * a_cov * (0.45 + 0.55 * p_polar))

    return {
        "radial": float(radial),
        "fold": float(fold),
        "enclosed": float(enclosed),
        "structure": float(structure),
    }
