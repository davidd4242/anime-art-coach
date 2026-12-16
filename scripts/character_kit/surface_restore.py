"""R24 surface_restore：局部色斑的同色面鲁棒曲面修复（离线，numpy + scipy）。

restore(lab, mask, valid, ink, pen) 对 mask 的每个 8 连通岛：
1. 取 12..40px 上下文环（随笔宽与岛面积自适应），去掉 mask、不可信像素和描线护边带；
2. 以描线（4 连通）切分色面，只用与待修像素同一色面的样本；
3. 先按 ΔE 的 MAD 粗剔跨界样本，再用 Huber→Tukey IRLS 拟合平滑底色 + 弯曲渐变
   （样本足且二维铺开时为二次曲面，否则为平面），预测值限制在内点样本范围；
4. 待修像素与曲面 ΔE 不超过容差时视为非真缺陷保持原样，超过后平滑过渡到曲面；
5. 同色面样本不足（无依据）时该部分保持原样。mask 外与描线像素逐值不变。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

MIN_SAMPLES = 8
QUAD_SAMPLES = 30
CTX_RANGE = (12, 40)


def _check(lab, mask, valid, ink, pen):
    if not isinstance(lab, np.ndarray) or lab.ndim != 3 or lab.shape[2] != 3:
        raise ValueError("lab 必须是 H×W×3 的 numpy 数组")
    if not np.issubdtype(lab.dtype, np.floating):
        raise ValueError("lab 必须是浮点 Lab 数组")
    shape = lab.shape[:2]
    if mask is None:
        mask = np.zeros(shape, dtype=bool)
    for name, arr in (("mask", mask), ("valid", valid), ("ink", ink)):
        if not isinstance(arr, np.ndarray) or arr.dtype != np.bool_ or arr.shape != shape:
            raise ValueError(f"{name} 必须是形状 {shape} 的 numpy bool 数组")
    if isinstance(pen, (bool, np.bool_)) or not isinstance(pen, (int, float, np.integer, np.floating)):
        raise ValueError(f"pen 必须是正数，得到 {pen!r}")  # noqa: TRY004 - invalid observation
    if not np.isfinite(pen) or pen <= 0:
        raise ValueError(f"pen 必须是有限正数，得到 {pen!r}")
    if not np.isfinite(lab[valid]).all():
        raise ValueError("lab 在 valid 像素上含非有限值")
    return mask, float(pen)


def _design(x, y, quad):
    cols = [np.ones_like(x), x, y]
    if quad:
        cols += [x * x, x * y, y * y]
    return np.stack(cols, axis=1)


def _robust_fit(xy, vals, w0):
    """返回 (系数, 是否二次, sigma, 下界, 上界)；内点不足时返回 None。"""
    r = np.linalg.norm(vals - np.median(vals, axis=0), axis=1)
    mad = 1.4826 * np.median(np.abs(r - np.median(r)))
    keep = r <= np.median(r) + 3.5 * max(mad, 1.0)  # 粗剔跨界 / 轮廓线混入样本
    if keep.sum() < MIN_SAMPLES:
        return None
    spread = xy[keep].std(axis=0).min()
    quad = keep.sum() >= QUAD_SAMPLES and spread > 0.2
    A = _design(xy[:, 0], xy[:, 1], quad)
    ridge = np.diag([0.0] + [1e-3] * (A.shape[1] - 1))
    w = w0 * keep
    for it in range(8):
        sw = w[:, None]
        coef = np.linalg.solve(
            np.einsum("ij,ik->jk", A, A * sw) + ridge * w.sum(),
            np.einsum("ij,ik->jk", A, vals * sw),
        )
        res = np.linalg.norm(vals - np.einsum("ij,jk->ik", A, coef), axis=1)
        sigma = max(1.4826 * float(np.median(res[w > 0])), 0.5)
        if it < 2:
            rw = np.minimum(1.0, 1.345 * sigma / np.maximum(res, 1e-9))
        else:
            u = res / (4.685 * sigma)
            rw = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        w = w0 * keep * rw
        if (w > 0).sum() < MIN_SAMPLES:
            return None
    inl = vals[w > 0]
    return coef, quad, sigma, inl.min(axis=0), inl.max(axis=0)


def restore(lab, mask, valid, ink, pen) -> np.ndarray:
    """修复 mask 内色斑，返回同形状 float32 Lab；不修改任何输入。"""
    mask, pen = _check(lab, mask, valid, ink, pen)
    out = np.array(lab, dtype=np.float32, copy=True)
    if not mask.any():
        return out
    comps, _ = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    guard = int(np.ceil(pen / 2.0)) + 1
    h, w = mask.shape
    for idx, box in enumerate(ndimage.find_objects(comps), start=1):
        area = int(np.count_nonzero(comps[box] == idx))
        ctx = int(np.clip(round(max(4.0 * pen, np.sqrt(area))), *CTX_RANGE))
        pad = ctx + guard
        win = (
            slice(max(0, box[0].start - pad), min(h, box[0].stop + pad)),
            slice(max(0, box[1].start - pad), min(w, box[1].stop + pad)),
        )
        comp = comps[win] == idx
        m, v, k = mask[win], valid[win], ink[win]
        src = np.asarray(lab[win], dtype=np.float64)
        dist = ndimage.distance_transform_edt(~comp)
        near_ink = ndimage.distance_transform_edt(~k) <= guard if k.any() else np.zeros_like(k)
        ring = (dist <= ctx) & ~m & v & ~near_ink
        surf, _ = ndimage.label(~k)
        target = comp & v & ~k
        yy, xx = np.mgrid[win[0], win[1]].astype(np.float64)
        cy, cx = yy[comp].mean(), xx[comp].mean()
        extent = max(box[0].stop - box[0].start, box[1].stop - box[1].start)
        scale = max(float(ctx), 0.5 * extent)  # 归一化坐标，保持方程组条件良好
        view = out[win]
        for sid in np.unique(surf[target]):
            tgt = target & (surf == sid)
            smp = ring & (surf == sid)
            if smp.sum() < MIN_SAMPLES:
                continue  # 无依据：同色面可信样本不足，保持原样
            xy = np.stack([(xx[smp] - cx) / scale, (yy[smp] - cy) / scale], axis=1)
            fit = _robust_fit(xy, src[smp], np.exp(-dist[smp] / ctx))
            if fit is None:
                continue
            coef, quad, sigma, lo, hi = fit
            pred = np.einsum(
                "ij,jk->ik",
                _design((xx[tgt] - cx) / scale, (yy[tgt] - cy) / scale, quad),
                coef,
            )
            pred = np.clip(pred, lo, hi)
            cur = src[tgt]
            tol = max(3.0 * sigma, 2.0)
            de = np.linalg.norm(cur - pred, axis=1)
            alpha = np.clip((de - tol) / tol, 0.0, 1.0)[:, None]  # 未超容差视为非真缺陷
            view[tgt] = (cur + alpha * (pred - cur)).astype(np.float32)
    return out
