"""局部阴影污染修复（离线后端）。

restore(lab, mask, valid, ink, pen) -> float32 Lab，mask 外逐值不变。

做法：
- 每个污染块只在同一描线分区内取参考，范围是周围 12 到 40 px 的环带，
  描线会挡住对岸取色。
- 环带明度若分成暗、亮两岸（相差至少 4 L*），按像素自身明度在两岸的局部
  估计之间取插值位置 t。重建出的色度随 t 变化，所以软边和硬边都随原有
  明度保留。
- 明度给出的 t 与环带的空间归属相差太大时，才改用空间归属，并只把局部
  明度拉回两岸走向。
- 只有一岸时，只修与该岸同明度的像素；明显更暗的投影没有依据，保持不动，
  因此不会整片抹掉阴影。
- 参考太少、岸内色度杂乱、像素本身已经一致，都视为无依据，不做改动。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

MIN_REF = 8  # 环带最少参考像素
MIN_BANK = 6  # 每岸最少参考像素
SPLIT = 4.0  # 两岸成立的最小明度差 L*
SPREAD = 8.0  # 岸内 ab 稳健离散上限
MOVE = 2.5  # Lab 距离低于此值视为已一致
CONFLICT = 0.6  # 明度归属与空间归属允许的最大分歧
NEIGHBOURS = 12
EIGHT = np.ones((3, 3), bool)

__all__ = ["restore"]


def _check(lab, mask, valid, ink, pen):
    if (
        not isinstance(lab, np.ndarray)
        or lab.dtype != np.float32
        or lab.ndim != 3
        or lab.shape[2] != 3
        or 0 in lab.shape[:2]
    ):
        raise ValueError("lab 必须是非空 float32 H×W×3")
    if not np.isfinite(lab).all():
        raise ValueError("lab 含非有限值")
    for name, m in (("mask", mask), ("valid", valid), ("ink", ink)):
        if name == "mask" and m is None:
            continue
        if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.shape != lab.shape[:2]:
            raise ValueError(f"{name} 必须是与 lab 同尺寸的 bool ndarray")
    if (
        isinstance(pen, (bool, np.bool_))
        or not isinstance(pen, (int, float, np.integer, np.floating))
        or not np.isfinite(pen)
        or pen <= 0
    ):
        raise ValueError("pen 必须是正有限数")


def _spread(ab):
    return float(np.median(np.linalg.norm(ab - np.median(ab, axis=0), axis=1)))


def _banks(L):
    """一维两均值分岸，返回亮岸布尔；不足以成岸时返回 None。"""
    lo, hi = (float(v) for v in np.percentile(L, [10, 90]))
    if hi - lo < SPLIT:
        return None
    for _ in range(12):
        cut = (lo + hi) / 2
        dark, lit = L[L < cut], L[L >= cut]
        if dark.size == 0 or lit.size == 0:
            return None
        lo, hi = float(np.median(dark)), float(np.median(lit))
    lit = L >= (lo + hi) / 2
    if hi - lo < SPLIT or lit.sum() < MIN_BANK or (~lit).sum() < MIN_BANK:
        return None
    return lit


def _idw(coords, values, points):
    k = min(NEIGHBOURS, len(coords))
    d, i = cKDTree(coords).query(points, k=k)
    d, i = d.reshape(len(points), k), i.reshape(len(points), k)
    w = 1.0 / (d + 1.0) ** 2
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("nk,nk...->n...", w, values[i])


def _repair(out, lab, comp, ref):
    """对一个污染块就地写入 out 视图。"""
    rp = np.argwhere(ref)
    if len(rp) < MIN_REF:
        return
    pts = np.argwhere(comp)
    rl = lab[ref].astype(np.float64)
    cur = lab[comp].astype(np.float64)
    new = cur.copy()
    lit = _banks(rl[:, 0])
    if lit is None:
        if _spread(rl[:, 1:]) > SPREAD:
            return
        est = _idw(rp, rl, pts)
        apply = np.abs(cur[:, 0] - est[:, 0]) <= SPLIT  # 明暗不同即无依据
        new[:, 1:] = est[:, 1:]
    else:
        if _spread(rl[~lit, 1:]) > SPREAD or _spread(rl[lit, 1:]) > SPREAD:
            return
        ed = _idw(rp[~lit], rl[~lit], pts)
        el = _idw(rp[lit], rl[lit], pts)
        ts = _idw(rp, lit.astype(np.float64), pts)
        gap = el[:, 0] - ed[:, 0]
        split = gap >= SPLIT
        tl = np.clip((cur[:, 0] - ed[:, 0]) / np.where(split, gap, 1.0), 0.0, 1.0)
        conflict = np.abs(tl - ts) > CONFLICT
        t = np.where(conflict, ts, tl)
        new[:, 1:] = (1 - t)[:, None] * ed[:, 1:] + t[:, None] * el[:, 1:]
        new[:, 0] = np.where(conflict, ed[:, 0] + t * gap, np.minimum(cur[:, 0], el[:, 0] + SPLIT))
        deeper = (cur[:, 0] < ed[:, 0] - SPLIT) & ~conflict  # 更深一层阴影：不知其色，不动
        apply = split & ~deeper
    apply &= np.linalg.norm(new - cur, axis=1) >= MOVE
    if apply.any():
        view = out[comp]
        view[apply] = new[apply]
        out[comp] = view


def restore(lab, mask, valid, ink, pen):
    _check(lab, mask, valid, ink, pen)
    out = lab.copy()
    if mask is None:
        return out
    fix = mask & valid & ~ink
    if not fix.any():
        return out
    reach = int(np.clip(round(6 * float(pen)), 12, 40))
    free = (valid | mask) & ~ink
    usable = valid & ~mask & ~ink
    labels, _ = ndimage.label(fix, EIGHT)
    height, width = mask.shape
    for idx, sl in enumerate(ndimage.find_objects(labels), 1):
        box = (
            slice(max(0, sl[0].start - reach), min(height, sl[0].stop + reach)),
            slice(max(0, sl[1].start - reach), min(width, sl[1].stop + reach)),
        )
        comp = labels[box] == idx
        region, _ = ndimage.label(free[box], EIGHT)
        own = region == region[comp][0]
        near = ndimage.distance_transform_edt(~comp) <= reach
        _repair(out[box], lab[box], comp, usable[box] & own & near)
    return out
