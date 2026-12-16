"""串色局部修复：只从受染侧取色，沿接缝方向保留渐变，证据不足保留原值。

restore(lab, mask, valid, ink, pen, donor_xy, receiver_xy) -> float32 H x W x 3 Lab
- 取色源：valid、非墨线且离墨线 > pen、不贴 mask（外扩 1px）、与受染侧参考色
  相近（离受染参考色 < SIDE_RATIO x 离供色参考色）、且与 receiver_xy 邻域经
  四连通、无色阶跳变相连的像素；供色面、墨线、透明区与第三件表面都被排除。
- 估色：接缝法向 n = receiver - donor，切向 t 垂直于 n。按 (t / pen, s / REACH)
  的各向异性距离取最近 NEIGHBORS 个源像素加权，切向贴近、法向外推，渐变随 t 保留。
- 只改真缺陷：mask 内 valid、非墨线像素，偏差主要沿“受染色 -> 供色”方向且
  >= DEFECT_MIN 才替换；无依据（两侧色差不足、源不够、偏差不像串色，如高光/小物件）保留。
- 输入契约错误（类型、尺寸、笔宽、坐标越界或落在 mask 内）报 ValueError。
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

REACH = 40.0  # 法向最远取样距离（px），对应裁图外扩上限
MIN_SEPARATION = 3.0  # 两侧参考色 ΔE76 低于此值：无依据
SIDE_RATIO = 0.5  # 源像素离受染参考色须 < 该倍数 x 离供色参考色
EDGE_FRACTION = 0.5  # 相邻色差 > 两侧色差 x 该比例视为表面边界
EDGE_RANGE = (3.0, 15.0)
NEIGHBORS = 8
MIN_SUPPORT = 3
DEFECT_MIN = 2.0  # 沿串色方向的最小偏差
PERP_FRACTION = 0.5  # 垂直于串色方向的偏差上限（相对沿向偏差）
PERP_SLACK = 3.0
FOUR = ndimage.generate_binary_structure(2, 1)

__all__ = ["restore"]


def _check(lab, mask, valid, ink, pen):
    if not isinstance(lab, np.ndarray) or lab.dtype != np.float32:
        raise ValueError("lab 必须是 float32 ndarray")
    if lab.ndim != 3 or lab.shape[2] != 3 or 0 in lab.shape[:2]:
        raise ValueError("lab 必须是非空 H x W x 3")
    if not np.all(np.isfinite(lab)):
        raise ValueError("lab 含非有限值")
    shape = lab.shape[:2]
    for name, arr in (("mask", mask), ("valid", valid), ("ink", ink)):
        if name == "mask" and arr is None:
            continue
        if not isinstance(arr, np.ndarray) or arr.dtype != np.bool_ or arr.shape != shape:
            raise ValueError(f"{name} 必须是 {shape} 的 bool ndarray")
    if isinstance(pen, (bool, np.bool_)) or not isinstance(pen, (int, float, np.integer, np.floating)):
        raise ValueError("pen 必须是数值")  # noqa: TRY004 - invalid observation
    if not np.isfinite(pen) or pen <= 0:
        raise ValueError("pen 必须为正")
    return shape, float(pen)


def _point(name, xy, shape, mask):
    try:
        x, y = xy
    except (TypeError, ValueError):
        raise ValueError(f"{name} 必须是 (x, y)") from None
    for v in (x, y):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"{name} 必须是整数坐标")  # noqa: TRY004 - invalid observation
    x, y = int(x), int(y)
    if not (0 <= x < shape[1] and 0 <= y < shape[0]):
        raise ValueError(f"{name} 超出图像范围")
    if mask is not None and mask[y, x]:
        raise ValueError(f"{name} 不得落在 mask 内")
    return x, y


def _disk(shape, xy, radius):
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= radius * radius


def _reference(lab, usable, xy, radius):
    near = _disk(usable.shape, xy, radius) & usable
    return np.median(lab[near].astype(np.float64), axis=0) if near.any() else None


def _receiver_surface(lab, usable, receiver, radius, r_ref, d_ref, sep):
    edge = float(np.clip(EDGE_FRACTION * sep, *EDGE_RANGE))
    jump = np.zeros(usable.shape, bool)
    dy = (np.linalg.norm(lab[1:] - lab[:-1], axis=-1) > edge) & usable[1:] & usable[:-1]
    dx = (np.linalg.norm(lab[:, 1:] - lab[:, :-1], axis=-1) > edge) & usable[:, 1:] & usable[:, :-1]
    jump[1:] |= dy
    jump[:-1] |= dy
    jump[:, 1:] |= dx
    jump[:, :-1] |= dx
    near_r = np.linalg.norm(lab - r_ref, axis=-1)
    near_d = np.linalg.norm(lab - d_ref, axis=-1)
    like = usable & ~jump & (near_r < SIDE_RATIO * near_d)
    labels, _ = ndimage.label(like, structure=FOUR)
    seeds = np.unique(labels[_disk(usable.shape, receiver, radius) & like])
    return np.isin(labels, seeds[seeds > 0])


def _estimate(lab, targets, source, donor, receiver, pen):
    normal = np.subtract(receiver, donor, dtype=np.float64)
    normal /= np.linalg.norm(normal)
    tangent = np.array([-normal[1], normal[0]])

    def frame(region):
        ys, xs = np.nonzero(region)
        pts = np.stack([xs, ys], axis=1).astype(np.float64)
        return (
            ys,
            xs,
            np.stack(
                [
                    np.sum(pts * tangent, axis=1) / max(pen, 1.0),
                    np.sum(pts * normal, axis=1) / REACH,
                ],
                axis=1,
            ),
        )

    sy, sx, s_coord = frame(source)
    ty, tx, t_coord = frame(targets)
    k = min(NEIGHBORS, sy.size)
    dist, idx = cKDTree(s_coord).query(t_coord, k=k, distance_upper_bound=1.0)
    dist, idx = dist.reshape(ty.size, k), idx.reshape(ty.size, k)
    found = np.isfinite(dist)
    weight = np.where(found, np.exp(-4.0 * np.where(found, dist, 0.0) ** 2), 0.0)
    colors = lab[sy, sx][np.where(found, idx, 0)]
    est = (weight[..., None] * colors).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12)[:, None]
    return ty, tx, est, found.sum(axis=1) >= MIN_SUPPORT


def restore(lab, mask, valid, ink, pen, donor_xy, receiver_xy):
    shape, pen = _check(lab, mask, valid, ink, pen)
    donor = _point("donor_xy", donor_xy, shape, mask)
    receiver = _point("receiver_xy", receiver_xy, shape, mask)
    if donor == receiver:
        raise ValueError("donor_xy 与 receiver_xy 不能相同")
    out = lab.copy()
    if mask is None or not (targets := mask & valid & ~ink).any():
        return out
    f = lab.astype(np.float64)
    usable = valid & ~ink & ~ndimage.binary_dilation(mask, structure=FOUR)
    if ink.any():
        usable &= ndimage.distance_transform_edt(~ink) > pen
    radius = max(2.0, pen)
    r_ref, d_ref = (
        _reference(f, usable, receiver, radius),
        _reference(f, usable, donor, radius),
    )
    if r_ref is None or d_ref is None:
        return out
    sep = float(np.linalg.norm(d_ref - r_ref))
    if sep < MIN_SEPARATION:
        return out
    source = _receiver_surface(f, usable, receiver, radius, r_ref, d_ref, sep)
    if np.count_nonzero(source) < MIN_SUPPORT:
        return out
    ty, tx, est, ok = _estimate(f, targets, source, donor, receiver, pen)
    axis = (d_ref - r_ref) / sep
    diff = f[ty, tx] - est
    along = np.sum(diff * axis, axis=1)
    perp = np.linalg.norm(diff - along[:, None] * axis, axis=1)
    fix = ok & (along >= DEFECT_MIN) & (perp <= PERP_FRACTION * along + PERP_SLACK)
    out[ty[fix], tx[fix]] = est[fix].astype(np.float32)
    return out
