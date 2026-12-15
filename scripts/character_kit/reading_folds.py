"""Complement the long-step fold detector with short, two-bank relief evidence."""

from __future__ import annotations

import cv2
import fold_study
import numpy as np

from .visible_parts import disk, islands


def pleats(raw, ids, names, marks, fw):
    """Find narrow shaded valleys whose flanks are on the same visible cloth.

    Record these separately from long folds with pose support. A short
    depression need not identify an attachment or the direction of load.
    """
    lab = cv2.cvtColor(np.float32(raw[:, :, :3]) / 255, cv2.COLOR_RGB2Lab)
    L = lab[:, :, 0]
    allowed = np.isin(ids, [i for i, name in names.items() if name in fold_study.CLOTH]) & (
        raw[:, :, 3] >= 235
    )
    if not allowed.any():
        return []
    r = max(4, round(fw * 0.09))
    field = np.where(allowed, L, 100.0).astype("f")
    trough = cv2.morphologyEx(field, cv2.MORPH_BLACKHAT, disk(r))
    dark = (trough > 4) & allowed & (L > 25) & (marks == 0)
    dark = cv2.morphologyEx(np.uint8(dark), cv2.MORPH_OPEN, disk(max(1, fw * 0.008)))
    rows = []
    for sl, m, (x, y, w, h, n) in islands(dark, max(8, 0.0007 * fw**2)):
        if max(w, h) < 0.06 * fw or n > 0.85 * fw**2 or n < 0.105 * w * h:
            continue
        yy, xx = np.where(m)
        xy = np.array([xx + x, yy + y]).T
        eig, v = np.linalg.eigh(np.cov(xy.T))
        axis = v[:, -1]
        if (eig[1] + 0.01) < 1.7**2 * (eig[0] + 0.01):
            continue
        normal = axis[::-1] * [-1, 1]
        along = np.einsum("ij,j->i", xy, axis)
        across = np.einsum("ij,j->i", xy, normal)
        length = np.ptp(along)
        width = np.ptp(np.percentile(across, [5, 95]))
        if width < 1.6 or width > 0.24 * fw or length < max(6, 0.06 * fw):
            continue
        pts = np.outer(np.linspace(*np.percentile(along, [8, 92]), 11), axis) + np.median(across) * normal
        owner = int(np.bincount(ids[sl][m]).argmax())
        if names.get(owner) not in fold_study.CLOTH:
            continue
        radius = max(2, round(width * 0.76 + 2))
        samples = np.rint(pts[:, None, :] + np.arange(-radius, radius + 1)[None, :, None] * normal).astype(
            int
        )
        u, j = samples.transpose(2, 0, 1)
        valid = ((u >= 0) & (j >= 0) & (u < ids.shape[1]) & (j < len(ids))).all(1)
        index = (j.clip(0, len(ids) - 1), u.clip(0, ids.shape[1] - 1))
        # Every intervening sample has to be supported, not just the endpoints.
        valid &= ((ids[index] == owner) & (marks[index] == 0) & allowed[index]).all(1)
        if valid.sum() < 6:
            continue
        z = lab[index][valid]
        middle = z[:, radius]
        drop = np.minimum(z[:, 0, 0], z[:, -1, 0]) - middle[:, 0]
        tint = np.maximum(
            np.linalg.norm((z[:, 0] - middle)[:, 1:], axis=1),
            np.linalg.norm((z[:, -1] - middle)[:, 1:], axis=1),
        )
        med = float(np.median(drop))
        if not 3 < med < 32 or np.percentile(tint, 60) > 18:
            continue
        edge = np.rint(pts[valid][[0, -1]]).astype(int)
        if np.linalg.norm(edge[0] - edge[1]) < 4:
            continue
        rows.append(
            {
                "part_id": owner,
                "start": edge[0].tolist(),
                "end": edge[1].tolist(),
                "drop_L": round(med, 2),
                "supported_profiles": int(valid.sum()),
                "state": "valley_only",
            }
        )
    return rows
