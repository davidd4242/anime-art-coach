"""Corroborate a broken accent row across locks. A clip or single line is not a style cue."""

from __future__ import annotations

import cv2
import numpy as np


def coherent(mask, info):
    f = info.get("face", {})
    if f.get("eye_mid") is None or not f.get("face_width"):
        return np.zeros_like(mask)
    n, cc, stats, centres = cv2.connectedComponentsWithStats(np.uint8(mask))
    fw = f["face_width"]
    limits = (stats[:, 4] >= max(3, 0.00018 * fw * fw)) & (stats[:, 4] < 0.045 * fw * fw)
    limits[0] = False
    theta = f.get("angle", 0)
    u = np.array([np.cos(theta), np.sin(theta)])
    v = np.array([-u[1], u[0]])
    p = (centres - f["eye_mid"]) / fw
    x = np.einsum("ij,j->i", p, u)
    y = np.einsum("ij,j->i", p, v)
    limits &= (abs(x) < 0.73) & (y > -1.05) & (y < -0.18)
    keep = np.zeros(n, bool)
    for j in np.flatnonzero(limits):
        row = limits & (abs(y - y[j]) <= 0.145) & (abs(x - x[j]) < 0.81)
        if row.sum() < 2 or np.ptp(x[row]) < 0.18 or not np.any(row & (abs(x) < 0.25)):
            continue
        if np.sum(stats[row, 4]) < 0.0018 * fw * fw:
            continue
        keep |= row
    return keep[cc]


def fringe(raw, front, info, protected, guide=None):
    """Find an existing bright or colourful band on the new figure, without creating one."""
    f = info.get("face", {})
    if f.get("eye_mid") is None or not f.get("face_width"):
        return np.zeros_like(front, dtype="f")
    h, w = front.shape
    fw = f["face_width"]
    cx, cy = f["eye_mid"]
    theta = f.get("angle", 0)
    x = np.arange(w, dtype="f")[None, :] - cx
    y = np.arange(h, dtype="f")[:, None] - cy
    u = (np.cos(theta) * x + np.sin(theta) * y) / fw
    v = (-np.sin(theta) * x + np.cos(theta) * y) / fw
    valid = front & ~protected & (raw[:, :, 3] > 220) & (np.abs(u) < 0.72) & (v > -1.13) & (v < -0.16)
    if valid.sum() < 80:
        return np.zeros_like(front, dtype="f")
    L = cv2.cvtColor(np.float32(raw[:, :, :3]) / 255, cv2.COLOR_RGB2Lab)[:, :, 0]
    threshold = np.percentile(L[valid], 62)
    r = max(3.0, fw * 0.108)
    step = np.rint([-np.sin(theta) * r, np.cos(theta) * r]).astype(int)
    left, right = [np.roll(L, (s * step[1], s * step[0]), axis=(0, 1)) for s in (1, -1)]
    # A vertical search may reach the opposite canvas edge or land on
    # an ornament. Never borrow a bank from either one.
    banks = front & (raw[:, :, 3] > 220)
    valid &= (x + cx >= abs(step[0])) & (x + cx < w - abs(step[0]))
    valid &= (y + cy >= abs(step[1])) & (y + cy < h - abs(step[1]))
    for sign in (-1, 1):
        valid &= np.roll(banks, (sign * step[1], sign * step[0]), axis=(0, 1))
    if valid.sum() < 80:
        return np.zeros_like(front, dtype="f")
    both = np.minimum(L - left, L - right)
    # Do not pick ordinary lit triangles between two intensely dark troughs.
    amount = np.clip((both - 1.35) / 3.3, 0, 1) * np.clip((L - threshold - 1.0) / 3.1, 0, 1)
    amount *= valid & (abs(left - right) < 15) & (L > max(64, threshold))
    if guide is not None:
        amount *= np.clip((0.32 - abs(v - guide["centre_y"])) / 0.12, 0, 1)
        amount *= np.clip((0.72 * guide["width"] - abs(u)) / 0.16, 0, 1)
    ok = coherent(amount > 0.22, info)
    if guide is not None and ok.any():
        # Shrink to the visible cores of the dabs, never expand them to
        # compensate for a difference in the two drawings' hair coverage.
        limit = max(1, round(fw**2 * guide["area_face_width_squared"]))
        weight = cv2.GaussianBlur(np.float32(amount * ok), (0, 0), max(0.68, fw * 0.009))
        val = weight[ok]
        if val.sum() > limit:
            lo, hi = 0.0, float(val.max())
            for _ in range(16):
                mid = (lo + hi) * 0.5
                if np.clip((val - mid) / 0.26 + 0.5, 0, 1).sum() > limit:
                    lo = mid
                else:
                    hi = mid
            amount *= np.clip((weight - hi) / 0.26 + 0.5, 0, 1)
    return np.float32(amount * ok)


def geometry(mask, info):
    f = info.get("face", {})
    if not mask.any() or f.get("eye_mid") is None:
        return None
    y, x = np.where(mask)
    pts = (np.column_stack([x, y]) - np.asarray(f["eye_mid"])) / f["face_width"]
    theta = f.get("angle", 0.0)
    u = np.array([np.cos(theta), np.sin(theta)])
    return {
        "area_face_width_squared": round(len(y) / f["face_width"] ** 2, 5),
        "centre_y": round(float(np.median(pts[:, 1] * u[0] - pts[:, 0] * u[1])), 5),
        "width": round(float(np.ptp(pts[:, 0] * u[0] + pts[:, 1] * u[1])), 5),
    }
