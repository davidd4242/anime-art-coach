"""Subdivide eyebrow strokes, eyelids, sclera and iris on the character itself."""

from __future__ import annotations

import cv2
import numpy as np


def masks(raw, info):
    face = info["face"]
    if "points" not in face:
        return
    h, w = raw.shape[:2]
    points = np.asarray(face["points"])
    for j, side in enumerate(("l", "r")):
        if j >= len(face["eyes"]):
            continue
        e = face["eyes"][j]
        if e["closed_or_narrow"]:
            continue
        lid = points[11 + j * 6 : 17 + j * 6, :2]
        brow = points[5 + j * 3 : 8 + j * 3, :2]
        span = np.linalg.norm(lid[2] - lid[0])
        if span < 8:
            continue
        corner = (lid[2] - lid[0]) / span
        normal = np.array([-corner[1], corner[0]])
        all_points = np.vstack((lid, brow))
        l, t = np.maximum(0, np.floor(all_points.min(0) - 0.5 * span).astype(int))
        r, b = np.minimum((w, h), np.ceil(all_points.max(0) + 0.5 * span).astype(int))
        tile = raw[t:b, l:r, :3].copy()
        light = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
        rows, cols = np.indices(light.shape, dtype=float)
        xy = np.stack([cols + l, rows + t], axis=2)

        def projection(offset, v, span=span):
            return np.einsum("...j,j->...", offset, v) / span

        def coords(pt, lid=lid, corner=corner, normal=normal, projection=projection):
            return projection(pt - lid[0], corner), projection(pt - lid[0], normal)

        x, y = coords(xy)
        u, v = coords(lid)

        def curve(xv, yv, x=x):
            if np.ptp(xv) < 0.08 or abs(np.diff(xv)).min() < 0.01:
                return np.full_like(x, float(np.mean(yv)))
            return np.polyval(np.polyfit(xv, yv, 2), np.clip(x, xv.min() - 0.12, xv.max() + 0.12))

        upper = curve(u[:3], v[:3])
        lower = curve(u[3:], v[3:])
        inward = x if j == 0 else 1 - x
        aperture = (x > -0.065) & (x < 1.065) & (y > upper - 0.02) & (y < lower + 0.055)
        edge_contrast = cv2.morphologyEx(
            light,
            cv2.MORPH_BLACKHAT,
            np.ones((max(3, round(0.15 * span)), max(3, round(0.065 * span))), np.uint8),
        )
        # Keep actual local ink close to the three brow control points.
        ux, vy = coords(brow)
        base = curve(ux, vy)
        brow_signal = (
            (abs(y - base) < 0.104)
            & (edge_contrast > 10)
            & (light < 204)
            & (x >= ux.min() - 0.11)
            & (x <= ux.max() + 0.11)
        )
        f = (x - ux.min()) / max(0.1, np.ptp(ux))
        f = f if j else 1 - f
        regions = {
            "brow_head": brow_signal & (f < 0.32),
            "brow_arch": brow_signal & (f >= 0.32) & (f < 0.68),
            "brow_tail": brow_signal & (f >= 0.68),
        }
        lashes = (light < 153) | (edge_contrast > 19)
        regions["outer_corner"] = (
            (inward < 0.19) & (inward > -0.29) & (y > upper - 0.19) & (y < lower + 0.075) & lashes
        )
        regions["inner_corner"] = (
            (inward > 0.81)
            & (inward < 1.13)
            & (y > upper - 0.17)
            & (y < lower + 0.075)
            & (lashes | (light > 218))
        )
        regions["upper_lid"] = (x > -0.16) & (x < 1.12) & (y > upper - 0.175) & (y < upper + 0.112) & lashes
        regions["lower_lid"] = (
            (x > 0.02) & (x < 0.98) & (abs(y - lower) < 0.085) & ((edge_contrast > 5) | (light < 205))
        )
        if "iris" in e["study"]:
            a, d, rx, ry = e["study"]["iris"]
            iris_center = np.array(e["box"][:2]) + [a, d]
            ux, vy = coords(iris_center)
            xi = (x - ux) * span / max(2, rx)
            eta = (y - vy) * span / max(2, ry)
            rad = np.hypot(xi, eta)
            core = aperture & (rad < 1.08)
            white = aperture & ~core & (light > 174)
            regions.update(
                outer_white=white & (inward < 0.5),
                inner_white=white & (inward >= 0.5),
                iris_rim=core & (rad >= 0.72),
                iris_upper=core & (eta < 0) & (rad < 0.93),
                iris_lower=core & (eta >= 0) & (rad < 0.93),
                upper_spark=core & (eta < 0) & (light > 198),
                lower_spark=core & (eta >= 0) & (light > 205),
            )
        for name, region in regions.items():
            if region.sum() < 2:
                continue
            full = np.zeros((h, w), bool)
            full[t:b, l:r] = region
            yield (
                name + "_" + side,
                full,
                {
                    "kind": "eye_component",
                    "owner": ("brow_" if name.startswith("brow") else "eye_") + side,
                    "method": "oriented_lid_fit_and_local_pigment",
                    "critical": True,
                },
            )
