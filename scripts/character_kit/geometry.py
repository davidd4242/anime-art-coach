"""Proportion transfer on a reversible coordinate map, with fold-over rejection."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import xlogy

from .observe import FEATURES


def features(info):
    if info.get("face", {}).get("points") is None:
        return {}
    p = np.array(info["face"]["points"])[:, :2]
    return {key: p[list(ix)] for key, ix in FEATURES.items()}


def body_frame(info):
    x, y, w, h = info["body_xywh"]
    return np.array([x + w / 2, y]), float(h)


def basis(face):
    c, s = np.cos(face["angle"]), np.sin(face["angle"])
    return np.array([[c, s], [-s, c]])


def _ratio(a, b, lo=0.7, hi=1.28):
    return float(np.clip(b / max(a, 1.0e-6), lo, hi))


def plan(content, style=None, strength=0.78):
    if not 0 <= strength <= 1:
        raise ValueError("Strength must be in [0,1]")
    w, h = content["analysis_size"]
    f = content["face"]
    b = content["body_ratios"]
    coords = []
    report = {}

    def add(key, src, dst, weight=1.0):
        pt = np.asarray(src, float)
        dst = pt + strength * weight * (np.asarray(dst) - pt)
        if not (0 <= pt[0] < w and 0 <= pt[1] < h):
            return
        if any(np.linalg.norm(pt - np.array(rec["source"])) < 2 for rec in coords):
            return
        coords.append({"key": key, "source": pt.tolist(), "guide": dst.tolist()})

    for x in np.linspace(0.0, w - 1, 5):
        for y in [0, h - 1]:
            add("border", (x, y), (x, y))
    for y in np.linspace(0.0, h - 1, 9)[1:-1]:
        for x in [0, w - 1]:
            add("border", (x, y), (x, y))
    if style is None:
        return {"points": coords, "size": [w, h], "effect": "identity", "strength": 0.0, "measurements": {}}
    sf = style["face"]
    if (
        f["state"] != "measured"
        or sf["state"] != "measured"
        or any(v.get("closed_or_narrow") for v in f["eyes"] + sf["eyes"])
    ):
        report["face"] = "unmeasured_or_closed_keep_source"
    else:
        so = style["body_ratios"]
        factor = _ratio(b["face_width"], so["face_width"], 0.8, 1.14)
        p = np.array(f["points"])[:, :2]
        fp = features(content)
        centre = np.array(f["eye_mid"])
        B = basis(f)
        src = f["ratios"]
        target = sf["ratios"]
        report["face_width_scale"] = factor
        for i in range(5):
            add("jaw_" + str(i), p[i], centre + (p[i] - centre) * factor)
        for j, vec in enumerate(([-0.65, -0.65], [0, -0.9], [0.65, -0.65], [-0.74, 0.21], [0.74, 0.21])):
            base = np.asarray(vec) @ B * f["face_width"]
            add("head_" + str(j), centre + base, centre + factor * base)
        eye_scale = np.array(
            [
                _ratio(src["eye_width"], target["eye_width"], 0.84, 1.15),
                _ratio(src["eye_height"], target["eye_height"], 0.62, 1.28),
            ]
        )
        eye_gap = _ratio(src["eye_spacing"], target["eye_spacing"], 0.84, 1.16)
        for name, idx in FEATURES.items():
            local = fp[name]
            start = local.mean(0)
            v = (start - centre) @ B.T
            if name.startswith("eye"):
                v[0] *= eye_gap
                stretch = eye_scale
            elif name.startswith("brow"):
                v *= np.array([eye_gap, _ratio(src["brow_gap"], target["brow_gap"], 0.75, 1.20)])
                stretch = [_ratio(src["brow_width"], target["brow_width"], 0.83, 1.17), 1.0]
            else:
                v[1] *= _ratio(src[name + "_y"], target[name + "_y"], 0.85, 1.15)
                stretch = (
                    [_ratio(src["mouth_width"], target["mouth_width"], 0.8, 1.2), 1.0]
                    if name == "mouth"
                    else [1.0, 1.0]
                )
            dest = centre + (v + ((local - start) @ B.T) * stretch) @ B * factor
            for index, a, c in zip(idx, local, dest, strict=True):
                if f["points"][index][2] > 0.30:
                    add(name + "_" + str(index), a, c)
        report.update(eye_xy_scale=eye_scale.tolist(), eye_gap_scale=eye_gap)
    # Copy proportions only. Preserve each source limb direction, covering
    # sleeve, pose and asymmetric accessory. An occluded endpoint has less pull.
    for side in ("left", "right"):
        for root, limbs in [
            ("shoulder", [("elbow", "upper_arm"), ("wrist", "forearm")]),
            ("hip", [("knee", "thigh"), ("ankle", "shin")]),
        ]:
            pt = content["joints"].get(side + "_" + root)
            if not pt:
                continue
            src = np.asarray(pt["xy"], float)
            target = src.copy()
            add(side + "_" + root, src, target)
            for joint, segment in limbs:
                name = side + "_" + joint
                key = side + "_" + segment
                cur = content["joints"].get(name)
                if not cur or key not in b or key not in style["body_ratios"]:
                    break
                end = np.asarray(cur["xy"], float)
                factor = _ratio(b[key], style["body_ratios"][key], 0.87, 1.15)
                measured = content["both_endpoints_projected"][key] and style["both_endpoints_projected"][key]
                trust = 1 if measured else 0.35
                if "uncertain" in (cur["status"], pt["status"]):
                    trust = 0
                factor = 1 + trust * (factor - 1)
                dest = target + (end - src) * factor
                if joint == "ankle":
                    # Keep clearance at the toes.
                    dest[1] = min(dest[1], end[1] + 0.012 * h)
                add(name, end, dest)
                add(key + "_mid", (src + end) / 2, (target + dest) / 2)
                report[key] = {"factor": round(factor, 5), "confidence_weight": trust}
                src, target, pt = end, dest, cur
    return {
        "points": coords,
        "size": [w, h],
        "strength": strength,
        "effect": "proportions",
        "measurements": report,
    }


def _spline(xy, values, queries, smoothing):
    """Thin-plate interpolation with an affine tail and finite-value checks."""

    def kernel(pts):
        distance = cdist(pts, xy, metric="sqeuclidean")
        return 0.5 * xlogy(distance, distance)

    def affine(pts):
        return np.column_stack([np.ones(len(pts)), pts])

    a = affine(xy)
    system = np.block([[kernel(xy) + smoothing * np.eye(len(xy)), a], [a.T, np.zeros((3, 3))]])
    coefficients = np.linalg.solve(system, np.vstack([values, np.zeros((3, 2))]))
    mapped = []
    for start in range(0, len(queries), 8192):
        sample = queries[start : start + 8192]
        basis_values = np.hstack((kernel(sample), affine(sample)))
        mapped.append(np.einsum("ij,jk->ik", basis_values, coefficients))
    result = np.vstack(mapped)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite transformation")
    return result


def fit_grid(size, source, target, smoothing=1.0e-5):
    """Return a destination-to-source map. Destinations may have arbitrary aspect."""
    w, h = map(int, size)
    # Sample a smooth displacement field at fixed lattice knots, including
    # the borders. Interpolate displacements, not pixel positions.
    div = max(1, int(max(w, h) / 460))
    x, y = np.meshgrid(np.linspace(0, w - 1, max(3, w // div)), np.linspace(0, h - 1, max(3, h // div)))
    normal = max(w, h)
    sample = np.column_stack([x.ravel(), y.ravel()]) / normal
    shift = (
        _spline(target / normal, source - target, sample, smoothing).reshape(*x.shape, 2).astype(np.float32)
    )
    dx, dy = np.moveaxis(cv2.resize(shift, (w, h), interpolation=cv2.INTER_CUBIC), -1, 0)
    return np.ascontiguousarray(dx + np.arange(w, dtype=np.float32)[None, :]), np.ascontiguousarray(
        dy + np.arange(h, dtype=np.float32)[:, None]
    )


def mapping(geometry):
    w, h = geometry["size"]
    src = np.array([r["source"] for r in geometry["points"]])
    dst = np.array([r["guide"] for r in geometry["points"]])
    if np.allclose(src, dst):
        geometry["accepted_strength"] = 0.0
        geometry["min_jacobian"] = 1.0
        return np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    for factor in (1, 0.85, 0.7, 0.5, 0.25):
        chosen = src + (dst - src) * factor
        x, y = fit_grid((w, h), src, chosen)
        xy, xx = np.gradient(x)
        yy, yx = np.gradient(y)
        j = xx * yy - xy * yx
        if np.isfinite(j).all() and j.min() > 0.19 and j.max() < 3.5:
            geometry["min_jacobian"] = round(float(j.min()), 5)
            geometry["max_jacobian"] = round(float(j.max()), 5)
            geometry["accepted_strength"] = geometry["strength"] * factor
            for rec, pt in zip(geometry["points"], chosen, strict=True):
                rec["guide"] = pt.round(4).tolist()
            return x, y
    raise ValueError("Unstable control points. No folded guide was exported.")


def remap(source, grid, nearest=False):
    return cv2.remap(
        source, *grid, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )


def reshape_rgba(raw, grid):
    if not grid:
        return raw.copy()
    data = raw.astype(np.float32)
    data[:, :, :3] *= data[:, :, 3, None] / 255
    result = remap(data, grid)
    result[:, :, :3] *= 255 / np.maximum(result[:, :, 3, None], 1.0)
    quantized = np.uint8(np.clip(np.rint(result), 0, 255))
    if result.shape == raw.shape:
        # Preserve even the unassociated RGB in stationary transparent pixels.
        stable = (grid[0] == np.arange(raw.shape[1])[None, :]) & (grid[1] == np.arange(raw.shape[0])[:, None])
        quantized[stable] = raw[stable]
    return quantized


def relocate(points, geometry):
    """Move source annotations with the same landmarks as the guide."""
    source = np.float64([r["source"] for r in geometry["points"]])
    target = np.float64([r["guide"] for r in geometry["points"]])
    normal = max(geometry["size"])
    return points + _spline(source / normal, target - source, points / normal, 1.0e-5)
