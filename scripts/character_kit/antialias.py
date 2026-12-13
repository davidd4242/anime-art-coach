"""Fit and compare opaque silhouette boundaries without redrawing protected details."""

from __future__ import annotations

from io import BytesIO
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from resvg_py import svg_to_bytes
from scipy.ndimage import gaussian_filter1d
from skimage.measure import find_contours

from .observe import digest, read, rgba, save, write


def paths(alpha):
    # find_contours uses pixel-center coordinates. Padding leaves the image
    # ground at +1; SVG centers live at +.5 relative to the viewBox.
    for curve in find_contours(np.pad(alpha, 1), 127.5, fully_connected="high"):
        raw = curve[:, ::-1] - 0.5
        if len(raw) < 4:
            continue
        step = np.linalg.norm(np.diff(raw, axis=0), axis=1)
        d = np.r_[0, np.cumsum(step)]
        if d[-1] < 1:
            continue
        n = max(8, int(np.ceil(d[-1] * 1.25)))
        span = np.linspace(0, d[-1], n, endpoint=False)
        yield np.column_stack([np.interp(span, d, p) for p in raw.T])


def _angles(p, r=5):
    before = p - np.roll(p, r, axis=0)
    after = np.roll(p, -r, axis=0) - p
    cos = np.sum(before * after, axis=1) / np.maximum(
        1.0e-7, np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    )
    return np.arccos(np.clip(cos, -1, 1))


def _sparse_cubics(p):
    # Fit shared endpoint tangents over arc-length intervals. Recursively
    # split only where the actual silhouette is too far from the cubic.
    n = len(p)
    turn = _angles(p)
    sharp = turn > 0.77
    q = gaussian_filter1d(p, 1.12, axis=0, mode="wrap")
    q[sharp] = p[sharp]
    tangents = (np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) * 0.5
    knots = set(range(0, n, 12))
    for i in np.nonzero(sharp & (turn >= np.roll(turn, 1)) & (turn > np.roll(turn, -1)))[0]:
        knots.add(int(i))
    knots = sorted(knots) + [n]

    def interval(a, b):
        i, j = a % n, b % n
        t = np.linspace(0, 1, b - a + 1)[:, None]
        q0, q3 = q[i], q[j]
        q1 = q0 + tangents[i] * (b - a) / 3
        q2 = q3 - tangents[j] * (b - a) / 3
        if sharp[i]:
            q1 = q0 + (q3 - q0) / 3
        if sharp[j]:
            q2 = q3 - (q3 - q0) / 3
        fit = (1 - t) ** 3 * q0 + 3 * t * (1 - t) ** 2 * q1 + 3 * (1 - t) * t * t * q2 + t**3 * q3
        delta = np.linalg.norm(fit - p[np.arange(a, b + 1) % n], axis=1)
        if b - a > 2 and delta.max() > 0.61:
            split = a + int(np.clip(delta.argmax(), 1, b - a - 1))
            yield from interval(a, split)
            yield from interval(split, b)
        else:
            yield q1, q2, q3

    parts = []
    for a, b in pairwise(knots):
        parts.extend(interval(a, b))
    return q[0], parts


def _fourier(p):
    # Arc-length parameterization prevents oversampling the diagonal.
    # Attenuate only the short wavelengths. Keep corners and long waves.
    spectrum = np.fft.rfft(p, axis=0)
    freq = np.fft.rfftfreq(len(p), d=0.8)
    smooth = np.fft.irfft(spectrum * np.exp(-0.5 * (freq / 0.205) ** 4)[:, None], n=len(p), axis=0)
    displacement = smooth - p
    gain = np.clip((0.88 - _angles(p)) / 0.52, 0, 1)
    delta = (
        displacement
        * np.minimum(1.0, 0.55 / np.maximum(1.0e-6, np.linalg.norm(displacement, axis=1)))[:, None]
    )
    return p + delta * gain[:, None]


def _d(p, method):
    def pt(v):
        return f"{v[0]:.3f} {v[1]:.3f}"

    if len(p) >= 22 and method == "bezier":
        start, segments = _sparse_cubics(p)
        return "M" + pt(start) + "".join("C" + " ".join(map(pt, s)) for s in segments) + "Z"
    points = _fourier(p) if len(p) >= 22 else p
    return "M" + "L".join(map(pt, points)) + "Z"


def render(loops, shape, method):
    h, w = shape
    scale = max(1, min(4, int(np.sqrt(40000000 / (h * w)))))
    cmd = " ".join(_d(p, method) for p in loops)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f'<path fill="white" fill-rule="evenodd" d="{cmd}"/></svg>'
    )
    enlarged = svg.replace(f'width="{w}" height="{h}"', f'width="{scale * w}" height="{scale * h}"')
    png = svg_to_bytes(svg_string=enlarged, skip_system_fonts=True)
    with Image.open(BytesIO(png)) as im:
        alpha = np.array(im.convert("RGBA").getchannel("A"))
    return cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA), svg


def targets(loops, m):
    """Sample the proposed continuous boundary, including curved segments."""
    out = []
    for p in loops:
        if len(p) < 22:
            continue
        if m == "fourier":
            out.append(_fourier(p))
        else:
            origin, cubics = _sparse_cubics(p)
            for q1, q2, q3 in cubics:
                t = np.linspace(0, 1, max(2, round(np.linalg.norm(q3 - origin) * 2)), endpoint=False)[:, None]
                out.append(
                    (1 - t) ** 3 * origin + 3 * t * (1 - t) ** 2 * q1 + 3 * t * t * (1 - t) * q2 + t**3 * q3
                )
                origin = q3
    return np.vstack(out) if out else np.empty((0, 2))


def optimize(alpha, band, rawtarget, xy, blend=0.32, regularize=0.08):
    """Relax bilinear alpha samples to half coverage on the fitted curve.
    The vector coverage is the prior. Only the narrow allowed band can move.
    """
    h, w = alpha.shape
    x, y = xy.T - 0.5
    l, t = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - l, y - t
    valid = (l >= 0) & (t >= 0) & (l < w - 1) & (t < h - 1)
    ids = np.column_stack([t * w + l, t * w + l + 1, (t + 1) * w + l, (t + 1) * w + l + 1])[valid]
    weights = np.column_stack([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])[valid]
    if not len(ids):
        return alpha
    keep = np.all(band.ravel()[ids] | (weights < 0.25), 1)
    ids, weights = ids[keep], weights[keep]
    support, indices = np.unique(ids, return_inverse=True)
    indices = indices.reshape(ids.shape)
    mutable = band.ravel()[support]
    raw = alpha.ravel()[support].astype(float)
    bias = (rawtarget.ravel()[support] - raw) * blend * mutable
    den = np.bincount(indices.ravel(), weights=weights.ravel(), minlength=len(raw))
    curr = bias.copy()
    for k in range(12):
        residual = 127.5 - np.sum((raw + curr)[indices] * weights, axis=1)
        delta = np.bincount(
            indices.ravel(), weights=(residual[:, None] * weights).ravel(), minlength=len(raw)
        )
        curr += 0.86 * mutable * (delta - regularize * (curr - bias)) / (den + regularize)
        curr = np.clip(curr, -raw, 255 - raw)
    a = alpha.astype("f")
    a.ravel()[support] = raw + curr
    return a


def _roughness(loops):
    # High-frequency normal residual on low-curvature contours, in pixels.
    ss = 0.0
    count = 0
    for p in loops:
        if len(p) < 40:
            continue
        smooth = gaussian_filter1d(p, 1.45, axis=0, mode="wrap")
        v = np.roll(smooth, -1, axis=0) - np.roll(smooth, 1, axis=0)
        norm = np.linalg.norm(v, axis=1)
        delta = smooth - p
        d = (delta[:, 0] * v[:, 1] - delta[:, 1] * v[:, 0]) / np.maximum(0.001, norm)
        valid = (_angles(smooth, 7) < 0.48) & (norm > 1)
        ss += np.sum(d[valid] ** 2)
        count += valid.sum()
    return float(np.sqrt(ss / max(1, count)))


def _support(alpha, protect):
    solid = alpha >= 128
    inside = cv2.distanceTransform(np.uint8(solid), cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(np.uint8(~solid), cv2.DIST_L2, 5)
    # A thin feature has no neighbouring 2-pixel core. Its soft boundary
    # may be intentional. Exclude such features and extended soft glows.
    ker = np.ones((5, 5), np.uint8)
    firm = (cv2.dilate(alpha, ker) > 231) & (cv2.erode(alpha, ker) < 24)
    safe = cv2.dilate(inside, ker) >= 2
    band = ((inside + outside) <= 1.45) & firm & safe & ~protect
    return solid, band, outside


def _fringe(alpha, solid, distance, protect):
    # Only very low-coverage, detached specks or a faint residue well
    # outside any supported stroke. Keep low-alpha strokes on a soft tail.
    support = cv2.dilate(alpha, np.ones((7, 7), np.uint8))
    return (alpha > 0) & (alpha <= 7) & (support <= 12) & (distance > 3.5) & ~solid & ~protect


def _apply(raw, estimate, protect, amount, clean):
    alpha = raw[:, :, 3]
    out = raw.copy()
    solid, band, distance = _support(alpha, protect)
    delta = np.clip(estimate.astype(np.float32) - alpha, -93, 93)
    corrected = alpha + amount * delta
    # No change of topology at the 50% contour, including holes and hair tips.
    corrected = np.where(solid, np.maximum(128, corrected), np.minimum(127, corrected))
    out[band, 3] = np.uint8(np.rint(corrected[band]))
    fringe = _fringe(alpha, solid, distance, protect) if clean else np.zeros_like(band)
    out[fringe, 3] = 0
    need = band & (alpha < 22) & (out[:, :, 3] > alpha)
    if need.any():
        visible = alpha >= 128
        _, labels = cv2.distanceTransformWithLabels(
            np.uint8(~visible), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        out[need, :3] = raw[visible, :3][labels[need] - 1]
    changed = np.any(raw != out, axis=2)
    if (
        not np.array_equal(out[:, :, 3] >= 128, solid)
        or np.any(changed & protect)
        or np.any(changed & ~(band | fringe))
    ):
        raise RuntimeError("Edge edit escaped its permitted pixels")
    return out, band, fringe


def antialias(source, output, *, guard=None, method="compare", amount=0.9, clean=True):
    if not 0 <= amount <= 1 or method not in ("bezier", "fourier", "compare"):
        raise ValueError("Invalid edge options")
    picture = rgba(source)
    raw = np.array(picture)
    out = Path(output)
    a = raw[:, :, 3]
    if not (np.any(a >= 128) and np.any(a < 128)):
        raise ValueError("Supply an isolated RGBA character with foreground and background")
    protect = np.zeros_like(a, bool)
    if guard is not None:
        guard = Path(guard)
        meta = read(guard / "report.json")
        if digest(source) != meta["source_sha256"] or digest(guard / "protect.png") != meta["guard_sha256"]:
            raise ValueError("Wrong image or changed guard")
        with Image.open(guard / "protect.png") as g:
            protect = np.array(g.convert("L")) > 0
        if protect.shape != a.shape:
            raise ValueError("Mismatched protection dimensions")
    out.mkdir(parents=True, exist_ok=False)
    loops = list(paths(a))
    baseline = _roughness(loops)
    variants = {}
    best = "original"
    minimum = baseline
    _, eligible, _ = _support(a, protect)
    for option in ("bezier", "fourier") if method == "compare" else (method,):
        fitted, vector = render(loops, a.shape, option)
        # Match the half-alpha contour after rasterization. Simply replacing
        # the input coverage with the vector render can add quantization noise.
        samples = targets(loops, option)
        projected = optimize(a, eligible, fitted, samples)
        candidates = []
        for level in (amount, amount * 0.65, amount * 0.35):
            trial, band, fringe = _apply(raw, projected, protect, level, clean and amount > 0)
            candidates.append((_roughness(paths(trial[:, :, 3])), level))
        rough, accepted = min(candidates)
        result, band, fringe = _apply(raw, projected, protect, accepted, clean and amount > 0)
        al = result[:, :, 3]
        diff = np.any(raw != result, axis=2)
        area = float(abs(al.sum(dtype=float) - a.sum(dtype=float)) / max(1, a.sum(dtype=float)))
        report = {
            "accepted_amount": accepted,
            "roughness": round(rough, 7),
            "relative_area_change": round(area, 8),
            "edge_pixels": int(np.sum(band & diff)),
            "speck_pixels": int(fringe.sum()),
            "changed": int(diff.sum()),
            "protected_changes": int((diff & protect).sum()),
            "half_alpha_changes": int(((a >= 128) != (al >= 128)).sum()),
            "cubic_count": vector.count("C"),
        }
        variants[option] = report
        (out / (option + ".svg")).write_text(vector, encoding="utf-8")
        save(out / (option + ".png"), result)
        if rough < minimum:
            best = option
            minimum = rough
    save(out / "allowed.png", band | fringe)
    save(out / "protect.png", protect)
    save(out / "faint_residue.png", fringe)
    import shutil

    if best == "original":
        # Leave an already smoother silhouette alone.
        kept = raw.copy()
        kept[fringe, 3] = 0
        save(out / "result.png", kept)
    else:
        shutil.copyfile(out / (best + ".png"), out / "result.png")
    with Image.open(out / "result.png") as f:
        final = np.array(f)
    save(out / "change_mask.png", np.any(raw != final, 2))
    report = {
        "source_sha256": digest(source),
        "result_sha256": digest(out / "result.png"),
        "guard_sha256": digest(out / "protect.png"),
        "original_roughness": round(baseline, 7),
        "chosen": best,
        "methods": variants,
        "contours": len(loops),
        "amount": amount,
        "clean": clean,
        "metric": "RMS high-frequency normal displacement in pixels. Lower is smoother on gently curved regions.",
    }
    write(out / "report.json", report)
    return report
