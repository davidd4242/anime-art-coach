"""Fit small vector paint corrections in crop coordinates, then render them with resvg."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from itertools import combinations

import cv2
import numpy as np
from paint_guards import structural_marks
from paint_study import detail_floor, gray
from PIL import Image
from skimage.morphology import skeletonize


@dataclass
class Patch:
    rgb: np.ndarray  # original display RGB, 0..1
    target: np.ndarray  # requested area, no padding
    allowed: np.ndarray  # hard visibility, anatomy, protection and depth gates
    groups: np.ndarray
    parts: np.ndarray
    ink: np.ndarray
    shadow: np.ndarray
    highlight: np.ndarray
    depth: np.ndarray
    radius: int  # measured on the full canvas


class Skip(Exception):
    """An ambiguous crop is evidence for review, never a reason to expand the edit."""


def render(svg):
    from resvg_py import svg_to_bytes

    with Image.open(BytesIO(svg_to_bytes(svg_string=svg, skip_system_fonts=True))) as im:
        return np.asarray(im.convert("RGBA"), dtype=np.float32) / 255


def document(shape, body):
    h, w = shape
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">\n{body}\n</svg>\n'
    )


def color(rgb):
    return "#" + "".join(f"{v:02x}" for v in np.uint8(np.clip(np.rint(rgb * 255), 0, 255)))


def point(p):
    return f"{p[0]:.3f},{p[1]:.3f}"


def gradient_svg(mask, sample, rgb):
    """Robustly fit a local colour plane, then project it onto the main colour axis."""
    y, x = np.nonzero(sample)
    if len(x) < 12:
        raise Skip("insufficient same-surface paint around mark")
    basis = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
    values = rgb[sample]
    keep = np.ones(len(values), bool)
    for _ in range(3):
        coeff, _, rank, _ = np.linalg.lstsq(basis[keep], values[keep], rcond=None)
        if rank < 3:
            raise Skip("degenerate colour samples")
        residual = np.max(abs(np.einsum("ij,jk->ik", basis, coeff) - values), axis=1)
        keep = residual <= max(0.008, 2.5 * np.median(residual))
    if np.median(residual) > 0.032:
        raise Skip("neighbouring paint is too complex for a smooth gradient")
    # Reject one-sided extrapolation across folds or silhouettes.
    hull = cv2.convexHull(np.float32(basis[keep, :2] - 0.5))
    support = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(support, np.int32(hull), 1)
    mask = mask & (support > 0)
    if not mask.any():
        raise Skip("no two-sided colour support")
    axis = np.linalg.svd(coeff[:2], full_matrices=False)[0][:, 0]
    centre = basis[keep, :2].mean(axis=0)
    span = np.sum((basis[keep, :2] - centre) * axis, axis=1)
    p = centre + axis * span.min()
    q = centre + axis * span.max()
    start, end = np.dot(np.r_[p, 1.0], coeff), np.dot(np.r_[q, 1.0], coeff)
    # One pixel of bleed allows resvg to anti-alias; a separate mask clips writeback.
    support = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(support, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    paths = []
    for contour in contours:
        pts = cv2.approxPolyDP(contour, 0.45, True).reshape(-1, 2)
        if len(pts) >= 3:
            paths.append("M" + " L".join(map(point, pts + 0.5)) + " Z")
    if not paths:
        raise Skip("no paintable contour")
    body = (
        f'<defs><linearGradient id="paint" gradientUnits="userSpaceOnUse" '
        f'x1="{p[0]:.3f}" y1="{p[1]:.3f}" x2="{q[0]:.3f}" y2="{q[1]:.3f}">\n'
        f'  <stop offset="0" stop-color="{color(start)}"/>\n'
        f'  <stop offset="1" stop-color="{color(end)}"/>\n'
        "</linearGradient></defs>\n"
        f'<path fill="url(#paint)" fill-rule="evenodd" d="{" ".join(paths)}"/>'
    )
    return document(mask.shape, body), mask


def tone(patch, action, materials, study, references, automatic, part_names=None):
    radius = patch.radius
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    raw_value = gray(patch.rgb)
    value = cv2.GaussianBlur(raw_value, (0, 0), 0.7)
    glare = action == "glare"
    signal = cv2.morphologyEx(value, cv2.MORPH_TOPHAT if glare else cv2.MORPH_BLACKHAT, kernel)
    layer = patch.highlight if glare else patch.shadow
    free = patch.allowed & (patch.ink < 0.08) & (patch.parts > 0) & (patch.groups > 0)
    initial = patch.target & free & (signal > 0.008) & (layer > 0.002)
    if initial.sum() < 4:
        raise Skip("no supported mark on the requested paint layer")
    pairs, counts = np.unique(
        np.stack((patch.groups[initial], patch.parts[initial]), 1), axis=0, return_counts=True
    )
    group, part = map(int, pairs[counts.argmax()])
    material = materials.get(group, "unknown")
    name = (part_names or {}).get(part)
    hair = name in ("hair", "braid", "bangs") or material == "hair"
    if hair:
        material = "hair"
    if automatic and (material != "skin" or counts.max() < 0.85 * initial.sum()):
        raise Skip("uncertain material or part boundary")
    surface = free & (patch.groups == group) & (patch.parts == part)
    centre_z = float(np.median(patch.depth[surface & initial]))
    surface &= abs(patch.depth - centre_z) <= 0.09
    guard, evidence = structural_marks(raw_value, surface, initial, radius, hair)
    surface &= ~guard
    if (initial & surface).sum() < 4 and guard.any():
        raise Skip("intentional hair ribbon or cast-shadow boundary")
    floor, n_refs = detail_floor(study, references, material, action)
    strong = surface & initial & (signal > floor / 255)
    if strong.sum() < 4:
        raise Skip("within reference contrast or across a depth break")
    # Only extend into the shoulders of the same stroke. Avoid changing a broad
    # shadow just because it lies inside a manually supplied rectangle.
    near = cv2.dilate(np.uint8(strong), np.ones((3, 3), np.uint8)) > 0
    mark = surface & patch.target & near & (layer > 0.001)
    ring = cv2.dilate(mark.astype(np.uint8), kernel) > 0
    buffer = cv2.dilate(mark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    sample = ring & surface & ~buffer & (signal < 0.012)
    svg, mark = gradient_svg(mark, sample, patch.rgb)
    paint = render(svg)
    sign = 1 if glare else -1
    contrast = sign * (gray(patch.rgb) - gray(paint[..., :3]))
    # Leave the reference's residual contrast and the broad underlying light intact.
    delta = np.maximum(contrast - floor / 255, 0)
    limit = np.minimum(1.45 * signal, 0.065)
    weight = np.minimum(delta, limit) / np.maximum(contrast, 1e-6)
    weight *= paint[..., 3] * mark * (contrast < 0.12)
    return (
        svg,
        paint[..., :3],
        weight,
        {
            "material": material,
            "group": group,
            "part_id": part,
            "reference_count": n_refs,
            "residual_codes": round(floor, 3),
            "sample_pixels": int(sample.sum()),
            "structural_guard": evidence,
        },
    )


def endpoints(ink, radius):
    """Estimate the tangent leaving each isolated stroke end, using its own branch."""
    thin = np.uint8(skeletonize(ink))
    degree = cv2.filter2D(thin, cv2.CV_32F, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
    ends = np.argwhere((degree == 2) & (thin > 0))
    if len(ends) > 80:
        raise Skip("too many competing line ends")
    dist = cv2.distanceTransform(np.uint8(ink), cv2.DIST_L2, 5)
    for y, x in ends:
        if min(x, y, ink.shape[0] - 1 - y, ink.shape[1] - 1 - x) < 2:
            continue
        trail = [(int(y), int(x))]
        for _ in range(max(4, 2 * radius)):
            j, i = trail[-1]
            if min(i, j, ink.shape[0] - 1 - j, ink.shape[1] - 1 - i) < 1:
                break
            nxt = [
                (int(a + j - 1), int(b + i - 1))
                for a, b in np.argwhere(thin[j - 1 : j + 2, i - 1 : i + 2])
                if (a + j - 1, b + i - 1) not in trail
            ]
            if len(nxt) != 1:
                break
            trail.append(nxt[0])
        if len(trail) < 4:
            continue
        coords = tuple(np.array(trail).T)
        v = np.subtract(trail[0], trail[-1])[::-1]
        yield (
            np.array([x + 0.5, y + 0.5]),
            v / np.linalg.norm(v),
            max(1.0, 2 * float(np.median(dist[coords])) - 1),
            coords,
        )


def ink_bridge(patch):
    """Join just one pair of facing ends. A human selects the gap to avoid closing design openings."""
    candidates = []
    for left, right in combinations(endpoints(patch.ink > 0.42, patch.radius), 2):
        p, a, w, samples = left
        q, b, v, other = right
        length = np.linalg.norm(q - p)
        if not 2 <= length <= max(8, 4 * patch.radius) or max(w, v) > 1.8 * min(w, v):
            continue
        axis = (q - p) / length
        if a @ axis < 0.88 or -b @ axis < 0.88:
            continue
        xx, yy = np.floor(np.linspace(p, q, 2 * int(length) + 1)).astype(int).T
        gap = patch.ink[yy, xx] < 0.25
        if not gap.any() or not (patch.target & patch.allowed)[yy[gap], xx[gap]].all():
            continue
        if np.ptp(patch.depth[yy, xx]) > 0.06:
            continue
        c1, c2 = [np.median(patch.rgb[s], axis=0) for s in (samples, other)]
        if np.max(abs(c1 - c2)) > 0.12:
            continue
        path = f"M{point(p)} C{point(p + a * length / 3)} {point(q + b * length / 3)} {point(q)}"
        stroke = (
            f'<path d="{path}" fill="none" stroke="{color((c1 + c2) / 2)}" '
            f'stroke-width="{(w + v) / 2:.2f}" stroke-linecap="round"/>'
        )
        candidates.append(document(patch.target.shape, stroke))
    if len(candidates) != 1:
        raise Skip(f"expected one unambiguous gap, found {len(candidates)}")
    svg = candidates[0]
    paint = render(svg)
    weight = paint[..., 3] * patch.target * patch.allowed * (1 - patch.ink)
    return svg, paint[..., :3], weight, {"brush": "cubic"}
