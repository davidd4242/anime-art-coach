"""Distinguish an entire pale lock from repeated reflections on dyed hair."""

from __future__ import annotations

import itertools

import cv2
import dye_family
import numpy as np
from figure_parts import PART
from scipy.spatial import cKDTree

PALE, GROUP, DYE = 1, 2, 3


def bridge(labels, ink, lab, depth):
    """Rejoin a two-tone forelock absorbed by a headpiece only if both hues continue below."""
    H, W = labels.shape
    short = min(W, H)
    hair = labels == PART["hair"]
    trim = labels == PART["ornament"]
    fg = labels == PART["face"]
    out = np.zeros_like(hair)
    # A candidate must have a central position over a visible face.
    n, _, stats, _ = cv2.connectedComponentsWithStats(np.uint8(fg))
    if n < 2:
        return out
    x, y, w, h, _size = map(int, stats[1 + stats[1:, 4].argmax()])
    if min(w, h) < 0.035 * short:
        return out
    l = max(0, x - round(w * 0.04))
    r = min(W, x + round(w * 1.04))
    t = max(0, y - round(0.87 * h))
    b = min(H, y + round(h * 0.42))
    sl = np.s_[t:b, l:r]
    on = hair[sl]
    eligible = trim[sl]
    inner = np.zeros_like(on)
    for row, m in enumerate(on):
        ends = np.flatnonzero(np.diff(np.int8(m)))
        for a, p in itertools.pairwise(ends):
            if m[a] and p - a < 0.32 * w and eligible[row, a + 1 : p + 1].all():
                inner[row, a + 1 : p + 1] = True
    k, cc, s, _ = cv2.connectedComponentsWithStats(np.uint8(inner))
    L, A, B = lab[sl].transpose(2, 0, 1)
    for i in range(1, k):
        _u, _v, bw, bh, num = map(int, s[i])
        if num < 0.006 * w * h or bh < 1.35 * bw or bh < 0.15 * h:
            continue
        support = cc == i
        rim = cv2.dilate(np.uint8(support), np.ones((5, 5), np.uint8)) > 0
        rim &= ~support
        if on[rim].mean() < 0.8 or (ink[sl][support] > 0.11).mean() > 0.18:
            continue
        core = np.where(support)[0]
        near = rim & on & (np.arange(len(on))[:, None] >= np.percentile(core, 58))
        warm = (A > 34) & (B < 25) & (L > 41)
        white = (A < 22) & (L > 69) & (abs(B) < 18)
        if min(warm[support].mean(), white[support].mean()) < 0.04 or not near.any():
            continue
        if min(warm[near].mean(), white[near].mean()) < 0.1:
            continue
        if np.percentile(abs(depth[sl][rim & on] - np.median(depth[sl][support])), 75) > 0.071:
            continue
        if (B[support] > 24).mean() > 0.04:
            continue
        out[sl] |= support
    return out


def _bodies(light, scale, dark):
    """Estimate actual local width, independent of inclination or curvature."""
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(light))
    radius = cv2.distanceTransform(np.uint8(light), cv2.DIST_L2, 5)
    # A wide core traced into long tapering tips still owns its tips. Find it
    # before cropping by the red neighbourhood, which would break the lock.
    broad = np.bincount(cc[radius >= max(2.0, 0.0021 * scale)], minlength=n)
    substantial = (broad >= max(5, 0.00001 * scale**2)) & (stats[:, 4] >= max(20, 0.000065 * scale**2))
    # A very narrow white lock can still have two drawn contours of its
    # own. Reject a streak interpretation when they persist along both sides.
    margin = max(2, round(scale * 0.002))
    for i in np.flatnonzero((stats[:, 3] > max(6, 0.01 * scale)) & ~substantial):
        if not i:
            continue
        x, y, w, h, _ = map(int, stats[i])
        cells = cc[y : y + h, x : x + w] == i
        left = x + np.argmax(cells, axis=1)
        right = x + w - 1 - np.argmax(cells[:, ::-1], axis=1)
        yy = np.arange(y, y + h)[:, None]
        step = np.arange(1, margin + 1)
        l = dark[yy, (left[:, None] - step).clip(0, dark.shape[1] - 1)]
        r = dark[yy, (right[:, None] + step).clip(0, dark.shape[1] - 1)]
        substantial[i] = np.mean(l.any(1) & r.any(1)) > 0.59
    substantial[0] = False
    return substantial[cc]


def _edge_dabs(high, low, body, dye, band, anchors, scale, family, contrast):
    """Test unresolved reflections beside a white lock along a confirmed band."""
    # Downsampling may blend the contour into a dab. A peak across the
    # flow is then unreliable. Require dyed ground on BOTH ends along
    # the flow, plus a continuous path to an independently measured band.
    near = cv2.dilate(np.uint8(body), np.ones((5, 5), np.uint8)) > 0
    free = cv2.dilate(np.uint8(band), np.ones((3, 3), np.uint8)) == 0
    candidates = dye & near & free & (high > family.high - 12) & (low > family.low + 0.35 * contrast)
    step = max(3, round(0.005 * scale))
    margin = round(0.008 * scale)
    h, w = dye.shape
    surface = dye | band
    found = np.zeros_like(dye)
    for centre, axis in anchors:
        x, y = np.rint(centre).astype(int)
        l, t = max(step, x - margin), max(step, y - margin)
        r, b = min(w - step, x + margin + 1), min(h - step, y + margin + 1)
        if l >= r or t >= b:
            continue
        py, px = np.nonzero(candidates[t:b, l:r])
        points = np.column_stack([px + l, py + t])
        offset = points - centre
        across = abs(offset[:, 0] * axis[1] - offset[:, 1] * axis[0])
        inside = (abs(offset @ axis) <= 0.004 * scale) & (across <= 0.0065 * scale)
        points, across = points[inside], across[inside]
        if len(points) < 2:
            continue
        xx, yy = np.rint(np.linspace(points, centre, 2 * margin + 1)).astype(int).T
        linked = surface[yy, xx].all(1)
        dx, dy = np.rint(axis[:, None] * np.arange(-step, step + 1)).astype(int)
        px, py = points.T
        xx, yy = px[:, None] + dx, py[:, None] + dy
        line = low[yy, xx]
        peak = line[:, step] - np.maximum(line[:, 0], line[:, -1]) > 0.42 * contrast
        valid = linked & dye[yy, xx].all(1) & peak
        # A single bright pixel or a broad stripe is not a glint.
        if 2 <= valid.sum() <= step and np.ptp(across[valid]) < 1.5:
            found[py[valid], px[valid]] = True
    n, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(found))
    if n > 1:
        keep = (stats[:, 4] >= 2) & (stats[:, 4] <= step)
        keep[0] = False
        return band | keep[labels]
    return band


def _grouped(rgb, hair, body, dye, scale, family=None):
    """Several short marks aligned across the same patch of dyed pigment."""
    # A dab on a saturated ground raises the weakest channel. Partial
    # coverage reduces this excursion below two samples per dab.
    family = family or dye_family.measure(rgb, hair)
    if family is None:
        return np.zeros_like(hair)
    high, low, middle = family.axes(rgb * (255 / family.exposure))
    coverage = np.clip(scale * 0.001 / 2.0, 0.5, 1.0)
    colour_span = family.high - family.low
    contrast = np.clip(colour_span * 0.23, 20, 36)
    ridge = hair & ~body & (high > family.high - 12) & (low > family.low + contrast * coverage)
    ridge &= (high - low < colour_span * 1.15 - contrast * coverage) & family.near(high, low, middle)
    n, cc, s, centers = cv2.connectedComponentsWithStats(np.uint8(ridge))
    # Threshold crossings on a gradual dye change can break into several
    # nearly parallel fragments. At least one peer must have a bright core.
    cores = np.zeros(n, bool)
    # At small sizes each dab consumes some of the pixels used to
    # establish the underlying colour. It still needs two independent
    # neighbours across the flow, even at the coarsest scale.
    small = np.clip((1250 - scale) / 500, 0.0, 1.0)
    slender = []
    tiny = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, a = map(int, s[i])
        span = max(w, h)
        if (
            span < max(2, round(0.0028 * scale))
            or span > 0.019 * scale
            or a > max(2, 0.0024 * scale) * span
            or a < max(2, round(4 - 2 * small))
        ):
            continue
        at = cc[y : y + h, x : x + w] == i
        yy, xx = np.where(at)
        variance, axis = np.linalg.eigh(np.cov([xx, yy]))
        # The transverse second moment of a pixel footprint is 1/12.
        # A short diagonal dab can look too wide by this much after
        # resampling. It may complete a band, never establish one.
        deficit = 6.0 * variance[0] - variance[-1]
        unresolved = deficit > 1e-8
        if unresolved and (scale * 0.001 >= 1.5 or deficit > 6.0 / 12 or variance[-1] < 4 * variance[0]):
            continue
        # A two-sample fragment may complete an observed band but cannot
        # seed it. Test the cross-section first: a white lock's boundary
        # has a brighter side, not a narrow peak between two dark sides.
        tiny[i] = a < 3 or unresolved
        if a <= 3:
            dx, dy = np.rint(axis[:, 0]).astype(int)
            py, px = y + yy, x + xx
            if min(x, y) < 1 or x + w >= hair.shape[1] or y + h >= hair.shape[0]:
                continue
            left = low[py - dy, px - dx]
            right = low[py + dy, px + dx]
            if np.max(low[py, px] - np.maximum(left, right)) < 7:
                continue
        margin = max(3, round(0.0035 * scale))
        sl = np.s_[max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin]
        if np.mean(dye[sl]) < 0.5 - 0.10 * small:
            continue
        cores[i] = (
            np.percentile(low[y : y + h, x : x + w][at], 80) > family.low + colour_span * 0.38 * coverage
        )
        slender.append((i, axis[:, -1]))
    cluster = []
    links = np.zeros(n, int)
    # A real band needs neighbours across the flow, never just two fragments
    # of the very same streak lined up along its tangent.
    if len(slender) < 3:
        return np.zeros_like(hair)
    tree = cKDTree(centers[[k for k, _ in slender]])
    for left, right in sorted(tree.query_pairs(0.012 * scale)):
        i, v = slender[left]
        j, w = slender[right]
        d = centers[j] - centers[i]
        if abs(np.dot(v, w)) < 0.79:
            continue
        if abs(d @ v) > 0.007 * scale or abs(d[0] * v[1] - d[1] * v[0]) < max(2, 0.0018 * scale):
            continue
        test = np.rint(np.linspace(centers[j], centers[i], 9)).astype(int)
        x, y = test.T
        if not (hair[y, x] & ~body[y, x]).all() or dye[y, x].mean() < 0.30:
            continue
        links[i] += int(not tiny[j])
        links[j] += int(not tiny[i])
        cluster.append((i, j))
    supported = cores.copy()
    for i, j in cluster:
        supported[i] |= cores[j] and not tiny[j]
        supported[j] |= cores[i] and not tiny[i]
    hubs = (links > 1) & supported & ~tiny
    groups = hubs.copy()
    for i, j in cluster:
        if hubs[i] or hubs[j]:
            groups[i] = groups[j] = True
    band = groups[cc]
    if coverage == 0.5 and hubs.any():
        anchors = [
            (centers[i], axis)
            for i, axis in slender
            if hubs[i] and cores[i] and 4 <= s[i, 4] <= 1.7 * max(s[i, 2:4])
        ]
        if anchors:
            band = _edge_dabs(high, low, body, dye, band, anchors, scale, family, contrast)
    return band


def analyse(rgb, lab, hair, *, family=None):
    scale = min(hair.shape)
    L, A, B = lab.transpose(2, 0, 1)
    family = family or dye_family.measure(rgb, hair)
    exposure = family.exposure if family else 1.0
    dye = hair & family.mass(rgb * (255 / exposure)) if family else np.zeros_like(hair)
    light = 85 * exposure**0.75 - 16
    chroma = exposure**0.85
    low = (L > light) & (abs(A) < 23 * chroma) & (abs(B) < 22 * chroma) & (B < 13 * chroma) & hair & ~dye
    body = _bodies(low, scale, hair & (L < 46 * exposure**0.8))
    reflections = _grouped(rgb, hair, body, dye, scale, family)
    roles = np.zeros(hair.shape, np.uint8)
    roles[dye] = DYE
    roles[body] = PALE
    roles[reflections] = GROUP
    return roles


def regroup(stack, roles, remove=None):
    """Transfer diffuse white pigment back to the base, preserving the composite."""
    area = roles == PALE
    if remove is not None:
        area |= remove
    area &= np.any(stack.highlight != 0, axis=2)
    base = stack.flat[area]
    diffuse = base * stack.shadow[area]
    paint = diffuse + (1.0 - diffuse) * stack.highlight[area]
    flat = np.maximum(base, paint)
    stack.flat[area] = flat
    stack.shadow[area] = np.divide(paint, flat, out=np.ones_like(paint), where=flat > 0)
    stack.highlight[area] = 0
    return int(area.sum())


def export(folder, plate, roles, jobs, *, veto=None):
    from PIL import Image

    isolated = np.zeros(roles.shape, bool)
    for action, box, record, _ in jobs:
        if action == "hair_line":
            l, t, r, b = box
            isolated[t:b, l:r] |= record.mask()
    if veto is not None:
        isolated &= ~veto
    if np.any(isolated & np.isin(roles, [PALE, GROUP])):
        raise RuntimeError("An isolated line overlaps white pigment or grouped reflections")
    result = roles.copy()
    result[isolated] = 4
    Image.fromarray(result).save(folder / "hair_material_id.png")
    proof = np.asarray(plate).copy()
    proof[roles == PALE] = [75, 134, 190]
    proof[roles == GROUP] = [238, 173, 29]
    proof[isolated] = [8, 148, 115]
    Image.fromarray(proof).save(folder / "hair_material.png")
    return isolated


def observed_paths(folder, rgb, roles, grid):
    """Trace the source's grouped glints as separate SVG paths for inspection."""
    from svg_repair import document

    chosen = roles == GROUP
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(chosen))
    paths = []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        mask = labels[y : y + h, x : x + w] == index
        yy, xx = np.where(mask)
        closest = np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2)
        cell = grid.locate(x + int(xx[closest]), y + int(yy[closest]))
        pigment = np.uint8(np.rint(np.median(rgb[yy + y, xx + x], 0) * 255)).tobytes().hex()
        # Keep even one-pixel tips. Use the measured run lengths rather than a
        # stroke with round caps, which could grow into the adjoining white lock.
        runs = []
        for v, scan in enumerate(mask):
            for l, r in np.flatnonzero(np.diff(np.pad(np.int8(scan), 1))).reshape(-1, 2):
                runs.append(f"M{x + l} {y + v}h{r - l}v1h{l - r}Z")
        paths.append(
            f'<path id="glint-{index}" data-grid="{cell}" data-pixels="{area}" fill="#{pigment}" d="{"".join(runs)}"/>'
        )
    drawing = document(chosen.shape, '<g shape-rendering="crispEdges">' + "".join(paths) + "</g>")
    (folder / "observed_glints.svg").write_text(drawing, encoding="utf-8")
    return len(paths)
