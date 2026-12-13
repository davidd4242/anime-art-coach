"""Read pigment, form shade and light marks independently on the original image."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import hair_material as hm
import numpy as np
import stroke_context as marks
from colorfix import from_lab, to_lab
from colour_field import ease

HAIR = ("hair", "braid", "bangs")
SKIN = ("leg", "arm", "face", "neck")


def surface_mean(values, area, r):
    """Box-normalised reference samples never include outside matte colours."""
    size = (2 * r + 1,) * 2
    support = np.float32(area)
    count = cv2.boxFilter(support, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sm = cv2.boxFilter(values * support, -1, size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    return np.divide(sm, count, out=values.copy(), where=count >= 4)


def as_byte(value):
    return np.uint8(np.rint(np.clip(value, 0.0, 1.0) * 255))


@dataclass
class Study:
    pigment: np.ndarray
    regions: np.ndarray
    shade: np.ndarray
    light: np.ndarray
    edge: np.ndarray
    palette: list
    cheek: np.ndarray | None = None
    strokes: np.ndarray | None = None


def _compact(v, size):
    low, high = np.percentile(v[:, 0], size)
    band = v[(v[:, 0] >= low) & (v[:, 0] <= high)]
    return np.median(band, 0) if len(band) > 0 else np.median(v, 0)


def _dyed_fabric(z, good):
    """Accept a cloth gradient only when the hue change follows the long axis."""
    if np.min(z.shape[:2]) < 32 or good.sum() < 400:
        return False
    y, x = np.where(good)
    axis = y if np.ptp(y) > np.ptp(x) else x
    light, a, b = z[good].T
    if min(np.std(light), np.std(a)) < 6 or np.std(b) > 17:
        return False
    if np.ptp(axis) < 12:
        return False
    return abs(np.corrcoef(axis, light)[0, 1]) > 0.70 and np.corrcoef(light, a)[0, 1] < -0.62


def _axis_colour(z, good, scale):
    """Measure the bright side of successive cross sections on a graded sleeve."""
    transverse = z.shape[0] < z.shape[1]
    if transverse:
        z = z.transpose(1, 0, 2)
        good = good.T
    step = max(4, round(scale * 0.009))
    t = []
    samples = []
    for i in range(0, len(good), step):
        sel = good[i : i + step]
        if sel.sum() < 24:
            continue
        values = z[i : i + step][sel]
        samples.append(_compact(values, (74, 90)))
        t.append(i + 0.5 * len(sel) - 0.5)
    if not samples:
        return None
    axis = np.arange(len(z))
    series = np.array([np.interp(axis, t, band) for band in np.asarray(samples).T], np.float32).T
    series = cv2.GaussianBlur(series[None], (0, 1), max(2.0, step * 1.25))[0]
    ref = np.broadcast_to(series[:, None, :], z.shape)
    return ref.transpose(1, 0, 2) if transverse else ref


def _paired(light, valid, possible, distance):
    """Prominence above both flanks, excluding contours and gaps."""
    y, x = np.where(possible)
    best = np.zeros_like(y, dtype=np.float32)
    if len(x):
        h, w = light.shape
        mid = light[y, x]
        for d in sorted({max(2, distance // 2), distance}):
            diagonal = round(0.7071 * d)
            for dx, dy in ((d, 0), (0, d), (diagonal, diagonal), (-diagonal, diagonal)):
                i, j = (y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)
                k, q = (y - dy).clip(0, h - 1), (x - dx).clip(0, w - 1)
                ok = valid[i, j] & valid[k, q]
                near, far = light[i, j], light[k, q]
                ok &= np.abs(near - far) < 8
                best = np.maximum(best, ok * (mid - np.maximum(near, far)))
    support = np.zeros_like(light)
    support[y, x] = best
    return support


def _units(ids, parts, ok, lab, roles, ink):
    """A boundary between different pigments is not a change of light."""
    for part in parts:
        name = part["part"]
        if name not in (*HAIR, *SKIN, "frill", "sleeve", "ribbon", "top", "skirt", "dress"):
            continue
        x, y, r, b = part["box"]
        sl = np.s_[y:b, x:r]
        m = (ids[sl] == part["id"]) & ok[sl]
        if m.sum() < 96:
            continue
        good = m & (ink[sl] < 0.12)
        if good.sum() < 64:
            continue
        l, a, bb = lab[sl].transpose(2, 0, 1)
        if name not in HAIR and name not in SKIN:
            # Restrict the cloth fit to a pale or single-hue colour mass.
            # Patterned or multicoloured fabric keeps its original separation.
            neutral = np.hypot(a, bb) < 17.0
            if name == "sleeve" and _dyed_fabric(lab[sl], good):
                yield sl, part, "fabric_gradient", m, good
            elif np.mean(neutral[good]) > 0.52:
                surface = m & neutral
                if np.count_nonzero(surface & good) > 64:
                    yield sl, part, "cloth", surface, surface & good
            elif neutral[good].mean() <= 0.18 and np.std(a[good]) < 12 and np.std(bb[good]) < 10:
                yield sl, part, "cloth", m, good
            continue
        if name in SKIN:
            candidate = good & (l > 29) & (a > -6) & (a < 36) & (abs(bb) < 38)
            if candidate.sum() < 0.45 * good.sum():
                continue
            # A mouth, eye or hair contour can be inside the broad face label.
            if name == "face":
                foreign = m & ((l < 56) | (a > 25) | (np.abs(bb) > 20) | (ink[sl] > 0.35))
                guard = cv2.dilate(np.uint8(foreign), np.ones((9, 9), np.uint8)) > 0
                m = m & ~guard
            # Eyes and saturated accessories are not palette donors or skin.
            region = m & (l > 33) & (a > -10) & (a < 43) & (abs(bb) < 39)
            yield sl, part, "skin", region, candidate & region
            continue
        # Quantify the supported dye before a thin reflection can split it.
        role = roles[sl]
        ground = (role == hm.DYE) & good
        broad = np.count_nonzero(ground) > max(64, m.sum() * 0.02)
        if broad:
            k = max(3, round(min(ids.shape) * 0.008))
            mass = surface_mean(ground.astype(np.float32), good, k)
            dyed = m & ((role == hm.DYE) | (role == hm.GROUP) | ((mass > 0.43) & (role != hm.PALE)))
            yield sl, part, "dyed", dyed, ground
            m = m & ~dyed
            good = good & m
        if good.sum() < 64:
            continue
        neutral = good & (l > 89) & (np.hypot(a, bb) < 12)
        key = "white" if neutral.sum() >= (0.095 if broad else 0.18) * good.sum() else "hair"
        yield sl, part, key, m, good


def _enclosed(values, labels, k, area, ink, reach):
    """Measure ink between fills for each island, ignoring the outside silhouette."""
    island = labels == k
    count, component = cv2.connectedComponents(np.uint8(island))
    inside = cv2.erode(np.uint8(island), np.ones((3, 3), np.uint8)) > 0
    y, x = np.where(island & ~inside)
    owner = component[y, x]
    level = values[y, x]
    height, width = area.shape
    pairs = np.zeros(count, np.int64)
    walls = np.zeros_like(pairs)
    for dy, dx in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        lowest = level
        line = np.zeros_like(level)
        valid = np.ones(len(y), bool)
        for d in range(1, reach + 1):
            i = (y + dy * d).clip(0, height - 1)
            j = (x + dx * d).clip(0, width - 1)
            target = labels[i, j]
            valid &= area[i, j]
            contact = valid & (target != 0) & (target != k)
            # A colour step alone, however sharp, is not an outline.
            wall = (lowest < np.minimum(level, values[i, j]) - 3.0) | (line > 0.18)
            pairs += np.bincount(owner[contact], minlength=count)
            walls += np.bincount(owner[contact & wall], minlength=count)
            valid &= target == 0
            if not valid.any():
                break
            lowest = np.minimum(lowest, values[i, j])
            line = np.maximum(line, ink[i, j])
    # A repeated colour can occur both inside a sewn inset and as an
    # ordinary cast shadow. Never pool outline votes between the islands.
    enough = np.bincount(component.ravel(), minlength=count) >= 16
    accepted = enough & (pairs >= 8) & (walls >= 0.60 * pairs)
    return accepted[component]


def _separate_flats(z, area, good, ink, scale):
    """Split distinct, outlined fills that share one broad semantic label."""
    samples = z[good]
    if len(samples) < 256:
        return
    # Narrow L* peaks are just a fast shortlist. Check a* and b* as well,
    # then require direct evidence of separating lines between these fills.
    keys = np.rint(samples[:, 0] * 4).astype(np.int16)
    bins = np.bincount(keys, minlength=401)
    order = np.argsort(-bins, kind="stable")[:6]
    if bins[order[:4]].sum() < 0.87 * len(samples):
        return
    labels = np.zeros_like(area, np.uint8)
    y, x = np.where(good)
    levels = []
    for val in order:
        if bins[val] < max(64, 0.003 * len(samples)):
            break
        chosen = keys == val
        tone = np.median(samples[chosen], axis=0)
        if any(np.linalg.norm(t - tone) < 3 for t in levels):
            continue
        keep = np.linalg.norm(samples[chosen] - tone, axis=1) < 1.0
        if keep.mean() < 0.85:
            continue
        # A long, thin contour may itself be a frequent colour. It cannot
        # serve as the neighbouring fill for either of the two real swatches.
        block = np.zeros_like(labels)
        block[y[chosen][keep], x[chosen][keep]] = 1
        solid = cv2.morphologyEx(block, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        if np.count_nonzero(solid) < 20:
            continue
        levels.append(tone)
        # Opening tests that a colour has a body. Preserve its original
        # geometry when measuring the gap to another colour.
        labels[block > 0] = len(levels)
    for k in range(2, len(levels) + 1):
        block = _enclosed(z[..., 0], labels, k, area, ink, max(4, round(0.005 * scale)))
        if block.any():
            yield block


def _surfaces(lab, ids, parts, opaque, ink, roles):
    for sl, part, kind, area, good in _units(ids, parts, opaque, lab, roles, ink):
        if kind not in ("dyed", "fabric_gradient"):
            for block in _separate_flats(lab[sl], area, good, ink[sl], min(ids.shape)):
                if (block & (roles[sl] == hm.GROUP)).any() or (good & ~block).sum() < 64:
                    continue
                yield sl, part, "outlined_fill", block, block
                area = area & ~block
                good = good & ~block
        yield sl, part, kind, area, good


def rim_signal(z, solid, scale):
    """Ask whether the hue crest actually straddles a lit and a dark bank."""
    l, a, _ = z.transpose(2, 0, 1)
    scores = np.zeros_like(l)
    # Substrate checks on both sides prevent a red outline on the matte
    # from counting as the artist's warm skin terminator.
    y, x = np.where(solid & (l > 54) & (a > 4))
    height, width = l.shape
    current = l[y, x]
    local_a = a[y, x]
    best = np.zeros_like(current)
    for distance in sorted({max(2, round(scale * r)) for r in (0.003, 0.007, 0.012)}):
        for dx, dy in [
            (distance, 0),
            (0, distance),
            (round(distance * 0.707), round(distance * 0.707)),
            (-round(distance * 0.707), round(distance * 0.707)),
        ]:
            i, j = (y - dy).clip(0, height - 1), (x - dx).clip(0, width - 1)
            t, u = (y + dy).clip(0, height - 1), (x + dx).clip(0, width - 1)
            left, right = l[i, j], l[t, u]
            ok = solid[i, j] & solid[t, u] & (np.minimum(left, right) > 45)
            low = np.minimum(left, right)
            high = np.maximum(left, right)
            crest = local_a - np.maximum(a[i, j], a[t, u])
            v = ease((high - low - 4) / 8) * ease((crest - 1.0) / 4.0) * ease((current - low + 10) / 6.0)
            best = np.maximum(best, v * ok)
    scores[y, x] = best
    return scores


def _classify(z, m, good, base, kind, scale, roles):
    if kind == "outlined_fill":
        return tuple(np.zeros_like(z[..., 0]) for _ in range(3))
    l, a, b = z.transpose(2, 0, 1)
    L, A, B = base if base.ndim == 1 else base.transpose(2, 0, 1)
    r = max(5, round(scale * 0.014))
    avg = surface_mean(l, good, r)
    peak = l - avg
    delta = l - L
    cool = surface_mean(a, good, r) - a
    vivid = surface_mean(b, good, r) - b
    # A pale stroke can be cooler than its own nominally white material.
    # Use a transverse chroma deviation as well as a luminance crest.
    if kind == "white":
        cyan = ease((-a + 0.24) / 1.6)
        # No globally bright region becomes a reflection on its own.
        # A silver or white body can carry tinted or colourless strokes.
        hue = cyan * ease((l - 83) / 7) * ease((-b - 1.45) / 3.2) * ease((b + 17) / 5.5)
        # A continuous cyan or silver field may itself be the base. A
        # coloured highlight needs contrast against that same pigment.
        hue *= ease((np.hypot(a - A, b - B) - 0.9) / 2.0)
        mark = hue
        bright = ease((delta - 1.0) / 2.2) * ease((peak - 2) / 3.5) * ease((cool - 0.4) / 1.9)
        mark = np.maximum(mark, bright)
    elif kind == "skin":
        mark = (
            ease((delta - 0.85) / 2.6) * ease((peak - 0.18) / 1.7) * ease((cool + vivid * 0.5 + 0.4) / 1.55)
        )
    elif kind == "dyed":
        # Bright peaks surrounded by red include white hairs and isolated
        # streaks. Require agreement across the band before calling them glints.
        mark = np.zeros_like(l)
    elif kind in ("cloth", "fabric_gradient"):
        mark = ease((peak - 3.5) / 5) * ease((delta - 3.0) / 6.0) * ease((cool + 0.5) / 3.0)
    else:
        mark = np.maximum(
            ease((delta - 2.0) / 6.0) * ease((peak - 0.75) / 3.0),
            ease((peak - 3.5) / 3.5) * ease((cool + 0.25) / 2.5) * ease((delta + 0.25) / 5.0),
        )
        # A transition over the whole surface should stay in the material.
        if L < 70:
            mark = np.maximum(mark, ease((delta - 3) / 10) * ease((b - B - 2) / 8))
    if kind not in ("dyed", "fabric_gradient"):
        # The same nominal pigment can carry light. A whole pale ribbon,
        # however, is often bracketed by unrelated dark locks. Its raised
        # luminance alone provides no evidence for a local light stroke.
        ridge = _paired(l, good, mark > 0.01, max(3, round(scale * 0.0055)))
        if kind == "white":
            # Check the width of the underlying pale plane before treating a
            # raised edge as a neutral hot spot. A tinted light has its own hue.
            tint = bright * ease((ridge - 2.5) / 4.0) * ease((cool - 1.75) / 2.5)
            mark = np.maximum(hue, tint)
        elif kind == "hair":
            if L > 74:
                mixed = (roles == hm.PALE) & (abs(A) > 10) & (abs(B) < 7)
                mark[mixed] *= ease((ridge[mixed] - 2.0) / 4.0)
                mark *= np.maximum(ease((ridge - 1.0) / 2.8), ease((delta - 5) / 4.0))
        elif kind == "skin":
            mark *= np.maximum(ease((ridge - 0.45) / 1.7), ease((delta - 1.4) / 2.6))
    mark *= good
    if kind not in ("skin", "cloth"):
        mark[(roles == hm.GROUP) & m] = 1
    # L* is compared within a pigment. The strength is evidence for shadow,
    # not a generic dark-pixel or opacity threshold.
    loss = -delta

    # Shadows shift skin toward red. A cool cast lowers b* on a neutral
    # surface. Use a continuous response so two very different shadow
    # strengths do not saturate to the same value.
    def relative(drop, mid):
        positive = np.maximum(0.0, drop)
        return positive / (positive + mid)

    if kind == "skin":
        warmth = np.clip(a - A, 0.0, np.maximum(0.0, loss + 2))
        strength = relative(loss + 0.6 * warmth - 2.5, 9.0)
    elif kind == "white":
        strength = relative(0.65 * loss + np.maximum(B - b, 0.0) - 4.0, 12.0)
    elif kind == "hair" and B > 8 and L > 63:
        # On golden shades the warmer secondary shadow is informative
        # even where there is little difference in luminance.
        strength = relative(0.36 * loss + 1.45 * (a - A) + 0.4 * (B - b) - 2.5, 8.5)
    elif kind == "hair" and L < 70:
        strength = relative(0.35 * loss + np.maximum(0.0, B - b) - 2.5, 9.0)
    else:
        strength = relative(loss - 2.2, 6.5 if kind == "fabric_gradient" else 9.0)
    # A broad shadow can carry a genuine glint. Estimate nearby diffuse
    # depth instead of inferring the full loss from the bright spot alone.
    if np.any(mark > 0.35):
        surrounding = surface_mean(strength, good & (mark < 0.25), max(3, r // 2))
        strength += mark * (surrounding - strength)
    edge = rim_signal(z, good, scale) if kind == "skin" else np.zeros_like(l)
    return strength * m, mark, edge * m


def eye_margins(allowed, eyes):
    """Restrict the analysis to confirmed automatic windows, outside the iris."""
    windows = np.zeros_like(allowed)
    exclude = np.zeros_like(allowed)
    for e in eyes:
        x, y, r, b = e["box"]
        if e.get("origin") != "automatic" or e.get("kind") == "outline":
            exclude[y:b, x:r] = True
            continue
        if e.get("iris"):
            cx, cy, rx, ry = e["iris"]
            yy, xx = np.ogrid[: b - y, : r - x]
            exclude[y:b, x:r] |= (
                ((xx + 0.5 - cx) / (rx * 1.08 + 1)) ** 2 + ((yy + 0.5 - cy) / (ry * 1.08 + 1)) ** 2
            ) <= 1
        elif not e.get("locator", {}).get("closed_or_narrow"):
            exclude[y:b, x:r] = True
            continue
        windows[y:b, x:r] = True
    return windows & allowed & ~exclude


def _cheek(z, ink, donor, permitted):
    """Join colour-compatible cheek pixels to their substrate across a crop edge."""
    reliable = donor & (ink < 0.06)
    if reliable.sum() < 96 or not permitted.any():
        return np.zeros_like(donor)
    samples = z[reliable]
    lo, mid, hi = np.percentile(samples, [1, 50, 99], axis=0)
    if np.linalg.norm(mid[1:]) < 2.0:
        return np.zeros_like(donor)
    pad = np.clip(0.15 * (hi - lo), 0.55, 2)
    low = np.maximum(lo - pad, mid - [14, 7, 8])
    high = np.minimum(hi + pad, mid + [5, 15, 8])
    compatible = (z >= low).all(axis=2) & (z <= high).all(axis=2)
    compatible &= (np.hypot(z[..., 1], z[..., 2]) > 1.8) & (ink < 0.09)
    links = compatible & (reliable | permitted)
    n, groups = cv2.connectedComponents(np.uint8(links), connectivity=4)
    support = np.bincount(groups[reliable & links], minlength=n)
    ok = support >= 16
    ok[0] = False
    return permitted & ok[groups]


def read(lab, ids, parts, opaque, ink, roles, screen=None, *, face_windows=None):
    region = np.zeros_like(ids, np.uint16)
    cheek = np.zeros_like(ids, bool)
    shade = np.zeros(ids.shape, np.uint8)
    light = np.zeros_like(shade)
    edge = np.zeros_like(shade)
    strokes = np.zeros_like(shade)
    palette = []
    pigment = np.zeros_like(lab, np.float32)
    # Read the design before colour-based segmentation. A blue print on
    # skin can be outside the skin palette, or it can be mistaken for ink.
    # Neither should disconnect a sequence with a common material owner.
    for part in parts:
        if part["part"] not in (
            *HAIR,
            "leg",
            "arm",
            "neck",
            "frill",
            "sleeve",
            "ribbon",
            "top",
            "skirt",
            "dress",
        ):
            continue
        x, y, r, b = part["box"]
        sl = np.s_[y:b, x:r]
        area = (ids[sl] == part["id"]) & opaque[sl]
        if area.sum() < 128:
            continue
        strokes[sl] |= marks.patterns(lab[sl], area, area, min(ids.shape))
    strokes[roles == hm.GROUP] = 0
    for sl, part, kind, m, good in _surfaces(lab, ids, parts, opaque, ink, roles):
        good = good & (strokes[sl] == 0)
        if good.sum() < 64:
            continue
        z = lab[sl]
        quant = {
            "outlined_fill": (0, 100),
            "skin": (67, 84),
            "white": (85, 96),
            "dyed": (49, 72),
            "hair": (65, 84),
            "cloth": (68, 85),
            "fabric_gradient": (68, 85),
        }
        v = _compact(z[good], quant[kind])
        if kind == "white" and np.mean(roles[sl][good] == hm.PALE) > 0.35:
            # Recover a pale base from the lit end of THIS surface. An extended
            # dye transition can dominate the rest of its colour histogram.
            pale = good & (roles[sl] == hm.PALE)
            v = _compact(z[pale], (82, 95))
        if kind == "white" and v[0] > 97 and np.linalg.norm(v[1:]) < 4.0:
            v[0] = max(v[0], 99.0)
        flat = v.copy()
        if kind in ("white", "hair") and v[0] > 62:
            # Find the lit end without the almost-white tail that loses
            # pigment. The middle colour still governs light classification.
            core = z[good]
            tolerance = max(3.0, np.linalg.norm(v[1:]) * 0.28)
            anchor = core[np.linalg.norm(core[:, 1:] - v[1:], axis=1) < tolerance]
            if len(anchor) > max(60, 0.08 * len(core)):
                flat = _compact(anchor, (94, 98.5))
                if flat[0] > 99.1 and np.linalg.norm(flat[1:]) < 1.2:
                    flat = np.float32([100.0, 0.0, 0.0])
        rgb0 = np.clip(from_lab(flat.reshape(1, 1, 3))[0, 0], 0.0, 1.0)
        ref = _axis_colour(z, good, min(ids.shape)) if kind == "fabric_gradient" else None
        name = part["part"]
        if kind == "skin" and name == "face" and face_windows is not None:
            # Sample pigment only outside the reserved rectangle. Let the
            # same skin extend into its margin without making it a donor.
            allowed = face_windows[sl] & ~opaque[sl] & (ids[sl] == part["id"])
            connected = _cheek(z, ink[sl], good, allowed)
            m = m | connected
            cheek[sl] |= connected
        s, h, e = _classify(z, m, good, v if ref is None else ref, kind, min(ids.shape), roles[sl])
        if kind == "skin" and screen is not None:
            # Combine the initial layer fit with local contrast. Saturated
            # eyelashes, features and background never enter this sample.
            reflected = screen[sl]
            # A clipped white or pale flat can have large screen coefficients
            # even when it carries no extra light. Keep a same-colour stroke
            # if darker skin is visible on both flanks.
            distance_sq = np.sum((z - v) ** 2, axis=2)
            near = good & (distance_sq < 1.0)
            flat_count = np.count_nonzero(good & (distance_sq < 0.02))
            if flat_count > 0.40 * good.sum() and np.any(reflected[near]):
                ridge = _paired(
                    z[..., 0], good, near & (reflected > 0), max(3, round(0.0055 * min(ids.shape)))
                )
                reflected = np.where(near, reflected * ease((ridge - 0.45) / 1.7), reflected)
            h = (0.60 * reflected + 0.40 * h) * good
        if kind != "outlined_fill":
            short = min(ids.shape)
            clear = m & (ink[sl] < 0.10) & ~cheek[sl]
            # Keep the colour of a repeated inlay separate from illumination.
            protected_pattern = (strokes[sl] != 0) & m
            h[protected_pattern] = 0
            if kind != "dyed" and (s > 0.53).any():
                lit = marks.raised_light(z, clear & ~protected_pattern, s, h, short)
                h[lit] = np.maximum(h[lit], 0.78)
                s[lit] = np.maximum(s[lit], 0.54)
                strokes[sl][lit] |= marks.SHADED_LIGHT
        # Exclude only ink that actually obscures the underlying colour.
        s *= ease((0.6 - ink[sl]) / 0.45)
        h *= ease((0.52 - ink[sl]) / 0.42)
        h[m & (roles[sl] == hm.GROUP)] = 1
        e *= ease((0.5 - ink[sl]) / 0.4)
        num = len(palette) + 1
        pigment[sl][m] = rgb0 if ref is None else from_lab(ref)[m]
        region[sl][m] = num
        shade[sl][m] = as_byte(s[m])
        light[sl][m] = as_byte(h[m])
        edge[sl][m] = as_byte(e[m])
        palette.append(
            {
                "id": num,
                "material": kind,
                "part_id": part["id"],
                "part": name,
                "pixels": int(m.sum()),
                "sample_count": int(good.sum()),
                "rgb": as_byte(rgb0).tolist(),
                "lab": flat.astype(float).round(3).tolist(),
                "mid_lab": v.astype(float).round(3).tolist(),
            }
        )
    return Study(pigment, region, shade, light, edge, palette, cheek, strokes)


def _over(ground, target):
    """A feasible normal-blend colour stroke, including cooler light over white."""
    delta = target - ground
    slope = np.where(delta >= 0.0, 1.0 - ground, ground)
    weight = np.max(np.divide(abs(delta), slope, out=np.zeros_like(delta), where=slope > 0), 1)
    # Round coverage up to ensure an in-gamut brush can reproduce every channel.
    alpha = np.ceil(np.clip(weight, 0.0, 1.0) * 255.0) / 255.0
    colour = ground + np.divide(delta, alpha[:, None], out=np.zeros_like(delta), where=alpha[:, None] > 0)
    colour[alpha == 0] = 0.0
    return as_byte(np.column_stack((colour, alpha)))


def _reference(paint, diffuse, m, samples, coverage, r):
    """Estimate what lay under detected strokes from the same pigment only."""
    selected = m & (coverage > 0)
    if not selected.any():
        return
    for ch in range(3):
        estimated = surface_mean(paint[..., ch], samples, r)
        current = paint[..., ch][selected]
        diffuse[..., ch][selected] = current + (estimated[selected] - current) * (coverage[selected] / 255.0)


def _soft_dye(study, part, sl, colour, scale):
    """Interpolate between coherent dyed and pale bases on an uncut ombre.

    Broad local saturation is used only to choose the substrate. We retain
    lateral value differences as shadow, rather than snapping an entire lock
    to one of two paint chips at the red pigment threshold.
    """
    samples = {p["material"]: p for p in study.palette if p["part_id"] == part}
    if "white" not in samples or "dyed" not in samples:
        return
    white, dye = samples["white"], samples["dyed"]
    pale = np.float32(white["lab"][1:])
    direction = np.float32(dye["lab"][1:]) - pale
    length = float(np.linalg.norm(direction))
    if length < 22:
        return
    direction /= length
    ids = study.regions[sl]
    area = (ids == white["id"]) | (ids == dye["id"])
    lab = to_lab(colour)
    # Measure distance along this hair's two actual pigments in Lab. An
    # accent in another hue must not be swept into their transition.
    delta = lab[..., 1:] - pale
    axis = np.einsum("ijk,k->ij", delta, direction)
    across = np.abs(delta[..., 0] * direction[1] - delta[..., 1] * direction[0])
    lightness = lab[..., 0]
    # Only interpolate over a sustained colour change, away from the
    # facing side of a separate white lock and from individual glints.
    chromatic = area & (axis > 0.46 * length) & (across < 18)
    mass = surface_mean(np.float32(chromatic), area, max(4, round(0.012 * scale)))
    blend = area & (mass > 0.26) & (across < 18) & (axis > 4) & (lightness > 42)
    if study.strokes is not None:
        blend &= study.strokes[sl] == 0
    strength = np.clip(axis / length, 0.0, 1.0)
    avg = surface_mean(strength, area & (study.light[sl] < 50), max(2, round(0.002 * scale)))
    weight = (strength * 0.7 + avg * 0.3)[blend, None]
    light = np.float32(white["rgb"]) / 255.0
    dyed = np.float32(dye["rgb"]) / 255.0
    target = light + weight * (dyed - light)
    previous = study.pigment[sl][blend]
    # Strongly coloured shade still retains its coherent dyed pigment.
    mix = ease((axis[blend] - 4) / 12) * ease((mass[blend] - 0.26) / 0.30)
    study.pigment[sl][blend] = previous + (target - previous) * mix[:, None]


def separate(stack, study, parts):
    """Create a second, editable reading of the source in normal paint and multiply layers.

    The source Stack remains available for byte-compatible legacy brush replay.
    Unidentified regions retain the source separation. Ink and alpha are not
    resampled. The stroke colours here are fitted, not recovered artist inks.
    """
    base = stack.flat.copy()
    diffuse = base * stack.shadow
    colour = diffuse + (1.0 - diffuse) * stack.highlight
    # Outside the recognised materials use the original screen operation as a
    # normal layer of equivalent local contribution.
    shade = stack.shadow.copy()
    highlights = np.zeros(stack.lines.shape, np.uint8)
    edges = np.zeros_like(highlights)
    outside = (study.regions == 0) & np.any(colour != diffuse, axis=2)
    highlights[outside] = _over(diffuse[outside], colour[outside])
    from studio_grid import slices

    boxes = {p["id"]: p["box"] for p in parts}
    width = min(study.regions.shape)
    for row in study.palette:
        if row["material"] == "dyed":
            sl = slices(boxes[row["part_id"]])
            _soft_dye(study, row["part_id"], sl, colour[sl], width)
    for row in study.palette:
        sl = slices(boxes[row["part_id"]])
        area = study.regions[sl] == row["id"]
        edge = study.edge[sl]
        glow = study.light[sl]
        painted = colour[sl]
        target = painted.copy()
        reliable = area & (stack.lines[sl][..., 3] < 0.09)
        if study.cheek is not None:
            reliable &= ~study.cheek[sl]
        if np.any(edge[area]):
            # Remove just the hue overshoot at the same L*. Neither the
            # shadow contour nor the light/dark value split is blurred.
            lab = to_lab(painted)
            active = area & (edge > 0)
            candidate = lab.copy()
            samples = reliable & (edge < 20)
            for ch in [1, 2]:
                smooth = surface_mean(lab[..., ch], samples, max(3, round(width * 0.006)))
                change = (smooth[active] - lab[..., ch][active]) * edge[active] / 255.0
                candidate[..., ch][active] += change
            target[active] = from_lab(candidate)[active]
            edges[sl][active] = _over(target[active], painted[active])
        plane = target.copy()
        _reference(
            target, plane, area, reliable & (glow < 16) & (edge < 20), glow, max(4, round(width * 0.012))
        )
        high = area & (glow > 0)
        if high.any():
            highlights[sl][high] = _over(plane[high], target[high])
        # Leave open the lit-end variation of a soft dye gradient instead of
        # baking that gradient into a white screen reflection.
        sample = study.pigment[sl][area]
        flat = np.maximum(plane[area], sample)
        base[sl][area] = flat
        shade[sl][area] = np.divide(plane[area], flat, out=np.ones_like(flat), where=flat > 0)
    return as_byte(base), as_byte(shade), highlights, edges


def lift_dyed_glints(result, ink, visible, study, roles):
    """Transfer pale ink, highlight and its antialias fringe off a confirmed dyed band."""
    flat, shadow, lights, edges = result
    core = (roles == hm.GROUP) & (study.regions != 0)
    if not core.any():
        return
    scale = min(roles.shape)
    grow = max(2, round(0.0020 * scale))
    around = cv2.dilate(np.uint8(core), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(around)
    for index in range(1, n):
        x, y, w, h, _ = map(int, stats[index])
        reach = max(6, round(0.005 * scale))
        sl = np.s_[max(0, y - reach) : y + h + reach, max(0, x - reach) : x + w + reach]
        mask = cc[sl] == index
        regions = study.regions[sl]
        pixels = visible[sl]
        for key in np.unique(regions[mask & core[sl]]):
            if study.palette[int(key) - 1]["material"] != "dyed":
                continue
            band = regions == key
            sample = mask & band & core[sl]
            paint = np.float32(study.palette[int(key) - 1]["rgb"]) / 255.0
            # Do not borrow skin or a second lock as the red ground.
            reference = band & (roles[sl] == hm.DYE) & (ink[sl][..., 3] < 32) & ~core[sl]
            reference &= np.linalg.norm(pixels - paint, axis=2) < 0.15
            body = np.stack([surface_mean(pixels[..., j], reference, reach) for j in range(3)], axis=2)
            coverage = cv2.boxFilter(reference.astype(np.float32), -1, (2 * reach + 1,) * 2, normalize=False)
            body[coverage < 4] = paint
            hot = pixels[:, :, 1] - body[:, :, 1]
            close = mask & band & (roles[sl] != hm.PALE) & (pixels[:, :, 0] > 0.86) & (hot > 0.014)
            # A confirmed tip is paint even if the initial ink pass assigned
            # full coverage to it. Preserve genuinely dark outlines.
            hit = sample | close
            shoulder = cv2.dilate(np.uint8(sample), np.ones((5, 3), np.uint8)) > 0
            hit |= shoulder & band & (hot > -0.062) & (pixels[:, :, 0] > 0.91) & (roles[sl] != hm.PALE)
            flat[sl][hit] = as_byte(np.maximum(body[hit], paint))
            shade = flat[sl][hit].astype(np.float32) / 255.0
            shadow[sl][hit] = as_byte(np.divide(body[hit], shade, out=np.ones_like(shade), where=shade > 0))
            lights[sl][hit] = _over(body[hit], pixels[hit])
            ink[sl][hit] = 0
            edges[sl][hit] = 0


def _runs(mask):
    """Write exact closed pixel runs without bridging holes in a thin reflected stroke."""
    lines = []
    for y in np.flatnonzero(mask.any(axis=1)):
        runs = np.flatnonzero(np.diff(np.pad(mask[y].astype(np.int8), 1))).reshape(-1, 2)
        lines.extend(f"M{start} {y}h{end - start}v1h{start - end}Z" for start, end in runs)
    return "".join(lines)


def paths(folder, study, state):
    """Layered evidence in source coordinates. These are masks, not repaint requests."""
    from svg_repair import document

    groups = []
    for name, flag, tint in (
        ("shadow", study.shade >= 128, "#6464A2"),
        ("highlight", study.light >= 128, "#FFD976"),
        ("warm-edge", study.edge >= 128, "#E58375"),
        ("repair", state == 1, "#CE4157"),
        ("keep", state == 2, "#12957C"),
        ("review", state == 3, "#E5A12F"),
    ):
        segments = _runs(flag)
        if segments:
            groups.append(f'<g id="{name}"><path d="{segments}" fill="{tint}" fill-opacity=".68"/></g>')
    (folder / "evidence.svg").write_text(
        document(state.shape, '<g shape-rendering="crispEdges">' + "".join(groups) + "</g>"), encoding="utf-8"
    )


def export(folder, stack, study, parts, state, conflicts, roles, preview, original=None, changed=None):
    from PIL import Image

    # A reviewed anomaly may overlap a genuine stroke. An accepted isolated
    # white streak on a dyed band, however, is not supporting evidence for a glint.
    study.light[conflicts] = 0
    flags = study.strokes if study.strokes is not None else np.zeros_like(state)
    Image.fromarray(flags).save(folder / "stroke_flags.png")
    # The cleaned colours already came from the source-only SVG plan. Their
    # pre-repair values are a reversible plate above ink, not base pigment.
    if changed is not None:
        old = np.zeros((*changed.shape, 4), np.uint8)
        old[changed, :3] = original[changed]
        old[changed, 3] = 255
        Image.fromarray(old).save(folder / "original_marks.png")
        del old
    Image.fromarray(study.cheek).save(folder / "eye_skin.png")
    paths(folder, study, state)
    result = separate(stack, study, parts)
    artist_ink = as_byte(stack.lines)
    if np.any(roles == hm.GROUP):
        lift_dyed_glints(result, artist_ink, stack.composite(), study, roles)
    Image.fromarray(artist_ink).save(folder / "ink.png")
    for name, data in zip(("base", "multiply", "light_paint", "edge_paint"), result, strict=True):
        Image.fromarray(data).save(folder / (name + ".png"))
    for name, data in [
        ("base_id", study.regions),
        ("shadow", study.shade),
        ("highlight", study.light),
        ("warm_edge", study.edge),
        ("decision", state),
    ]:
        Image.fromarray(data).save(folder / (name + ".png"))
    chosen = np.asarray(preview).copy()
    for name, k in [([206, 65, 87], 1), ([18, 149, 124], 2), ([229, 161, 47], 3)]:
        chosen[state == k] = name
    Image.fromarray(chosen).save(folder / "decisions.png")
    return {
        "pigments": len(study.palette),
        "surface_pixels": int(np.count_nonzero(study.regions)),
        "protected_face_pixels": int(np.count_nonzero(study.cheek)),
        "shadow_pixels": int((study.shade >= 128).sum()),
        "highlight_pixels": int((study.light >= 128).sum()),
        "light_on_pale_hair": int(((study.light >= 128) & (roles == hm.PALE)).sum()),
        "stroke_pixels": {
            "repeated_dots": int(np.count_nonzero(flags & marks.DOT)),
            "parallel_accents": int(np.count_nonzero(flags & marks.ACCENT)),
            "shaded_light": int(np.count_nonzero(flags & marks.SHADED_LIGHT)),
            "all_light_and_shade": int(np.sum((study.shade >= 128) & (study.light >= 128))),
        },
        "warm_edge_pixels": int((study.edge >= 128).sum()),
        "decision_pixels": {
            name: int((state == k).sum()) for k, name in enumerate(("repair", "keep", "review"), 1)
        },
    }
