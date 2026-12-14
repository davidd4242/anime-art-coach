"""Deterministic per-surface calibration of decoded images in D65 CIELAB."""

from __future__ import annotations

import numpy as np
from skimage.color import deltaE_ciede2000

from . import colourspace as cs
from .colour_key import GAMUT_BINS, gamut_coordinates, profiles, summarize
from .surfaces import NAMES

LOCK_HUE = {"face", "arm", "leg", "leg_left", "leg_right", "front_hair", "back_hair"}
NEUTRAL = {"white_cloth", "draped_cloth"}


def _interior_scale(src, ref, scale):
    """Avoid fitting a radial gain to the compressed end of a palette."""
    ratios = []
    for key in ("1", "2", "3"):
        a, b = src.get("bands", {}).get(key), ref.get("bands", {}).get(key)
        if not a or not b or abs(a["L"][3] - b["L"][3]) > 1.5:
            continue
        # Compare the tenth and twenty-fifth percentiles away from the
        # achromatic axis. Require support across at least two bands.
        for x, y in zip(a["C"][1:3], b["C"][1:3], strict=True):
            if min(x, y) > 4:
                ratios.append(y / x)
    if len(ratios) >= 3:
        estimate = float(np.median(ratios))
        if (
            max(0.52, 0.90 * scale) < estimate < 0.99 * scale
            and np.median(abs(np.subtract(ratios, estimate))) < 0.025
        ):
            return estimate
    return scale


def _boundary_confidence(current, reference):
    """Estimated reliability of reducing chroma at the sRGB boundary."""
    src, ref = current.get("gamut_counts"), reference.get("gamut_counts")
    if src is None or ref is None:  # older fixed colour keys
        return None
    rows, cols = GAMUT_BINS
    src, ref = np.asarray(src, float), np.asarray(ref, float)
    if src.shape != (2, rows * cols) or ref.shape != src.shape:
        raise ValueError("Wrong colour key gamut histogram dimensions")
    if any(
        not np.isfinite(hist).all() or (hist < 0).any() or (hist[1] > hist[0]).any() for hist in (src, ref)
    ):
        raise ValueError("Invalid colour key gamut counts")
    n, hit = src
    m, previous = ref
    coverage = (n / current["n"]) / np.maximum(m / reference["n"], 1e-8)
    known = (np.minimum(n, m) > 16) & (hit >= 6) & (coverage > 0.55) & (coverage < 1.82)
    shared = (previous / np.maximum(m, 1)) / np.maximum(hit / np.maximum(n, 1), 1e-6)
    # When the reference also touches the same edge, the saturated
    # swatch may be deliberate. Prefer the unmodified value there.
    confidence = 0.18 * np.clip(1 - shared / 0.3, 0, 1) ** 2
    return np.where(known, confidence, 0.08).reshape(rows, cols).astype("f")


def _lookup(table, values):
    """Bilinear interpolation with circular wrap at the hue seam."""
    v, h = gamut_coordinates(values)
    i, j = np.floor(v).astype(int), np.floor(h).astype(int)
    x = (h - j).astype("f")
    y = (v - i).astype("f")
    k = np.minimum(i + 1, len(table) - 1)
    j, l = j % table.shape[1], (j + 1) % table.shape[1]
    return (1 - y) * ((1 - x) * table[i, j] + x * table[i, l]) + y * ((1 - x) * table[k, j] + x * table[k, l])


def _midtones(src, ref, groups, coarse):
    """Confirm a translation using comparable L* bands, independent of position.

    A bright swatch touching the sRGB boundary has lost some of its chroma.
    Counting each sunlit limb as a separate estimate can bias the whole image.
    Require both a stable distribution shape and agreement across materials.
    """
    offsets = {}
    for key in ("1", "2", "3"):  # 20 <= L* < 80
        a, b = src.get("bands", {}).get(key), ref.get("bands", {}).get(key)
        if not a or not b:
            continue
        coverage = (a["n"] / src["n"]) / (b["n"] / ref["n"])
        mean = np.subtract(b["mean"], a["mean"])
        median = np.subtract(b["median"], a["median"])
        if (
            0.80 <= coverage <= 1.25
            and np.percentile(abs(np.subtract(a["L"], b["L"])), 80) <= 0.75
            and np.linalg.norm(np.subtract(a["std"], b["std"])) <= 0.85
            and np.linalg.norm(mean - median) <= 0.85
        ):
            offsets[key] = mean
    if len(offsets) < 2:
        return None
    shift = np.median(list(offsets.values()), axis=0)
    size = np.linalg.norm(shift)
    if not 1.2 < size <= 12 or np.linalg.norm(coarse - shift) > 0.5 * size:
        return None
    bands = [k for k, d in offsets.items() if np.linalg.norm(d - shift) <= 0.65]
    if len(bands) < 2:
        return None
    shift = np.median([offsets[k] for k in bands], axis=0)
    names, families = [], set()
    for name, family, current, target in groups:
        for key in bands:
            a = current.get("bands", {}).get(key)
            b = target.get("bands", {}).get(key)
            if not a or not b:
                continue
            delta = np.subtract(b["median"], a["median"])
            if (
                abs(a["L"][3] - b["L"][3]) <= 1.5
                and np.linalg.norm(delta - shift) <= 1.0
                and np.linalg.norm(np.subtract(b["mean"], a["mean"]) - shift) <= 1.25
            ):
                families.add(family)
                names.append(name)
                break
    if len(families) < 2:
        return None
    return {"offset_ab": shift.tolist(), "bands": bands, "materials": names}


def common_drift(current, reference):
    """Use only aggregate measurements to test a common cast or change of gain.

    Require comparable value distributions and agreement of multiple independent
    materials. A change of costume coverage alone is not a white balance cue.
    """
    src, ref = current.get("global"), reference.get("global")
    if not src or not ref:
        return None
    if np.percentile(abs(np.subtract(src["L"], ref["L"])), 80) > 1.2:
        return None
    groups = []
    for name, a in current.items():
        b = reference.get(name)
        if name in ("global", "other", "outside") or not b or b is ref:
            continue
        ratio = (a["n"] / src["n"]) / (b["n"] / ref["n"])
        if min(a["n"], b["n"]) < 150 or not 0.53 < ratio < 1.87:
            continue
        if abs(a["L"][3] - b["L"][3]) > 4:
            continue
        family = "skin" if name in ("arm", "face", "leg_left", "leg_right", "leg") else name.split("_")[-1]
        groups.append((name, family, a, b))
    if len(groups) < 3:
        return None

    def agree(keys):
        return (
            len(keys) >= max(3, int(np.ceil(0.5 * len(groups))))
            and len({family for name, family, _, _ in groups if name in keys}) >= 2
        )

    gain = None
    source_c, ref_c = np.asarray(src["C"]), np.asarray(ref["C"])
    take = (source_c > 3) & (ref_c > 3)
    if take.sum() >= 3:
        ratios = ref_c[take] / source_c[take]
        scale = float(np.median(ratios))
        if (
            0.52 <= scale <= 2.2
            and abs(np.log(scale)) > 0.105
            and np.median(abs(np.log(ratios / scale))) < 0.05
        ):
            matches = [
                k for k, _, a, b in groups if abs(a["C"][4] * scale - b["C"][4]) < max(0.75, 0.12 * b["C"][4])
            ]
            if agree(matches):
                gain = {"type": "gain", "scale": scale, "support": matches}
                if scale < 1 and "gamut_counts" in src and "gamut_counts" in ref:
                    gain["scale"] = _interior_scale(src, ref, scale)
                    gain["coarse_scale"] = scale
    delta = np.subtract(ref["mean"], src["mean"])
    magnitude = np.linalg.norm(delta)
    if not 1.2 < magnitude <= 12:
        return gain
    votes = {
        k: np.subtract(b["median"], a["median"])
        for k, _, a, b in groups
        if np.linalg.norm(np.subtract(b["median"], a["median"]) - delta) < 0.48 * magnitude + 0.8
    }
    if agree(votes):
        shift = (delta + np.median(list(votes.values()), axis=0)) / 2
        evidence = _midtones(src, ref, groups, shift)
        if evidence is None:
            return gain or {"type": "cast", "offset_ab": shift.tolist(), "support": list(votes)}
        if gain:
            # A cast can change the radius distribution like a gain,
            # especially if one hair colour covers most of the picture.
            # Compare the *vectors* in the same matched bands before
            # accepting either explanation. A gain also scales the spread.
            errors = []
            for key in evidence["bands"]:
                a, b = src["bands"][key], ref["bands"][key]
                before, target = [np.r_[p["mean"], p["std"]] for p in (a, b)]
                delta = np.r_[evidence["offset_ab"], 0, 0]
                errors.append(
                    (np.linalg.norm(before * gain["scale"] - target), np.linalg.norm(before + delta - target))
                )
            scale_err, cast_err = np.median(errors, axis=0)
            if scale_err <= cast_err + 0.25:
                return gain
            evidence["fit_error"] = {"gain": float(scale_err), "cast": float(cast_err)}
        return {
            "type": "cast",
            "offset_ab": evidence["offset_ab"],
            "coarse_ab": shift.tolist(),
            "support": list(votes),
            "midtones": evidence,
        }
    return gain


def _boundary_shift(values, encoded, shift):
    """Estimate the missing radial component at a clipped sRGB channel.

    At fixed L*, gamut compression shortens an a*b* ray. Undoing just the
    measured cast can therefore darken the chroma of an already clipped
    highlight. Solve for the smallest radial compensation that keeps the
    active channel near its boundary, then shrink this uncertain estimate.
    """
    rgb = cs.unit(encoded)
    gap = np.minimum(rgb, 1 - rgb)
    weight = np.clip(1 - gap * 127.5, 0, 1)
    at = weight.max(axis=1) > 0
    if not at.any():
        return shift
    sample = values[at]
    ab = sample[:, 1:]
    radius = np.linalg.norm(ab, axis=1)
    ray = ab / np.maximum(radius[:, None], 1e-5)
    moved = sample.copy()
    moved[:, 1:] += shift[at]
    probe = sample.copy()
    probe[:, 1:] += ray
    origin = cs.from_lab(sample)
    change = cs.from_lab(moved) - origin
    slope = cs.from_lab(probe) - origin
    # One least-squares step over the active channels, fading smoothly
    # over the last two sRGB codes (also for native 16-bit inputs).
    grad = slope * weight[at]
    distance = -np.sum(change * grad, axis=1) / np.maximum(np.sum(slope * grad, axis=1), 1e-12)
    size = np.linalg.norm(shift[at], axis=1)
    distance = np.clip(distance, 0, np.minimum(1.5 * size, 1.5 * radius))
    updated = shift.copy()
    contact = weight[at].max(axis=1)
    step = shift[at] + (0.85 * distance * contact)[:, None] * ray
    # A residual below the quantization uncertainty at a saturated
    # channel should not flip a highlight by a single RGB code.
    reliable = np.clip((np.linalg.norm(step, axis=1) - 0.65) / 0.8, 0, 1)
    updated[at] = step * (1 - contact * (1 - reliable))[:, None]
    return updated


def _common(values, drift, strength, lock_hue, encoded=None, boundary=None):
    """Correct a shared exposure-independent drift without importing a reference hue."""
    dst = values.copy()
    ab = values[:, 1:]
    if drift["type"] == "gain":
        amount = strength * (drift["scale"] - 1)
        if amount > 0 and encoded is not None and encoded.dtype == np.uint8:
            # Near-neutral 8-bit colours can differ by one channel code
            # after rounding. Amplifying this difference invents a tint.
            amount = amount * np.clip((np.linalg.norm(ab, axis=1, keepdims=True) - 0.5) / 0.2, 0, 1)
        dst[:, 1:] = ab * (1 + amount)
    else:
        shift = np.array(drift["offset_ab"], dtype=values.dtype)
        chroma = np.linalg.norm(ab, axis=1, keepdims=True)
        if "midtones" in drift and encoded is not None:
            # The apparent hue of a pale surface includes the cast. Only
            # remove that translation if matching midtones corroborate it.
            support = np.clip(chroma - 0.02, 0, 1)
            headroom = np.minimum(values[:, :1], 100 - values[:, :1])
            fade = np.clip((headroom - 0.8) / 1.2, 0, 1)
            delta = fade * _boundary_shift(values, encoded, shift * support)
            if lock_hue:
                # Project the correction onto the existing hue ray. Use
                # the CIEDE2000 a* weighting at the observed chroma, and
                # skip weak projections dominated by the angular error.
                c7 = (chroma / 25) ** 7
                weight = 1.5 - 0.5 * np.sqrt(c7 / (1 + c7))
                metric = ab.copy()
                metric[:, :1] *= weight**2
                gain = np.sum(metric * delta, axis=1, keepdims=True) / np.maximum(
                    np.sum(metric * ab, axis=1, keepdims=True), 1e-6
                )
                reliable = np.clip((abs(gain) * chroma - 0.5) / 1.25, 0, 1)
                delta = ab * np.clip(gain * reliable, -1, 1)
            dst[:, 1:] = ab + strength * delta
            return dst
        support = np.clip(chroma / 2.5, 0, 1)
        if lock_hue:
            ray = ab / np.maximum(chroma, 1.0e-5)
            shift = ray * np.maximum(-chroma, np.sum(ray * shift, axis=1, keepdims=True))
        dst[:, 1:] = ab + strength * shift * support
    if encoded is not None and (drift["type"] == "cast" or drift.get("scale", 1) < 1):
        # A clipped RGB value no longer tells us the size of the cast or
        # desaturation. Avoid extrapolating through that lost information.
        rgb = cs.unit(encoded)
        distance = np.minimum(1 - rgb.max(1), rgb.min(1))
        if boundary is None:
            floor = 0.18
            confidence = np.clip(distance / 0.022, 0, 1)
        else:
            floor = _lookup(boundary, values)
            confidence = np.clip(distance * (255 / 2.5), 0, 1)
        confidence = floor + (1 - floor) * confidence**2 * (3 - 2 * confidence)
        dst[:, 1:] = ab + confidence[:, None] * (dst[:, 1:] - ab)
    return dst


def _fit(ab, src, ref, mode):
    """Estimate a robust chroma mapping. Map a,b, never L or pixel coordinates."""
    center = np.float32(src["mean"])
    goal = np.float32(ref["mean"])
    loc = np.float32(src["std"])
    scale = np.clip((np.float32(ref["std"]) + 1) / (loc + 1), 0.58, 1.68)
    if mode == "reinhard":
        return (ab - center) * scale + goal
    if mode == "histogram":
        # Monotone histogram matching of the joint a*b* radius. Preserves
        # hue and stays stable with ties and small, flat colour ranges.
        points, inv = np.unique(src["C"], return_inverse=True)
        mapped = np.bincount(inv.ravel(), weights=ref["C"]) / np.bincount(inv.ravel())
        radius = np.linalg.norm(ab, axis=1)
        predicted = np.interp(radius, points, mapped)
        predicted += np.maximum(0, radius - points[-1])
        return ab * np.float32(predicted / np.maximum(radius, 0.001))[:, None]
    if mode == "none":
        return ab
    raise ValueError("Expected reinhard, histogram or none")


def _proposal(L, ab, src, ref, mode):
    if mode == "median":
        # A broad coloured panel can change its coverage with a new pose.
        # In that case keep its spread and move the robust centre only.
        return ab + np.float32(ref["median"]) - np.float32(src["median"])
    base = _fit(ab, src, ref, mode)
    # Smoothly interpolate statistics, not actual pixels. There is no
    # colour jump where a continuous gradient crosses a conditioning bin.
    weighted = np.zeros_like(ab)
    den = np.zeros_like(L)
    for k in sorted(set(src.get("bands", {})).intersection(ref.get("bands", {}))):
        bias = np.maximum(0, 1 - np.abs(L - (10 + 20 * int(k))) / 20)
        use = bias > 0
        if not use.any():
            continue
        fit = _fit(ab[use], src["bands"][k], ref["bands"][k], mode)
        weighted[use] += bias[use, None] * fit
        den += bias
    return base * (1 - 0.68 * den[:, None]) + 0.68 * weighted


def transform(values, kind, src=None, ref=None, *, strength=0.8, boost=0.16, mode="reinhard"):
    if not 0 <= strength <= 1 or not 0 <= boost <= 1:
        raise ValueError("Strength and boost must be between zero and one")
    if mode not in ("reinhard", "histogram", "median", "none"):
        raise ValueError("Unknown colour mapping")
    data = np.asarray(values)
    if data.ndim != 2 or data.shape[1] != 3 or not np.isfinite(data).all():
        raise ValueError("Expected a list of Lab colours")
    out = data.copy()
    L, ab = data[:, 0], data[:, 1:]
    c = np.linalg.norm(ab, axis=1)
    theta = np.arctan2(ab[:, 1], ab[:, 0])
    change = np.zeros_like(theta)
    want = c.copy()
    guided = src is not None and ref is not None and mode != "none" and strength > 0
    # A neutral remains achromatic. At high chroma reduce the gain before
    # any gamut check. This avoids overdriving pink cheeks or deep ink.
    if guided:
        pred = _proposal(L, ab, src, ref, mode)
        radius = np.linalg.norm(pred, axis=1)
        angle = np.arctan2(pred[:, 1], pred[:, 0])
        turn = (angle - theta + np.pi) % (2 * np.pi) - np.pi
        # Temper a reference with a conflicting base hue or a missing dye.
        coherent = np.clip((1.55 - abs(turn)) / 0.88, 0, 1)
        if kind in NEUTRAL:
            coherent = np.maximum(coherent, 0.72)
        conf = (0.4 + 0.6 * coherent) * strength
        if kind in ("footwear", "trim", "other", "global"):
            conf *= 0.66
        if kind not in LOCK_HUE | {"global", "other"} and mode in ("reinhard", "median"):
            change = np.clip(turn, -0.12, 0.12) * conf * coherent * np.clip(c / 6, 0, 1)
        bounded = np.clip(radius - c, -np.minimum(c * 0.44, 12), np.minimum(c * 0.65, 12))
        want += conf * bounded
    nonlinear = boost * (1 - np.exp(-c / 8)) * np.exp(-c / 55)
    if kind in LOCK_HUE:
        nonlinear *= 0.48
    if guided:
        nonlinear *= np.where(want < c, 1 - strength, 0.8)
    if mode == "median" and guided:
        nonlinear *= 0.2
    if kind in NEUTRAL:
        nonlinear *= np.clip((c - 3) / 10, 0, 1)
    target = want * (1 + nonlinear)
    # Exactly preserve white, black and effectively neutral RGB. A clear
    # white highlight must never take the colour of a nearby reference.
    factor = np.clip(c / 0.65, 0, 1) * np.clip((100 - L) * 1.8, 0, 1) * np.clip(L / 2, 0, 1)
    target = c + (target - c) * factor
    angle = theta + change * factor
    out[:, 1] = target * np.cos(angle)
    out[:, 2] = target * np.sin(angle)
    out[c < 0.02, 1:] = ab[c < 0.02]
    return out


def calibrate_tensor(
    tensor,
    *,
    space,
    channel_axis=-1,
    reference=None,
    reference_space=None,
    strength=0.8,
    boost=0.16,
    mode="reinhard",
):
    """RGB(A), HWC/CHW, NHWC/NCHW. The optional reference is one shared image.
    Input transfer functions are explicit. Returns floating sRGB, same shape.
    """
    arr = np.moveaxis(
        cs.convert_tensor(tensor, source=space, target="linear", channel_axis=channel_axis), channel_axis, -1
    )
    if arr.ndim not in (3, 4):
        raise ValueError("Use a single image or image batch")
    if min(arr.shape) < 1:
        raise ValueError("Empty colour tensor")
    target = None
    if reference is not None:
        refaxis = -1 if channel_axis in (-1, arr.ndim - 1) else -3
        if reference_space is None or np.ndim(reference) != 3:
            raise ValueError("Declare one reference image and its colour space")
        ref = np.moveaxis(
            cs.convert_tensor(reference, source=reference_space, target="linear", channel_axis=refaxis),
            refaxis,
            -1,
        )
        supported = ref[:, :, 3] >= 0.88 if ref.shape[-1] == 4 else np.ones(ref.shape[:2], bool)
        target = summarize(cs.lab(ref[supported, :3]))
        if target is None:
            raise ValueError("Not enough reference colour samples")
    result = arr.copy()
    for item in result if result.ndim == 4 else result[None]:
        valid = item[:, :, 3] > 0 if item.shape[-1] == 4 else np.ones(item.shape[:2], bool)
        x = cs.lab(item[valid, :3])
        if len(x):
            values = transform(x, "global", summarize(x), target, strength=strength, boost=boost, mode=mode)
            item[valid, :3] = cs.gamut(values)[0]
    encoded = cs.convert_tensor(result, source="linear", target="srgb")
    if space == "srgb" and arr.shape[-1] == 4:
        original = np.moveaxis(cs.unit(tensor), channel_axis, -1)
        encoded[arr[..., 3] == 0] = original[arr[..., 3] == 0]
    return np.moveaxis(encoded, -1, channel_axis)


def measure(before, after, include):
    indices = np.flatnonzero(include)
    if not len(indices):
        return {"count": 0}
    picked = indices[:: max(1, int(np.ceil(len(indices) / 110000)))]
    a, b = [cs.lab(cs.decode(img.reshape(-1, 4)[picked, :3])) for img in (before, after)]
    dl = np.abs(a[:, 0] - b[:, 0])
    de = deltaE_ciede2000(a, b)
    return {
        "count": len(indices),
        "samples": len(a),
        "mean_abs_delta_L": float(dl.mean()),
        "p99_abs_delta_L": float(np.percentile(dl, 99)),
        "mean_delta_E00": float(np.mean(de)),
        "p95_delta_E00": float(np.percentile(de, 95)),
    }


def apply(
    raw,
    labels,
    reference=None,
    *,
    strength=0.8,
    boost=0.16,
    mode="reinhard",
    protected=None,
    _drift=None,
    _profile=None,
    lock_hue=False,
):
    if labels.shape != raw.shape[:2]:
        raise ValueError("Unmatched material plate")
    if not 0 <= strength <= 1 or not 0 <= boost <= 1:
        raise ValueError("Expected strengths in [0,1]")
    if mode not in ("reinhard", "histogram", "median", "none"):
        raise ValueError("Unknown colour mapping")
    protect = np.zeros_like(labels, bool) if protected is None else np.asarray(protected, bool)
    if protect.shape != labels.shape:
        raise ValueError("Wrong guard dimensions")
    input_profile = profiles(raw, labels) if _profile is None else _profile
    boundary_confidence = None
    if _drift and _drift.get("scale", 1) < 1:
        boundary_confidence = _boundary_confidence(input_profile["global"], reference["global"])
    result = raw.copy()
    limit = np.iinfo(raw.dtype).max
    mask = (raw[:, :, 3] >= 0.05 * limit) & ~protect
    # Segmentation borders are uncertain. Fade the adjustment there, never
    # the painting itself. In particular keep near-transparent strand tips.
    import cv2

    boundary = ~mask
    if not _drift:
        boundary |= cv2.erode(labels, np.ones((3, 3), np.uint8)) != cv2.dilate(
            labels, np.ones((3, 3), np.uint8)
        )
    safe_dist = cv2.distanceTransform(np.uint8(~boundary), cv2.DIST_L2, 3)
    gain = np.clip(0.16 + safe_dist / max(2, max(labels.shape) * 0.002), 0, 1)
    gain *= np.clip((raw[:, :, 3].astype("f") / limit - 0.05) / 0.7, 0, 1)
    clipped = 0
    max_shift = 0.0
    hue_errors = []
    for id_ in np.unique(labels[mask]):
        group = NAMES[id_]
        ids = np.flatnonzero((labels == id_) & mask)
        part = input_profile.get(group)
        ref = reference.get(group) if reference else None
        if reference and set(reference).issubset({"other", "global"}):
            ref = reference["global"]
        if group == "other" and ref is None and reference:
            ref = reference["global"]
        for j in range(0, len(ids), 160000):
            ix = ids[j : j + 160000]
            initial = raw.reshape(-1, 4)[ix, :3]
            source = cs.lab(cs.decode(initial))
            if _drift:
                confirmed = _drift.get("midtones", {}).get("materials", ())
                locked = group in LOCK_HUE and (lock_hue or group not in confirmed)
                target = _common(source, _drift, strength, locked, initial, boundary_confidence)
            else:
                target = transform(source, group, part, ref, strength=strength, boost=boost, mode=mode)
            # Scale only the Lab chroma displacement. No RGB-domain blending.
            target[:, 1:] = source[:, 1:] + gain.ravel()[ix, None] * (target[:, 1:] - source[:, 1:])
            linear, unsafe = cs.gamut(target)
            clipped += int(unsafe.sum())
            encoded = np.rint(cs.encode(linear) * limit).astype(raw.dtype)
            if not boost and (not strength or mode == "none" or ref is None):
                encoded = initial
            result.reshape(-1, 4)[ix, :3] = encoded
            observed = cs.lab(cs.decode(encoded))
            max_shift = max(max_shift, float(np.max(abs(observed[:, 0] - source[:, 0]))))
            if group in LOCK_HUE:
                strong = (np.linalg.norm(source[:, 1:], axis=1) > 10) & (
                    np.linalg.norm(observed[:, 1:], axis=1) > 10
                )
                if strong.any():
                    turns = np.arctan2(observed[strong, 2], observed[strong, 1]) - np.arctan2(
                        source[strong, 2], source[strong, 1]
                    )
                    hue_errors.append(np.abs(np.degrees((turns + np.pi) % (2 * np.pi) - np.pi)))
    after = profiles(result, labels)
    if not np.array_equal(result[~mask], raw[~mask]) or not np.array_equal(result[:, :, 3], raw[:, :, 3]):
        raise RuntimeError("Calibration modified alpha or excluded pixels")
    detail = {}
    for key, a in input_profile.items():
        b = after[key]
        ref = reference.get(key) if reference else None
        row = {
            "C_before": float(a["C"][3]),
            "C_after": float(b["C"][3]),
            "S_metric": "CIELAB C*ab",
            "L_before": float(a["L"][3]),
            "L_after": float(b["L"][3]),
        }
        if ref is not None:
            row.update(
                C_reference=float(ref["C"][3]),
                ab_error_before=float(np.linalg.norm(np.subtract(a["median"], ref["median"]))),
                ab_error_after=float(np.linalg.norm(np.subtract(b["median"], ref["median"]))),
            )
        detail[key] = row
    report = {
        "algorithm": mode,
        "reference_strength": strength,
        "nonlinear_boost": boost,
        "gamut_compressed": clipped,
        "alpha_changes": 0,
        "excluded_changes": 0,
        "max_abs_delta_L": max_shift,
        "p95_skin_hair_hue_error_deg": float(np.percentile(np.concatenate(hue_errors), 95))
        if hue_errors
        else None,
        "net_change": measure(raw, result, mask),
        "regions": detail,
    }
    return result, report


def automatic(raw, labels, reference, *, strength=0.8, boost=0.16, protected=None, lock_hue=False):
    """Use a corroborated common correction or independently select each material."""
    if not reference:
        return apply(raw, labels, None, mode="none", strength=strength, boost=boost, protected=protected)
    initial = profiles(raw, labels)
    picks = {k: "keep" for k in initial}
    mask = raw[:, :, 3] >= 0.05 * np.iinfo(raw.dtype).max
    if protected is not None:
        mask &= ~np.asarray(protected, bool)
    result = raw.copy()
    summary = {}
    scores = {}

    def residual(v, anchor):
        return float(np.linalg.norm(np.subtract(v["median"], anchor["median"])))

    def score(v, anchor):
        return residual(v, anchor) + 0.18 * float(np.mean(abs(np.subtract(v["C"], anchor["C"]))))

    for k, a in initial.items():
        anchor = reference.get(k)
        if anchor is not None:
            scores[k] = {"keep": score(a, anchor)}
    drift = common_drift(initial, reference)
    selected_common = False
    methods = ["reinhard", "histogram", "median"]
    if drift:
        methods.insert(0, "common")
    for method in methods:
        candidate, doc = apply(
            raw,
            labels,
            reference,
            mode="median" if method == "common" else method,
            strength=strength,
            boost=boost,
            protected=protected,
            _profile=initial,
            _drift=drift if method == "common" else None,
            lock_hue=lock_hue,
        )
        profile = profiles(candidate, labels)
        summary[method] = {
            "gamut_compressed": doc["gamut_compressed"],
            "max_abs_delta_L": doc["max_abs_delta_L"],
        }
        if method == "common":
            # With a confirmed common cast/gain, pixels can cross a
            # material-class threshold (e.g. a washed-out coloured dress).
            # A change of class must not split a smooth area in two.
            anchor = reference["global"]
            key = "global"
            trial = score(profile[key], anchor)
            if (
                trial + 0.002 < scores[key]["keep"]
                and residual(profile[key], anchor) <= residual(initial[key], anchor) + 1.0e-6
            ):
                result = candidate
                selected_common = True
                for key, options in scores.items():
                    options[method] = score(profile[key], reference[key])
                    picks[key] = method
                break
            continue
        for i in np.unique(labels[mask]):
            key = NAMES[i]
            if key not in scores:
                continue
            anchor = reference[key]
            scores[key][method] = score(profile[key], anchor)
            if (
                scores[key][method] + 0.002 < scores[key][picks[key]]
                and residual(profile[key], anchor) <= residual(initial[key], anchor) + 1e-6
            ):
                m = labels == i
                result[m] = candidate[m]
                picks[key] = method
    final = profiles(result, labels)
    regions = {}
    for k, v in initial.items():
        info = {
            "selection": picks[k] if k != "global" else "aggregate",
            "C_before": v["C"][3],
            "C_after": final[k]["C"][3],
            "L_before": v["L"][3],
            "L_after": final[k]["L"][3],
        }
        if k in scores:
            ref = reference[k]
            info.update(
                C_reference=ref["C"][3],
                ab_error_before=residual(v, ref),
                ab_error_after=residual(final[k], ref),
                scores=scores[k] if k != "global" else {},
            )
        regions[k] = info
    # Re-measure quantization error on selected pixels at native depth.
    maximum = 0.0
    angles = []
    flat_ids = labels.ravel()
    loc = np.flatnonzero(mask)
    for j in range(0, len(loc), 150000):
        index = loc[j : j + 150000]
        a, b = [cs.lab(cs.decode(im.reshape(-1, 4)[index, :3])) for im in (raw, result)]
        maximum = max(maximum, float(np.max(np.abs(a[:, 0] - b[:, 0]))))
        in_group = np.isin(flat_ids[index], [n for n, k in enumerate(NAMES) if k in LOCK_HUE])
        valid = in_group & (np.linalg.norm(a[:, 1:], axis=1) > 10) & (np.linalg.norm(b[:, 1:], axis=1) > 10)
        if valid.any():
            deg = np.arctan2(b[valid, 2], b[valid, 1]) - np.arctan2(a[valid, 2], a[valid, 1])
            angles.append(abs(np.degrees((deg + np.pi) % (2 * np.pi) - np.pi)))
    return result, {
        "algorithm": "auto",
        "common_drift": drift,
        "common_selected": selected_common,
        "hue_correction_materials": sorted(
            LOCK_HUE.intersection(drift.get("midtones", {}).get("materials", ()))
        )
        if selected_common and not lock_hue
        else [],
        "hue_lock_forced": lock_hue,
        "reference_strength": strength,
        "nonlinear_boost": boost,
        "candidates": summary,
        "regions": regions,
        "max_abs_delta_L": maximum,
        "p95_skin_hair_hue_error_deg": float(np.percentile(np.concatenate(angles), 95)) if angles else None,
        "alpha_changes": int(np.sum(raw[:, :, 3] != result[:, :, 3])),
        "excluded_changes": int(np.count_nonzero(np.any(raw != result, axis=2) & ~mask)),
        "net_change": measure(raw, result, mask),
    }
