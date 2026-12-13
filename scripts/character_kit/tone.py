"""Transfer value, contrast and saturation without exchanging character hues."""

from __future__ import annotations

import cv2
import numpy as np

from .observe import materials
from .paint_reading import ROLE
from .surfaces import NAMES

# Quantiles, not pixel correspondence. The reference may use a different pose.
STOPS = (1, 5, 10, 20, 35, 50, 65, 80, 90, 95, 99)


def _channels(rgb):
    rgb = np.float32(rgb) / 255
    light = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[:, :, 0]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return light, hsv[:, :, 1], hsv[:, :, 0]


def _q(x):
    return np.percentile(x, STOPS).round(5).tolist()


def describe(raw, labels):
    if raw.shape[:2] != labels.shape:
        raise ValueError("Misaligned material plate")
    light, sat, hue = _channels(raw[:, :, :3])
    visible = (raw[:, :, 3] >= 230) & (labels > 0)
    if not visible.any():
        raise ValueError("No measurable foreground")
    rec = {}
    zones = materials(labels)
    zones["figure"] = visible
    for key, mask in zones.items():
        use = mask & visible
        if use.sum() < 64:
            continue
        L, S = light[use], sat[use]
        q = _q(L)
        colour = use & (sat > 0.075) & (light >= 25)
        angle = np.deg2rad(hue[colour])
        # Dense chromatic regions carry identity. Ignore near-neutral pixels.
        avg = np.mean(np.exp(1j * angle)) if len(angle) else 0j
        rec[key] = {
            "pixels": int(use.sum()),
            "L": q,
            "S": _q(S),
            "mean_L": round(float(L.mean()), 3),
            "contrast": round(q[-3] - q[2], 3),
            "mean_S": round(float(S.mean()), 5),
            "chromatic_fraction": round(float(colour.sum() / use.sum()), 5),
            "hue_deg": round(float(np.rad2deg(np.angle(avg)) % 360), 3) if abs(avg) > 0.001 else None,
            "coherence": round(float(abs(avg)), 4),
        }
    if "figure" not in rec:
        raise ValueError("Foreground too small for a value study")
    return rec


def identity(reference, observed):
    """Flag replacement of a dominant hue family independently of exact swatch checks."""
    results = {}
    for k in ("hair", "fabric"):
        a = reference.get(k)
        b = observed.get(k)
        row = {"status": "not_measured"}
        if a and b and a["coherence"] >= 0.48 and a["chromatic_fraction"] > 0.09:
            row = {
                "reference_hue": a["hue_deg"],
                "observed_hue": b["hue_deg"],
                "coverage_ratio": round(b["chromatic_fraction"] / a["chromatic_fraction"], 4),
            }
            if b["hue_deg"] is None or b["coherence"] < 0.27:
                row["status"] = "review"
            else:
                distance = abs((a["hue_deg"] - b["hue_deg"] + 180) % 360 - 180)
                row.update(
                    hue_distance=round(distance, 3),
                    status="review" if distance > 46 or row["coverage_ratio"] < 0.23 else "within_family",
                )
        results[k] = row
    return {"regions": results, "review": [k for k, v in results.items() if v["status"] == "review"]}


def _render(h, s, L):
    # A pure value change along an sRGB hue ray. Solve for the V giving
    # the requested perceptual luminance. Clip only at the gamut boundary.
    base = cv2.cvtColor(np.stack([h, s, np.ones_like(h)], -1).astype("f"), cv2.COLOR_HSV2RGB)
    f = (L + 16) / 116
    y = np.where(L > 8, f * f * f, L / 903.2963)
    lo = np.zeros_like(h)
    hi = np.ones_like(h)
    lut = np.linspace(0, 1, 4097, dtype="f")
    lut = np.where(lut <= 0.04045, lut / 12.92, ((lut + 0.055) / 1.055) ** 2.4)
    for _ in range(12):
        mid = (lo + hi) * 0.5
        xx = lut[np.int32(base * (mid * 4096)[:, :, None] + 0.5)]
        value = 0.2126729 * xx[:, :, 0] + 0.7151522 * xx[:, :, 1] + 0.072175 * xx[:, :, 2]
        lo = np.where(value < y, mid, lo)
        hi = np.where(value < y, hi, mid)
    return np.uint8(np.rint(base * (((lo + hi) * 0.5) * 255)[:, :, None]))


def pairs(name, source, reference):
    """Match lighting roles, not proportional amounts of shadow or absolute screen sides."""
    a = source["regions"].get(name)
    b = reference["regions"].get(name)
    if not a or not b or min(a["samples"], b["samples"]) < 140:
        return []
    if name in ("trim", "footwear", "other"):
        return []
    if name == "coloured_cloth" and min(a["samples"], b["samples"]) < 0.03 * max(a["samples"], b["samples"]):
        return []
    if name == "coloured_cloth":
        # A few isolated gold trimmings are not a material example for a
        # dress dominated by coloured panels.
        ref_share = b["samples"] / max(1, reference["ownership"]["opaque_foreground"])
        src_share = a["samples"] / max(1, source["ownership"]["opaque_foreground"])
        if min(src_share, ref_share) < 0.018 or min(src_share, ref_share) < max(src_share, ref_share) * 0.18:
            return []
    legs = name.startswith("leg")
    rows = []
    for role in ("deep", "shade", "modelled", "light"):
        src = a["roles"].get(role)
        if not src or src["n"] < 24:
            continue
        # A cast shadow can only be applied where the subject already has
        # the corresponding receiving plane. Never darken both shins.
        if legs:
            candidates = [
                v["roles"].get(role) for key, v in reference["regions"].items() if key.startswith("leg")
            ]
        else:
            candidates = [b["roles"].get(role)]
        dst = [m for m in candidates if m and m["n"] >= 24]
        if not dst:
            continue
        rows.append(
            {
                "role": role,
                "source_L": src["L"][1],
                "source_S": src["S"][1],
                "target_L": float(np.mean([m["L"][1] for m in dst])),
                "target_S": float(np.mean([m["S"][1] for m in dst])),
            }
        )
    return rows


def _controls(anchors, light, sat):
    v = np.array([[m["source_L"], m["target_L"], (m["target_S"] - m["source_S"]) / 100] for m in anchors])
    x, idx = np.unique(v[:, 0], return_index=True)
    delta = np.interp(light, x, np.clip(v[idx, 1] - x, -14, 9))
    add = np.interp(light, x, np.clip(v[idx, 2], -0.11, 0.12))
    return delta.astype("f"), np.clip(add, -0.4 * sat, np.minimum(0.13, 0.78 * sat)).astype("f")


def _blurred(field, sigma):
    return cv2.GaussianBlur(np.float32(field), (0, 0), sigma)


def calibrate(raw, labels, ids, roles, depth, source, reference, exclude, strength=0.98):
    """Tone a source-derived guide only. No generated texture input or style hue transfer."""
    if not 0 <= strength <= 1:
        raise ValueError("Tone strength must be in [0,1]")
    if any(a.shape != raw.shape[:2] for a in (labels, ids, roles, depth, exclude)):
        raise ValueError("Misaligned style guide")
    original = describe(raw, labels)
    light, sat, hue = _channels(raw[:, :, :3])
    keep = exclude | (raw[:, :, 3] < 70) | (roles == ROLE["facial_detail"])
    eligible = (ids > 0) & ~keep
    active = np.zeros_like(eligible)
    out = raw.copy()
    match = {}
    dl = np.zeros_like(light)
    ds = np.zeros_like(sat)
    radius = max(1.15, max(ids.shape) * 0.0023)
    for n, key in enumerate(NAMES[1:], 1):
        mask = (ids == n) & eligible
        if mask.sum() < 28:
            continue
        knots = pairs(key, source, reference)
        match[key] = knots
        if not knots:
            continue
        active |= mask
        # Work per surface in a tight box. Fade unreliable assignment near
        # an edge instead of drawing a hard seam at a parser boundary.
        x, y, w, h = cv2.boundingRect(np.uint8(mask))
        pad = round(4 * radius)
        cut = np.s_[max(y - pad, 0) : y + h + pad, max(x - pad, 0) : x + w + pad]
        m = mask[cut]
        support = _blurred(m, radius)[m]
        gate = np.clip(support / 0.9, 0, 1)
        L = light[cut][m]
        S = sat[cut][m]
        vel, boost = _controls(knots, L, S)
        if key == "back_hair":
            # Darken a broad rear plane only when the drawing actually
            # supports recession. No monotonic darkening by canvas Y.
            z = depth[cut][m]
            lo, hi = np.percentile(z, [12, 80])
            if hi - lo > 0.035:
                near = np.clip((z - lo) / (hi - lo), 0, 1)
                src = source["regions"][key]["body"]
                dst = reference["regions"][key]["body"]
                span = np.clip(dst["contrast_L"] - src["contrast_L"], 0, 40)
                # Depth is a weak cue only. A dark shape needs a pre-existing
                # shaded receiver, not just a dip in an estimated depth map.
                lightest = source["regions"][key]["roles"].get("light", src)["L"][1]
                shaded = np.clip((lightest - L) / 19, 0, 1)
                amount = span * 0.22 * (1 - near) * shaded
                vel -= amount
                boost += np.minimum(0.025, S * 0.22) * (1 - near) * shaded
        # Never borrow the other figure's face or clothes. Pigment-free
        # white folds and dark outlines stay neutral.
        if key == "front_hair":
            ref = reference["regions"][key]["roles"].get("chroma_accent")
            # A highlight in the original may carry a saturated accent only
            # when the reference has a repeated, well supported chroma cue.
            if ref and ref["n"] >= 12 and ref["fraction"] >= 0.001:
                points = (roles[cut] == ROLE["light_accent"]) | (roles[cut] == ROLE["chroma_accent"])
                glow = _blurred(points & m, max(0.8, radius * 0.37))[m]
                glow *= np.clip(S / 0.06, 0, 1) * np.clip((L - 75) / 13, 0, 1)
                shift = np.maximum(0, ref["S"][1] / 100 - S)
                boost += glow * np.minimum(shift, 0.18)
                vel += glow * np.clip(ref["L"][1] - L, -3, 3)
        dl[cut][m] = vel * gate
        ds[cut][m] = boost * gate
    # Existing flat colours stay flat even on low resolution masks. This
    # regularizes the correction field, never the character's pixel detail.
    gain = 1.15 * radius
    inner = cv2.distanceTransform(np.uint8(active), cv2.DIST_L2, 5)
    # A hard object mask derived from a hand-off polygon is not an
    # observed line. Ease the adjustment inside it, preserving the image.
    ease = np.clip((inner - 0.8) / (3.6 * radius), 0, 1)
    ease = ease * ease * (3 - 2 * ease)
    for field in (dl, ds):
        field[:] = _blurred(field, gain) * ease
        field[~active] = 0
    changed = active & ((abs(dl) > 0.02) | (abs(ds) > 0.0008)) & (strength > 0)
    if changed.any():
        target_L = np.clip(light + strength * dl, 0, 100)
        target_S = np.clip(sat + strength * ds, 0, 1)
        # Preserve true neutral pixels, even under a warm neighbouring hue.
        target_S = np.minimum(target_S, 2.5 * sat)
        result = _render(hue, target_S, target_L)
        out[changed, :3] = result[changed]
    if not np.array_equal(out[:, :, 3], raw[:, :, 3]) or not np.array_equal(out[keep], raw[keep]):
        raise RuntimeError("Appearance study changed protected material")
    return out, {
        "before": original,
        "after": describe(out, labels),
        "strength": strength,
        "quantiles": STOPS,
        "matched_roles": match,
        "reference_sha256": reference["source_sha256"],
        "reserved_changes": 0,
        "geometry_changes": 0,
        "alpha_changes": 0,
        "method": "Compare light, form shade, cast shadow and accents only on matching surfaces. No hue exchange.",
    }
