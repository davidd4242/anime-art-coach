"""Post-generation checks and local photometric corrections. No geometric resampling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import accents, tone
from .observe import digest, read, rgba, save, write
from .paint_reading import ROLE, channels
from .restyle import verify_brief
from .surfaces import ID


def guard_for(source, guard):
    path = Path(guard)
    meta = read(path / "report.json")
    if meta["source_sha256"] != digest(source) or meta["guard_sha256"] != digest(path / "protect.png"):
        raise ValueError("Protection mask does not match this image")
    with Image.open(path / "protect.png") as g:
        return np.array(g.convert("L")) > 0


def carry_guard(original, source, raw, protected, folder, details):
    """Issue a new source-bound guard only after checking exact protected pixels."""
    out = Path(folder)
    if not np.array_equal(original[protected], raw[protected]):
        raise RuntimeError("A protected pixel changed")
    if not np.array_equal(original[:, :, 3], raw[:, :, 3]):
        raise RuntimeError("An interior operation changed coverage")
    delta = np.any(original != raw, axis=2)
    save(out / "result.png", raw)
    save(out / "change_mask.png", delta)
    save(out / "protect.png", protected)
    report = dict(
        input_sha256=digest(source),
        source_sha256=digest(out / "result.png"),
        result_sha256=digest(out / "result.png"),
        guard_sha256=digest(out / "protect.png"),
        changed=int(delta.sum()),
        protected_changes=0,
        alpha_changes=0,
        **details,
    )
    write(out / "report.json", report)
    return report


def protected_studio(source, run, mask, raw):
    """Suppress an entire studio patch on collision with a verified character mark."""
    run = Path(run)
    rep = read(run / "report.json")
    if rep["source_sha256"] != digest(source) or rep["size"] != list(raw.shape[1::-1]):
        raise ValueError("Use the studio pass for this image")
    repaired = np.asarray(rgba(run / "result.png"))
    if raw.shape != repaired.shape or not np.array_equal(raw[:, :, 3], repaired[:, :, 3]):
        raise ValueError("Studio pass changed dimensions or alpha")
    change = np.any(raw != repaired, 2)
    with Image.open(run / "change_mask.png") as f:
        allowed = np.asarray(f.convert("L")) > 0
    if not np.array_equal(change, allowed) or change.sum() != rep["changed_pixels"]:
        raise ValueError("Inconsistent studio repair map")
    deny = np.zeros_like(mask)
    seen = np.zeros_like(mask)
    # Count only the pixels under the patch's recorded brush. Do not use
    # the 25 percent context border as a write region.
    blocked = []
    for patch in rep["patches"]:
        x, y, r, b = patch["box"]
        if not (0 <= x < r <= mask.shape[1] and 0 <= y < b <= mask.shape[0]):
            raise ValueError("Bad studio patch")
        sl = np.s_[y:b, x:r]
        # A brightness-only overshoot may be a stylized contact edge.
        # It is not evidence of an off-colour island during transfer.
        if patch.get("action") == "shadow_gap" or np.any(mask[sl] & change[sl]):
            deny[sl] = True
            blocked.append(patch["folder"])
        seen[sl] = True
    if np.any(change & ~seen):
        raise ValueError("Unattributed studio change")
    use = change & ~deny & ~mask
    dst = raw.copy()
    dst[use] = repaired[use]
    return dst, {
        "checkpoint": rep["checkpoint"],
        "proposed_pixels": int(change.sum()),
        "applied_pixels": int(use.sum()),
        "blocked_patches": blocked,
    }


def _levels(raw, mask):
    if not mask.any():
        return None
    l, c, s = channels(raw[mask, :3][:, None])
    return {
        "median_L": round(float(np.median(l)), 3),
        "median_C": round(float(np.median(c)), 3),
        "median_S": round(float(np.median(s)) * 100, 3),
        "pixels": int(mask.sum()),
    }


def _field(a):
    return np.clip(a, 0, 1)


def rebalance(raw, ids, roles, info, protected, study, reference, strength=1.0):
    """Match lit skin (not cast shadow) and a corroborated, already drawn hair glint."""
    if not 0 <= strength <= 1:
        raise ValueError("Expected a strength between 0 and 1")
    if any(x.shape != raw.shape[:2] for x in (ids, roles, protected)):
        raise ValueError("Wrong plate size")
    L, S, H = tone._channels(raw[:, :, :3])
    gain = max(0.7, max(L.shape) / 1936)
    dL = np.zeros_like(L)
    dS = np.zeros_like(S)
    data = {}
    for key in ("leg_left", "leg_right", "leg", "arm"):
        pairs = tone.pairs(key, study, reference)
        entry = next((m for m in pairs if m["role"] == "light"), None)
        if entry is None:
            continue
        region = (ids == ID[key]) & ~protected & (raw[:, :, 3] >= 230)
        take = region & (roles == ROLE["light"])
        if take.sum() < max(50, 0.15 * study["regions"][key]["samples"]):
            continue
        # Leave edges, pointed highlights and the shadow design in place.
        # Use one smooth colour field for an entire continuous lit plane.
        unoccluded = cv2.distanceTransform(np.uint8(region), cv2.DIST_L2, 5)
        # Arms under a ribbon can have only a narrow lit triangle. Keep
        # room for its interior rather than consuming it in the edge ramp.
        span = max(2.5, float(np.percentile(unoccluded[take], 85)) * 0.56)
        grad = _field((unoccluded - 0.35) / min(12 * gain, span))
        # An object box may have a straight border on a smooth skin plane.
        # Ramp from that guard in a wider band than an actual silhouette.
        bound = cv2.distanceTransform(np.uint8(~protected), cv2.DIST_L2, 5)
        grad *= _field((bound - 0.5) / min(36 * gain, span * 1.05 if key == "arm" else 36 * gain))
        grad *= _field((L - entry["source_L"] + 13) / 10) * _field((99 - L) / 4)
        grad *= _field((S - 0.025) / 0.055)
        grad = grad * grad * (3 - 2 * grad)
        dl = float(np.clip(entry["target_L"] - entry["source_L"], -5.5, 5.5))
        ds = float(np.clip(entry["target_S"] - entry["source_S"], -7.5, 7.5) / 100)
        dL += dl * grad
        dS += ds * grad
        data[key] = {"anchor": entry, "measured_before": _levels(raw, take)}
    front = ids == ID["front_hair"]
    glint = reference["regions"].get("front_hair", {}).get("roles", {}).get("chroma_accent")
    weight = np.zeros_like(L)
    painted = front & (roles == ROLE["chroma_accent"])
    method = "none"
    if glint and glint["n"] >= 16 and glint["fraction"] >= 0.001:
        if painted.any():
            # The existing colour grouping is stronger evidence than an
            # adjacent value peak. Never paint a second row into those peaks,
            # even if the original row was covered by an accessory guard.
            method = "existing_colour_group"
            weight = np.float32(painted & ~protected & (raw[:, :, 3] >= 230))
        else:
            method = "brightness_group"
            weight = accents.fringe(raw, front, info, protected, reference.get("fringe_accent"))
        if np.count_nonzero(weight > 0.45) >= 8:
            weight = cv2.GaussianBlur(weight, (0, 0), 0.72 * gain + 0.22)
            weight[~front | protected | (raw[:, :, 3] < 230)] = 0
            boost = np.clip(glint["S"][1] / 100 - S, 0, 0.29)
            if painted.any():
                weight[~painted] = 0
                # Different hues can reach the same C* at very different
                # HSV saturation values. Keep already rich strokes quiet.
                _, c, _ = channels(raw[:, :, :3])
                headroom = np.maximum(0, glint["C"][1] - c)
                boost = np.minimum(boost, S * headroom / np.maximum(c, 1))
            dS += weight * boost
            dL += weight * np.clip(glint["L"][1] - L, -3.8, 2.4)
    active = ((np.abs(dL) > 0.04) | (np.abs(dS) > 0.001)) & ~protected & (strength > 0)
    dst = raw.copy()
    if active.any():
        colours = tone._render(
            H[active, None],
            _field(S[active, None] + strength * dS[active, None]),
            np.clip(L[active, None] + strength * dL[active, None], 0, 100),
        )
        dst[active, :3] = colours[:, 0]
    for key, report in data.items():
        mask = (ids == ID[key]) & ~protected & (raw[:, :, 3] >= 230) & (roles == ROLE["light"])
        report["measured_after"] = _levels(dst, mask)
    peak = weight > 0.68
    return (
        dst,
        weight,
        {
            "light_planes": data,
            "accent": {
                "method": method,
                "before": _levels(raw, peak),
                "after": _levels(dst, peak),
                "eligible_pixels": int((weight > 0.01).sum()),
                "core_threshold": 0.68,
                "reference": glint,
            },
        },
    )


def balance(source, brief, audit, output, guard=None, studio=None, strength=1.0, study_dir=None):
    brief = Path(brief)
    audit = Path(audit)
    out = Path(output)
    rec = verify_brief(brief)
    meta = read(audit / "report.json")
    if digest(source) != meta["source_sha256"] or digest(brief / "generation.json") != meta.get(
        "brief_sha256"
    ):
        raise ValueError("Use the matching source and style check")
    if (
        rec["character_sha256"] != meta["character_sha256"]
        or rec["protect_colour"]
        or rec["protect_shadow_style"]
    ):
        raise ValueError("Explicit rendering-only style transfer required")
    if meta.get("identity_review"):
        raise ValueError("The character colour family needs review before finishing")
    im = rgba(source)
    raw = np.asarray(im)
    mask = guard_for(source, audit)
    exposed = np.zeros_like(mask)
    if guard is not None:
        reviewed = read(Path(guard) / "report.json")
        if reviewed.get("audit_sha256") != digest(audit / "report.json"):
            raise ValueError("The visual review is for another audit")
        mask |= guard_for(source, guard)
        if reviewed.get("exposed_arm_sha256"):
            location = Path(guard) / "confirmed_exposed_arm.png"
            if digest(location) != reviewed["exposed_arm_sha256"]:
                raise ValueError("Stale arm observations")
            with Image.open(location) as cert:
                exposed = np.asarray(cert.convert("L")) > 0
    f = audit / "appearance"
    if meta["appearance_sha256"] != digest(f / "reading.json"):
        raise ValueError("Modified appearance measurements")
    study = read(f / "reading.json")
    ref_path = (Path(study_dir) if study_dir else brief / "reference") / "reading.json"
    reference = read(ref_path)
    if reference["source_sha256"] != rec["style_sha256"]:
        raise ValueError("Style re-measurement must use the same original")
    info = read(audit / "measurement.json")
    if info["source_sha256"] != study["source_sha256"] or study["source_sha256"] != digest(source):
        raise ValueError("Measurements not from this artwork")
    for name in ("surfaces.png", "roles.png"):
        if study["files"][name] != digest(f / name):
            raise ValueError("Changed surface evidence")
    with Image.open(f / "surfaces.png") as a, Image.open(f / "roles.png") as b:
        ids = np.array(a)
        roles = np.array(b)
    status = None
    base = raw
    if studio is not None:
        base, status = protected_studio(source, studio, mask, raw)
    # Make all sampling decisions on the measured plate. For larger
    # deliverables lift the masks, not the RGB of the rendered character.
    if ids.shape != raw.shape[:2]:
        ids = cv2.resize(ids, im.size, interpolation=cv2.INTER_NEAREST_EXACT)
        roles = cv2.resize(roles, im.size, interpolation=cv2.INTER_NEAREST_EXACT)
        ax, ay = info["analysis_to_native"]
        if "eye_mid" in info["face"]:
            info["face"]["eye_mid"] = (np.asarray(info["face"]["eye_mid"]) * [ax, ay]).tolist()
            info["face"]["face_width"] *= ax
    mask &= ~(exposed & (ids == ID["arm"]) & np.isin(roles, [ROLE["light"], ROLE["modelled"]]))
    dst, weight, data = rebalance(base, ids, roles, info, mask, study, reference, strength)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "fringe-light.png", np.uint8(np.rint(weight * 255)))
    return carry_guard(
        raw,
        source,
        dst,
        mask,
        out,
        dict(studio=status, strength=strength, style_reading_sha256=digest(ref_path), **data),
    )
