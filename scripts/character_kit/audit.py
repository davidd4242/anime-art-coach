"""Re-detect the generated character and check matched regions, not identical coordinates."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator

from .observe import digest, models_at, observe, read, save, write
from .package import verify
from .pigments import measure
from .proportion import body_measures


def _rect(box, width, height):
    x, y, r, b = np.rint(box).astype(int)
    x, y = int(np.clip(x, 0, width - 1)), int(np.clip(y, 0, height - 1))
    return [x, y, int(np.clip(r, x + 1, width)), int(np.clip(b, y + 1, height))]


def alignment(p, ori, obs):
    """Project small details with the pose; alignment cannot permit a write."""
    oh, gh = ori["body_xywh"][3], obs["body_xywh"][3]
    y1, y2 = ori["body_xywh"][1], obs["body_xywh"][1]
    ykeys = ["eye", "chin", "shoulder", "hip", "knee", "ankle"]
    sx, _sy = [ori["body_xywh"][0] + ori["body_xywh"][2] / 2, ori["body_xywh"][1]]
    tx = obs["body_xywh"][0] + obs["body_xywh"][2] / 2
    if "eye_mid" in ori["face"] and "eye_mid" in obs["face"]:
        sx, tx = ori["face"]["eye_mid"][0], obs["face"]["eye_mid"][0]
    ref_level = ori["body"].get("levels", {})
    dest_level = obs["body"].get("levels", {})
    g = read(p / "character/geometry.json")
    ax = g.get("guide_levels", ref_level)
    if all(k in ax and k in dest_level for k in ykeys):
        pre = [0] + [ax[k] for k in ykeys] + [1]
        post = [0] + [dest_level[k] for k in ykeys] + [1]
        fun = PchipInterpolator(pre, post, extrapolate=True)
    else:
        fun = lambda y: y

    def transfer(pts):
        pts = np.asarray(pts, dtype=float)
        px = (pts[:, 0] - sx) * gh / oh + tx
        py = y2 + fun((pts[:, 1] - y1) / oh) * gh
        return np.column_stack([px, py])

    return transfer


def _colours(rgb, mask):
    values = rgb[:, :, :3][mask]
    if len(values) < 2:
        return np.zeros(6)
    lab = cv2.cvtColor(np.float32(values[:, None]) / 255, cv2.COLOR_RGB2Lab)[:, 0]
    return np.r_[np.median(lab, 0), np.ptp(np.percentile(lab, [10, 90], axis=0), axis=0)]


def _codes(img):
    rgb = img[:, :, :3].astype("f")
    a = img[:, :, 3, None].astype("f") / 255
    neutral = np.uint8(np.rint((rgb - 202) * a + 202))
    gray = cv2.cvtColor(neutral, cv2.COLOR_RGB2GRAY)
    # Keep orientation and value contrasts, suppress broad lighting changes.
    return cv2.GaussianBlur(gray.astype("f"), (0, 0), 0.65) - cv2.GaussianBlur(gray.astype("f"), (0, 0), 3.4)


def locate(item, part, source, obs, feature, transfer):
    """Local translation and scale search. Weak support is a review, never a deletion."""
    l, t, r, b = item["guide_box"]
    h, w = obs.shape[:2]
    predicted = transfer(np.array([[l, t], [r, b]])).reshape(-1)
    x, y, u, v = _rect(predicted, w, h)
    width, height = u - x, v - y
    margin = int(np.clip(0.32 * max(width, height), max(6, 0.014 * h), 0.076 * h))
    x0, y0, x1, y1 = _rect([x - margin, y - margin, u + margin, v + margin], w, h)
    window = feature[y0:y1, x0:x1]
    # A rectangular template retains a little texture context on both sides.
    roi = source[t:b, l:r]
    template = _codes(roi)
    best = -1.0
    match = [x, y, u, v]
    for scale in (0.84, 0.94, 1.0, 1.09, 1.2):
        sx, sy = max(3, round(width * scale)), max(3, round(height * scale))
        if sx > window.shape[1] or sy > window.shape[0]:
            continue
        guide = cv2.resize(template, (sx, sy), interpolation=cv2.INTER_AREA)
        if np.std(guide) < 1.1:
            continue
        response = cv2.matchTemplate(window, guide, cv2.TM_CCOEFF_NORMED)
        rows, cols = np.indices(response.shape)
        distance = np.hypot(cols + x0 + sx / 2 - (x + u) / 2, rows + y0 + sy / 2 - (y + v) / 2)
        response -= np.float32(0.115 * np.minimum(1.5, distance / max(1, margin)))
        _, score, _, (xx, yy) = cv2.minMaxLoc(response)
        if score > best:
            best = score
            match = [x0 + xx, y0 + yy, x0 + xx + sx, y0 + yy + sy]
    a, d, c, f = match
    fragment = obs[d:f, a:c]
    shape = cv2.resize(np.uint8(part[:, :, 3]), (c - a, f - d), interpolation=cv2.INTER_AREA) > 60
    support = shape & (fragment[:, :, 3] > 60)
    cover = support.sum() / max(1, shape.sum())
    point = _colours(part, part[:, :, 3] > 120)
    other = _colours(fragment, support)
    return {
        "predicted": [x, y, u, v],
        "matched": match,
        "mask": shape,
        "coverage": round(float(cover), 4),
        "detail_similarity": round(float(best), 4),
        "delta_chroma": round(float(np.linalg.norm(point[1:3] - other[1:3])), 3),
        "delta_L": round(float(abs(point[0] - other[0])), 3),
        "contrast_ratio": round(float(other[3] / max(4, point[3])), 4),
    }


def compare(package, source, out, models, brief=None, *, appearance=False):
    from . import paint_reading, protection, tone

    package, out = Path(package), Path(out)
    ori = verify(package)
    request = read(package / "generation.json")
    mode = request["mode"]
    if brief is not None:
        from .restyle import verify_brief

        request = verify_brief(brief, request)
    colour, shadow = protection.validate_mode(
        mode, request["protect_colour"], request["protect_shadow_style"]
    )
    original = package / "character"
    parts = read(original / "parts.json")
    master, raw, maps, info = observe(source, models_at(models))
    info["body"] = body_measures(info, raw, maps["labels"])
    out.mkdir(parents=True, exist_ok=False)
    measure(raw, maps, info, out)
    write(out / "measurement.json", info)
    with Image.open(original / "working.png") as im, Image.open(original / "material_id.png") as plane:
        reference_pixels = np.array(im)
        reference_labels = np.array(plane)
    gray = cv2.cvtColor(reference_pixels[:, :, :3].copy(), cv2.COLOR_RGB2GRAY).astype(np.float32)
    reference_ink = np.clip((cv2.GaussianBlur(gray, (0, 0), 1.8) - gray) / 51 - 0.12, 0, 1)
    guards = protection.compare(
        protection.profile(reference_pixels, reference_labels, reference_ink),
        protection.profile(raw, maps["labels"], maps["ink"]),
        colour=colour,
        shadow=shadow,
    )
    identity = tone.identity(
        tone.describe(reference_pixels, reference_labels), tone.describe(raw, maps["labels"])
    )
    write(out / "identity.json", identity)
    paint = None
    if brief is not None or appearance:
        paint, _, _ = paint_reading.study(
            master, raw, maps["labels"], info, maps["depth"], out / "appearance"
        )
    if brief is not None:
        ref = read(Path(brief) / "reference/reading.json")
        write(out / "paint-comparison.json", paint_reading.differences(ref, paint))
    write(out / "protection.json", guards)
    transfer = alignment(package, ori, info)
    with Image.open(original / "guide.png") as im:
        guide = np.array(im)
    feature = _codes(raw)
    summary = []
    protect = np.zeros(raw.shape[:2], bool)
    uncertain = np.zeros_like(protect)
    check_img = Image.new("RGB", (raw.shape[1], raw.shape[0]), (238, 241, 244))
    check_img.paste(Image.fromarray(raw), mask=Image.fromarray(raw[:, :, 3]))
    draw = ImageDraw.Draw(check_img, "RGBA")
    has_semantic = any(item["kind"] == "vision" for item in parts)
    for item in parts:
        if not item["critical"]:
            continue
        if has_semantic and item["kind"] in ("detached", "accessory", "textile"):
            continue
        with Image.open(original / item["guide_cutout"]) as im:
            part = np.array(im)
        evidence = locate(item, part, guide, raw, feature, transfer)
        mask = evidence.pop("mask")
        a, b, r, t = evidence["matched"]
        reasons = []
        if evidence["coverage"] < 0.66:
            reasons.append("silhouette_or_missing")
        if evidence["detail_similarity"] < (0.18 if mode == "transfer" else 0.35):
            reasons.append("shape_or_texture")
        if evidence["contrast_ratio"] < 0.34:
            reasons.append("flattened_detail")
        if colour and (evidence["delta_chroma"] > 10 or evidence["delta_L"] > 13):
            reasons.append("colour_jump")
        if item["kind"] in ("feature", "eye_detail", "eye_component") and info["face"]["state"] != "measured":
            reasons.append("unresolved_face")
        protect[b:t, a:r] |= mask
        if reasons:
            uncertain[b:t, a:r] |= mask
        if item["kind"] == "vision":
            draw.rectangle(
                (a, b, r - 1, t - 1), outline=(194, 82, 22, 190) if reasons else (10, 119, 122, 155), width=1
            )
        record = {
            k: item[k]
            for k in ("id", "owner", "relation", "description", "kind", "feature_class")
            if k in item
        }
        summary.append(
            dict(**record, **evidence, status="review" if reasons else "matched_estimate", reasons=reasons)
        )
    # Re-detected face/eye regions remain guarded even when a template fails.
    for eye in info["face"].get("eyes", []):
        l, t, r, b = eye["box"]
        protect[t:b, l:r] = True
    face = info["face"]
    if "points" in face:
        for i in (5, 6, 7, 8, 9, 10):
            x, y = map(round, face["points"][i][:2])
            pad = max(4, round(face["face_width"] * 0.08))
            protect[max(0, y - pad) : y + pad + 1, max(0, x - pad) : x + pad + 1] = True
    # A region is evidence for review, never automatic permission to repaint.
    save(out / "protect.png", cv2.resize(np.uint8(protect), master.size, interpolation=cv2.INTER_NEAREST) > 0)
    save(
        out / "review.png", cv2.resize(np.uint8(uncertain), master.size, interpolation=cv2.INTER_NEAREST) > 0
    )
    check_img.save(out / "locations.png")
    write(out / "matches.json", summary)
    source_info = read(package / "style/reading.json") if mode == "transfer" else ori
    metrics = {}
    for key in ("body_ratios", "face", "levels"):

        def values(rec, key=key):
            if key == "face":
                return rec["face"].get("ratios", {})
            if key == "levels":
                return rec["body"].get("levels", {})
            return rec[key]

        start, goal, found = map(values, (ori, source_info, info))
        metrics[key] = {k: [start[k], goal[k], found[k]] for k in start if k in goal and k in found}
    shade = {}
    for part, after in info["materials"].items():
        if part not in source_info["materials"]:
            continue
        before = source_info["materials"][part]
        shade[part] = {
            "reference": before["edges"],
            "output": after["edges"],
            "delta_saturation": round(after["saturation"] - before["saturation"], 4),
            "delta_brightness": round(after["brightness_L"] - before["brightness_L"], 3),
        }
    result = {
        "mode": mode,
        "source_sha256": digest(source),
        "character_sha256": ori["source_sha256"],
        "observed": len(summary),
        "review": sum(s["status"] == "review" for s in summary),
        "colour_and_shadow_lock": colour and shadow,
        "protect_colour": colour,
        "protect_shadow_style": shadow,
        "paint_veto": guards["requires_review"],
        "identity_review": identity["review"],
        "appearance_sha256": digest(out / "appearance/reading.json") if paint else None,
        "brief_sha256": digest(Path(brief) / "generation.json") if brief else None,
        "metric_order": ["character", "target", "output"],
        "measurements": metrics,
        "material_checks": shade,
        "guard_sha256": digest(out / "protect.png"),
        "policy": "Estimates require visual review. A candidate does not grant write permission.",
    }
    write(out / "report.json", result)
    return result


def confirm(source, audit, review, output):
    """Apply visual observations only to the measured source. No region permits editing."""
    audit = Path(audit)
    output = Path(output)
    report = read(audit / "report.json")
    observed = read(review)
    if digest(source) != report["source_sha256"] or observed.get("source_sha256") != report["source_sha256"]:
        raise ValueError("Review and measurements need the same generated image")
    if digest(audit / "protect.png") != report["guard_sha256"]:
        raise ValueError("Stale automatic guard")
    im = np.asarray(Image.open(source).convert("RGBA"))
    h, w = im.shape[:2]
    if observed["size"] != [w, h]:
        raise ValueError("Review dimensions changed")
    rows = {row["id"]: row for row in read(audit / "matches.json")}
    with Image.open(audit / "protect.png") as g:
        mask = np.asarray(g).copy() > 0
    seen = set()
    for note in observed["regions"]:
        key = note["id"]
        if key not in rows or key in seen:
            raise ValueError("Unknown or repeated review id")
        if note["state"] not in ("present", "interpreted", "missing", "uncertain"):
            raise ValueError("Unknown visual verdict")
        seen.add(key)
        x, y, r, b = note["box"]
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError("Invalid location")
        rows[key]["visual"] = note
        if not isinstance(note.get("lock", True), bool):
            raise TypeError("Use a boolean for a review lock")
        if note["state"] != "missing" and note.get("lock", True):
            mask[y:b, x:r] |= im[y:b, x:r, 3] >= 24
    output.mkdir(exist_ok=False, parents=True)
    # Boxes around loops can include the skin visible through them. Allow
    # explicit visual reclassification only on independently measured,
    # opaque arm interiors. The stroke, hand and strap guards remain.
    released = np.zeros_like(mask)
    windows = observed.get("exposed_arm", [])
    if windows:
        from .paint_reading import ROLE
        from .pieces import poly
        from .surfaces import ID

        base = audit / "appearance"
        if report.get("mode") != "transfer" or digest(base / "reading.json") != report.get(
            "appearance_sha256"
        ):
            raise ValueError("An exposed arm needs matching transfer measurements")
        ref = read(base / "reading.json")
        for key in ("surfaces.png", "roles.png"):
            if digest(base / key) != ref["files"][key]:
                raise ValueError("Modified surface mask")
        with Image.open(base / "surfaces.png") as chart, Image.open(base / "roles.png") as bands:
            region = (np.asarray(chart) == ID["arm"]) & np.isin(
                np.asarray(bands), [ROLE["light"], ROLE["modelled"]]
            )
        region = cv2.resize(np.uint8(region), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        safe = cv2.erode(region, np.ones((3, 3), np.uint8)) > 0
        for entry in windows:
            pts = np.asarray(entry["polygon"], float)
            if (
                pts.ndim != 2
                or pts.shape[1] != 2
                or len(pts) < 3
                or not np.isfinite(pts).all()
                or np.any(pts < 0)
                or np.any(pts >= [w, h])
            ):
                raise ValueError("Invalid arm polygon")
            key = entry["through"]
            if key not in seen or rows[key].get("feature_class") != "sheer":
                raise ValueError("The arm opening must belong to a reviewed sheer loop")
            l, t, r, b = rows[key]["visual"]["box"]
            window = poly(mask.shape, pts)
            if not window[t:b, l:r].any():
                raise ValueError("Opening away from the specified loop")
            allowed = np.zeros_like(mask)
            allowed[max(0, t - 20) : min(h, b + 20), l:r] = True
            released |= mask & safe & window & allowed & (im[:, :, 3] >= 240)
        for note in observed["regions"]:
            if rows[note["id"]].get("feature_class") in (
                "eye",
                "jewel",
                "hand",
                "diamond",
                "pattern",
                "band",
                "ears",
            ):
                l, t, r, b = note["box"]
                released[t:b, l:r] = False
        save(output / "confirmed_exposed_arm.png", released)
        mask &= ~released
    # Bind the verified interior. Low-alpha fringe is handled only by the
    # anti-alias pass using its own topology and distance tests.
    mask &= im[:, :, 3] >= 16
    save(output / "protect.png", mask)
    write(output / "matches.json", list(rows.values()))
    summary = {
        "source_sha256": report["source_sha256"],
        "guard_sha256": digest(output / "protect.png"),
        "manually_localized": len(seen),
        "observations_sha256": digest(review),
        "automatic_guard_sha256": report["guard_sha256"],
        "exposed_arm_pixels": int(released.sum()),
        "exposed_arm_sha256": digest(output / "confirmed_exposed_arm.png") if windows else None,
        "audit_sha256": digest(audit / "report.json"),
        "pending": [
            key
            for key, item in rows.items()
            if (
                item.get("visual", {}).get("state") in ("missing", "uncertain")
                or (item["status"] == "review" and key not in seen)
            )
        ],
    }
    write(output / "report.json", summary)
    return summary
