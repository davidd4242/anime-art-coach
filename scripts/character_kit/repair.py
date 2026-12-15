"""Turn a bound visual review into local edit inputs and apply only its allowed pixels."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .geometry import fit_grid, reshape_rgba
from .observe import digest, read, rgba, save, write
from .pieces import bbox, poly


def _clip_to_runs(mark, runs):
    """Intersect a polygon with reviewed scanlines, preserving holes and one-pixel edges."""
    if not isinstance(runs, list) or not runs:
        raise ValueError("The exact target needs nonempty horizontal runs")
    result = np.zeros_like(mark)
    last = (-1, 0)
    for row in runs:
        if not isinstance(row, list) or len(row) != 3 or any(type(v) is not int for v in row):
            raise ValueError("Use integer [y, left, right) scanlines")
        y, left, right = row
        if (y, left) < last or not (0 <= y < mark.shape[0] and 0 <= left < right <= mark.shape[1]):
            raise ValueError("Out of bounds, overlapping or unordered scanlines")
        result[y, left:right] = mark[y, left:right]
        last = (y, right)
    return result


def _colour_component(raw, mark, seed):
    """Intersect a scoped target with one connected area of similar visible colour.

    Always compare to the fixed sample, not the last neighbour. A gradual
    colour ramp must not let a flood fill walk across the whole strand.
    """
    from . import colourspace

    x, y = seed["xy"]
    tolerance = seed["delta_e76"]
    h, w = mark.shape
    if type(x) is not int or type(y) is not int or not (0 <= x < w and 0 <= y < h and mark[y, x]):
        raise ValueError("The colour seed must remain inside the approved region")
    if type(tolerance) not in (int, float) or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Specify a finite non-negative Lab distance")
    if raw[y, x, 3] != 255:
        raise ValueError("Use an opaque colour sample")
    l, t, r, b = bbox(mark)
    tile = raw[t:b, l:r]
    eligible = mark[t:b, l:r] & (tile[:, :, 3] == 255)
    reference = colourspace.lab(colourspace.decode(raw[y, x, :3]))
    samples = colourspace.lab(colourspace.decode(tile[eligible, :3]))
    near = np.zeros_like(eligible)
    near[eligible] = np.linalg.norm(samples - reference, axis=1) <= tolerance
    _, ids = cv2.connectedComponents(near.astype("u1"), connectivity=4)
    chosen = ids[y - t, x - l]
    if not chosen:
        raise ValueError("Missing seed component")
    result = np.zeros_like(mark)
    result[t:b, l:r] = ids == chosen
    return result


def make_request(source, review, output, *, layers=None, inspection=None, protect=None):
    spec = read(review)
    output = Path(output)
    if spec.get("source_sha256") != digest(source):
        raise ValueError("Review does not belong to this image")
    im = rgba(source)
    raw = np.array(im)
    if list(im.size) != spec["size"]:
        raise ValueError("Different source dimensions")
    width, height = im.size
    scope_check = inventory_hash = guard = guard_hash = None
    if inspection is not None or protect is not None:
        from . import colourspace, recheck

        pixels = colourspace.load(source).rgba
        if pixels.dtype != np.uint8 or not np.array_equal(pixels, raw):
            raise ValueError("Guarded mask/apply needs a normalized 8-bit sRGB source")
        if inspection is not None:
            scope_check, inventory_hash = recheck.scope(inspection, source, spec)
        guard, guard_hash = recheck.protection(protect, source, inspection, raw.shape[:2])
    if inspection is None and (
        "inspection_sha256" in spec
        or any(
            "part_ids" in r or "lock_ids" in r or "colour_seed" in r or "confirm_light_mark" in r
            for r in spec["regions"]
        )
    ):
        raise ValueError("Use --inspection to apply the requested part constraints")

    def mask_for(row):
        if len(row) < 3:
            raise ValueError("Not enough mask vertices")
        xy = np.array(row, float)
        if xy.shape != (len(row), 2) or not np.isfinite(xy).all() or np.any((xy < 0) | (xy >= im.size)):
            raise ValueError("Invalid mask polygon")
        return poly(raw.shape[:2], xy)

    owners = None
    if layers is not None:
        path = Path(layers)
        summary = read(path / "report.json")
        if (
            summary["source_sha256"] != digest(source)
            or digest(path / "owner.png") != summary["owner_sha256"]
        ):
            raise ValueError("Stale layer order")
        with Image.open(path / "owner.png") as imap:
            owners = np.array(imap)
        if owners.shape != raw.shape[:2]:
            raise ValueError("Layer map size differs from target")
        codes = {n["id"]: n["number"] for n in read(path / "parts.json") if n.get("pixels")}
    allowed = np.zeros(raw.shape[:2], bool)
    requested = np.zeros_like(allowed)
    excluded = np.zeros_like(allowed)
    for exclusion in spec.get("exclude", []):
        excluded |= mask_for(exclusion)
    for part in spec["regions"]:
        mark = np.zeros_like(allowed)
        for area in part["polygons"]:
            mark |= mask_for(area)
        if "clip_runs" in part:
            if inspection is None:
                raise ValueError("Use --inspection for an exact location")
            mark = _clip_to_runs(mark, part["clip_runs"])
        requested |= mark
        if scope_check is not None:
            mark &= ~excluded
        if guard is not None:
            mark &= ~guard
        if owners is not None:
            keys = part.get("owners", [part["id"]])
            if not keys or not all(k in codes for k in keys):
                raise ValueError("No visible layer for this detail")
            mark &= np.isin(owners, [codes[k] for k in keys])
        if scope_check is not None:
            mark = scope_check(mark, part)
        if "colour_seed" in part:
            if len(part["part_ids"]) != 1:
                raise ValueError("One colour seed can select only one visible part")
            mark = _colour_component(raw, mark, part["colour_seed"])
        if not mark.any():
            raise ValueError("No pixels inside the requested visible layer")
        allowed |= mark
    allowed &= ~excluded
    if not spec.get("silhouette", False):
        allowed &= raw[:, :, 3] > 0
    if not allowed.any():
        raise ValueError("Empty edit selection")
    x, y, r, b = bbox(allowed)
    sx = int(np.ceil(0.25 * (r - x)))
    sy = int(np.ceil(0.25 * (b - y)))
    lo = max(0, x - sx)
    top = max(0, y - sy)
    right = min(width, r + sx)
    end = min(height, b + sy)
    context = spec.get("context", [lo, top, right, end])
    l, t, u, v = map(int, context)
    if not (0 <= l <= lo and 0 <= t <= top and right <= u <= width and end <= v <= height):
        raise ValueError("Include a 25 percent context on each available side")
    factor = min(10, max(1, round(1500 / max(u - l, v - t))))
    output.mkdir(parents=True, exist_ok=False)
    write(output / "vision.json", spec)
    save(output / "allowed.png", allowed)
    preview = raw.copy()
    preview[allowed, :3] = [12, 167, 140]
    save(output / "overlay.png", preview)
    clip = (l, t, u, v)
    size = (factor * (u - l), factor * (v - t))
    crop = im.crop(clip)
    crop.save(output / "original.png")
    if crop.getchannel("A").getextrema() == (255, 255):
        crop = crop.convert("RGB")
    crop.resize(size, Image.Resampling.LANCZOS).save(output / "input.png")
    local = Image.fromarray(np.uint8(allowed[t:v, l:u]) * 255)
    local.resize(size, Image.Resampling.NEAREST).save(output / "mask.png")
    save(output / "marked.png", preview[t:v, l:u])
    req = {
        "vision_sha256": digest(output / "vision.json"),
        "inspection_sha256": inventory_hash,
        "protection_sha256": guard_hash,
        "source_sha256": spec["source_sha256"],
        "size": list(im.size),
        "box": [x, y, r, b],
        "crop": list(clip),
        "scale": factor,
        "description": spec["instruction"],
        "requested_pixels": int(requested.sum()),
        "withheld_pixels": int((requested & ~allowed).sum()),
        "pixels": int(allowed.sum()),
        "silhouette": bool(spec.get("silhouette", False)),
        "mask_sha256": digest(output / "allowed.png"),
        "input_sha256": digest(output / "input.png"),
        "local_mask_sha256": digest(output / "mask.png"),
    }
    write(output / "request.json", req)
    return req


def apply(source, request, repaint, output, correspondences=None, *, native_patch=False):
    request = Path(request)
    request_hash = digest(request / "request.json")
    expected = read(request / "request.json")
    if expected.get("vision_sha256") and expected["vision_sha256"] != digest(request / "vision.json"):
        raise ValueError("Changed target description")
    for p, key in [
        (source, "source_sha256"),
        (request / "allowed.png", "mask_sha256"),
        (request / "input.png", "input_sha256"),
        (request / "mask.png", "local_mask_sha256"),
    ]:
        if digest(p) != expected[key]:
            raise ValueError("Input or edit mask changed")
    l, t, r, b = expected["crop"]
    w, h = r - l, b - t
    src = np.array(rgba(source))
    with Image.open(request / "allowed.png") as mask:
        allowed = np.array(mask) > 0
    if allowed.shape != src.shape[:2]:
        raise ValueError("Mismatched mask shape")
    local = allowed[t:b, l:r]
    if local.sum() != allowed.sum():
        raise ValueError("The mask escapes its edit context")
    if native_patch:
        from . import colourspace

        if correspondences is not None or expected["silhouette"] or not expected.get("inspection_sha256"):
            raise ValueError("Native patches require an inspected colour target with no registration")
        pixels = colourspace.load(repaint).rgba
        if pixels.dtype != np.uint8 or pixels.shape[:2] != (h, w):
            raise ValueError("Supply the aligned 8-bit crop at its native size")
        if (pixels[local, 3] != 255).any() or (src[t:b, l:r, 3][local] != 255).any():
            raise ValueError("Native replacement needs opaque pixels on both sides")
        body = Image.fromarray(pixels)
    else:
        body = rgba(repaint)
    if abs((body.width / body.height) / (w / h) - 1) > 0.12:
        raise ValueError("The returned crop changed aspect ratio")
    size = tuple(max(1, i * expected["scale"]) for i in (w, h))
    detailed = body if native_patch else body.resize(size, Image.Resampling.LANCZOS)
    if correspondences is not None:
        anchors = read(correspondences)
        if anchors.get("sha256") != digest(repaint):
            raise ValueError("Wrong registration source")
        src_pts = np.asarray(anchors["returned"], float) * np.array(size) / body.size
        dst_pts = np.asarray(anchors["target"], float)
        if len(src_pts) < 3 or src_pts.shape != dst_pts.shape or not np.isfinite(src_pts + dst_pts).all():
            raise ValueError("Need at least three finite paired anchors")
        corners = np.array([[0, 0], [0, size[1] - 1], [size[0] - 1, 0], [size[0] - 1, size[1] - 1]], float)
        gx, gy = fit_grid(size, np.vstack([src_pts, corners]), np.vstack([dst_pts, corners]))
        xy, xx = np.gradient(gx)
        yy, yx = np.gradient(gy)
        if (xx * yy - xy * yx).min() < 0.15:
            raise ValueError("Unsafe local registration")
        detailed = Image.fromarray(reshape_rgba(np.asarray(detailed), (gx, gy)))
    patch = np.asarray(detailed if native_patch else detailed.resize((w, h), Image.Resampling.LANCZOS))
    a = src.copy()
    view = a[t:b, l:r]
    weight = np.minimum(1, cv2.distanceTransform(np.uint8(local), cv2.DIST_L2, 5) / 1.6)
    if not expected["silhouette"]:
        if (patch[local, 3] < 245).any():
            raise ValueError("A colour repair returned transparent pixels inside the mask")
        weight *= src[t:b, l:r, 3] > 0
        n = 3
    else:
        n = 4
    if native_patch:
        view[local, :3] = patch[local, :3]
    else:
        edited = view[..., :n] * (1 - weight[..., None]) + patch[..., :n] * weight[..., None]
        view[local, :n] = np.uint8(np.rint(edited[local]))
    changed = np.any(src != a, axis=2)
    if changed[~allowed].any():
        raise RuntimeError("Edit escaped its mask")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "result.png", a)
    save(output / "change_mask.png", changed)
    detailed.save(output / "aligned.png")
    result = {
        "native_patch": native_patch,
        "request_sha256": request_hash,
        "source_sha256": digest(source),
        "repaint_sha256": digest(repaint),
        "edit_sha256": expected["mask_sha256"],
        "changed_pixels": int(changed.sum()),
        "outside_mask": int(changed[~allowed].sum()),
        "alpha_changed": int(np.sum(a[:, :, 3] != src[:, :, 3])),
        "result_sha256": digest(output / "result.png"),
    }
    write(output / "writeback.json", result)
    return result


def restore_original(original, canvas, review, output):
    """Project only specified original details. Never resize or warp the generated canvas."""
    spec = read(review)
    if digest(original) != spec["original_sha256"] or digest(canvas) != spec["canvas_sha256"]:
        raise ValueError("Original and canvas must match the inspection")
    donor = rgba(original)
    base = np.array(rgba(canvas))
    h, w = base.shape[:2]
    if [w, h] != spec["size"] or list(donor.size) != spec["original_size"]:
        raise ValueError("Changed resolution")
    changed = base.copy()
    allowed = np.zeros((h, w), bool)
    results = []
    for item in spec["regions"]:
        mask = poly((h, w), item["target_mask"])
        if np.any(allowed & mask) or not mask.any():
            raise ValueError("Overlapping or empty repair")
        if np.any(base[mask, 3] < 180):
            raise ValueError("Texture restoration requires a solid surface")
        l, t, r, b = bbox(mask)
        u0 = np.float32(item["source_quad"])
        u1 = np.float32(item["target_quad"])
        for points, extent in [(u0, donor.size), (u1, (w, h))]:
            if (
                points.shape != (4, 2)
                or not np.isfinite(points).all()
                or not cv2.isContourConvex(points)
                or np.any((points < 0) | (points >= extent))
            ):
                raise ValueError("Invalid texture anchors")
        if cv2.contourArea(u0, oriented=True) * cv2.contourArea(u1, oriented=True) <= 0:
            raise ValueError("Texture reflection is not allowed")
        tx = cv2.getPerspectiveTransform(u1, u0)
        scale = max(1, min(6, round(np.sqrt(cv2.contourArea(u0) / max(1.0, cv2.contourArea(u1))))))
        y, x = np.indices(((b - t) * scale, (r - l) * scale), np.float32)
        source = cv2.perspectiveTransform(
            np.stack([l + (x + 0.5) / scale - 0.5, t + (y + 0.5) / scale - 0.5], 2), tx
        )
        if not np.isfinite(source).all():
            raise ValueError("Unstable texture projection")
        x0, y0 = np.maximum(0, np.floor(source.min((0, 1))).astype(int) - 3)
        x1, y1 = np.minimum(donor.size, np.ceil(source.max((0, 1))).astype(int) + 4)
        tile = np.array(donor.crop((int(x0), int(y0), int(x1), int(y1))))
        piece = cv2.remap(tile, np.float32(source - [x0, y0]), None, cv2.INTER_CUBIC)
        part = cv2.resize(piece, (r - l, b - t), interpolation=cv2.INTER_AREA)
        m = mask[t:b, l:r]
        if not (part[m, 3] >= 240).all():
            raise ValueError("Original detail lacks opaque support")
        coverage = cv2.distanceTransform(np.uint8(np.pad(m, 1)), cv2.DIST_L2, 5)[1:-1, 1:-1]
        blend = np.clip((coverage - 0.5) / 1.3, 0, 1) * float(item.get("strength", 1))
        if not np.isfinite(blend).all() or np.any(blend > 1) or np.any(blend < 0):
            raise ValueError("Invalid opacity")
        current = changed[t:b, l:r, :3]
        current[:] = np.uint8(np.rint(current * (1 - blend[..., None]) + part[:, :, :3] * blend[..., None]))
        allowed |= mask
        results.append(
            {
                "id": item["id"],
                "box": [l, t, r, b],
                "source_bounds": [int(u) for u in [x0, y0, x1, y1]],
                "sample_factor": scale,
                "mask_pixels": int(m.sum()),
            }
        )
    if not allowed.any():
        raise ValueError("No original details specified")
    edited = np.any(changed != base, axis=2)
    if np.any(edited & ~allowed) or not np.array_equal(base[:, :, 3], changed[:, :, 3]):
        raise RuntimeError("Mask failure")
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    save(output / "result.png", changed)
    save(output / "allowed.png", allowed)
    save(output / "change_mask.png", edited)
    report = {
        "original_sha256": digest(original),
        "canvas_sha256": digest(canvas),
        "review_sha256": digest(review),
        "result_sha256": digest(output / "result.png"),
        "details": results,
        "changed": int(edited.sum()),
        "outside_mask": 0,
        "changed_alpha": 0,
        "generated_canvas_resampled": False,
    }
    write(output / "report.json", report)
    return report
