"""One resampling of the unedited character at native resolution.

Never accept a generated result as a replacement for the preparation source.
All geometry operations compose on coordinates. RGBA is read only at the end.
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .observe import digest, read, rgba, save, write
from .package import verify
from .proportion import full_map, rigid_details


def maps(info, reference, notes, strength=1.0):
    if notes.get("source_sha256") != info["source_sha256"] or (
        notes.get("style_sha256", reference["source_sha256"]) != reference["source_sha256"]
    ):
        raise ValueError("Measurements need their original character and style sources")
    if list(notes.get("size", info["analysis_size"])) != list(info["analysis_size"]):
        raise ValueError("Geometry parameters must use the analysis plate coordinates")
    if strength == 0:
        w, h = info["analysis_size"]
        return {"effect": "identity", "strength": 0.0, "size": [w, h]}, np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
    geometry, grid = full_map(info, reference, strength, notes.get("stations"))
    grid, pins = rigid_details(grid, notes)
    geometry["rigid_details"] = pins
    a, b = np.gradient(grid[0])
    c, d = np.gradient(grid[1])
    det = b * c - a * d
    if not np.isfinite(det).all() or det.min() <= 0.01:
        raise ValueError("Rejecting a fold-over in the coordinate field")
    geometry.update(min_jacobian=float(det.min()), max_jacobian=float(det.max()))
    if notes.get("stations"):
        geometry["stations"] = notes["stations"]
    return geometry, grid


def native_fields(grid, size):
    """Lift displacements, preserving stationary positions at the native edges."""
    width, height = size
    y, x = np.indices(grid[0].shape, dtype=np.float32)
    for k, (axis, field) in enumerate(zip((x, y), grid, strict=True)):
        scale = size[k] / axis.shape[1 - k]
        delta = cv2.resize(field - axis, size, interpolation=cv2.INTER_CUBIC) * scale
        if not k:
            delta += np.arange(width, dtype=np.float32)[None, :]
        else:
            delta += np.arange(height, dtype=np.float32)[:, None]
        yield delta


def sample(master, grid, output=None):
    """Evaluate the inverse field once on straight input using premultiplied filtering."""
    raw = np.asarray(master)
    h, w = raw.shape[:2]
    mx, my = grid
    if mx.shape != (h, w) or my.shape != (h, w) or not np.isfinite(mx).all() or not np.isfinite(my).all():
        raise ValueError("Invalid field resolution")
    result = np.empty_like(raw) if output is None else output
    # Local tiles keep both the interpolator and its four-pixel support
    # in bounds even on a tall 8K character.
    for top in range(0, h, 256):
        s = np.s_[top : min(top + 256, h), :]
        a, b = mx[s], my[s]
        x0 = max(0, int(np.floor(a.min())) - 5)
        y0 = max(0, int(np.floor(b.min())) - 5)
        r = min(w, int(np.ceil(a.max())) + 6)
        end = min(h, int(np.ceil(b.max())) + 6)
        if x0 >= r or y0 >= end:
            result[s] = 0
            continue
        color = raw[y0:end, x0:r].astype(np.float32)
        color[:, :, :3] *= color[:, :, 3, None] / 255.0
        filtered = cv2.remap(color, a - x0, b - y0, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT)
        filtered[:, :, :3] *= 255 / np.maximum(filtered[:, :, 3, None], 0.5)
        quant = np.uint8(np.clip(np.rint(filtered), 0, 255))
        quant[quant[:, :, 3] == 0, :3] = 0
        stable = (a == np.arange(w)[None, :]) & (b == np.arange(top, top + len(a))[:, None])
        quant[stable] = raw[s][stable]
        result[s] = quant
    return result


def export(package, original, style, out, review=None, strength=1.0):
    base = Path(package)
    info = verify(base)
    out = Path(out)
    if digest(original) != info["source_sha256"]:
        raise ValueError("This is not the original character file")
    if not (base / "style/reading.json").exists():
        raise ValueError("Needs a style preparation")
    ref = read(base / "style/reading.json")
    if digest(style) != ref["source_sha256"]:
        raise ValueError("This is not the original style reference")
    notes = read(review) if review else {"source_sha256": info["source_sha256"]}
    geometry, working = maps(info, ref, notes, strength)
    master = rgba(original)
    out.mkdir(parents=True, exist_ok=False)
    grid = tuple(native_fields(working, master.size))
    result = sample(master, grid)
    save(out / "result.png", result)
    white = Image.new("RGB", master.size, (250, 250, 252))
    image = Image.fromarray(result)
    white.paste(image, mask=image.getchannel("A"))
    white.thumbnail((1500, 2500), Image.Resampling.LANCZOS)
    white.save(out / "clean-guide.png")
    np.savez_compressed(out / "map.npz", x=working[0], y=working[1])
    write(out / "geometry.json", geometry)
    write(out / "observations.json", notes)
    report = {
        "source_sha256": info["source_sha256"],
        "style_sha256": ref["source_sha256"],
        "native_size": master.size,
        "geometry_sha256": digest(out / "geometry.json"),
        "grid_sha256": digest(out / "map.npz"),
        "result_sha256": digest(out / "result.png"),
        "used_generated_images": False,
        "source_resamplings": 1,
        "coordinate_units": "analysis pixels, inverse mapping lifted by displacement",
        "interpolation": "Lanczos4, premultiplied RGBA",
        "strength": strength,
    }
    write(out / "report.json", report)
    return report


def replay(original, out):
    out = Path(out)
    r = read(out / "report.json")
    if (
        digest(original) != r["source_sha256"]
        or digest(out / "map.npz") != r["grid_sha256"]
        or digest(out / "result.png") != r["result_sha256"]
    ):
        raise ValueError("Source, grid or output digest changed")
    master = rgba(original)
    with np.load(out / "map.npz", allow_pickle=False) as z:
        fields = tuple(native_fields((z["x"], z["y"]), master.size))
    actual = sample(master, fields)
    return int(np.any(actual != np.asarray(rgba(out / "result.png")), axis=2).sum())
