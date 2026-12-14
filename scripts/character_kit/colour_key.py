"""Freeze one character palette and make the Codex reference handoff repeatable."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import colourspace as cs
from .observe import digest, hex_value, read, write
from .surfaces import ID, NAMES

CEL_PROMPT = "Flat cel-shaded anime illustration, vector art aesthetic, solid colors, sharp clean cel-shading, rich flat color blocks. Strict sRGB palette, clean neutral white balance, pure vibrant tones. High contrast between shadow and light."
COLOUR_PROMPT = "flat cel-shaded anime illustration, strict sRGB color accuracy, clean neutral white balance, no warm yellow or muddy color cast, high-contrast crisp shadows"
EXCLUDE = "Exclude 3D render, hyper-realism, complex textures, gradient shading, muddy shadows, noise, film grain, photorealistic lighting, subsurface scattering, oily skin texture. Crisp, flat, clean visual presentation."
STOPS = [2, 10, 25, 50, 75, 90, 98]
GAMUT_BINS = (26, 24)


def gamut_coordinates(lab):
    """L* and circular hue coordinates, invariant to radial chroma scaling."""
    rows, cols = GAMUT_BINS
    value = np.clip(lab[:, 0] * ((rows - 1) / 100), 0, rows - 1)
    hue = np.arctan2(lab[:, 2], lab[:, 1]) * (cols / (2 * np.pi))
    return value, hue


def _gamut_counts(pixels, lab):
    """Count edge occupancy without retaining any pixel coordinates."""
    rows, cols = GAMUT_BINS
    light, hue = gamut_coordinates(lab)
    bins = np.rint(light).astype(int) * cols + np.rint(hue).astype(int) % cols
    clipped = (pixels.min(1) == 0) | (pixels.max(1) == np.iinfo(pixels.dtype).max)
    return np.stack([np.bincount(b, minlength=rows * cols) for b in (bins, bins[clipped])])


def continuous_fabric(raw, labels):
    """Stabilize ambiguous cloth labels without crossing a perceptual edge.

    A translucent ribbon can lie on the same chroma threshold that
    separates white and coloured cloth. Let a smooth connected wash vote
    before picking a calibration curve. Never cross into another material.
    """
    fabric = np.isin(labels, (ID["white_cloth"], ID["coloured_cloth"])) & (
        raw[:, :, 3] > 0.82 * np.iinfo(raw.dtype).max
    )
    if fabric.sum() < 80:
        return labels
    x, y, w, h = cv2.boundingRect(np.uint8(fabric))
    box = np.s_[y : y + h, x : x + w]
    use = fabric[box]
    initial = labels[box]
    pixels = raw[box]
    values = cs.lab(cs.decode(pixels[:, :, :3]))
    values[~use] = 0
    threshold = np.clip(9.0 + 0.23 * (100.0 - values[:, :, 0]), 10, 23)
    signed = np.linalg.norm(values[:, :, 1:], axis=2) - threshold
    result = labels.copy()
    uncertain = use & (abs(signed) < 6)
    if not uncertain.any():
        return result
    # Match by position AND colour. A large chroma difference can be a
    # print boundary even if there is little change in lightness.
    radius = max(2, min(7, round(max(labels.shape) / 360)))
    ys, xs = np.where(uncertain & (abs(signed) < 3.6))
    tint = initial == ID["coloured_cloth"]
    total = tint[ys, xs].astype("f")
    mass = np.ones_like(total)
    samples = values[ys, xs]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            d = dx * dx + dy * dy
            if d == 0 or d > radius * radius:
                continue
            j = np.clip(ys + dy, 0, h - 1)
            i = np.clip(xs + dx, 0, w - 1)
            delta = samples - values[j, i]
            weight = np.exp(-np.einsum("ij,ij->i", delta, delta) / 42.0 - d / (0.85 * radius**2)) * use[j, i]
            total += weight * tint[j, i]
            mass += weight
    result[box][ys, xs] = np.where(2 * total > mass, ID["coloured_cloth"], ID["white_cloth"])
    kernel = np.ones((3, 3), np.uint8)
    span = np.zeros_like(signed)
    for channel in np.moveaxis(values, -1, 0):
        span += np.square(cv2.dilate(channel, kernel) - cv2.erode(channel, kernel))
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(uncertain & (span < 5.5**2)), connectivity=4)
    votes = np.bincount(cc.ravel(), weights=np.sign(signed).ravel(), minlength=n)
    stable = stats[:, 4] > max(24, round(labels.size * 0.00004))
    stable[0] = False
    selected = stable[cc]
    result[box][selected] = np.where(votes[cc[selected]] > 0, ID["coloured_cloth"], ID["white_cloth"])
    return result


def region_map(source, rgba, study=None):
    size = rgba.shape[1::-1]
    if study is None:
        return np.ones(rgba.shape[:2], np.uint8) * ID["other"]
    path = Path(study)
    meta = read(path / "reading.json")
    if meta["source_sha256"] != digest(source) or list(size) != meta["original_size"]:
        raise ValueError("Mismatched colour measurement source")
    if list(NAMES) != meta["surface_names"] or digest(path / "surfaces.png") != meta["files"]["surfaces.png"]:
        raise ValueError("Invalid surface vocabulary or altered region map")
    with Image.open(path / "surfaces.png") as f:
        if list(f.size) != meta["analysis_size"]:
            raise ValueError("Invalid region dimensions")
        ids = cv2.resize(np.array(f), size, interpolation=cv2.INTER_NEAREST_EXACT)
        if ids.dtype != np.uint8 or ids.ndim != 2 or ids.max() >= len(NAMES):
            raise ValueError("Invalid material plate")
        return continuous_fabric(rgba, ids)


def summarize(lab, *, minimum=12):
    if len(lab) < minimum:
        return None
    ab = lab[:, 1:]
    c = np.linalg.norm(ab, axis=1)
    # Winsorize the two tails. White marks and very dark outlines should
    # not determine the spread of a whole surface.
    lo, hi = np.percentile(ab, [3, 97], axis=0)
    body = np.clip(ab, lo, hi)
    return {
        "n": len(lab),
        "mean": body.mean(0).round(6),
        "std": body.std(0).round(6),
        "median": np.median(ab, axis=0).round(6),
        "C": np.percentile(c, STOPS).round(6),
        "L": np.percentile(lab[:, 0], STOPS).round(6),
    }


def _support(alpha):
    # Some exported layers (chiffon, tinted panes) are wholly translucent.
    # Sample near their maximum opacity without using the invisible matte.
    peak = int(alpha.max())
    if peak == 0:
        raise ValueError("No visible colour samples")
    return alpha >= 0.88 * peak


def profiles(rgb, ids):
    if rgb.shape[:2] != ids.shape or ids.dtype.kind not in "ui" or ids.max() >= len(NAMES):
        raise ValueError("Invalid colour region map")
    valid = _support(rgb[:, :, 3])
    result = {}
    for idx in (None, *np.unique(ids[valid])):
        if idx == 0:
            continue
        key = "global" if idx is None else NAMES[idx]
        samples = np.flatnonzero(valid if idx is None else valid & (ids == idx))
        take = samples[:: max(1, int(np.ceil(len(samples) / 150000)))]
        sw = rgb.reshape(-1, 4)[take, :3]
        lab = cs.lab(cs.decode(sw))
        record = summarize(lab, minimum=1 if idx is None or key == "other" else 12)
        if record:
            if idx is None:
                record["gamut_counts"] = _gamut_counts(sw, lab)
            # Correlate only comparable brightness ranges when there are
            # enough independent samples on both sides.
            record["bands"] = {}
            for k in range(5):
                band = np.minimum(4, np.int32(lab[:, 0] // 20)) == k
                if band.sum() >= 96:
                    record["bands"][str(k)] = summarize(lab[band])
            result[key] = record
    if "global" not in result:
        raise ValueError("Colour reference too small")
    return result


def swatches(source, rgba, ids, samples=None):
    h, w = ids.shape
    limit = np.iinfo(rgba.dtype).max
    usable = _support(rgba[:, :, 3])
    entries = []
    if samples:
        spec = read(samples)
        if spec["source_sha256"] != digest(source) or spec["size"] != [w, h]:
            raise ValueError("Wrong colour sample sheet")
        for item in spec["swatches"]:
            name = item["name"]
            if not isinstance(name, str) or not re.fullmatch(r"[\w .-]{1,48}", name):
                raise ValueError("Invalid colour name")
            x, y = item["xy"]
            r = item.get("radius", 2)
            if not all(type(k) is int for k in (x, y, r)) or not (0 <= x < w and 0 <= y < h and 0 <= r <= 80):
                raise ValueError("Invalid colour location")
            box = rgba[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            selected = usable[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            pixels = box[selected, :3]
            if len(pixels) < 0.5 * box.shape[0] * box.shape[1]:
                raise ValueError("Unreliable transparent colour sample")
            mid = np.median(pixels, axis=0)
            index = np.abs(pixels - mid).sum(1).argmin()
            value = hex_value(pixels[index].astype(float) * (255 / limit))
            entries.append({"name": name, "hex": value, "xy": [x, y], "radius": r})
    else:
        # For a fully automatic reference, choose actual representative
        # pixels for each sufficiently common material/value group.
        seen = []
        for j in np.unique(ids):
            if j == 0:
                continue
            pos = np.flatnonzero((ids == j) & usable)
            if not len(pos) or (len(pos) < 60 and j != ID["other"]):
                continue
            pos = pos[:: max(1, len(pos) // 50000)]
            rgb = rgba.reshape(-1, 4)[pos, :3]
            lab = cs.lab(cs.decode(rgb))
            for suffix, q in (("base", 60), ("shade", 20)):
                centre = np.percentile(lab[:, 0], q)
                band = abs(lab[:, 0] - centre) <= 5
                if not np.any(band):
                    continue
                mid = np.median(lab[band], 0)
                k = int(np.linalg.norm(lab - mid, axis=1).argmin())
                if any(np.linalg.norm(lab[k] - prev) < 6 for prev in seen):
                    continue
                seen.append(lab[k])
                entries.append(
                    {
                        "name": NAMES[j] + " " + suffix,
                        "hex": hex_value(rgb[k].astype(float) * (255 / limit)),
                        "xy": [int(pos[k] % w), int(pos[k] // w)],
                        "radius": 0,
                    }
                )
        entries = entries[:16]
    if not entries or len(entries) > 32 or len({v["name"] for v in entries}) != len(entries):
        raise ValueError("Expected one to 32 distinct swatch names")
    return entries


def card(entries, path):
    cols = min(4, len(entries))
    sheet = Image.new("RGB", (cols * 280, ((len(entries) + cols - 1) // cols) * 170), (247, 248, 250))
    pen = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=25)
    for i, item in enumerate(entries):
        x = i % cols * 280
        y = i // cols * 170
        pen.rectangle((x + 10, y + 10, x + 270, y + 120), fill=item["hex"], outline="#dce1e8", width=1)
        pen.text((x + 12, y + 128), f"{i + 1:02d}   {item['hex']}", fill="#19243a", font=font)
    cs.save_srgb(path, np.asarray(sheet))


def instructions(entries, change=""):
    values = ", ".join(f"{s['name']} {s['hex']}" for s in entries)
    lines = [
        CEL_PROMPT,
        COLOUR_PROMPT,
        "Use the last colour chips as fixed local paint anchors. Preserve the subject's identity, outfit, layer order and all markings. Keep the swatches, numbers and text out of the artwork.",
        values + ".",
        EXCLUDE,
        "Keep this same palette and lighting across edits. Change only the requested variable.",
    ]
    if change:
        lines.append("Single requested change — " + change)
    return "\n".join(lines)


def make(source, out, *, study=None, samples=None, guide=None, space="auto", require_profile=False):
    img = cs.load(source, space, require_profile)
    labels = region_map(source, img.rgba, study)
    entries = swatches(source, img.rgba, labels, samples)
    record = profiles(img.rgba, labels)
    out = Path(out)
    refs = []
    if guide:
        from .restyle import verify_brief

        guide = Path(guide)
        desc = verify_brief(guide)
        if desc["character_sha256"] != digest(source):
            raise ValueError("The palette belongs to another character")
    out.mkdir(parents=True, exist_ok=False)
    if guide:
        for name in desc["references"]:
            shutil.copyfile(guide / name, out / name)
            refs.append(name)
    else:
        # The palette card alone cannot convey the subject's costume or face.
        img.save(out / "subject.png")
        refs.append("subject.png")
    card(entries, out / "colour-key.png")
    refs.append("colour-key.png")
    text = instructions(entries)
    if guide:
        text = (
            desc["brief"].splitlines()[0]
            + "\nUse the style plates only for drawing and light placement. Keep all the garment and hair hues of the first character.\n"
            + text
        )
    (out / "prompt.txt").write_text(text + "\n", encoding="utf-8")
    data = {
        "version": 1,
        "source_sha256": digest(source),
        "size": list(img.rgba.shape[1::-1]),
        "input": img.metadata,
        "entries": entries,
        "regions": record,
        "percentiles": STOPS,
        "references": refs,
        "hashes": {k: digest(out / k) for k in [*refs, "prompt.txt"]},
        "use": "Keep these references unchanged across renders and local edits. Use only one variable per revision.",
    }
    write(out / "key.json", data)
    write(out / "manifest.json", {"key_sha256": digest(out / "key.json")})
    return {"source_sha256": data["source_sha256"], "references": refs, "swatches": entries}


def verify(folder):
    folder = Path(folder)
    p = folder / "key.json"
    if digest(p) != read(folder / "manifest.json")["key_sha256"]:
        raise ValueError("Colour baseline changed")
    data = read(p)
    if data["version"] != 1 or data["references"][-1] != "colour-key.png":
        raise ValueError("Unknown colour key")
    if set(data["hashes"]) != set(data["references"]) | {"prompt.txt"}:
        raise ValueError("Incomplete colour key")
    for name, code in data["hashes"].items():
        item = folder / name
        if Path(name).name != name or item.is_symlink() or digest(item) != code:
            raise ValueError("Changed reference or prompt")
    return data


def prompt(folder, output, change, patch=None):
    """Provide the same verified chips for a new full frame or a local edit."""
    key = Path(folder)
    record = verify(key)
    if not change.strip() or len(change.splitlines()) != 1:
        raise ValueError("Supply one change for this turn")
    files = [key / k for k in record["references"]]
    text = (key / "prompt.txt").read_text(encoding="utf-8").strip()
    if patch is not None:
        crop = Path(patch)
        req = read(crop / "request.json")
        for name, field in (("input.png", "input_sha256"), ("mask.png", "local_mask_sha256")):
            if digest(crop / name) != req[field]:
                raise ValueError("Local edit inputs changed")
        files = [crop / "input.png", crop / "mask.png", key / "colour-key.png"]
        text = (
            "The first picture is the edit crop. The second picture identifies the editable region in white. Keep all surrounding pixels, identity and lighting fixed. "
            + instructions(record["entries"])
        )
    text += "\nSingle requested change — " + change.strip() + "\n"
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    for p in files:
        shutil.copyfile(p, out / p.name)
    (out / "prompt.txt").write_text(text, encoding="utf-8")
    info = {
        "key_sha256": digest(key / "key.json"),
        "references": [p.name for p in files],
        "change": change,
        "colour_key_sha256": digest(out / "colour-key.png"),
        "prompt_sha256": digest(out / "prompt.txt"),
        "hashes": {p.name: digest(out / p.name) for p in files},
    }
    write(out / "request.json", info)
    return info
