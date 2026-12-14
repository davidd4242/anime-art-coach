"""Local colour and flat-paint postprocessing. Shared palettes are fitted once per batch."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import calibration, cel, colour_key, retouch
from . import colourspace as cs
from .observe import digest, hex_value, read, write
from .paint_reading import ROLE


def _resolve_study(source, folder, root, models):
    if folder is not None:
        folder = Path(folder)
        if (folder / "reading.json").is_file():
            return folder
        if (folder / "appearance/reading.json").is_file():
            return folder / "appearance"
        for p in (folder / source.stem, folder / source.stem / "appearance"):
            if (p / "reading.json").is_file():
                return p
        raise ValueError(f"No measurement plate for {source.name}")
    if models is not None:
        from .paint_reading import analyze

        dest = root / "study"
        analyze(source, dest, models)
        return dest
    return None


def _features(study, shape):
    if not study:
        return np.zeros(shape, bool)
    meta = read(study / "reading.json")
    if digest(study / "roles.png") != meta["files"]["roles.png"]:
        raise ValueError("Changed material role map")
    with Image.open(study / "roles.png") as f:
        ids = cv2.resize(np.array(f), shape[::-1], interpolation=cv2.INTER_NEAREST_EXACT)
    return np.isin(ids, [ROLE["line"], ROLE["facial_detail"], ROLE["chroma_accent"]])


def _references(key, reference, ref_study, root, models, require_profile):
    if key and reference:
        raise ValueError("Use a frozen character key or a colour reference")
    if key:
        data = colour_key.verify(key)
        return data["regions"], [k["hex"] for k in data["entries"]], digest(Path(key) / "key.json")
    if reference:
        ref = cs.load(reference, require_profile=require_profile)
        p = root / "reference"
        study = _resolve_study(Path(reference), ref_study, p, models)
        ref_ids = colour_key.region_map(reference, ref.rgba, study)
        return colour_key.profiles(ref.rgba, ref_ids), [], digest(reference)
    return None, [], None


def _fine_guard(src, folder, shape):
    if folder is None:
        return np.zeros(shape, bool)
    folder = Path(folder)
    if not (folder / "report.json").is_file():
        folder = folder / src.stem
    mask = retouch.guard_for(src, folder)
    if mask.shape != shape:
        raise ValueError("Mismatched detail guard")
    return mask


def _visible_details(source, folder, names, shape):
    """Restore only verified object pixels, never hypothesized occluded areas."""
    if not folder:
        return np.zeros(shape, bool), []
    folder = Path(folder)
    if not (folder / "report.json").is_file():
        folder = folder / source.stem
    report = read(folder / "report.json")
    if (
        report["source_sha256"] != digest(source)
        or digest(folder / "owner.png") != report["owner_sha256"]
        or digest(folder / "observations.json") != report["observations_sha256"]
    ):
        raise ValueError("Stale layer evidence for colour details")
    from .occlusion import order

    scene = read(folder / "observations.json")
    stack = order(scene["regions"], scene["relations"])
    requested = set(names)
    if not requested:
        requested = {
            n["id"]
            for n in scene["regions"]
            if n.get("feature_class") in ("eye", "sheer", "jewel", "diamond", "pattern", "satellite")
        }
    if not requested or requested - set(stack):
        raise ValueError("Specify visible detail layer names from the input scene")
    with Image.open(folder / "owner.png") as plane:
        owners = np.asarray(plane)
    if owners.shape != shape:
        raise ValueError("Unexpected layer dimensions")
    selected = [i for i, n in enumerate(stack, 1) if n in requested]
    if not set(selected).issubset(np.unique(owners)):
        raise ValueError("A requested layer is fully occluded")
    return np.isin(owners, selected), sorted(requested)


def _flatness(data):
    visible = data[:, :, 3] > np.iinfo(data.dtype).max * 0.8
    k = np.ones((3, 3), np.uint8)
    area = cv2.erode(np.uint8(visible), k) > 0
    same = area.copy()
    for j in range(3):
        ch = data[:, :, j]
        same &= cv2.dilate(ch, k) == cv2.erode(ch, k)
    return round(float(same.sum() / max(1, area.sum())), 6)


def _family_reference(target, labels):
    if not target:
        return None
    # Standalone PNG references also work with no installed part parser.
    # Preserve the source hue when global statistics are the only evidence.
    result = dict(target)
    result.setdefault("other", target["global"])
    if not set(target) - {"global", "other"}:
        from .surfaces import NAMES

        for k in np.unique(labels):
            if k:
                result[NAMES[k]] = target["global"]
    return result


def _prepare(
    src,
    out,
    target,
    *,
    space,
    require_profile,
    study,
    guard,
    layers,
    keep_layers,
    models,
    mode,
    lock_hue,
    strength,
    boost,
    method,
    radius,
    sigma,
    render,
):
    picture = cs.load(src, space, require_profile)
    raw = picture.rgba
    plate = _resolve_study(src, study, out, models)
    labels = colour_key.region_map(src, raw, plate)
    protect = _fine_guard(src, guard, labels.shape)
    feature = _features(plate, labels.shape)
    locks = feature | protect
    visible, names = _visible_details(src, layers, keep_layers, labels.shape)
    # Sample the fixed character anew for every item; a previous result
    # must never serve as the next item's reference.
    ref = _family_reference(target, labels)
    options = {"strength": strength, "boost": boost, "protected": protect}
    if mode == "auto":
        calibrated, report = calibration.automatic(raw, labels, ref, lock_hue=lock_hue, **options)
    else:
        calibrated, report = calibration.apply(raw, labels, ref, mode=mode, **options)
    picture.save(out / "calibrated.png", calibrated)
    summary = {
        "input_sha256": digest(src),
        "name": src.name,
        "colour": picture.metadata,
        "calibrated_sha256": digest(out / "calibrated.png"),
        "size": list(raw.shape[1::-1]),
        "reference_scope": "surface" if plate else "global",
        "calibration": report,
        "preserved_details": int(protect.sum()),
        "edge_and_feature_pixels": int(locks.sum()),
        "visible_detail_layers": names,
        "visible_detail_pixels": int(visible.sum()),
        "flat_fraction_original": _flatness(raw),
    }
    if render:
        filtered = cel.smooth(calibrated, labels, locks, method, radius, sigma)
        if not np.array_equal(filtered[locks], calibrated[locks]):
            raise RuntimeError("Filter altered a protected feature")
        picture.save(out / "smoothed.png", filtered)
        summary.update(
            bilateral_or_guided={
                "filter": method,
                "radius": radius,
                "sigma_lab": sigma,
                "excluded_changes": 0,
            },
            flat_fraction_smoothed=_flatness(filtered),
            smoothed_sha256=digest(out / "smoothed.png"),
        )
        Image.fromarray(locks).save(out / "protected.png")
        summary["protected_sha256"] = digest(out / "protected.png")
        if names:
            Image.fromarray(visible).save(out / "visible-details.png")
            summary["visible_details_sha256"] = digest(out / "visible-details.png")
        # Numeric region maps contain no colour content and are never a
        # generator input. Keep them to replay a batch without re-segmentation.
        Image.fromarray(labels).save(out / "regions.png")
        summary["regions_sha256"] = digest(out / "regions.png")
        return summary, cel.representative(filtered)
    return summary, None


def _colours(samples, ks, core, reference_hash, reuse):
    if reuse:
        entry = read(reuse)
        if entry["reference_sha256"] != reference_hash:
            raise ValueError("Palette belongs to another colour reference")
        tables = {}
        for k in ks:
            values = entry["palettes"][str(k)]
            if not 1 <= len(values) <= k:
                raise ValueError("Invalid fixed palette count")
            array = np.array([list(bytes.fromhex(v.removeprefix("#"))) for v in values], np.uint8)
            if array.shape != (len(values), 3):
                raise ValueError("Invalid fixed palette entry")
            tables[k] = array
        return tables
    return {k: cel.fit(samples, k, core) for k in ks}


def run(
    source,
    output,
    *,
    key=None,
    reference=None,
    study=None,
    ref_study=None,
    models=None,
    guard=None,
    layers=None,
    keep_layers=(),
    space="auto",
    require_profile=False,
    mode="auto",
    lock_hue=False,
    strength=0.8,
    boost=0.16,
    colors=(),
    cel_mode="connected",
    method="bilateral",
    radius=3,
    sigma=5.5,
    nearest=1.0,
    reuse=None,
    details=True,
):
    src = Path(source)
    out = Path(output)
    batch = src.is_dir()
    files = (
        sorted(
            x for x in src.iterdir() if x.is_file() and x.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
        if batch
        else [src]
    )
    if not files:
        raise ValueError("No inputs")
    if not 0 <= strength <= 1 or not 0 <= boost <= 1 or not 0.9 <= nearest <= 1:
        raise ValueError("Invalid calibration options")
    ks = sorted(set(colors))
    if cel_mode not in ("adaptive", "connected", "pixel"):
        raise ValueError("Expected adaptive, connected or pixel cel mode")
    if cel_mode != "connected" and not ks:
        raise ValueError("Choose palette sizes for cel processing")
    if cel_mode == "pixel" and nearest != 1.0:
        raise ValueError("Pixel comparison requires the original label grid")
    if any(type(k) is not int or not 2 <= k <= 256 for k in ks):
        raise ValueError("Use a palette size from 2 to 256")
    if reuse and not ks:
        raise ValueError("Supply palette sizes to reuse")
    if reuse and not Path(reuse).is_file():
        raise ValueError("Expected a previous palettes.json")
    if mode not in ("auto", "reinhard", "histogram", "median", "none"):
        raise ValueError("Unknown colour matching mode")
    if ref_study and not reference:
        raise ValueError("A reference study needs a colour reference")
    if keep_layers and not layers:
        raise ValueError("Supply --layers with --keep-layer")
    if layers and (not details or not ks):
        raise ValueError("Layer retention requires a detail palette output")
    out.mkdir(exist_ok=False, parents=True)
    target, core, refhash = _references(key, reference, ref_study, out, models, require_profile)
    jobs = []
    sample_list = []
    for idx, f in enumerate(files, 1):
        folder = out / f"{idx:03d}-{f.stem}" if batch else out
        if batch:
            folder.mkdir()
        summary, pts = _prepare(
            f,
            folder,
            target,
            space=space,
            require_profile=require_profile,
            study=study,
            guard=guard,
            layers=layers,
            keep_layers=keep_layers,
            models=models,
            mode=mode,
            lock_hue=lock_hue,
            strength=strength,
            boost=boost,
            method=method,
            radius=radius,
            sigma=sigma,
            render=bool(ks),
        )
        summary["reference_sha256"] = refhash
        jobs.append((folder, summary))
        if pts is not None:
            stride = max(1, int(np.ceil(len(pts) * len(files) / 450000)))
            sample_list.append((summary["input_sha256"], pts[::stride]))
    if ks:
        points = np.concatenate([p for _, p in sorted(sample_list, key=lambda r: r[0])])
        tables = _colours(points, ks, core, refhash, reuse)
        write(
            out / "palettes.json",
            {
                "reference_sha256": refhash,
                "space": "sRGB",
                "algorithm": "CIELAB bounded Lloyd K-means",
                "palette_source": digest(reuse) if reuse else "joint_batch",
                "palettes": {str(k): [hex_value(v) for v in t] for k, t in tables.items()},
            },
        )
    results = []
    for folder, summary in jobs:
        if ks:
            filtered = cs.load(folder / "smoothed.png", require_profile=True)
            with Image.open(folder / "regions.png") as f, Image.open(folder / "protected.png") as m:
                mat = np.array(f)
                lock = np.asarray(m.convert("L")) > 0
            visible = np.zeros_like(lock)
            if layers:
                with Image.open(folder / "visible-details.png") as masks:
                    visible = np.asarray(masks.convert("L")) > 0
            if details:
                calibrated = cs.load(folder / "calibrated.png", require_profile=True)
            summary["cel_mode"] = cel_mode
            summary["palettes"] = {}
            for k in ks:
                data, _index, stats = cel.quantize(
                    filtered.rgba,
                    tables[k],
                    lock,
                    resample=nearest,
                    ids=mat,
                    regularize=cel_mode != "pixel",
                    adaptive=cel_mode == "adaptive",
                )
                filename = f"cel-{k}.png"
                filtered.save(folder / filename, data)
                stats.update(file=filename, sha256=digest(folder / filename), flat_fraction=_flatness(data))
                summary["palettes"][str(k)] = stats
                if details:
                    # The strict asset stays limited to K. The optional
                    # companion keeps antialias ramps and tiny eye details.
                    data = cel.restore_edges(data, filtered.rgba, lock, mat)
                    if layers:
                        data[visible] = calibrated.rgba[visible]
                    if cel_mode == "adaptive":
                        data, stats["transitions"] = cel.reconcile_detail(
                            data, filtered.rgba, calibrated.rgba, lock, visible
                        )
                    keep = lock | visible
                    if not np.array_equal(data[keep], calibrated.rgba[keep]):
                        raise RuntimeError("Changed protected features or restored layers")
                    name = f"cel-{k}-detail.png"
                    filtered.save(folder / name, data)
                    stats.update(
                        detail_file=name,
                        detail_sha256=digest(folder / name),
                        detail_flat_fraction=_flatness(data),
                        detail_scope="Restored native antialiasing, facial plane and critical features. These can use additional colours.",
                    )
        write(folder / "report.json", summary)
        results.append(
            {
                "source": summary["name"],
                "folder": str(folder.relative_to(out)),
                "source_sha256": summary["input_sha256"],
                "max_delta_L": summary["calibration"]["max_abs_delta_L"],
                "alpha_changes": summary["calibration"]["alpha_changes"],
                "palette_sizes": {k: r["used"] for k, r in summary.get("palettes", {}).items()},
            }
        )
    entry = {"reference_sha256": refhash, "items": results}
    if batch:
        write(out / "batch.json", entry)
    return entry


def polish(folder, output, count=64):
    """Optional ink and silhouette pass on a *separate* detail asset."""
    from .antialias import antialias
    from .ink import clean

    folder, output = Path(folder), Path(output)
    report = read(folder / "report.json")
    record = report.get("palettes", {}).get(str(count), {})
    raw = folder / f"cel-{count}-detail.png"
    if not isinstance(count, int) or not 2 <= count <= 256 or record.get("detail_file") != raw.name:
        raise ValueError("Select a detail variant present in the supplied calibration")
    if digest(raw) != record["detail_sha256"]:
        raise ValueError("Detail image changed")
    raster = cs.load(raw, require_profile=True)
    a = raster.rgba
    if (
        not raster.has_alpha
        or a.dtype != np.uint8
        or not (a[:, :, 3] < 128).any()
        or not (a[:, :, 3] >= 128).any()
    ):
        raise ValueError("Contour work requires an isolated 8-bit RGBA subject")
    guard = np.zeros(a.shape[:2], bool)
    for name, field in (("protected", "protected_sha256"), ("visible-details", "visible_details_sha256")):
        if name == "visible-details" and not report.get("visible_detail_pixels"):
            continue
        path = folder / (name + ".png")
        if digest(path) != report.get(field):
            raise ValueError("Detail mask changed")
        with Image.open(path) as f:
            if f.size != a.shape[1::-1]:
                raise ValueError("Unmatched detail mask size")
            guard |= np.asarray(f.convert("L")) > 0
    output.mkdir(parents=True, exist_ok=False)
    locked = output / "guard"
    locked.mkdir()
    Image.fromarray(guard).save(locked / "protect.png")
    write(
        locked / "report.json",
        {
            "source_sha256": digest(raw),
            "guard_sha256": digest(locked / "protect.png"),
            "source_report_sha256": digest(folder / "report.json"),
        },
    )
    pen = clean(raw, output / "pen", locked)
    edge = antialias(output / "pen/result.png", output / "outline", guard=output / "pen")
    b = cs.load(output / "outline/result.png").rgba
    if not np.array_equal(a[guard], b[guard]) or not np.array_equal(a[:, :, 3] >= 128, b[:, :, 3] >= 128):
        raise RuntimeError("Polish altered protected pixels or the silhouette")
    cs.save_srgb(output / "result.png", b)
    summary = {
        "source_sha256": digest(raw),
        "result_sha256": digest(output / "result.png"),
        "ink": pen,
        "outline": edge,
        "preserved": int(guard.sum()),
        "protected_changes": 0,
        "coverage_changes": 0,
        "pixels_with_alpha_change": int((a[:, :, 3] != b[:, :, 3]).sum()),
    }
    write(output / "report.json", summary)
    return summary
