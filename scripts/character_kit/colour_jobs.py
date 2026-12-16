"""Non-destructive CLI jobs for identifying and repairing individual colour defects."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import svg_repair
from PIL import Image, ImageDraw

from . import colour_defects, colour_patch, colourspace, observe
from .pigment_scan import bounds

COLOURS = {"spot": "#c34579", "bleed": "#00988b", "shadow": "#704fc9"}


@contextmanager
def _fresh(directory):
    target = Path(directory)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as d:
        p = Path(d) / "job"
        p.mkdir()
        yield p
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        p.rename(target)


def _load(path):
    digest = observe.digest(path)
    image = colourspace.load(path)
    if image.rgba.dtype != np.uint8:
        raise ValueError("Colour inspection needs an 8-bit copy. Keep the original high-bit file.")
    if digest != observe.digest(path):
        raise ValueError("Source changed during reading")
    return image, digest


def _mask(path, shape, *, locked=False):
    with Image.open(path) as im:
        if (
            im.format != "PNG"
            or im.mode not in ("1", "L")
            or im.size[::-1] != shape
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError("Expected a single native-size grayscale PNG mask")
        v = np.asarray(im.convert("L"))
    if not locked and not np.all((v == 0) | (v == 255)):
        raise ValueError("Use a binary 0/255 permission mask")
    return v > 0


def _record(row, digest):
    """Bind the selection to its source and both exact, native-grid masks."""
    data = {k: v for k, v in row.items() if k not in ("mask", "core")}
    h = hashlib.sha256(digest.encode())
    for field in ("kind", "box", "source", "donor_xy", "receiver_xy", "review_only"):
        h.update(json.dumps(data[field], separators=(",", ":")).encode())
    for name in ("mask", "core"):
        h.update(np.ascontiguousarray(row[name], dtype="u1").tobytes())
        data[name + "_pixels"] = int(np.sum(row[name]))
    data["id"] = h.hexdigest()[:20]
    return data


def _binary(path, mask):
    Image.fromarray(mask.astype("u1") * 255).save(path, compress_level=4)


def _native(shape, row, name):
    return colour_defects.plane(shape, {"box": row["box"], "mask": row[name]})


def _unique(rgba, digest):
    seen = set()
    for row in colour_defects.find(rgba):
        data = _record(row, digest)
        if data["id"] in seen:
            raise ValueError("Ambiguous colour candidate id")
        seen.add(data["id"])
        yield row, data


def scan(source, output):
    image, digest = _load(source)
    rgba = image.rgba
    h, w = rgba.shape[:2]
    report = {
        "schema": 1,
        "source_sha256": digest,
        "size": [w, h],
        "encoding": image.metadata,
        "coordinates": "native xy, right & bottom exclusive",
        "candidates": [],
    }
    with _fresh(output) as root:
        canvas = Image.new("RGB", (w, h), "#e1e5ec")
        stage = Image.fromarray(rgba)
        canvas.paste(stage, mask=stage.getchannel("A"))
        draw = ImageDraw.Draw(canvas)
        for j, (row, data) in enumerate(_unique(rgba, digest), 1):
            key = data["id"]
            detail = root / key
            detail.mkdir()
            data["number"] = j
            for name in ("mask", "core"):
                _binary(detail / (name + ".png"), _native((h, w), row, name))
            x, y, r, b = row["box"]
            context = bounds((h, w), row["box"], max(24, int(np.ceil(max(r - x, b - y) * 0.25))))
            data["crop"] = list(context)
            colourspace.save_srgb(
                detail / "before.png",
                rgba[context[1] : context[3], context[0] : context[2]],
            )
            report["candidates"].append(data)
            col = COLOURS[row["kind"]]
            draw.rectangle((x, y, r - 1, b - 1), outline=col, width=max(1, max(w, h) // 750))
            pending = row.get("offline_state") != "ready" if "offline_state" in row else row["review_only"]
            data["review_only"] = pending
            tag = f"{j} {row['kind']}" + (" ?" if pending else "")
            p = (min(x, max(0, w - 69)), y - 16 if y >= 16 else min(b, h - 15))
            draw.rectangle(draw.textbbox(p, tag), fill=col)
            draw.text(p, tag, fill="white")
        observe.write(root / "scan.json", report)
        canvas.save(root / "map.png")
    return {
        "source_sha256": digest,
        "output": str(output),
        "candidates": [
            {k: s[k] for k in ("id", "number", "box", "kind", "source", "review_only")}
            for s in report["candidates"]
        ],
    }


def fix(
    source,
    output,
    *,
    candidate=None,
    mask=None,
    kind=None,
    donor=None,
    receiver=None,
    edit_lock=None,
    review_dir=None,
    compare=False,
    proposal=None,
):
    """An explicit id selects a fresh matching prediction. Never trust a mutable report."""
    if sum(x is not None for x in (candidate, mask, proposal)) != 1:
        raise ValueError("Select one candidate, localized proposal or permission mask")
    image, digest = _load(source)
    if review_dir is not None and candidate is None:
        raise ValueError("A judgement binds one candidate, not a replacement mask")
    rgba = image.rgba
    shape = rgba.shape[:2]
    lock = None if edit_lock is None else _mask(edit_lock, shape, locked=True)
    linked = False
    core = None
    ruling = None
    localized = None
    if proposal is not None:
        from . import colour_localize

        if any(x is not None for x in (kind, donor, receiver)):
            raise ValueError("The proposal already specifies the sampling points and class")
        selection, localized = colour_localize.checked(rgba, digest, proposal)
        kind = localized["kind"]
    elif candidate is not None:
        if any(x is not None for x in (kind, donor, receiver)):
            raise ValueError("A candidate already specifies the kind and sampling direction")
        if review_dir is not None:
            from . import colour_ruling

            row, ruling = colour_ruling.selected(rgba, digest, review_dir, candidate)
        else:
            matches = [r for r, meta in _unique(rgba, digest) if meta["id"] == candidate]
            if len(matches) != 1:
                raise ValueError("Candidate does not match this original and detector")
            row = matches[0]
            if row["kind"] == "bleed" and row.get("offline_state", "ready") != "ready":
                raise ValueError("This spill needs review or an explicit approved mask")
        selection = _native(shape, row, "mask")
        core = _native(shape, row, "core")
        kind = ruling["kind"] if ruling else row["kind"]
        donor, receiver = row["donor_xy"], row["receiver_xy"]
        linked = True
    else:
        if kind not in COLOURS:
            raise ValueError("Specify the kind when supplying a mask")
        selection = _mask(mask, shape)
    renderer = colour_patch.restore
    if ruling or compare or localized or (linked and kind == "bleed"):
        from . import colour_trials

        renderer = colour_trials.restore
    if linked and row["source"] == "reciprocal_seam":
        from . import host_trial

        result, info, svg = host_trial.repair(rgba, core, receiver, donor, locked=lock)
    elif localized is not None and kind == "bleed":
        from . import host_trial

        donor, receiver = localized["donor"], localized["receiver"]
        result, info, svg = host_trial.repair(rgba, selection, receiver, donor, locked=lock)
    else:
        result, info, svg = renderer(
            rgba,
            selection,
            kind,
            donor_xy=donor,
            receiver_xy=receiver,
            protected=lock,
            core=core,
            linked=linked,
        )
    if localized is not None:
        info["localization"] = localized
    if ruling:
        info["judgement"] = ruling
    changed = np.any(result != rgba, axis=2)
    if (
        np.any(changed & ~selection)
        or (lock is not None and np.any(changed & lock))
        or not np.array_equal(result[..., 3], rgba[..., 3])
    ):
        raise ValueError("The rendered result exceeded its approved area")
    x, y, r, b = info["box"]
    sl = np.s_[y:b, x:r]
    info.update(
        source_sha256=digest,
        candidate=candidate,
        donor_xy=donor,
        receiver_xy=receiver,
        encoding=image.metadata,
        outside_pixels=int((changed & ~selection).sum()),
        locked_pixels=int((changed & lock).sum()) if lock is not None else 0,
        alpha_changes=int(np.count_nonzero(result[..., 3] != rgba[..., 3])),
    )
    with _fresh(output) as root:
        image.save(root / "result.png", result)
        info["result_sha256"] = observe.digest(root / "result.png")
        _binary(root / "permission.png", selection)
        _binary(root / "changed.png", changed)
        _binary(root / "matte.png", changed[sl])
        if lock is not None:
            _binary(root / "lock.png", lock)
            info["lock_sha256"] = observe.digest(root / "lock.png")
            info["locked_selection_pixels"] = int(np.count_nonzero(selection & lock))
        for name, a in [("before", rgba), ("after", result)]:
            colourspace.save_srgb(root / (name + ".png"), a[sl])
        if svg is not None:
            (root / "paint.svg").write_text(svg, encoding="utf-8")
            drawing = svg.split(">", 1)[1].rsplit("</svg>", 1)[0]
            overlay = svg_repair.document(shape, f'<g transform="translate({x} {y})">{drawing}</g>')
            (root / "overlay.svg").write_text(overlay, encoding="utf-8")
            info["svg"] = {
                "paint.svg": {"origin": [x, y], "size": [r - x, b - y]},
                "overlay.svg": {"origin": [0, 0], "size": [shape[1], shape[0]]},
            }
        observe.write(root / "repair.json", info)
    return info
