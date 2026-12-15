"""One supervised red-hair streak cycle. Never find or edit further targets."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from studio_grid import expand

from . import colourspace, recheck, repair, visible_parts
from .observe import digest, read, write
from .pieces import bbox, poly


def _red(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    return (r > 135) & (r - g > 38) & (r - b > 16)


def _fit(tile, mask, tracks, eligible, reach, *, continuation=None):
    """Locally fit the visible pigment gradient on each side of the line.

    Every estimate reads the same unmodified tile. Require support spanning
    the target and discard high residuals. If the selected stroke split one
    surface, only a confirmed local continuation can supply a missing bank.
    """
    yy, xx = np.nonzero(mask)
    if len(xx) < 4 or cv2.connectedComponents(mask.astype("u1"), connectivity=4)[0] != 2:
        raise ValueError("Select a single connected light stroke")
    short, long = np.linalg.eigvalsh(np.cov([xx, yy]))
    if long < 4 * max(short, 0.25) or np.sqrt(short) > 0.45 * reach:
        raise ValueError("The target is too broad or lacks a stroke direction")
    raw = tile[:, :, :3]
    if (raw[mask].min(1) < 175).any() or (np.ptp(raw[mask], axis=1) > 50).any():
        raise ValueError("The selection includes non-white pigment")
    if not np.all((tile[:, :, 3][mask] == 255) & (tracks[mask] > 0) & eligible[mask]):
        raise ValueError("White stroke crosses an unverified track")
    supports = eligible & ~mask & (tile[:, :, 3] == 255) & _red(raw)
    # A crop cutting through a white lock must not look like an isolated streak.
    border = (cv2.dilate(mask.astype("u1"), np.ones((3, 3), "u1")) > 0) & ~mask
    if not border.any() or supports[border].mean() < 0.80:
        raise ValueError("The stroke lacks isolated red surroundings")
    linear = colourspace.decode(raw)
    result = tile.copy()
    support_min = tile.size
    recovered = 0
    for y, x in zip(yy, xx, strict=True):
        top, left = max(0, y - reach), max(0, x - reach)
        win = np.s_[top : y + reach + 1, left : x + reach + 1]
        dy, dx = np.indices(supports[win].shape)
        dx += left - x
        dy += top - y
        distance = dx * dx + dy * dy
        options = [tracks[win] == tracks[y, x]]
        if continuation is not None:
            options.append(continuation[win])
        for retry, same in enumerate(options):
            candidate = supports[win] & same & (distance <= reach**2)
            # Do not sample through ink, a transparent gap or a coloured trim.
            _, cc = cv2.connectedComponents(np.uint8(candidate | (same & mask[win])), connectivity=4)
            candidate &= cc == cc[y - top, x - left]
            n = int(candidate.sum())
            if n < 5:
                continue
            offsets = np.column_stack([dx[candidate], dy[candidate]]).astype(np.float32)
            if cv2.pointPolygonTest(cv2.convexHull(offsets), (0.0, 0.0), False) < 0:
                continue
            if retry:
                # Geometry cannot by itself justify merging different dyes.
                pigment = colourspace.lab(linear[win][candidate])
                spread = np.linalg.norm(pigment - np.median(pigment, axis=0), axis=1)
                if np.percentile(spread, 90) > 6:
                    continue
                recovered += 1
            break
        else:
            raise ValueError("Insufficient donors surrounding the stroke on this lock")
        support_min = min(support_min, n)
        design = np.column_stack([np.ones(n), offsets])
        weights = np.exp(-distance[candidate] / (0.4 * reach**2))
        colours = linear[win][candidate]
        for _ in range(3):
            coef, _, rank, _ = np.linalg.lstsq(
                weights[:, None] * design, weights[:, None] * colours, rcond=None
            )
            if rank < 3:
                raise ValueError("Degenerate pigment support")
            residual = np.linalg.norm(design @ coef - colours, axis=1)
            weights *= np.minimum(1, 0.015 / np.maximum(residual, 1e-6))
        if np.median(residual) > 0.06:
            raise ValueError("Incompatible colours at the two banks")
        result[y, x, :3] = np.rint(colourspace.encode(coef[0].clip(0, 1)) * 255)
    if not _red(result[mask, :3]).all():
        raise ValueError("Unexpected fitted pigment")
    return result, {
        "min_donors": support_min,
        "continuation_pixels": recovered,
        "tracks": np.unique(tracks[mask]).tolist(),
        "radius": reach,
        "method": "robust linear RGB fit on a visible hair surface",
    }


def cycle(source, atlas, selection, output, models, *, protect=None):
    """Stage one candidate atomically, leaving the original and its atlas in place."""
    source, atlas, selection, output = map(Path, (source, atlas, selection, output))
    if output.exists():
        raise FileExistsError("Use a new output directory")
    request = read(selection / "request.json")
    spec = read(selection / "vision.json")
    if (
        not request.get("inspection_sha256")
        or len(spec["regions"]) != 1
        or "colour_seed" not in spec["regions"][0]
    ):
        raise ValueError("Review one sampled region using mask --inspection first")
    if request["source_sha256"] != digest(source) or request["inspection_sha256"] != digest(
        atlas / "inspection.json"
    ):
        raise ValueError("Stale target or reading")
    l, t, r, b = request["crop"]
    shape = tuple(request["size"][::-1])
    if (
        spec["source_sha256"] != request["source_sha256"]
        or spec["size"] != request["size"]
        or digest(selection / "vision.json") != request["vision_sha256"]
        or digest(selection / "allowed.png") != request["mask_sha256"]
    ):
        raise ValueError("Target changed after selection")
    mask = recheck._mask(selection / "allowed.png", shape)
    if bbox(mask) != request["box"] or not (0 < mask.sum() <= max(128, max(shape))):
        raise ValueError("Unexpected stroke footprint")
    x, y, u, v = expand(request["box"], request["size"], 0.25)
    if not (0 <= l <= x < u <= r <= shape[1] and 0 <= t <= y < v <= b <= shape[0]):
        raise ValueError("Invalid stroke crop")
    support, stamp = recheck.protection(protect, source, atlas, shape)
    if stamp != request["protection_sha256"] or (support is not None and (mask & support).any()):
        raise ValueError("Missing, changed or overlapping protected area")
    scope, _ = recheck.scope(atlas, source, spec)
    target = spec["regions"][0]
    approved = np.zeros(shape, bool)
    for vertices in target["polygons"]:
        approved |= poly(shape, vertices)
    for vertices in spec.get("exclude", []):
        approved &= ~poly(shape, vertices)
    scope_crop = np.zeros(shape, bool)
    scope_crop[t:b, l:r] = True
    if support is not None:
        scope_crop &= ~support
    connected = scope(scope_crop, target, include_context=True)
    if not np.array_equal(scope(mask & approved & connected, target), mask):
        raise ValueError("Selection outside confirmed hair tracks")
    sl = np.s_[t:b, l:r]

    def plane(name):
        with Image.open(atlas / (name + ".png")) as im:
            return np.array(im.crop((l, t, r, b)))

    tracks = plane("lock_id")
    eligible = (plane("material") == visible_parts.HAIR) & (plane("review") == 0)
    if target.get("confirm_light_mark") is True:
        # Only the actual, independently verified target becomes writable.
        # Untouched ambiguous marks are never donors.
        eligible |= mask[sl]
    if support is not None:
        eligible &= ~support[sl]
    original = colourspace.load(source).rgba
    if original.dtype != np.uint8 or not np.array_equal(
        repair._colour_component(original, mask, target["colour_seed"]), mask
    ):
        raise ValueError("Expected a connected 8-bit stroke matching the original seed")
    tile = original[sl]
    candidate, evidence = _fit(
        tile, mask[sl], tracks, eligible, min(14, max(5, round(max(shape) / 550))), continuation=connected[sl]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".stroke-") as temp:
        trial = Path(temp) / "cycle"
        trial.mkdir()
        colourspace.save_srgb(trial / "patch.png", candidate)
        write(trial / "fit.json", evidence)
        repair.apply(source, selection, trial / "patch.png", trial / "repair", native_patch=True)
        summary = recheck.recheck(
            source, atlas, selection, trial / "repair", trial / "review", models, protect=protect
        )
        if output.exists():
            raise FileExistsError("Output appeared during review")
        trial.rename(output)
    return summary
