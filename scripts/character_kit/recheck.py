"""Check a single completed, explicitly scoped colour edit and refresh its inventory."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from studio_grid import expand

from . import colourspace, inspection, paint_native
from .observe import digest, read, save, write


def _mask(path, shape):
    with Image.open(path) as f:
        if f.mode not in ("1", "L") or f.size != shape[::-1]:
            raise ValueError("Expected a source-sized black and white mask")
        values = np.asarray(f.convert("L"))
    if not np.all((values == 0) | (values == 255)):
        raise ValueError("Ambiguous non-binary mask")
    return values > 0


def protection(protect, source, atlas, shape):
    """Carry accepted footprints through arbitrarily many separate local edits."""
    if protect is None:
        return None, None
    path = Path(protect)
    if path.is_dir():
        state = read(path / "review.json")
        if (
            not atlas
            or state["after_sha256"] != digest(source)
            or state["next_inventory_sha256"] != digest(Path(atlas) / "inspection.json")
        ):
            raise ValueError("Previous review is for another image or inspection")
        for name in ("protected.png", "changes.png", "before.png", "after.png"):
            if digest(path / name) != state["files"][name]:
                raise ValueError("Changed review evidence: " + name)
        path = path / "protected.png"
    stamp = digest(path)
    mask = _mask(path, shape)
    if digest(path) != stamp:
        raise ValueError("Protection mask changed during reading")
    return mask, stamp


def _reachable_locks(lock, mark, point, contacts):
    """Admit only tracks locally continuous with the sampled hair surface."""
    x, y = point
    if (
        type(x) is not int
        or type(y) is not int
        or not (0 <= x < mark.shape[1] and 0 <= y < len(mark))
        or not mark[y, x]
        or lock[y, x] == 0
    ):
        raise ValueError("No reliable hair track at the colour seed")
    reachable = {int(lock[y, x])}
    shared = {}
    for record in contacts:
        a, c = map(int, record["tracks"])
        if lock[y, x] not in (a, c):
            continue
        l, t, r, b = record["box"]
        # A seam is indexed by the lesser coordinate of two adjacent
        # pixels. A straight seam may therefore have a one-pixel box.
        # Check actual neighbours, not just the two IDs somewhere in it.
        r += 1
        b += 1
        window = mark[t:b, l:r]
        if not window.any():
            continue
        part = lock[t:b, l:r]
        first = window & (part == a)
        second = window & (part == c)
        if not (
            np.any(first[:, :-1] & second[:, 1:])
            or np.any(second[:, :-1] & first[:, 1:])
            or np.any(first[:-1] & second[1:])
            or np.any(second[:-1] & first[1:])
        ):
            continue
        pair = tuple(sorted((a, c)))
        stable = record["order"] == "continuous" and not record["local_ink_guard"]
        shared[pair] = stable and shared.get(pair, True)
    # A contradictory direct crossing also forbids reaching the same track
    # via a third one. Restrict exceptions to immediately adjacent fragments.
    for (a, b), stable in shared.items():
        if stable and lock[y, x] in (a, b):
            reachable.update((a, b))
    return np.isin(lock, sorted(reachable))


def scope(atlas, source, spec):
    """Allow a review to narrow its own explicit polygons to stable visible parts."""
    folder = Path(atlas)
    receipt = inspection.verify(source, folder)
    stamp = digest(folder / "inspection.json")
    if receipt["size"] != spec["size"] or spec.get("inspection_sha256") != stamp:
        raise ValueError("Bind the review to this inspection before selecting parts")
    if spec.get("silhouette"):
        raise ValueError("Surface constraints cannot authorize a silhouette edit")
    with (
        Image.open(folder / "part_id.png") as p,
        Image.open(folder / "lock_id.png") as h,
        Image.open(folder / "review.png") as q,
    ):
        owner, lock, flags = np.asarray(p), np.asarray(h), np.asarray(q)
    safe = flags == 0
    parts = {row["id"]: row["family"] for row in read(folder / "parts.json")}
    geo = read(folder / "structure.json")
    locks = {t["id"]: t["part_id"] for t in geo["tracks"] if t["pixels"]}

    def subset(mark, region, *, include_context=False):
        selected = region.get("part_ids")
        if (
            not isinstance(selected, list)
            or not selected
            or not all(type(i) is int and i in parts for i in selected)
        ):
            raise ValueError("Specify visible part_ids from this inspection")
        keep = mark & safe & np.isin(owner, selected)
        confirmed = None
        if region.get("confirm_light_mark") is True:
            # Explicit visual confirmation resolves only the light-mark
            # ambiguity at this spot. No other review flag can be overridden.
            if (
                len(spec["regions"]) != 1
                or len(selected) != 1
                or parts[selected[0]] != "hair"
                or "colour_seed" not in region
                or "paint_analysis" not in read(folder / "inspection.json")
            ):
                raise ValueError("Confirm exactly one sampled light mark on a hair part")
            x, y = region["colour_seed"]["xy"]
            with Image.open(folder / "paint_evidence.png") as pic:
                evidence = np.asarray(pic)
            active = np.uint8(
                mark
                & (flags == 64)
                & (owner == selected[0])
                & (lock > 0)
                & (evidence == paint_native.ISOLATED)
            )
            if (
                type(x) is not int
                or type(y) is not int
                or not (0 <= x < mark.shape[1] and 0 <= y < len(mark))
                or not active[y, x]
            ):
                raise ValueError("Seed is not an eligible confirmed light mark")
            cv2.floodFill(active, None, (x, y), 2, flags=4)
            confirmed = active == 2
            keep |= confirmed
        if "colour_seed" in region and len(selected) == 1 and parts[selected[0]] == "hair":
            keep &= _reachable_locks(lock, keep, region["colour_seed"]["xy"], geo["hair_contacts"])
        if "lock_ids" in region:
            ids = region["lock_ids"]
            if (
                not isinstance(ids, list)
                or not ids
                or not all(type(i) is int and locks.get(i) in selected for i in ids)
            ):
                raise ValueError("A requested lock does not belong to these parts")
            keep &= np.isin(lock, ids)
            if not set(ids).issubset(np.unique(lock[keep])):
                raise ValueError("A requested lock is not visible at this target")
        if not set(selected).issubset(np.unique(owner[keep])):
            raise ValueError("A requested part is not visible at this target")
        if confirmed is not None and not include_context:
            keep &= confirmed
        return keep

    return subset, stamp


def _validate_selection(before, atlas, selection, repair):
    """Support local mask/apply records and the optional white-line locator protocol."""
    old = read(atlas / "inspection.json")
    report = read(repair / "writeback.json")
    result = repair / "result.png"
    stamp = digest(before)
    if (
        stamp != old["source_sha256"]
        or stamp != report["source_sha256"]
        or digest(result) != report["result_sha256"]
    ):
        raise ValueError("Stale inspection or writeback")
    masks = [p for p in (selection / "request.json", selection / "localization.json") if p.is_file()]
    if len(masks) != 1:
        raise ValueError("Expected exactly one selection record")
    request = read(masks[0])
    mask = selection / "allowed.png"
    if (
        request["source_sha256"] != stamp
        or request["size"] != old["size"]
        or digest(mask) != request["mask_sha256"]
    ):
        raise ValueError("Stale or mismatched selection")
    if request.get("silhouette"):
        raise ValueError("Contour edits require a separate geometry review")
    if masks[0].name == "localization.json":
        if (
            request["status"] != "ready"
            or not request.get("selected")
            or request["selected"] != report["selected"]
            or report["localization_sha256"] != digest(masks[0])
            or report["mask_sha256"] != request["mask_sha256"]
        ):
            raise ValueError("Unconfirmed or mismatched target")
        context = request.get("stage1_context")
        if not context or any(
            digest(atlas / "context" / (k + ".png")) != context[k + "_sha256"]
            for k in ("classes", "uncertain")
        ):
            raise ValueError("Missing or unrelated hair evidence")
        crop = request["context"]
        if crop != report["context"]:
            raise ValueError("Context changed")
    else:
        if report["edit_sha256"] != request["mask_sha256"]:
            raise ValueError("Unexpected edit footprint")
        if report.get("request_sha256") != digest(masks[0]):
            raise ValueError("Unbound writeback or changed edit request")
        if request.get("inspection_sha256") not in (None, digest(atlas / "inspection.json")):
            raise ValueError("Selection made with another inventory")
        if request.get("vision_sha256") != digest(selection / "vision.json"):
            raise ValueError("Changed target description")
        crop = request["crop"]
    w, h = old["size"]
    allowed = _mask(mask, (h, w))
    yy, xx = np.where(allowed)
    if not len(xx):
        raise ValueError("No selected pixels")
    box = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    if masks[0].name == "localization.json":
        choices = [q for q in request["candidates"] if q["id"] == request["selected"]]
        if (
            len(choices) != 1
            or choices[0]["box"] != box
            or choices[0]["pixels"] != len(xx)
            or report["allowed_pixels"] != len(xx)
        ):
            raise ValueError("Selection differs from the confirmed candidate")
    elif request["box"] != box or request["pixels"] != len(xx):
        raise ValueError("Inconsistent mask footprint")
    a, b, c, d = expand(box, (w, h), 0.25)
    l, t, u, v = crop
    if not all(type(x) is int for x in crop) or not (0 <= l <= a < c <= u <= w and 0 <= t <= b < d <= v <= h):
        raise ValueError("The repair lacks the required context")
    return result, report, allowed, box, crop, request.get("protection_sha256")


def _compare(before, result, allowed, protect=None):
    a, b = [colourspace.load(p) for p in (before, result)]
    if a.rgba.shape != b.rgba.shape or allowed.shape != a.rgba.shape[:2] or a.rgba.dtype != b.rgba.dtype:
        raise ValueError("Image dimensions or bit depth changed")
    a, b = a.rgba, b.rgba
    if not np.array_equal(a[:, :, 3], b[:, :, 3]):
        raise ValueError("Changed alpha")
    changed = np.any(a != b, axis=2)
    if (changed & ~allowed).any():
        raise ValueError("Edits outside the selected area")
    if (changed & (a[:, :, 3] == 0)).any():
        raise ValueError("Invisible RGB changed")
    if protect is not None and (protect.shape != allowed.shape or (changed & protect).any()):
        raise ValueError("Edits inside a protected area")
    if not changed.any():
        raise ValueError("No changed pixels to review")
    delta = np.max(np.abs(a[changed, :3].astype(np.int32) - b[changed, :3]), axis=1)
    return changed, int((delta <= 1).sum())


def recheck(before, atlas, selection, repair, output, models, *, protect=None):
    before, atlas, selection, repair, output = map(Path, (before, atlas, selection, repair, output))
    if output.exists():
        raise FileExistsError("Use a new review directory")
    previous = inspection.verify(before, atlas)
    result, report, allowed, box, crop, bound = _validate_selection(before, atlas, selection, repair)
    guard, guard_hash = protection(protect, before, atlas, allowed.shape)
    if bound is not None and guard_hash != bound:
        raise ValueError("Use the protection record supplied at localization")
    changed, tiny = _compare(before, result, allowed, guard)
    if int(changed.sum()) != report["changed_pixels"]:
        raise ValueError("Incorrect writeback count")
    record = selection / (
        "localization.json" if (selection / "localization.json").exists() else "request.json"
    )
    inputs = [atlas / "inspection.json", record, repair / "writeback.json", selection / "allowed.png"]
    if (selection / "vision.json").is_file():
        inputs.append(selection / "vision.json")
    if protect:
        inputs.append(Path(protect) / "protected.png" if Path(protect).is_dir() else Path(protect))
    stamps = {p: digest(p) for p in inputs}
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".review-") as temp:
        parent = Path(temp) / "review"
        updated = parent / "inspection"
        # Re-run whole-image observations; an old atlas cannot be copied
        # onto a new image, even if the actual edit changed only one pixel.
        inspection.run(result, updated, models, mechanics=read(atlas / "inspection.json").get("mechanics"))
        now = inspection.verify(result, updated)
        if (
            read(atlas / "inspection.json")["model_sha256"]
            != read(updated / "inspection.json")["model_sha256"]
        ):
            raise ValueError("Cannot compare readings from different model weights")
        if (
            digest(before) != previous["source_sha256"]
            or now["source_sha256"] != report["result_sha256"]
            or digest(selection / "allowed.png") != report.get("mask_sha256", report.get("edit_sha256"))
        ):
            raise ValueError("Inputs changed during review")
        l, t, r, b = crop
        differences = {}
        for plane in ("material", "paint", "review"):
            with Image.open(atlas / (plane + ".png")) as old, Image.open(updated / (plane + ".png")) as new:
                diff = np.asarray(old) != np.asarray(new)
            local = int(diff[t:b, l:r].sum())
            differences[plane] = {"inside_context": local, "elsewhere": int(diff.sum()) - local}
        save(parent / "changes.png", changed)
        save(parent / "protected.png", allowed if guard is None else allowed | guard)
        for path, name in ((before, "before"), (result, "after")):
            pixels = colourspace.load(path).rgba
            colourspace.save_srgb(parent / (name + ".png"), pixels[t:b, l:r])
        summary = {
            "before_sha256": previous["source_sha256"],
            "after_sha256": now["source_sha256"],
            "previous_inventory_sha256": digest(atlas / "inspection.json"),
            "next_inventory_sha256": digest(updated / "inspection.json"),
            "selection_sha256": digest(selection / "allowed.png"),
            "box": box,
            "context": crop,
            "allowed_pixels": int(allowed.sum()),
            "changed_pixels": int(changed.sum()),
            "one_code_changes": tiny,
            "outside_changes": 0,
            "alpha_changes": 0,
            "protected_changes": 0 if protect is not None else None,
            "protection_sha256": guard_hash,
            "target_record_sha256": stamps[record],
            "writeback_sha256": stamps[repair / "writeback.json"],
            "files": {
                name: digest(parent / name)
                for name in ("protected.png", "changes.png", "before.png", "after.png")
            },
            "classification_differences": differences,
            "decision": "needs_visual_review",
            "next_input": "Use the verified result and its new inspection only after accepting this edit.",
        }
        if (
            any(digest(p) != stamp for p, stamp in stamps.items())
            or digest(result) != now["source_sha256"]
            or digest(before) != previous["source_sha256"]
        ):
            raise ValueError("Edit evidence changed during review")
        write(parent / "review.json", summary)
        if output.exists():
            raise FileExistsError("Output appeared during review")
        parent.rename(output)
    return summary
