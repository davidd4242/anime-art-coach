"""Read-only candidate previews and an explicit, source-bound confirmation step."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_grid import expand

from . import reading_review as review
from . import recheck, repair, target_parts, target_view, target_words
from .observe import digest, read, save, write
from .pieces import bbox

VERSION = "location-1"


def options(
    text="",
    *,
    point=None,
    grid=None,
    circle=None,
    ellipse=None,
    viewport=None,
    screen_size=None,
    marked=False,
    window=None,
    limit=6,
    surface=None,
    bank=None,
):
    if type(limit) is not int or not 1 <= limit <= 16:
        raise ValueError("Choose between 1 and 16 displayed candidates")
    result = {
        "text": text,
        "point": point,
        "grid": grid,
        "circle": circle,
        "ellipse": ellipse,
        "viewport": viewport,
        "screen_size": screen_size,
        "marked": marked,
        "window": window,
        "limit": limit,
    }
    if surface is not None:
        result["surface"] = surface
    if bank is not None:
        result["bank"] = list(bank)
    return result


def _guard_hash(folder, filename):
    if folder is None:
        return None
    return digest(Path(folder) / filename)


def _constraint_errors(request, opts, shot):
    problems = list(request["unresolved"])
    if opts["grid"] and request["grid"] and opts["grid"] != request["grid"]:
        problems.append("conflicting_grids")
    if not request["target"] and not request["role"]:
        if not any(
            [
                shot,
                opts["circle"],
                opts["ellipse"],
                opts["point"],
                opts["grid"],
                request["grid"],
                opts.get("bank"),
                opts.get("surface"),
            ]
        ):
            problems.append("no_supported_target")
        elif request["action"] != "locate":
            problems.append("unknown_edit_target")
    return problems


def _describe(view, result, candidate, index):
    data = review.facts(view, result, *candidate.anchor)
    sl = candidate.sl
    ids = view["part_id"][sl][candidate.mask]
    unique = np.unique(ids).tolist()
    prior = view["review"][sl][candidate.mask]
    alert = result["priority"][sl][candidate.mask]
    record = {
        "id": f"C{index:02d}",
        "index": index,
        "kind": candidate.kind,
        "anchor": data,
        "part_ids": unique,
        "box": candidate.box,
        "crop": list(expand(candidate.box, view.size, 0.25)),
        "pixels": candidate.area,
        "with_review_flags": int(np.count_nonzero(prior)),
        "priority_pixels": int(np.count_nonzero(alert)),
        "stroke": candidate.stroke,
    }
    return record


class Locator:
    """Verified inputs and cached planes. Every submitted instruction gets a distinct record."""

    def __init__(self, source, atlas, *, audit=None, protect=None, layer_map=None):
        self.view = review.Reading(source, atlas)
        self.audit = audit
        self.protect = protect
        self.audit_hash = _guard_hash(audit, "review.json")
        self.evidence = review.load_review(self.view, audit) if audit else review.analyse(self.view)
        self.guard, self.guard_hash = recheck.protection(protect, source, atlas, self.view.size[::-1])
        self.layers = None
        if layer_map is not None:
            from .virtual_layers import LayerMap

            self.layers = LayerMap(self.view, layer_map)
            if self.layers.report["review_sha256"] not in (None, self.audit_hash) and audit:
                raise ValueError("Layer map and supplied review differ")

    def plan(self, opts, shot=None):
        view = self.view
        request = target_words.parse(opts["text"])
        issues = _constraint_errors(request, opts, shot)
        if (opts.get("surface") is not None or opts.get("bank")) and self.layers is None:
            raise ValueError("Use --layer-map with a surface or bank")
        verdict = {
            "version": VERSION,
            "source_sha256": view.source_hash,
            "inspection_sha256": view.stamp,
            "audit_sha256": self.audit_hash,
            "protection_sha256": self.guard_hash,
            "size": list(view.size),
            "options": opts,
            "instruction": request,
            "registration": None,
            "scope": None,
            "candidates": [],
            "issues": issues,
            "read_only": True,
            "authorizes_edit": False,
        }
        if set(issues) - {"unspecified_left_right"}:
            verdict["status"] = "needs_clarification"
            return verdict, [], None
        if self.layers:
            verdict["layer_map_sha256"] = self.layers.stamp
        hints = {
            k: opts[k] for k in ("point", "circle", "ellipse", "viewport", "screen_size", "marked", "window")
        }
        state, registration, scope = target_view.prepare(
            view, grid=opts["grid"] or request["grid"], shot=shot, **hints
        )
        verdict["registration"] = registration
        if state != "matched":
            verdict["status"] = state
            return verdict, [], None
        if self.layers:
            refused = self.layers.restrict(scope, opts.get("surface"), opts.get("bank"))
            if refused:
                verdict["status"] = refused
                return verdict, [], None
            if opts.get("bank"):
                key = int(opts["bank"][0])
                relation = next(r for r in self.layers.rows if r["id"] == key)
                if relation["review"]:
                    issues.append("tentative_local_order")
        verdict["scope"] = bbox(scope)
        picks, status = target_parts.candidates(
            view,
            self.evidence,
            request,
            scope,
            self.guard,
            point=opts["point"],
            limit=opts["limit"],
            layers=self.layers,
        )
        if registration and registration.get("ring") and registration["ring"]["clipped"]:
            issues.append("partial_ring")
        verdict["candidates"] = [_describe(view, self.evidence, c, n) for n, c in enumerate(picks, 1)]
        if self.layers:
            for item, choice in zip(verdict["candidates"], picks, strict=True):
                item["surfaces"] = np.unique(self.layers.owners[choice.sl][choice.mask]).tolist()
                item["layer_veto_pixels"] = int(self.layers.veto[choice.sl][choice.mask].sum())
                if self.layers.semantic is not None:
                    samples = self.layers.semantic.mask[choice.sl][choice.mask]
                    item["visual_cases"] = np.unique(samples[samples > 0]).tolist()
                if self.layers.world is not None:
                    updates = self.layers.world.mask[choice.sl][choice.mask]
                    item["recognition_changes"] = np.unique(updates[updates > 0]).tolist()
                if self.layers.boundaries is not None:
                    item["boundary_warnings"] = self.layers.boundaries.point(*choice.anchor)
                    signals = self.layers.boundaries.signals[choice.sl]
                    item["boundary_review_pixels"] = int(np.count_nonzero(signals[choice.mask]))
                if self.layers.ownership is not None:
                    x, y = choice.anchor
                    item["owner_at_anchor"] = {
                        "visible_class": self.layers.nodes[int(self.layers.owners[y, x])]["material"],
                        **self.layers.ownership.point(x, y),
                    }
        verdict["status"] = "needs_clarification" if issues else status
        return verdict, picks, scope

    def run(self, output, opts, shot=None):
        output = Path(output)
        if output.exists():
            raise FileExistsError("Choose a new candidate directory")
        verdict, items, scope = self.plan(opts, shot)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=".locate-") as d:
            folder = Path(d) / "preview"
            folder.mkdir()
            if scope is not None:
                _draw(folder, self.view, verdict, items, scope)
            verdict["files"] = {f.name: digest(f) for f in sorted(folder.iterdir())}
            self.view.check()
            write(folder / "location.json", verdict)
            if output.exists():
                raise FileExistsError("Location destination appeared")
            folder.rename(output)
        return verdict


def _index(shape, items):
    index = np.zeros(shape, "u1")
    for n, entry in enumerate(items, 1):
        if np.any(index[entry.sl][entry.mask]):
            raise ValueError("Ambiguous candidate overlap")
        index[entry.sl][entry.mask] = n
    return index


def _draw(folder, view, verdict, items, scope):
    w, h = view.size
    index = _index((h, w), items)
    save(folder / "candidate_id.png", index)
    save(folder / "scope.png", np.uint8(scope) * 255)
    preview = Image.fromarray(view.raw)
    preview.thumbnail((1420, 1800), Image.Resampling.LANCZOS)
    plate = Image.new("RGB", preview.size, "#ecf1f3")
    plate.paste(preview, mask=preview.getchannel("A"))
    sx, sy = plate.width / w, plate.height / h
    draw = ImageDraw.Draw(plate)
    font = ImageFont.load_default(size=17)
    for row, item in zip(verdict["candidates"], items, strict=True):
        l, t, r, b = item.box
        outline = (round(l * sx), round(t * sy), round(r * sx), round(b * sy))
        draw.rectangle(outline, outline="#0b796c", width=2)
        x = max(0, min(plate.width - 45, outline[0]))
        y = max(0, min(plate.height - 24, outline[1] - 22))
        draw.rectangle((x, y, x + 44, y + 21), fill="#13364b")
        draw.text((x + 4, y + 1), row["id"], font=font, fill="white")
        left, top, right, bottom = row["crop"]
        trim = view.raw[top:bottom, left:right].copy()
        region = index[top:bottom, left:right] == row["index"]
        trim[region, :3] = [20, 171, 142]
        save(folder / (row["id"] + ".png"), trim)
    plate.save(folder / "preview.png")


def _scanlines(item):
    """Exact local bitmap including holes, encoded as ordered [y, x0, x1) intervals."""
    l, t, _, _ = item.box
    padded = np.pad(item.mask, ((0, 0), (1, 1)))
    ys, xs = np.nonzero(padded[:, 1:] != padded[:, :-1])
    return np.column_stack((ys[::2] + t, xs[::2] + l, xs[1::2] + l)).tolist()


def _spec(view, record, item, row, *, confirm_light):
    intent = record["instruction"]
    if intent["action"] == "locate" or not intent["target"]:
        raise ValueError("A read-only query cannot become a repair request")
    if len(row["part_ids"]) != 1:
        raise ValueError("Choose one visible part")
    if row["pixels"] > max(128, round(view.size[0] * view.size[1] * 0.035)):
        raise ValueError("Narrow the target to a local detail")
    if not item.stroke and not any(
        [
            intent["role"],
            record["registration"],
            record["options"]["circle"],
            record["options"]["ellipse"],
            record["options"]["point"],
        ]
    ):
        raise ValueError("Narrow the material with a visual cue or a paint role")
    l, t, r, b = item.box
    region = {
        "id": row["id"],
        "part_ids": row["part_ids"],
        "clip_runs": _scanlines(item),
        "polygons": [[[l, t], [r - 1, t], [r - 1, b - 1], [l, b - 1]]],
    }
    if item.stroke:
        if (
            not confirm_light
            or item.stroke["decision"] != "suspect"
            or item.stroke["partial"]
            or item.stroke.get("additional_base_pixels", 0)
            or item.stroke["family"] != "hair"
            or not item.stroke["single_part"]
        ):
            raise ValueError("A complete, explicitly confirmed, isolated hair mark is required")
        # The exported review is a convenience for browsing. Recheck the
        # physical stroke on the verified original before unblocking it.
        current = review.analyse(view)
        x, y = item.anchor
        number = int(current["stroke_id"][y, x])
        if (
            not number
            or current["strokes"][number - 1]["decision"] != "suspect"
            or not np.array_equal(current["stroke_id"][item.sl] == number, item.mask)
        ):
            raise ValueError("This stroke is not independently supported on the original")
        region["confirm_light_mark"] = True
        region["colour_seed"] = {"xy": item.anchor, "delta_e76": 6.0}
    elif confirm_light:
        raise ValueError("Only a supported isolated light mark can use this option")
    if intent["colour_spot"]:
        region["colour_seed"] = {"xy": item.anchor, "delta_e76": 6.0}
    if intent["target"] == "hair" and not item.stroke:
        locks = np.unique(view["lock_id"][item.sl][item.mask])
        if len(locks) != 1 or not locks[0]:
            raise ValueError("Select a single visible lock")
        region["lock_ids"] = locks.tolist()
    return {
        "source_sha256": view.source_hash,
        "inspection_sha256": view.stamp,
        "size": list(view.size),
        "instruction": intent["text"],
        "regions": [region],
    }


def confirm(
    source,
    atlas,
    folder,
    output,
    *,
    candidate,
    shot=None,
    audit=None,
    protect=None,
    confirm_light=False,
    layer_map=None,
):
    """Recompute the chosen mask. An ordinal alone never authorizes another version."""
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise FileExistsError("Choose a new selection directory")
    stamp = digest(folder / "location.json")
    record = read(folder / "location.json")
    if record.get("status") not in ("needs_confirmation", "needs_choice") or record.get("issues"):
        raise ValueError("Resolve the request or identify one unambiguous screenshot first")
    picker = Locator(source, atlas, audit=audit, protect=protect, layer_map=layer_map)
    pending, items, scope = picker.plan(record["options"], shot)
    if pending != {k: v for k, v in record.items() if k != "files"}:
        raise ValueError("The instruction, inputs or candidate ranking changed")
    files = {"candidate_id.png", "scope.png", "preview.png"} | {
        v["id"] + ".png" for v in pending["candidates"]
    }
    if set(record["files"]) != files or any(digest(folder / n) != record["files"][n] for n in files):
        raise ValueError("A candidate mask or preview changed")
    view = picker.view
    if not np.array_equal(np.uint8(scope) * 255, review.plane(folder / "scope.png")):
        raise ValueError("Screenshot or circle boundary changed")
    if not np.array_equal(_index(view.size[::-1], items), review.plane(folder / "candidate_id.png")):
        raise ValueError("The stored candidate pixels differ from the replay")
    chosen = [(r, item) for r, item in zip(pending["candidates"], items, strict=True) if r["id"] == candidate]
    if not chosen:
        raise ValueError("Unknown candidate identifier")
    row, item = chosen[0]
    if row.get("layer_veto_pixels") or len(row.get("surfaces", [])) > 1:
        raise ValueError("Surface conflict or inferred overlap. Narrow and review the visible target")
    spec = _spec(view, pending, item, row, confirm_light=confirm_light)
    if picker.layers:
        spec["layer_map_sha256"] = picker.layers.stamp
    spec["location_sha256"] = stamp
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".confirm-") as temp:
        base = Path(temp)
        selection = base / "selection"
        write(base / "decision.json", spec)
        req = repair.make_request(
            source, base / "decision.json", selection, inspection=atlas, protect=protect
        )
        expected = np.zeros(view.size[::-1], bool)
        expected[item.sl] = item.mask
        if not np.array_equal(review.plane(selection / "allowed.png") > 0, expected):
            raise ValueError("Protection would change this selection. Narrow and review it first")
        view.check()
        if output.exists() or digest(folder / "location.json") != stamp:
            raise ValueError("Selection destination or preview changed")
        selection.rename(output)
    return req
