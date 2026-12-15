"""Produce an independent, review-only fold study bound to an inventory."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw

from . import cloth_directions as directions
from . import cloth_mechanics as mechanics
from . import colourspace, reading_paint
from .observe import digest, read, write

DEPENDENCIES = (
    "part_id.png",
    "material.png",
    "review.png",
    "paint.png",
    "motif_id.png",
    "inverse_depth.png",
    "parts.json",
    "landmarks.json",
    "structure.json",
)
FILES = ("folds.json", "field.npz", "supports.png", "directions.png", "primary.json", "suggestions.png")
VERSION = "projected-folds-3"


def inputs(folder, source):
    report = read(folder / "inspection.json")
    if report["source_sha256"] != digest(source):
        raise ValueError("Different source for fold analysis")
    hashes = {name: digest(folder / name) for name in DEPENDENCIES}
    if any(report["files"][name] != stamp for name, stamp in hashes.items()):
        raise ValueError("Stale fold inputs")
    return {"source_sha256": report["source_sha256"], "size": report["size"], "inputs": hashes}


def plane(folder, name):
    with Image.open(folder / name) as f:
        return np.array(f)


def surfaces(folder, parts, rgba):
    visible = plane(folder, "part_id.png")
    eligible = np.zeros(int(visible.max()) + 1, bool)
    for row in parts:
        if row["family"] == "cloth":
            eligible[row["id"]] = True
    owners = visible.copy()
    owners[~eligible[visible]] = 0
    owners[plane(folder, "motif_id.png") > 0] = 0
    owners[rgba[:, :, 3] < (235 if rgba.dtype == np.uint8 else 235 * 257)] = 0
    return owners, visible


def supported(row, owners):
    """Recheck the whole sampled line against the native cloth, including tiny holes."""
    x0, y0 = row["start"]
    x1, y1 = row["end"]
    h, w = owners.shape
    if (
        not 0 <= min(x0, x1) <= max(x0, x1) < w
        or not 0 <= min(y0, y1) <= max(y0, y1) < h
        or (x0 == x1 and y0 == y1)
        or row["part_id"] <= 0
    ):
        return False
    steps = 1 + 2 * max(abs(x0 - x1), abs(y0 - y1))
    x, y = np.rint(np.linspace([x0, y0], [x1, y1], steps)).astype(int).T
    return bool((owners[y, x] == row["part_id"]).all())


def to_native(candidates, owners, size):
    scale = np.array(owners.shape[1::-1]) / size
    records = []
    for candidate in candidates:
        row = candidate.copy()
        for key in ("start", "end", "at"):
            row[key] = np.floor((np.array(row[key]) + 0.5) * scale).astype(int).tolist()
        if supported(row, owners):
            records.append(row)
    return records


def locked_pixels(atlas, primary):
    # Keep the actual source keylines and a corridor around all primary
    # predictions, regardless of the direction or strength of any loads.
    locked = np.uint8(plane(atlas, "paint.png") == reading_paint.LINE)
    pen = max(3, round(max(locked.shape) * 0.006))
    for row in primary:
        cv2.line(locked, tuple(row["start"]), tuple(row["end"]), 1, pen)
    return locked


def visual_pass(atlas, owners, lab, ids, depth, base):
    """Freeze immutable visual geometry before creating the first load case."""
    field = directions.visual_field(lab, ids, depth)
    raw = directions.segments(field, lab, ids, depth)
    primary = to_native(raw, owners, ids.shape[1::-1])
    locked = locked_pixels(atlas, base + primary)
    faint = directions.segments(field, lab, ids, depth, weak=True)
    remaining = []
    for row in to_native(faint, owners, ids.shape[1::-1]):
        a, b = np.array(row["start"]), np.array(row["end"])
        x, y = np.rint(np.linspace(a, b, 1 + 2 * int(np.max(abs(b - a))))).astype(int).T
        if locked[y, x].any():
            continue
        remaining.append(dict(row, visual_id=len(remaining) + 1))
    return primary, remaining


def _figures(folder, rgba, report, field):
    w, h = report["size"]
    scale = min(1.0, 1760 / max(w, h))

    def point(p):
        return tuple(np.rint((np.array(p) + 0.5) * scale - 0.5).astype(int))

    view = Image.fromarray(rgba if rgba.dtype == np.uint8 else np.uint8((rgba.astype("u4") + 128) // 257))
    view.thumbnail((1760, 1760), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", view.size, "#e9edf0")
    canvas.paste(view, mask=view.getchannel("A"))
    canvas = Image.blend(canvas, Image.new("RGB", view.size, "#FFFFFF"), 0.38)
    pen = max(1, round(max(canvas.size) / 640))

    def line(d, a, b, colour, width):
        xy = [point(a), point(b)]
        d.line(xy, fill="white", width=width + 2)
        d.line(xy, fill=colour, width=width)

    def dot(d, p, colour, r=pen * 2):
        x, y = point(p)
        d.ellipse((x - r, y - r, x + r, y + r), fill=colour, outline="white", width=max(1, pen // 2))

    hints = canvas.copy()
    draw = ImageDraw.Draw(hints)
    for tri, v, q in zip(field["vertices"][::2], field["axis2"][::2], field["quality"][::2], strict=True):
        if q <= 0.20:
            continue
        centre = tri.mean(0)
        angle = np.arctan2(v[1], v[0]) * 0.5
        axis = 0.35 * report["step"] * np.array([np.cos(angle), np.sin(angle)])
        draw.line(
            [point(centre - axis), point(centre + axis)],
            fill="#006858" if q > 0.5 else "#8c91ad",
            width=max(1, pen - 1),
        )
    for panel in report["panels"]:
        if panel["state"] != "estimated":
            continue
        for pin in panel["supports"]:
            dot(draw, pin["at"], "#152b45", pen * 3)
        for bend in panel["bends"]:
            for xy in bend["points"]:
                dot(draw, xy, "#b84627", pen * 3)
        for grip in panel["grips"]:
            dot(draw, grip["at"], "#b0449e", pen * 3)
    hints.save(folder / "supports.png")
    out = canvas.copy()
    draw = ImageDraw.Draw(out)
    for edge in report["base"]:
        line(draw, edge["start"], edge["end"], "#737d93", pen)
    for edge in report["visual"]:
        line(draw, edge["start"], edge["end"], "#6154a2", pen)
    out.save(folder / "directions.png")
    # Suggestions are a separate diagnostic, never painted over the primary view.
    hints = canvas.copy()
    draw = ImageDraw.Draw(hints)
    for row in report["trials"]["selected"]["suggestions"]:
        edge = report["weak"][row["visual_id"] - 1]
        line(draw, edge["start"], edge["end"], "#007360", pen + 1)
    hints.save(folder / "suggestions.png")


def build(source, atlas, output, *, acceleration=None, compare=False, rgba=None):
    """Write into a new, caller-staged folder. No source or atlas changes."""
    if acceleration is not None:
        mechanics.effective_gravity(acceleration)
    report = inputs(atlas, source)
    if rgba is None:
        rgba = colourspace.load(source).rgba
    parts = read(atlas / "parts.json")
    pose = read(atlas / "landmarks.json")
    geo = read(atlas / "structure.json")
    owners, visible = surfaces(atlas, parts, rgba)
    lab, ids, depth = directions.plate(rgba, owners, plane(atlas, "inverse_depth.png"))
    size = ids.shape[1::-1]
    base = [
        {"part_id": q["part_id"], "start": q["start"], "end": q["end"], "id": q["id"]}
        for q in geo["folds"]
        if supported(q, owners)
    ]
    visual, weak = visual_pass(atlas, owners, lab, ids, depth, base)
    output.mkdir()
    write(
        output / "primary.json",
        {
            "source_sha256": report["source_sha256"],
            "base": base,
            "visual": visual,
            "weak": weak,
            "authorizes_edit": False,
        },
    )
    vetoes = directions.visual_vetoes(
        weak, plane(atlas, "material.png"), plane(atlas, "review.png"), lab, ids
    )
    remaining = [r for r in weak if str(r["visual_id"]) not in vetoes]
    trials = {"visual": {"suggestions": []}}
    cases = {"gravity": (0.0, 0.0)}
    if compare:
        cases.update(left=(-0.5, 0.0), right=(0.5, 0.0))
    cases["selected"] = acceleration
    for key, frame in cases.items():
        panels, data, step = mechanics.project(owners, parts, pose, geo, visible=visible, acceleration=frame)
        pressure = directions.mechanical_field(ids, report["size"], panels, data)
        trials[key] = {"suggestions": directions.corroborate(remaining, pressure, report["size"])}
        trials[key]["acceleration_g"] = frame
        trials[key]["stable_triangles"] = sum(row["stable"] for row in panels)
    np.savez_compressed(output / "field.npz", **data)
    report.update(
        version=VERSION,
        authorizes_edit=False,
        read_only=True,
        step=step,
        panels=panels,
        base=base,
        visual=visual,
        weak=weak,
        visual_vetoes=vetoes,
        withheld_base=len(geo["folds"]) - len(base),
        trials=trials,
        analysis_size=size,
        settings={"acceleration_g": acceleration, "compare": compare},
        method={
            "model": "2D plane stress / uniform triangular elements",
            "nu": mechanics.POISSON,
            "normalization": "unit modulus and thickness, coordinates divided by long edge, load factor 0.01",
            "assumptions": "image coordinates x right y down; g_eff=(0,1)-support acceleration in g",
            "scope": "quasi-static direction hypotheses, no inferred physical speed or true stress",
            "sensitivity": "gravity rotated +/-15 degrees, local loads +/-50%, nonzero acceleration +/-35%",
            "direction": "axis2 stores (cos(2 theta),sin(2 theta)); quality > 0.2, spread <= 30 degrees",
            "candidates": "immutable base and visual first; suggestions reference weak visual IDs only",
        },
    )
    _figures(output, rgba, report, data)
    report["files"] = {name: digest(output / name) for name in FILES[1:]}
    if inputs(atlas, source)["inputs"] != report["inputs"]:
        raise ValueError("Inventory changed during analysis")
    write(output / "folds.json", report)
    return summary(report)


def summary(report):
    return {
        "read_only": True,
        "panels": len(report["panels"]),
        "estimated_panels": sum(p["state"] == "estimated" for p in report["panels"]),
        "motion_hypotheses": sum(
            p.get("motion", {}).get("basis") == "outline_only_hypothesis" for p in report["panels"]
        ),
        "stable_triangles": report["trials"]["selected"]["stable_triangles"],
        "base": len(report["base"]),
        "visual": len(report["visual"]),
        "weak_visual": len(report["weak"]),
        "withheld_weak": len(report["visual_vetoes"]),
        "supplement": len(report["trials"]["selected"]["suggestions"]),
    }


def run(source, atlas, output, *, acceleration=None, compare=False):
    from . import inspection

    source, atlas, output = map(Path, (source, atlas, output))
    if output.exists():
        raise FileExistsError("Use a new fold directory")
    inspection.verify(source, atlas)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".folds-", dir=output.parent) as temp:
        folder = Path(temp) / "folds"
        result = build(source, atlas, folder, acceleration=acceleration, compare=compare)
        verify(source, atlas, folder)
        if output.exists():
            raise FileExistsError("Output appeared during fold analysis")
        folder.rename(output)
    return result


def verify(source, atlas, folder, *, rgba=None):
    def check(ok, message):
        if not ok:
            raise ValueError(message)

    source, atlas, folder = map(Path, (source, atlas, folder))
    report = read(folder / "folds.json")
    check(
        report["version"] == VERSION and report["read_only"] is True and report["authorizes_edit"] is False,
        "Invalid fold record",
    )
    expected = inputs(atlas, source)
    check(all(report[k] == v for k, v in expected.items()), "Different inventory for fold evidence")
    check(report["files"] == {k: digest(folder / k) for k in FILES[1:]}, "Changed fold evidence")
    if rgba is None:
        rgba = colourspace.load(source).rgba
    owners, _ = surfaces(atlas, read(atlas / "parts.json"), rgba)
    original = read(atlas / "structure.json")["folds"]
    valid_base = [
        {k: r[k] for k in ("id", "part_id", "start", "end")} for r in original if supported(r, owners)
    ]
    check(
        report["base"] == valid_base and report["withheld_base"] == len(original) - len(valid_base),
        "Unverified source crease",
    )
    with np.load(folder / "field.npz", allow_pickle=False) as z:
        field = {k: z[k] for k in z.files}
    tri = field["vertices"]
    n = len(tri)
    quality = field["quality"]
    axis = field["axis2"]
    angles = field["spread_deg"]
    check(all(np.isfinite(v).all() for v in field.values()), "Non-finite cloth field")
    check(
        tri.shape == (n, 3, 2)
        and tri.dtype.kind == "i"
        and axis.shape == (n, 2)
        and all(
            field[k].shape == (n,) for k in ("quality", "spread_deg", "strain_min", "strain_max", "panel_id")
        ),
        "Inconsistent cloth grid",
    )
    good = quality > 0.2
    check(
        (quality >= 0).all()
        and (quality <= 1 + 1e-6).all()
        and (angles >= 0).all()
        and (angles[good] <= 30).all()
        and (field["strain_min"][good] < 0).all()
        and np.allclose(np.linalg.norm(axis[good], axis=1), 1),
        "Invalid stable directions",
    )
    h, w = owners.shape
    check(0 < report["step"] <= max(owners.shape), "Invalid mesh step")
    step = report["step"]
    grid, _, _ = mechanics.visible_cells(owners, step)
    offset = 0
    for pid, panel in enumerate(report["panels"], 1):
        check(
            panel["id"] == pid and panel["state"] in ("estimated", "unsupported", "unresolved"),
            "Invalid cloth panel",
        )
        if panel["state"] != "estimated":
            check(panel["stable"] == 0, "Unsupported garment has a simulated direction")
            continue
        count = panel["triangles"]
        sl = slice(offset, offset + count)
        portion = tri[sl]
        owner = panel["part_id"]
        check(
            count > 0
            and offset == panel["first_triangle"]
            and len(portion) == count
            and panel["residual"] <= 1e-6
            and panel["supports"]
            and (field["panel_id"][sl] == pid).all()
            and int(good[sl].sum()) == panel["stable"],
            "Unverified elastic equilibrium",
        )
        lower = portion.min(axis=1)
        cells = (lower - step // 2) // step
        check(
            (cells >= 0).all()
            and (cells < grid.shape[::-1]).all()
            and (np.ptp(portion, axis=1) == step).all()
            and ((portion - step // 2) % step == 0).all()
            and (grid[cells[:, 1], cells[:, 0]] == owner).all(),
            "Triangle crosses material boundary",
        )
        motion = panel["motion"]
        check(
            np.allclose(motion["effective_g"], mechanics.effective_gravity(motion["acceleration_g"])),
            "Wrong inertia sign",
        )
        for pin in panel["supports"] + panel["grips"]:
            u, v = pin["at"]
            check(0 <= u < w and 0 <= v < h and owners[v, u] == owner, "Support off cloth")
        offset += count
    check(
        offset == n and report["trials"]["selected"]["stable_triangles"] == int(good.sum()),
        "Unknown cloth triangles",
    )
    check(
        report["settings"]["acceleration_g"] == report["trials"]["selected"]["acceleration_g"],
        "Inconsistent frame setting",
    )
    modes = {"visual", "gravity", "selected"}
    if report["settings"]["compare"]:
        modes |= {"left", "right"}
    check(set(report["trials"]) == modes, "Missing load case")
    primary = read(folder / "primary.json")
    check(
        primary
        == {
            "source_sha256": report["source_sha256"],
            "base": report["base"],
            "visual": report["visual"],
            "weak": report["weak"],
            "authorizes_edit": False,
        },
        "Primary visual records changed",
    )
    # Rebuild the visual pass with no load arguments, even for a manually
    # specified acceleration. A changed hash alone is not permission to alter it.
    lab, ids, depth = directions.plate(rgba, owners, plane(atlas, "inverse_depth.png"))
    visual, weak = visual_pass(atlas, owners, lab, ids, depth, valid_base)
    check(visual == report["visual"] and weak == report["weak"], "Visual geometry or ordering changed")
    vetoes = directions.visual_vetoes(
        weak, plane(atlas, "material.png"), plane(atlas, "review.png"), lab, ids
    )
    check(vetoes == report["visual_vetoes"], "Changed visual exclusions")
    remaining = [r for r in weak if str(r["visual_id"]) not in vetoes]
    for name, run in report["trials"].items():
        entries = run["suggestions"]
        keys = [r["visual_id"] for r in entries]
        check(
            keys == sorted(set(keys))
            and all(1 <= i <= len(weak) and str(i) not in vetoes for i in keys)
            and all(
                r.get("review_only") is True
                and 0 <= r["median_axis_gap_deg"] <= 22.5
                and set(r) == {"visual_id", "agreeing_samples", "median_axis_gap_deg", "review_only"}
                for r in entries
            ),
            "Invalid mechanical suggestion",
        )
        if name == "visual":
            check(not entries, "Visual baseline contains mechanical suggestions")
    pressure = directions.mechanical_field(ids, report["size"], report["panels"], field)
    check(
        directions.corroborate(remaining, pressure, report["size"])
        == report["trials"]["selected"]["suggestions"],
        "Unverified mechanical support",
    )
    return summary(report)
