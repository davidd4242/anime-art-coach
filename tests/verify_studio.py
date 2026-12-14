"""Deterministic studio primitives and optional end-to-end SVG replay on a local run."""

import argparse
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import contour_repair
from layers import Stack
from paint_study import detail_floor, outline_ratio, read_studies, separate_reflections
from studio import update_stack
from studio_grid import Grid, apply_guide, expand, slices
from studio_models import verified
from svg_repair import Patch, Skip, ink_bridge, render, tone


def png(path):
    with Image.open(path) as im:
        return np.array(im)


def verify_layers(path, original, expected):
    import xml.etree.ElementTree as ET
    from io import BytesIO
    from zipfile import ZIP_STORED, ZipFile

    with ZipFile(path) as archive:
        first = archive.infolist()[0]
        assert first.filename == "mimetype" and first.compress_type == ZIP_STORED
        assert archive.read(first) == b"image/openraster"
        canvas = ET.fromstring(archive.read("stack.xml"))
        groups = [g for g in canvas.find("stack") if g.get("visibility") == "visible"]
        assert len(groups) == 1

        def image(name):
            with Image.open(BytesIO(archive.read(name))) as im:
                return np.array(im.convert("RGBA"))

        actual = image(groups[0][-1].get("src"))
        np.testing.assert_array_equal(actual, original)
        edits = []
        for group in groups[0][:-1]:
            assert group.get("composite-op") == "svg:src-atop"
            if group.tag == "stack":
                assert all(node.get("composite-op") == "svg:src-over" for node in group)
                edits.extend(group)
            else:
                edits.append(group)
        for layer in reversed(edits):
            stroke = image(layer.get("src"))
            assert np.isin(stroke[..., 3], [0, 255]).all()
            use = stroke[..., 3] > 0
            x, y = int(layer.get("x")), int(layer.get("y"))
            h, w = stroke.shape[:2]
            actual[y : y + h, x : x + w][use, :3] = stroke[use, :3]
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(image("mergedimage.png"), expected)


def verify_form(folder, report, ids, changed):
    """The form-only pixels must agree with their fitted object and permitted locks."""
    forms = folder / "form"
    wash = png(forms / "wash_id.png")
    locks = png(forms / "lock_id.png")
    extra = png(forms / "possible_hair.png")
    summary = report["form"]
    assert wash.shape == ids.shape == locks.shape and not np.any((wash > 0) & ~changed)
    assert locks.dtype == np.uint16 and np.count_nonzero(locks) == summary["lock_pixels"]
    assert int(extra.sum()) == summary["possible_hair_px"]
    assert not (extra & (wash != 0)).any()
    records = json.loads((forms / "locks.json").read_text(encoding="utf-8"))
    assert sum(t["pixels"] for t in records) == summary["lock_pixels"]
    blockers = set()
    for r in records:
        if r["part"] == "possible_hair":
            blockers.add(r["id"])
        x, y = np.array(r["axis"]).T
        assert (locks[y, x] == r["id"]).all()
    modes = ("turn", "contact", "bounce") + (("highlight",) if "highlight" in summary["paint_pixels"] else ())
    expected = np.zeros_like(wash)
    for rec in report["patches"]:
        if rec["status"] != "applied" or rec["action"] not in modes:
            continue
        sl = slices(rec["crop"])
        use = png(folder / rec["folder"] / "opacity.png") > 0
        assert int(use.sum()) == rec["changed_pixels"]
        assert np.all(ids[sl][use] == rec["part_id"])
        if rec["lock_ids"]:
            assert not blockers.intersection(rec["lock_ids"])
            assert np.isin(locks[sl][use], rec["lock_ids"]).all()
        assert not expected[sl][use].any()
        expected[sl][use] = modes.index(rec["action"]) + 1
    np.testing.assert_array_equal(expected, wash)
    assert {k: int(np.sum(wash == i)) for i, k in enumerate(modes, 1)} == summary["paint_pixels"]


def verify_automatic(folder, report, ids, changed, parts, original):
    params = report["params"]
    assert params["auto_eyes"] and not params["references"]
    assert not any(params[k] for k in ("part_guide_sha256", "form_guide_sha256", "protection_sha256"))
    assert not any(p["reviewed_pixels"] for p in parts["parts"])
    assert not (folder / "form" / "plan.json").exists()
    if params["study_only"]:
        assert not changed.any() and not report["patches"]
    names = {p["id"]: p["part"] for p in parts["parts"]}
    kinds = ("spill", "spot", "skin", "transition", "gradient")
    isolated = params.get("colour_only", False)
    targeted = report["checkpoint"] in (
        "studio-svg-5",
        "studio-svg-6",
        "studio-svg-7",
        "studio-svg-8",
        "studio-svg-9",
        "studio-svg-10",
        "studio-svg-11",
    )
    if targeted:
        from colour_field import ACTIONS

        kinds += (
            ACTIONS
            if report["checkpoint"] in ("studio-svg-8", "studio-svg-9", "studio-svg-10", "studio-svg-11")
            else ACTIONS[:7]
            if report["checkpoint"] in ("studio-svg-6", "studio-svg-7")
            else ACTIONS[:6]
        )
    if isolated:
        assert report["detection"] is None and not any(report["form"]["paint_pixels"].values())
        assert not any(
            p["action"] not in kinds or p["action"] in ("transition", "skin") for p in report["patches"]
        )
    codes = png(folder / "colour_id.png")
    lights = png(folder / "form/wash_id.png")
    locked = png(folder / "colour_protected.png")
    order = json.loads((folder / "form/order.json").read_text(encoding="utf-8"))
    links = {tuple(e["tracks"]): e["order"] for e in order}
    locks = png(folder / "form/lock_id.png")
    blocked = png(folder / "form/dividers.png") | png(folder / "form/crossings.png")
    assert locked.shape == changed.shape == codes.shape and not np.any((codes > 0) & locked)
    assert not np.any((lights > 0) & png(folder / "form/light_protected.png"))
    # Stains on a fork tip or underneath a hem can be *on* the painted edge.
    # Ordinary washes and glazes still cannot approach those boundaries.
    on_edge = (
        np.isin(codes, [kinds.index(k) + 1 for k in ("hair_split", "hair_underlay", "hair_line")])
        if targeted
        else np.zeros_like(changed)
    )
    if report["checkpoint"] in ("studio-svg-8", "studio-svg-9", "studio-svg-10", "studio-svg-11"):
        # Native pigment tests can resolve a coarse lock or separator
        # label. Require unambiguous ownership below for each such mark.
        on_edge |= np.isin(
            codes, [kinds.index(k) + 1 for k in ("taper_dye", "inner_lock", "pale_stain", "cross_residue")]
        )
    if targeted:
        for rec in report["patches"]:
            if rec["status"] == "applied" and rec["action"] == "hair_patch" and rec.get("bilateral"):
                sl = slices(rec["crop"])
                use = png(folder / rec["folder"] / "opacity.png") > 0
                assert links[tuple(rec["support_tracks"])] == "divider"
                assert np.isin(locks[sl][use], rec["support_tracks"]).all()
                assert not (png(folder / "form/crossings.png")[sl] & use).any()
                on_edge[sl] |= use
    assert not np.any(((lights > 0) | ((codes > 0) & ~on_edge)) & blocked)
    role_file = folder / "form/hair_material_id.png"
    if isolated or role_file.is_file():
        roles = png(role_file)
        if "observed_glints" in report["form"]:
            vectors = (folder / "form/observed_glints.svg").read_text(encoding="utf-8")
            assert "<image" not in vectors
            assert vectors.count("<path ") == report["form"]["observed_glints"]
            assert not ((roles == 1) & (png(folder / "layer_highlight.png").max(2) > 0)).any()
            np.testing.assert_array_equal(render(vectors)[..., 3] > 0, roles == 2)
            assert int((roles == 2).sum()) == report["parsing"]["grouped_reflection_pixels"]
            assert int((roles == 4).sum()) == report["parsing"]["line_candidate_pixels"]

        assert not ((roles == 1) & (png(folder / "original_layers/layer_highlight.png").max(2) > 0)).any()
        assert not ((roles == 1) & (lights == 4)).any()
        assert not ((roles == 2) & changed).any()
        if isolated:
            assert not (changed & (codes == 0)).any()
            assert not (
                changed & np.isin(ids, [k for k, v in names.items() if v in ("eye", "face", "ornament")])
            ).any()
    assert not np.any((lights > 0) & (codes > 0))
    colour = json.loads((folder / "colours.json").read_text(encoding="utf-8"))

    def palette_keys(rows):
        return [(r["part_id"], r["material"], r["samples"]) for r in rows]

    assert palette_keys(colour["palette_after"]) == palette_keys(colour["palette_before"])
    expected = np.zeros_like(codes)
    edits = np.zeros_like(changed)
    for rec in report["patches"]:
        if rec["status"] != "applied":
            continue
        sl = slices(rec["crop"])
        mask = png(folder / rec["folder"] / "opacity.png") > 0
        assert not edits[sl][mask].any()
        edits[sl] |= mask
        if rec["action"] not in kinds:
            continue
        part = rec["part_id"]
        assert np.all(ids[sl][mask] == part) and names[part] == rec["material"]
        if rec["action"] == "skin":
            assert names[part] in ("arm", "leg")
        if rec["action"] == "gradient":
            assert rec["flow_links"]
            assert np.isin(locks[sl][mask], [0, *rec["surface_tracks"]]).all()
            walk = np.isin(locks[sl], rec["surface_tracks"]) & (ids[sl] == part) & ~blocked[sl]
            gap = (locks[sl] == 0) & (ids[sl] == part) & ~blocked[sl]
            for _ in range(rec["max_gap_steps"]):
                walk |= (cv2.dilate(np.uint8(walk), np.ones((3, 3), np.uint8)) > 0) & gap
            assert walk[mask].all()
            assert all(links[tuple(pair)] == "continuous" for pair in rec["flow_links"])
            assert set(rec["surface_tracks"]) == {k for pair in rec["flow_links"] for k in pair}
        elif rec["action"] in ("shadow_gap", "shadow_tint"):
            assert names[part] == "leg" and rec["zone"] in ("knee", "thigh")
        elif rec["action"] == "foreign_pigment":
            assert names[part] in ("hair", "leg", "arm", "sleeve")
            if rec.get("detector") == "lock_wash":
                assert report["checkpoint"] == "studio-svg-11"
                assert not rec["review_only"] and not rec["interlaced"] and rec["chroma_gap"] >= 6.5
                assert min(rec["opposed_samples"]) >= 4 and rec["contrast_to_noise"] >= 3.15
                assert (locks[sl][mask] == rec["lock"]).all()
                zones = png(folder / "paint/dye_zone_id.png")
                assert (zones[sl][mask] == rec["dye_zone"]).all()
                assert not (blocked[sl][mask]).any()
            elif rec.get("detector") == "two_rings":
                assert rec["surface_residual_p91"] <= 2.6
                assert report["checkpoint"] in ("studio-svg-10", "studio-svg-11")
                assert not rec["review_only"] and rec["outer_samples"] >= 24 and rec["chroma_gap"] >= 7
                assert (
                    rec["outer_error"] <= 2.5
                    and rec["outer_coverage"] >= 0.83
                    and rec["weakest_sector"] >= 0.33
                )
                assert rec["contrast_to_noise"] >= 4
            else:
                assert rec["ring_samples"] >= 24 and rec["surface_residual_p91"] <= 2.6
                assert rec["chroma_gap"] >= 14.5
        elif rec["action"] in ("taper_dye", "inner_lock", "pale_stain", "cross_residue"):
            assert names[part] == "hair" and not np.any(roles[sl][mask] == 2)
            assert len(rec["flow_axis"]) >= 2 and np.all(original[sl][mask, 3] >= 245)
            if rec["action"] == "cross_residue":
                assert rec["light_jump"] >= 5.5 and rec["reference_lab"][0] >= 92
            elif rec["action"] == "pale_stain":
                assert rec["donor_count"] >= 30 and rec["tone_excess"] >= 3.25
                assert np.all(locks[sl][mask] == rec["lock"])
            else:
                assert rec["pale_flanks"] >= 0.47
                if rec["action"] == "inner_lock":
                    assert rec["occlusion"] >= 0.18 and rec["pale_flanks"] >= 0.67
                    assert (rec["mode"] == "pale") == bool(params.get("pale_insets"))
                else:
                    assert rec["white_break_pixels"] >= 7
        elif rec["action"] == "hair_line":
            assert names[part] == "hair" and np.all(roles[sl][mask] == 4)
            if "dye_support" in rec:
                hi, lo, _ = rec["dye_channels"]
                assert sorted(rec["dye_channels"]) == [0, 1, 2]
                assert rec["dye_support"] >= 0.54 and rec["carrier_rgb"][hi] > rec["carrier_rgb"][lo]
            else:
                assert rec["red_support"] >= 0.54 and rec["carrier_rgb"][0] > rec["carrier_rgb"][1]
        elif rec["action"] in ("hair_split", "hair_underlay"):
            assert names[part] == "hair"
            if rec["action"] == "hair_split" and "median_ab_gap" in rec:
                assert rec["median_ab_gap"] >= 7.0
        elif rec["action"] == "hair_patch":
            assert names[part] == "hair" and rec["lock"] in rec["support_tracks"]
            assert np.isin(locks[sl][mask], [0, *rec["support_tracks"]]).all()
            if rec.get("bilateral"):
                assert (roles[sl][mask] == 1).all()
        elif names[part] == "hair":
            assert rec["donors"]
            assert np.all(locks[sl][mask] == rec["lock"])
            for r in rec["donors"]:
                x, y = r["xy"]
                assert ids[y, x] == part and locks[y, x] == rec["lock"] and not locked[y, x]
        expected[sl][mask] = kinds.index(rec["action"]) + 1
    np.testing.assert_array_equal(changed, edits)
    np.testing.assert_array_equal(codes, expected)
    assert report["colour_pixels"] == {k: int((codes == i).sum()) for i, k in enumerate(kinds, 1)}


def verify_paint(folder, report, original, result, changed, ids):
    """Replay the artist-style planes independently from the correction patches."""
    d = folder / "paint"

    def read(name):
        return json.loads((d / f"{name}.json").read_text(encoding="utf-8"))

    summary = read("summary")
    assert report["paint"] == summary
    regions = png(d / "base_id.png")
    assert regions.shape == ids.shape and regions.dtype == np.uint16
    palette = read("palette")
    assert len(palette) == summary["pigments"]
    assert (regions > 0).sum() == summary["surface_pixels"]
    mapping = np.zeros(len(palette) + 1, int)
    for i, entry in enumerate(palette, 1):
        assert entry["id"] == i and entry["sample_count"] > 0
        assert np.sum(regions == i) == entry["pixels"]
        mapping[i] = entry["part_id"]
    used = regions > 0
    np.testing.assert_array_equal(mapping[regions[used]], ids[used])
    assert np.all(original[used, 3] >= 245)
    if "protected_face_pixels" in summary:
        cheek = png(d / "eye_skin.png").astype(bool)
        assert int(cheek.sum()) == summary["protected_face_pixels"]
        assert not np.any(cheek & (~used | changed))
        assert not np.any(cheek & ~png(folder / "protected.png").astype(bool))
        active = np.unique(regions[cheek])
        assert all(palette[i - 1]["part"] == "face" for i in active)
        windows = np.zeros_like(cheek)
        if (folder / "eyes.json").is_file():
            for eye in json.loads((folder / "eyes.json").read_text(encoding="utf-8"))["eyes"]:
                box = slices(eye["box"])
                zones = png(folder / eye["folder"] / "zones.png")
                assert not np.any(cheek[box] & (zones != 0))
                if eye["origin"] == "automatic":
                    windows[box] = True
        assert not np.any(cheek & ~windows)
    light = png(d / "highlight.png")
    for file, k in [
        ("shadow", "shadow_pixels"),
        ("highlight", "highlight_pixels"),
        ("warm_edge", "warm_edge_pixels"),
    ]:
        observed = png(d / (file + ".png"))
        assert observed.shape == ids.shape and not observed[~used].any()
        assert (observed >= 128).sum() == summary[k]
    roles = png(folder / "form/hair_material_id.png")
    if report["checkpoint"] in ("studio-svg-9", "studio-svg-10", "studio-svg-11"):
        flags = png(d / "stroke_flags.png")
        assert flags.shape == ids.shape and flags.dtype == np.uint8 and flags.max() < 8
        # A saturated drawing on a pale base can be outside the flat
        # palette, but still needs an original part and a write veto.
        assert not flags[ids == 0].any() and not changed[flags != 0].any()
        assert png(folder / "colour_protected.png")[flags != 0].all()
        assert not np.any(flags[~used] & 4)
        together = (png(d / "shadow.png") >= 128) & (light >= 128)
        assert not np.any(((flags & 4) != 0) & ~together)
        assert summary["stroke_pixels"] == {
            "repeated_dots": int(np.count_nonzero(flags & 1)),
            "parallel_accents": int(np.count_nonzero(flags & 2)),
            "shaded_light": int(np.count_nonzero(flags & 4)),
            "all_light_and_shade": int(together.sum()),
        }
    assert not np.any(light[roles == 4])
    assert ((light >= 128) & (roles == 1)).sum() == summary["light_on_pale_hair"]
    reference = read("preflight")
    assert len(reference) == report["parsing"]["isolated_colour_candidates"]
    assert (
        sum(row["area"] for row in reference if row.get("used_for_parsing", not row.get("review_only")))
        == report["parsing"]["analysis_only_reference_pixels"]
    )
    if report["checkpoint"] == "studio-svg-11":
        zones = png(d / "dye_zone_id.png")
        locks = png(folder / "form/lock_id.png")
        dividers = png(folder / "form/dividers.png")
        if (d / "dye_guard.png").is_file():
            guard = png(d / "dye_guard.png") > 0
            assert not changed[guard].any() and not (roles[guard] == 4).any()
            assert ((zones[guard] != 0) | dividers[guard]).all()
            assert (locks[guard] != 0).all()
            assert png(folder / "colour_protected.png")[guard].all()
        if "inlay_guard_pixels" in report["parsing"]:
            inlays = png(d / "inlay_guard.png") > 0
            assert int(inlays.sum()) == report["parsing"]["inlay_guard_pixels"]
            assert ((flags[inlays] & 3) != 0).all()
            assert not changed[inlays].any() and not (roles[inlays] == 4).any()
            assert png(folder / "colour_protected.png")[inlays].all()
        samples = read("dye_samples")
        assert zones.shape == locks.shape and int(zones.max()) == report["parsing"]["dye_zones"]
        assert not zones[dividers | (locks == 0) | (roles == 1) | (roles == 2)].any()
        local = [q for q in reference if q["detector"] == "lock_wash"]
        assert len(samples) == len(local) == report["parsing"]["lock_colour_candidates"]
        for row in local:
            rec = samples[row["sample_id"] - 1]
            assert row["lock"] == rec["lock"] and not row["used_for_parsing"]
            assert rec["box"] == row["box"] and rec["dye_zone"] == row["dye_zone"]
            assert not set(map(tuple, rec["fit_xy"])).intersection(map(tuple, rec["test_xy"]))
            assert abs(np.linalg.norm(rec["tangent"]) - 1) < 0.001
            for key, number in [("fit_xy", "ring_samples"), ("test_xy", "outer_samples")]:
                x, y = np.asarray(rec[key], int).T
                assert len(x) == row[number] and np.all(locks[y, x] == row["lock"])
                assert np.all(zones[y, x] == row["dye_zone"]) and row["dye_zone"] > 0
                assert (original[y, x, 3] >= 245).all()
    decisions = read("decisions")
    assigned = {r["id"] for r in reference if r["reason"] == "passed_for_review"}
    assert assigned == {r["preflight_id"] for r in decisions if r["action"] == "foreign_pigment"}
    if report["checkpoint"] in ("studio-svg-10", "studio-svg-11"):
        proposals = [r for r in decisions if r["action"] == "foreign_pigment"]
        changes = [r for r in report["patches"] if r["action"] == "foreign_pigment"]
        verdicts = {r["preflight_id"]: r for r in proposals}
        rendered = {r["preflight_id"]: r for r in changes}
        assert len(verdicts) == len(proposals) and len(rendered) == len(changes)
        assert set(rendered) <= assigned
        assert [r["id"] for r in reference] == list(range(1, len(reference) + 1))
        for row in reference:
            code = row["id"]
            patch = rendered.get(code, {})
            verdict = verdicts.get(code, {})
            assert row["detector"] in ("two_rings", "saturated", "lock_wash")
            if row["detector"] == "two_rings":
                assert row["outer_samples"] >= 24 and row["ring_samples"] >= 24
                assert 0 <= row["weakest_sector"] <= row["outer_coverage"] <= 1
            assert row["decision"] == verdict.get("status", "rejected")
            assert row["decision_reason"] == verdict.get("reason", row["reason"])
            assert row["patch_status"] == patch.get("status", "not_rendered")
            assert row["changed_pixels"] == patch.get("changed_pixels", 0)
            if row["decision"] != "repair" or row["review_only"]:
                assert not patch and row["changed_pixels"] == 0
            if patch:
                assert row["box"] == patch["box"] == verdict["box"]
        assert sum(r["changed_pixels"] for r in reference) == report["colour_pixels"]["foreign_pigment"]
    svg = (d / "evidence.svg").read_text(encoding="utf-8")
    assert "<image" not in svg
    state = png(d / "decision.png")
    assert state.shape == ids.shape and state.max() <= 3
    selected = (
        (state > 0) | (light >= 128) | (png(d / "shadow.png") >= 128) | (png(d / "warm_edge.png") >= 128)
    )
    np.testing.assert_array_equal(render(svg)[..., 3] > 0, selected)
    assert not changed[state >= 2].any()
    for i, k in enumerate(["repair", "keep", "review"], 1):
        assert sum(r["status"] == k for r in decisions) == summary["candidates"][k]
        assert np.sum(state == i) == summary["decision_pixels"][k]
    assert all(r["pixels"] > 0 and r["reason"] for r in decisions)
    is_colour = report["params"].get("colour_only")
    if is_colour:
        assert not changed[state != 1].any()
        restore = png(d / "original_marks.png")
        np.testing.assert_array_equal(restore[..., 3], changed.astype(np.uint8) * 255)
        np.testing.assert_array_equal(restore[changed, :3], original[changed, :3])
    plate = png(d / "base.png").astype(np.float32) * png(d / "multiply.png") / 255.0
    for path in (d / "light_paint.png", d / "edge_paint.png", d / "ink.png"):
        p = png(path)
        plate += (p[..., :3] - plate) * p[..., 3:] / 255.0

    def compare(plane, expected):
        diff = np.abs(plane - expected[..., :3])
        assert diff[original[..., 3] != 0].max(initial=0) < 3.0

    if is_colour:
        compare(plate, result)
        plate[changed] = restore[changed, :3]
    compare(plate, original)


def verify(source, folder):
    """Use only the emitted vectors, masks and pristine source. No models required."""
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert report["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    with Image.open(source) as im:
        original = np.array(im.convert("RGBA"))
    with Image.open(folder / "result.png") as im:
        result = np.array(im.convert("RGBA"))
    height, width = original.shape[:2]
    grid = Grid(width, height)
    assert result.shape == original.shape and report["size"] == [width, height]
    np.testing.assert_array_equal(original[..., 3], result[..., 3])
    changed = np.any(original != result, axis=2)
    assert not (changed & (original[..., 3] == 0)).any()
    assert not (changed & png(folder / "protected.png")).any()
    assert int(changed.sum()) == report["changed_pixels"]
    np.testing.assert_array_equal(changed, png(folder / "change_mask.png"))
    parts = json.loads((folder / "parts.json").read_text(encoding="utf-8"))
    ids = png(folder / "parts_id.png")
    for rec in parts["parts"]:
        x, y = rec["anchor"]
        assert ids[y, x] == rec["id"] and grid.locate(x, y) == rec["grid"]
    if "form" in report:
        verify_form(folder, report, ids, changed)
    if report["params"].get("auto_paint"):
        verify_automatic(folder, report, ids, changed, parts, original)
    if report.get("checkpoint") in (
        "studio-svg-6",
        "studio-svg-7",
        "studio-svg-8",
        "studio-svg-9",
        "studio-svg-10",
        "studio-svg-11",
    ):
        verify_paint(folder, report, original, result, changed, ids)
    depth = png(folder / "original_layers/layer_depth.png")
    assert depth.dtype == np.uint16 and depth.shape == changed.shape
    if report.get("eye_windows", 0):
        eyes = json.loads((folder / "eyes.json").read_text(encoding="utf-8"))
        assert len(eyes["eyes"]) == report["eye_windows"]
        protection = png(folder / "protected.png")
        for index, rec in enumerate(eyes["eyes"], 1):
            x0, y0, x1, y1 = rec["box"]
            assert protection[y0:y1, x0:x1].all() and not changed[y0:y1, x0:x1].any()
            zones = png(folder / f"eyes/{index:03d}/zones.png")
            assert zones.shape == (y1 - y0, x1 - x0) and zones.max() <= 5
            if rec["status"] == "review":
                assert not zones.any() and "pupil_xy" not in rec
            if "pupil_xy" in rec:
                x, y = rec["pupil_xy"]
                assert x0 <= x < x1 and y0 <= y < y1 and grid.locate(int(x), int(y)) == rec["pupil_cell"]
    if (folder / "result.ora").exists():
        verify_layers(folder / "result.ora", original, result)
    replay = original.copy()
    for patch in report["patches"]:
        path = folder / patch["folder"]
        box, crop = patch["box"], patch["crop"]
        assert tuple(crop) == expand(box, (width, height), report["params"]["padding_per_side"])
        sl = slices(crop)
        before = png(path / "before.png")
        after = png(path / "after.png")
        np.testing.assert_array_equal(original[sl][..., : before.shape[-1]], before)
        np.testing.assert_array_equal(result[sl][..., : after.shape[-1]], after)
        if patch["status"] == "review":
            continue
        mask = png(path / "opacity.png")
        target = png(path / "target.png")
        allowed = np.zeros_like(target)
        allowed[slices(patch["local_box"])] = True
        assert not (target & ~allowed).any() and not ((mask != 0) & ~target).any()
        svg = (path / "repair.svg").read_text(encoding="utf-8")
        assert "<path" in svg and "<image" not in svg
        for fit in patch.get("curve_choices", []):
            assert fit["kind"] in ("banks", "loop")
            assert fit["model"] in ("single", "turn", "even") and fit["samples"] >= fit["segments"] > 0
            if fit["model"] != "single":
                assert all(np.isfinite(fit[k]) and fit[k] >= 0 for k in ("even_p95", "turn_p95"))
                if not fit.get("fallback"):
                    chosen = fit[fit["model"] + "_p95"]
                    assert chosen <= min(fit["even_p95"], fit["turn_p95"]) + 0.0251
            if "maximum_error" in fit:
                assert 0 <= fit["fit_p95"] <= 0.43 and fit["fit_p95"] <= fit["maximum_error"] <= 0.93
        brush = render(svg)
        if (
            report.get("checkpoint")
            in ("studio-svg-7", "studio-svg-8", "studio-svg-9", "studio-svg-10", "studio-svg-11")
            or "vector" in patch
        ):
            paths = re.findall(r' d="([^"]+)"', svg)
            assert paths and all("C" in d and not re.search("[LlHhVv]", d) for d in paths)
            assert not np.any((mask > 0) & (brush[..., 3] == 0))
            assert patch["vector"] == {
                "paths": len(paths),
                "cubic_segments": sum(v.count("C") for v in paths),
                "line_segments": 0,
                "partial_pixels": int(np.sum((mask > 0) & (mask < 255))),
            }
        weight = mask[..., None].astype(np.float32) / 255
        base = before[..., :3].astype(np.float32) / 255
        rgb = np.uint8(np.rint((base + weight * (brush[..., :3] - base)) * 255))
        touched = np.any(rgb != before[..., :3], axis=2)
        assert touched.sum() == patch["changed_pixels"]
        np.testing.assert_array_equal(replay[sl][touched], original[sl][touched])
        replay[sl][touched, :3] = rgb[touched]
    np.testing.assert_array_equal(replay, result)
    for sub, expected in [(folder / "original_layers", original), (folder, result)]:
        arrays = [png(sub / f"layer_{name}.png") for name in ("flat", "shadow", "highlight", "lines")]
        if arrays[0].shape[2] == 4:
            np.testing.assert_array_equal(arrays[0][..., 3], expected[..., 3])
        stack = Stack(*(arr[..., :n].astype(np.float32) / 255 for arr, n in zip(arrays, (3, 3, 3, 4))))
        diff = abs(255 * stack.composite() - expected[..., :3])
        # Independent 8-bit rounding of four layer exports is expected.
        assert diff[expected[..., 3] != 0].max(initial=0) < 3
        del arrays, stack, diff
    print(
        f"PASS {width}x{height}, {len(parts['parts'])} parts, {len(report['patches'])} crops, "
        f"{int(changed.sum())} changed. Alpha, protection, masks, layers and SVG replay verified."
    )


class StudioTests(unittest.TestCase):
    def test_grid_boundaries(self):
        for size in ((997, 1578), (1024, 1536), (17, 25)):
            grid = Grid(*size)
            for name, (l, t, r, b) in grid.cells():
                for i in "abcd":
                    for j in "1234":
                        key = f"{name}.{i}{j}"
                        x, y, u, v = grid.box(key)
                        self.assertTrue(l <= x < u <= r and t <= y < v <= b)
                        self.assertEqual(grid.locate(x, y), key)
                        self.assertEqual(grid.locate(u - 1, v - 1), key)
            for invalid in ("A0", "Z1", "B1.z9", "-1,0,5,5", "5,4,2,1", "0,2,9999,99"):
                self.assertRaises(ValueError, grid.box, invalid)
        self.assertEqual(Grid(2160, 3840).locate(981, 3548), "B6.d3")

    def test_padding(self):
        self.assertEqual(expand((40, 50, 61, 81), (120, 120), 0.25), (34, 42, 67, 89))
        self.assertEqual(expand((0, 0, 1, 1), (50, 50), 0.25), (0, 0, 2, 2))
        self.assertEqual(expand((8, 8, 10, 10), (10, 10), 0.25), (7, 7, 10, 10))
        for invalid in (0.2, 0, -1, float("nan"), float("inf")):
            self.assertRaises(ValueError, expand, (1, 1, 3, 3), (5, 5), invalid)

    def test_guide_binding(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "guide.json"
            labels = np.zeros((34, 40), np.uint8)
            visible = labels == 0
            visible[3, 3] = False
            polygon = {"part": "hair", "points": [[2, 2], [20, 2], [2, 20]], "protect": True}
            record = {"source_sha256": "a", "polygons": [polygon]}
            path.write_text(json.dumps(record))
            self.assertRaises(ValueError, apply_guide, path, "b", labels, visible)
            reviewed, locked = apply_guide(path, "a", labels, visible)
            self.assertTrue(reviewed[4, 4] and locked[4, 4] and labels[4, 4] == 2)
            self.assertFalse(reviewed[3, 3] or locked[3, 3] or labels[3, 3])
            polygon["points"][0] = [-1, 0]
            path.write_text(json.dumps(record))
            self.assertRaises(ValueError, apply_guide, path, "a", labels, visible)

    def test_model_integrity(self):
        with TemporaryDirectory() as temp:
            self.assertRaises(ValueError, verified, temp, "parts")
            (Path(temp) / "depth.onnx").write_bytes(b"truncated")
            self.assertRaises(ValueError, verified, temp, "depth")

    def test_screen(self):
        rng = np.random.default_rng(201)
        stack = Stack(*(rng.random((36, 43, n), dtype=np.float32) for n in (3, 3, 3, 4)))
        stack.flat[0] = 1
        stack.flat[1] = 0
        original = stack.composite()
        separate_reflections(stack)
        np.testing.assert_allclose(stack.composite(), original, atol=3e-7)
        self.assertFalse(np.ptp(stack.highlight, axis=2).any())
        self.assertTrue(stack.shadow.min() >= 0 and stack.shadow.max() <= 1)
        self.assertEqual(
            outline_ratio(
                {"source_sha256": "a", "ink_width_per_1000": {"outline": 1}},
                [{"source_sha256": "b", "ink_width_per_1000": {"outline": 6}}],
            ),
            (1.2, 1),
        )

    def test_study(self):
        base = {"source_sha256": "a", "materials": {"skin": {"glare_p90": 1.0}}}
        ref = {
            "schema": "paint-study-1",
            "source_sha256": "b",
            "materials": {"skin": {"glare_p90": 3.0, "shade_p90": 2.0}},
        }
        with TemporaryDirectory() as temp:
            path = Path(temp) / "study.json"
            path.write_text(json.dumps(ref))
            refs = read_studies([path, path])
            self.assertEqual(detail_floor(base, [base] + refs, "skin", "glare"), (2.5, 1))
            self.assertEqual(detail_floor(base, refs, "metal", "glare"), (1.0, 0))

    @staticmethod
    def patch():
        zero = np.zeros((60, 84), np.float32)
        ids = np.ones_like(zero, np.int32)
        target = np.zeros_like(zero, bool)
        target[18:41, 27:58] = True
        rgb = np.full((60, 84, 3), 0.71, np.float32)
        return Patch(rgb, target, zero == 0, ids, ids, zero.copy(), zero.copy(), zero.copy(), zero, 5)

    def test_tone_and_guards(self):
        study = {"source_sha256": "a", "materials": {}}
        for action, direction in [("glare", 1), ("shade", -1)]:
            patch = self.patch()
            strip = np.s_[20:38, 39:44]
            patch.rgb[strip] += direction * 0.05
            layer = patch.highlight if direction == 1 else patch.shadow
            layer[strip] = 0.05
            patch.allowed[27:31] = False
            args = (patch, action, {1: "skin"}, study, [], True)
            svg, brush, weight, _ = tone(*args)
            self.assertIn("linearGradient", svg)
            self.assertGreater(weight.max(), 0.5)
            self.assertFalse(weight[27:31].any() or weight[~patch.target].any())
            self.assertTrue((direction * (patch.rgb - brush)[weight > 0.5] > 0).all())
            patch.allowed[:] = False
            self.assertRaises(Skip, tone, *args)

    def test_bridge_is_unique(self):
        patch = self.patch()
        patch.ink[29:32, 7:36] = 1
        patch.ink[29:32, 46:74] = 1
        patch.rgb[patch.ink > 0] = 0.18
        svg, paint, weight, _ = ink_bridge(patch)
        self.assertIn(" C", svg)
        self.assertTrue(weight[30, 40] > 0.95 and paint[30, 40, 0] < 0.2)
        self.assertFalse(weight[~patch.target].any())
        stack = Stack(
            patch.rgb.copy(),
            np.ones_like(patch.rgb),
            np.zeros_like(patch.rgb),
            np.zeros((*weight.shape, 4), np.float32),
        )
        update_stack(stack, np.s_[:, :], weight > 0, None, "ink", paint, weight)
        np.testing.assert_allclose(
            stack.composite(), patch.rgb + (paint - patch.rgb) * weight[..., None], atol=1e-6
        )
        patch.depth[:, 39:] = 0.5
        self.assertRaises(Skip, ink_bridge, patch)
        patch.depth[:] = 0
        patch.allowed[30, 40] = False
        self.assertRaises(Skip, ink_bridge, patch)

    def test_contour_vetoes(self):
        h, w = 240, 180
        alpha = np.zeros((h, w), np.uint8)
        alpha[12:-12, 28:-28] = 255
        ids = np.int32(alpha != 0)
        rgb = np.full((h, w, 3), 0.9, np.float32)
        depth = np.zeros_like(alpha, np.float32)
        self.assertFalse(contour_repair.traces(rgb, alpha, ids, depth))
        rgb[12:-12, 28:30] = np.random.default_rng(4).uniform(0.03, 0.63, (h - 24, 1, 1))
        found = contour_repair.traces(rgb, alpha, ids, depth)
        self.assertEqual(len(found), 1)
        self.assertFalse(contour_repair.traces(rgb, alpha, ids * 0, depth))
        depth[h // 2 :] = 0.35
        self.assertFalse(contour_repair.traces(rgb, alpha, ids, depth))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", nargs=2, type=Path, action="append", default=[], metavar=("SOURCE", "PASS_DIR")
    )
    args = parser.parse_args()
    tests = unittest.main(argv=[sys.argv[0]], exit=False)
    if not tests.result.wasSuccessful():
        sys.exit(1)
    for source, folder in args.run:
        verify(source, folder)
