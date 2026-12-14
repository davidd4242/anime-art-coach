"""Local-only repair. Extract the untouched stack, anchor each crop, then paint through SVG."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import auto_ridges
import colour_field
import contour_repair
import cv2
import detail_protection
import dye_family
import eye_locator
import figure_parts
import foreign_pigment
import form_color
import form_pose
import form_study
import hair_flow
import hair_gradient
import hair_islands
import hair_material
import illustration_models
import local_colour
import lock_pigment
import numpy as np
import paint_planes
import pigment_edge
import pigment_review
import stroke_context
import studio_models
from colorfix import load_source, to_lab
from eye_study import study_windows
from layers import light_direction
from paint_study import gray, measure, outline_ratio, read_studies, separate_reflections
from PIL import Image, ImageDraw
from redraw import analyze
from scene import analysis_plate, canvas_mode, visible_rgb
from studio_grid import PART_NAMES, Grid, apply_guide, atlas, expand, slices
from svg_repair import Patch, Skip, ink_bridge, tone


def write_json(path, record):
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def plate_for_models(rgb, alpha):
    im = Image.fromarray(np.uint8(np.rint(rgb * 255)))
    if alpha is not None:
        back = Image.new("RGB", im.size, "#eeeeee")
        back.paste(im, mask=Image.fromarray(alpha))
        return back
    return im


def targets(src, alpha, grid, fixes, ids, depth, groups, reviewed):
    if fixes:
        return [(kind, grid.box(addr), None, addr) for kind, addr in fixes], None
    mask, _, count, selected = auto_ridges.paired_mask(src, alpha)
    total, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    jobs = []
    for i in range(1, total):
        x, y, w, h, _ = map(int, stats[i])
        box = (x, y, x + w, y + h)
        # Locate every candidate on the same grid used by manual addressing.
        region = labels[slices(box)] == i
        yy, xx = np.nonzero(region)
        anchor = np.argmin((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
        jobs.append(("glare", box, region, grid.locate(x + int(xx[anchor]), y + int(yy[anchor]))))
    edges = contour_repair.traces(src, alpha, ids, depth, groups, reviewed)
    for edge in edges:
        x, y = map(int, edge.path[len(edge.path) // 2])
        jobs.append(("contour", edge.box, edge, grid.locate(x, y)))
    return jobs, {"ridge_candidates": count, "paired_ridges": selected, "noisy_contours": len(edges)}


def annotated_crop(grid_image, crop, box):
    proof = grid_image.crop(crop)
    x, y, r, b = box
    zoom = max(1, min(3, 1600 // max(proof.size)))
    proof = proof.resize((proof.width * zoom, proof.height * zoom), Image.Resampling.NEAREST)
    ImageDraw.Draw(proof).rectangle(
        (zoom * (x - crop[0]), zoom * (y - crop[1]), zoom * (r - crop[0]) - 1, zoom * (b - crop[1]) - 1),
        outline="#ce4552",
        width=2,
    )
    return proof


def update_stack(stack, sl, hit, edited, action, brush, opacity):
    """Encode the accepted paint in the corresponding layers without changing adjacent pixels."""
    lines = stack.lines[sl]
    if action in ("ink", "contour"):
        old = lines[hit]
        t = opacity[hit, None]
        alpha = t + (1 - t) * old[:, 3:]
        pigment = (brush[hit] * t + old[:, :3] * old[:, 3:] * (1 - t)) / alpha
        lines[hit] = np.column_stack((pigment, alpha))
        return
    a = lines[hit, 3:]
    value = edited[hit]
    if action in colour_field.ACTIONS:
        # A fine isolated streak can be in the estimated ink itself. Only
        # solve the part of its pigment that cannot be represented below it.
        lines[hit, :3] = np.clip(
            lines[hit, :3], (value - 1.0 + a) / np.maximum(a, 1e-7), value / np.maximum(a, 1e-7)
        )
    paint = np.clip(np.divide(value - lines[hit, :3] * a, 1.0 - a, out=value.copy(), where=a < 1.0), 0, 1)
    base = stack.flat[sl][hit]
    diffuse = np.minimum(paint, base)
    stack.shadow[sl][hit] = np.divide(diffuse, base, out=np.ones_like(base), where=base > 0)
    stack.highlight[sl][hit] = np.divide(
        paint - diffuse, 1 - diffuse, out=np.zeros_like(base), where=diffuse < 1
    )


def protection_masks(
    source, src, alpha, geometry, depth, labels, opaque, visible, explicit, locked, *, automatic=False
):
    """Guard all reviewed marks. Only the contour brush may approach the alpha edge."""
    protected = ~visible | geometry.eyes | locked
    protected |= np.isin(labels, [PART_NAMES.index(n) for n in ("eyewear", "face", "eye", "ornament")])
    protected |= np.isin(
        geometry.gmap,
        [i for i, m in geometry.materials.items() if m in ("metal", "gem", "eyes", "leather_glossy")],
    )
    for weight in (
        explicit,
        None if automatic else detail_protection.reviewed_mask(src, alpha),
        None if automatic else detail_protection.previous_result_mask(source, opaque.shape),
    ):
        if weight is not None:
            protected |= weight > 0
    edge_protected = protected.copy()
    if alpha is not None:
        edge_protected |= alpha < 64
    protected |= ~opaque | (geometry.protect >= 0.95)
    # A depth discontinuity is a veto, not a signal to brighten a pixel.
    kernel = np.ones((5, 5), np.uint8)
    discontinuity = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel) > 0.055
    protected |= discontinuity
    return protected, edge_protected


def locate_job(number, action, box, selection, address, grid, padding, ids, protected, edge_protected):
    """Resolve an image-space job and verify its anchor before using crop-local coordinates."""
    size = (grid.width, grid.height)
    crop = expand(box, size, padding)
    x, y, r, b = box
    u, v, end_x, end_y = crop
    loc = (x - u, y - v, r - u, b - v)
    sl = slices(crop)
    target = np.zeros(ids[sl].shape, bool)
    if action in (*form_color.MODES, *local_colour.ACTIONS):
        target[slices(loc)] = selection.mask()
    elif action == "contour":
        target[slices(loc)] = selection.mask()
        # Only the outline brush may touch antialiased edges. Depth and part
        # evidence is sampled inward along the trace, never from the backdrop.
        protected[sl][target] = edge_protected[sl][target]
    else:
        target[slices(loc)] = selection if selection is not None else True
    if selection is not None:
        cell = grid.box(address)
        if not target[
            slices((max(0, cell[0] - u), max(0, cell[1] - v), max(0, cell[2] - u), max(0, cell[3] - v)))
        ].any():
            raise RuntimeError("Grid anchor missed the target")
    entries = np.unique(ids[sl][target])
    rec = {
        "action": action,
        "address": address,
        "box": box,
        "crop": crop,
        "local_box": loc,
        "margin_px": [x - u, y - v, end_x - r, end_y - b],
        "cells": [
            cell
            for cell, (l, t, right, bottom) in grid.cells()
            if l < r and t < b and right > x and bottom > y
        ],
        "part_ids": [int(i) for i in entries if i],
        "changed_pixels": 0,
        "folder": f"patches/{number:03d}",
    }
    return rec, target, sl


def write_patch(folder, rec, patch, svg, brush, opacity, strength, sl, original, result, changed, stack):
    """Quantize opacity once, so the saved SVG and mask reproduce every accepted pixel."""
    (folder / "repair.svg").write_text(svg, encoding="utf-8")
    allowed = patch.target & patch.allowed
    mask = np.uint8(np.rint(255 * np.clip(opacity * strength, 0, 1) * allowed))
    weight = mask.astype(np.float32) / 255
    edited = patch.rgb + weight[..., None] * (brush - patch.rgb)
    pixels = np.uint8(np.rint(np.clip(edited, 0, 1) * 255))
    hit = allowed & np.any(pixels != original[sl], axis=2)
    # A nonzero fractional stroke may quantize back to its original RGB.
    # Zero such coverage before a later brush legitimately touches that pixel.
    # Every rasterized correction then has exactly one owner in the ORA.
    mask[~hit] = 0
    paths = re.findall(r' d="([^"]+)"', svg)
    rec["vector"] = {
        "paths": len(paths),
        "cubic_segments": sum(d.count("C") for d in paths),
        "line_segments": sum(len(re.findall("[LlHhVv]", d)) for d in paths),
        "partial_pixels": int(np.sum((mask > 0) & (mask < 255))),
    }
    Image.fromarray(mask).save(folder / "opacity.png")
    result[sl][hit] = pixels[hit]
    changed[sl] |= hit
    update_stack(stack, sl, hit, edited, rec["action"], brush, weight)
    rec.update(status="applied" if hit.any() else "unchanged", changed_pixels=int(hit.sum()))


def run(
    source,
    directory,
    *,
    models=studio_models.DEFAULT,
    padding=0.25,
    fixes=(),
    references=(),
    protect=None,
    study_only=False,
    strength=1.0,
    part_guide=None,
    eye_boxes=(),
    auto_eyes=False,
    form_analysis=False,
    form_guide=None,
    auto_form=False,
    auto_paint=False,
    colour_only=False,
    pale_insets=False,
    shadow_style=None,
):
    start = time.perf_counter()
    source, directory = Path(source), Path(directory)
    if not 0.2 < padding <= 2 or not 0 <= strength <= 1:
        raise ValueError("Use padding in (0.20, 2] and strength in [0, 1]")
    if study_only and fixes:
        raise ValueError("Study only cannot be combined with a repair request")
    if pale_insets and not colour_only:
        raise ValueError("--pale-insets requires --colour-only")
    if colour_only:
        if auto_paint or shadow_style is not None:
            raise ValueError("--colour-only excludes automatic lighting and --shadow-style")
        auto_paint = True
    if auto_paint:
        if part_guide or form_guide or auto_form or eye_boxes or protect or references or fixes:
            raise ValueError(
                "--auto-paint and --colour-only take the untouched source alone. Remove guides, references and boxes."
            )
        auto_form = auto_eyes = True
    form_analysis = form_analysis or form_guide is not None or auto_form
    if auto_form and form_guide is not None:
        raise ValueError("Choose --form-guide or --auto-form")
    if fixes and (form_guide or auto_form):
        raise ValueError("Use a separate pass for --fix and form painting")
    if shadow_style is not None and not (form_guide or auto_form):
        raise ValueError("Choose --form-guide or --auto-form to apply --shadow-style")
    shadow_style = shadow_style or "hybrid"
    if shadow_style not in form_color.STYLES:
        raise ValueError("Unknown shadow style")
    if auto_paint:
        model_files = {k: illustration_models.verified(models, k) for k in illustration_models.MODELS}
        model_files["depth"] = studio_models.verified(models, "depth")
        pose_path = model_files["anime_pose"]
        used_models = {"depth": studio_models.MODELS["depth"], **illustration_models.MODELS}
    else:
        pose_path = form_pose.model_path(models) if form_analysis else None
        model_files = {k: studio_models.verified(models, k) for k in studio_models.MODELS}
        used_models = studio_models.MODELS
    eye_files = eye_locator.verified_files(models) if auto_eyes else {}
    studies = read_studies(references)
    master, alpha = load_source(source)
    # The decomposition plate extends edges. Every other analysis branch,
    # including folds, crossings, sampling and colour proposals, receives
    # the same visible values irrespective of unassociated hidden RGB.
    src = visible_rgb(master, alpha)
    size = src.shape[1::-1]
    grid = Grid(*size)
    for addr in eye_boxes:
        grid.box(addr)
    for kind, addr in fixes:
        if kind not in ("glare", "shade", "ink"):
            raise ValueError(f"Unknown repair {kind}. Choose glare, shade or ink.")
        grid.box(addr)
    explicit = detail_protection.read_mask(protect, src.shape[:2]) if protect else None
    digest = detail_protection.file_digest(source)
    paint_plan = form_color.read_guide(form_guide, digest, size)
    if part_guide is not None:
        guide = json.loads(Path(part_guide).read_text(encoding="utf-8"))
        if not isinstance(guide, dict) or guide.get("source_sha256") != digest:
            raise ValueError("Part guide belongs to a different source")
    directory.mkdir(exist_ok=False, parents=True)
    mode = canvas_mode(src, alpha)
    plate = analysis_plate(src, alpha) if mode == "transparent" else src
    preview = plate_for_models(src, alpha)
    opaque = np.ones(src.shape[:2], bool) if alpha is None else alpha >= 245
    geometry = analyze(plate, mode, alpha, None, 1.0, True)
    visible = geometry.sil.copy() if mode == "paper" else np.ones_like(opaque)
    if alpha is not None:
        visible &= alpha >= 32

    # No white balance, denoise or daily rendering pass before local repairs.
    stack = geometry.decompose(plate)
    separate_reflections(stack)
    layers = directory / "original_layers"
    layers.mkdir()
    if geometry.gmap.max() > 65535:
        raise ValueError("Too many fill groups for a 16-bit index map")
    Image.fromarray(np.uint16(geometry.gmap)).save(layers / "fill_id.png")
    write_json(layers / "fills.json", {int(g): m for g, m in geometry.materials.items()})
    depth = studio_models.depth(model_files["depth"], preview, visible)
    Image.fromarray(np.uint16(np.rint(depth * 65535))).save(layers / "layer_depth.png")
    roles = None
    boundary_rgb = None

    pose = None
    fringe = None
    if auto_paint:
        lab = to_lab(src)
        stains = foreign_pigment.evidence(src, lab, stack.lines[..., 3], depth, visible & opaque, grid)
        proxy, repeat_pixels = stroke_context.structure_plate(src, lab, visible & opaque)
        corroborated = foreign_pigment.analysis_fields(stains)
        draft = src if proxy is None else proxy
        reference = foreign_pigment.for_parsing(
            preview if proxy is None else plate_for_models(proxy, alpha), corroborated
        )
        boundary_rgb = foreign_pigment.for_locks(draft, corroborated) if corroborated else proxy
        del draft, proxy
        labels, confidence, semantic, votes, pose, parsing = figure_parts.parse(
            reference, visible, stack.lines[..., 3], depth, model_files, grid
        )
        parsing["isolated_colour_candidates"] = len(stains)
        parsing["analysis_only_reference_pixels"] = int(sum(c.mask().sum() for c in corroborated))
        parsing["analysis_only_pattern_pixels"] = repeat_pixels
        joined = hair_material.bridge(labels, stack.lines[..., 3], lab, depth)
        continuity = hair_flow.recover(labels, lab, stack.lines[..., 3], opaque & visible)
        parsing["hair_recovered_pixels"] = int(continuity.sum())
        Image.fromarray(continuity).save(directory / "hair_recovered.png")
        joined |= continuity
        labels[joined] = PART_NAMES.index("hair")
        confidence[joined] = 0.76
        parsing["hair_continuation_pixels"] = int(joined.sum())
        Image.fromarray(joined).save(directory / "hair_continuation.png")
        fringe = pigment_edge.find(src, labels, stack.lines[..., 3], opaque)
        repairs = hair_islands.reassign(lab, labels, confidence, opaque, stack.lines[..., 3])
        hair = (labels == PART_NAMES.index("hair")) & opaque
        family = dye_family.measure(src, hair)
        parsing["dye_family"] = family.describe() if family else None
        roles = hair_material.analyse(src, lab, hair, family=family)
        parsing["white_pigment_pixels"] = int((roles == hair_material.PALE).sum())
        parsing["grouped_reflection_pixels"] = int((roles == hair_material.GROUP).sum())
        parsing["diffuse_reassigned_pixels"] = hair_material.regroup(stack, roles)
        del lab
        parsing["edge_refinement_pixels"] = int(fringe.sum())
        Image.fromarray(fringe).save(directory / "edge_fringe.png")
        Image.fromarray(semantic).save(directory / "semantic.png")
        Image.fromarray(votes).save(directory / "votes.png")
    else:
        labels, confidence = studio_models.parts(model_files["parts"], preview, visible)
    light, certainty = light_direction(stack, geometry.gmap)
    reviewed = np.zeros_like(visible)
    locked = np.zeros_like(visible)
    if part_guide is not None:
        _, auto_parts, auto_image = atlas(preview, labels, confidence, visible, depth, grid)
        auto_image.save(directory / "parts_auto.png")
        write_json(directory / "parts_auto.json", auto_parts)
        reviewed, locked = apply_guide(part_guide, digest, labels, visible)
    ids, parts, chart = atlas(preview, labels, confidence, visible, depth, grid, reviewed)
    study = measure(stack, geometry, opaque & visible, digest, labels, reviewed)
    write_json(directory / "study.json", study)
    ratio, outline_refs = outline_ratio(study, studies)
    part_names = {p["id"]: p["part"] for p in parts}
    chart.save(directory / "parts.png")
    Image.fromarray(ids).save(directory / "parts_id.png")
    grid_image = grid.draw(preview)
    grid_image.save(directory / "grid.png")
    write_json(
        directory / "parts.json",
        {
            "size": size,
            "source_sha256": digest,
            "parts": parts,
            "unassigned_visible": int(np.sum(visible & (ids == 0))),
            "grid": {
                "major": dict(grid.cells()),
                "subdivisions": [4, 4],
                "origin": "top-left; right/bottom exclusive",
            },
        },
    )

    detected = eye_locator.locate(preview, eye_files) if auto_eyes else []
    eye_guard, studies_of_eyes = study_windows(
        src, grid, eye_boxes, parts, directory, padding, alpha, detected
    )
    if auto_eyes:
        eye_locator.draw_evidence(preview, studies_of_eyes).save(directory / "eye_locations.png")
    locked |= eye_guard
    protected, edge_protected = protection_masks(
        source, src, alpha, geometry, depth, labels, opaque, visible, explicit, locked, automatic=auto_paint
    )

    if auto_paint:
        # Measured short reflections are part of the source. A generic glare
        # brush must not undo their classification in the lighting mode.
        protected |= roles == hair_material.GROUP
        edge_protected |= roles == hair_material.GROUP
    jobs, detection = (
        ([], None)
        if study_only or colour_only
        else targets(src, alpha, grid, fixes, ids, depth, geometry.gmap, reviewed)
    )
    form_info = None
    if form_analysis:
        support = visible if alpha is None else alpha >= 128
        plans, lock_ids, swatches, form_info, advisory, tracks, surface = form_study.study(
            directory,
            paint_plan,
            digest,
            pose_path,
            grid,
            preview,
            src,
            support,
            ids,
            part_names,
            depth,
            stack.lines[..., 3],
            protected,
            auto_form,
            reviewed,
            illustration_pose=pose,
            fringe=fringe,
            illumination=light if certainty >= 0.20 else (0, -1),
            material=roles,
            boundary_rgb=boundary_rgb,
        )
        if auto_paint:
            original_ink = stack.lines[..., 3].copy()
            # A pastel-to-red sliver can fool the generic gem classifier.
            # For gradients this exception still requires native hair votes.
            # Small colour fields have independent, support-limited guards.
            gem = np.isin(geometry.gmap, [i for i, kind in geometry.materials.items() if kind == "gem"])
            eligible = (
                gem
                & (semantic == 3)
                & (votes >= 3)
                & ~locked
                & ~geometry.eyes
                & (labels == PART_NAMES.index("hair"))
            )
            # Classify colour, illumination and layer edges independently.
            # All evidence is measured on the input before the first stroke.
            lab = to_lab(src)
            # A conservative eye window can contain the overlying fringe.
            # It still vetoes ALL writeback, but hair remains observable.
            read_area = opaque & visible & ((labels == PART_NAMES.index("hair")) | (~locked & ~geometry.eyes))
            parsing["hair_read_inside_eye_guard"] = int(np.sum(read_area & (locked | geometry.eyes)))
            planes = paint_planes.read(
                lab,
                ids,
                parts,
                read_area,
                original_ink,
                roles,
                screen=stack.highlight.max(2),
                face_windows=paint_planes.eye_margins(opaque & visible & eye_guard, studies_of_eyes),
            )
            lock_marks, dye_zones, dye_samples = lock_pigment.inspect(
                src,
                lab,
                ids,
                lock_ids,
                tracks,
                surface[0],
                surface[1],
                roles,
                original_ink,
                read_area,
                depth,
                grid,
                planes.strokes,
                stains,
            )
            stains.extend(lock_marks)
            parsing["isolated_colour_candidates"] = len(stains)
            parsing["dye_zones"] = int(dye_zones.max())
            parsing["lock_colour_candidates"] = len(lock_marks)
            colour_jobs, colour_allowed, colour_info = local_colour.plan(
                src,
                ids,
                parts,
                depth,
                original_ink,
                grid,
                lock_ids,
                tracks,
                protected,
                edge_protected,
                opaque,
                votes,
                fringe,
                surface,
                eligible,
                receivers=repairs,
                stains=stains,
                pose=pose,
                safe=~locked & ~geometry.eyes & visible,
                alpha=alpha if alpha is not None else np.full(ids.shape, 255, np.uint8),
                roles=roles,
                family=family,
                evidence=planes,
                lab=lab,
                colour_only=colour_only,
                pale_insets=pale_insets,
            )
            colour_jobs, veto, state, decisions = pigment_review.assess(
                colour_jobs, planes, lab, ids, original_ink, depth, roles, parts
            )
            # Other brushes can have a wider antialias footprint than
            # the compact mark that triggered the veto.
            dye_guard = lock_pigment.guard(lock_marks, dye_zones, lock_ids, surface[1])
            # A motif can cross a highlight outside the dye sampling
            # zone. Protect its footprint independently of donor validity.
            inlay_guard = np.zeros_like(dye_guard)
            parsing["inlay_guard_pixels"] = stroke_context.protect_inlays(
                lab, ids, read_area, colour_jobs, planes.strokes, inlay_guard
            )
            line_guard = dye_guard | inlay_guard
            veto |= line_guard
            state[line_guard & (state == 1)] = 3
            del lab
            colour_allowed &= ~veto
            protected |= veto
            edge_protected |= veto
            conflicts = hair_material.export(directory / "form", preview, roles, colour_jobs, veto=line_guard)
            form_info["observed_glints"] = hair_material.observed_paths(directory / "form", src, roles, grid)
            parsing["line_candidate_pixels"] = int(conflicts.sum())
            parsing["line_reassigned_pixels"] = hair_material.regroup(stack, roles, conflicts)
            destination = directory / "paint"
            destination.mkdir()
            Image.fromarray(dye_zones).save(destination / "dye_zone_id.png")
            Image.fromarray(dye_guard).save(destination / "dye_guard.png")
            Image.fromarray(inlay_guard).save(destination / "inlay_guard.png")
            write_json(destination / "dye_samples.json", dye_samples)
            del dye_zones, dye_guard, inlay_guard, line_guard
            if not colour_only:
                material_summary = paint_planes.export(
                    destination, stack, planes, parts, state, conflicts, roles, preview
                )
            write_json(directory / "surfaces.json", parsing)
            # Retain measured source glints. Never turn a review into a
            # lighting stroke or a generic contour fix.
            detail_mask = (planes.light >= 128) | (planes.edge >= 128)
            form_guard = protected | (roles == hair_material.GROUP) | conflicts | detail_mask
            protected |= detail_mask
            Image.fromarray(form_guard).save(directory / "form" / "light_protected.png")
            Image.fromarray(~colour_allowed).save(directory / "colour_protected.png")
            if not study_only:
                # Execute sources of colour evidence first, so a new stroke
                # cannot claim an existing blemish or override its repair.
                jobs = colour_jobs + jobs
        if study_only:
            form_info["applied_plan"] = "analysis"
        elif colour_only:
            form_info["applied_plan"] = "colour_only"
        else:
            jobs.extend(plans)
    stack.write(layers, alpha, master)
    original = np.uint8(np.rint(master * 255))
    result = original.copy()
    changed = np.zeros_like(opaque)
    records = []
    radius = max(3, round(min(size) * 0.006))
    # Plan before painting. All reference colours come from the unedited source.
    for number, (action, box, selection, address) in enumerate(jobs, 1):
        rec, target, sl = locate_job(
            number, action, box, selection, address, grid, padding, ids, protected, edge_protected
        )
        if action == "foreign_pigment":
            rec["preflight_id"] = selection.info["preflight_id"]
        crop = rec["crop"]
        records.append(rec)
        folder = directory / rec["folder"]
        folder.mkdir(parents=True)
        before = original[sl] if alpha is None else np.dstack((original[sl], alpha[sl]))
        Image.fromarray(before).save(folder / "before.png")
        annotated_crop(grid_image, crop, box).save(folder / "location.png")
        Image.fromarray(target).save(folder / "target.png")
        diffuse = stack.flat[sl] * stack.shadow[sl]
        patch = Patch(
            src[sl],
            target,
            ~protected[sl] & ~changed[sl],
            geometry.gmap[sl],
            ids[sl],
            stack.lines[sl][..., 3],
            gray(stack.flat[sl] - diffuse),
            gray((1 - diffuse) * stack.highlight[sl]),
            depth[sl],
            radius,
        )
        try:
            if action in local_colour.ACTIONS:
                patch.allowed = colour_allowed[sl] & ~changed[sl]
                if action == "gradient":
                    svg, brush, opacity, info = hair_gradient.paint(
                        patch, selection, crop[:2], rec["local_box"]
                    )
                elif action in colour_field.ACTIONS:
                    svg, brush, opacity, info = colour_field.paint(patch, selection, rec["local_box"])
                else:
                    patch.allowed &= ~edge_protected[sl]
                    svg, brush, opacity, info = local_colour.paint(patch, selection, rec["local_box"])
                rec["colour_id"] = f"C{number:02d}"
                # Only the approved colour pixels have this narrower guard.
                protected[sl][target & patch.allowed] = False
            elif action in form_color.MODES:
                # Provisional side-locks can reject cloth changes but never authorize colour.
                patch.allowed &= ~advisory[sl]
                if auto_paint:
                    patch.allowed &= ~form_guard[sl]
                    if action == "highlight":
                        patch.allowed &= roles[sl] != hair_material.PALE
                rec.update(stroke_id=selection.spec["id"], pin=selection.spec["pin"])
                svg, brush, opacity, info = form_color.paint(
                    patch, selection, np.array(crop[:2]), part_names, lock_ids[sl], swatches, shadow_style
                )
            elif action == "contour":
                if auto_paint:
                    patch.allowed &= ~detail_mask[sl]
                svg, brush, opacity, info = contour_repair.stroke(selection, patch, np.array(crop[:2]), ratio)
                info.update(reference_count=outline_refs, outline_ratio=round(ratio, 4))
            elif action == "ink":
                svg, brush, opacity, info = ink_bridge(patch)
            else:
                svg, brush, opacity, info = tone(
                    patch,
                    action,
                    geometry.materials,
                    study,
                    studies,
                    automatic=selection is not None,
                    part_names=part_names,
                )
        except Skip as err:
            rec.update(status="review", reason=str(err))
            continue
        rec.update(info)
        write_patch(folder, rec, patch, svg, brush, opacity, strength, sl, original, result, changed, stack)
    draw = ImageDraw.Draw(grid_image)
    for rec in records:
        l, t, r, b = rec["box"]
        draw.rectangle((l, t, r - 1, b - 1), outline="#d73643", width=max(1, min(size) // 670))
    grid_image.save(directory / "targets.png")
    # Export all same-location comparisons from the final canvas, even for overlapping crops.
    final = result if alpha is None else np.dstack((result, alpha))
    for rec in records:
        Image.fromarray(final[slices(rec["crop"])]).save(directory / rec["folder"] / "after.png")
    if np.any(changed & protected) or not np.array_equal(result[~changed], original[~changed]):
        raise RuntimeError("Local writeback escaped its mask")
    if auto_paint:
        foreign_pigment.finish_checks(colour_info["preflight"], decisions, records)
        colour_pixels = local_colour.finish(
            directory, colour_info, ids, parts, src, final, original_ink, (votes >= 2) & opaque, records
        )
        write_json(directory / "colours.json", colour_info)
    if form_analysis:
        form_study.finish(directory, records, preview, original, final, form_info)
    if auto_paint:
        if colour_only:
            material_summary = paint_planes.export(
                destination, stack, planes, parts, state, conflicts, roles, preview, original, changed
            )
        write_json(destination / "preflight.json", colour_info["preflight"])
        write_json(destination / "decisions.json", decisions)
        write_json(destination / "palette.json", planes.palette)
        material_summary["candidates"] = {
            status: sum(r["status"] == status for r in decisions) for status in ("repair", "review", "keep")
        }
        write_json(destination / "summary.json", material_summary)
        del planes
        hair_material.regroup(stack, roles, conflicts)
    stack.write(directory, alpha, master)
    Image.fromarray(final).save(directory / "result.png")
    Image.fromarray(protected).save(directory / "protected.png")
    Image.fromarray(changed).save(directory / "change_mask.png")
    report = {
        "checkpoint": "studio-svg-3" if form_analysis else "studio-svg-2",
        "size": size,
        "canvas": mode,
        "source_sha256": digest,
        "source_alpha": alpha is not None,
        "depth": "relative inverse depth; brighter is closer",
        "models": {
            k: {"repo": v[0], "revision": v[1], "sha256": v[2]}
            for k, v in (used_models | (eye_locator.EYE_MODELS if auto_eyes else {})).items()
        },
        "params": {
            "study_only": study_only,
            "auto_eyes": auto_eyes,
            "strength": strength,
            "padding_per_side": padding,
            "references": [s["source_sha256"] for s in studies],
            "part_guide_sha256": detail_protection.file_digest(part_guide) if part_guide else None,
            "protection_sha256": detail_protection.file_digest(protect) if protect else None,
        },
        "light_to_source_xy": light.tolist(),
        "light_confidence": certainty,
        "detection": detection,
        "eye_windows": len(studies_of_eyes),
        "patches": records,
        "changed_pixels": int(changed.sum()),
        "seconds": round(time.perf_counter() - start, 2),
    }
    if auto_paint:
        report["checkpoint"] = "studio-svg-11"
        report["paint"] = material_summary
        report["params"]["auto_paint"] = True
        if colour_only:
            report["params"]["colour_only"] = True
            report["params"]["pale_insets"] = pale_insets
        report["parsing"] = parsing
        report["colour_pixels"] = colour_pixels
    if form_info:
        report["form"] = form_info
        report["params"]["shadow_style"] = None if colour_only else shadow_style
        report["params"]["form_guide_sha256"] = (
            detail_protection.file_digest(Path(form_guide)) if form_guide else None
        )
        report["seconds"] = round(time.perf_counter() - start, 2)
    write_json(directory / "report.json", report)
    print(f"Studio: {len(jobs)} crops, {changed.sum()} changed pixels -> {directory}")
    return directory / "result.png"
