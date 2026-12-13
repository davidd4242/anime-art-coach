"""Prepare hash-bound inputs for generation and verify the observation package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import mapping, plan, reshape_rgba
from .guides import board, detail_metrics, prepare_prompt, swatches
from .observe import digest, models_at, observe, read, save, write
from .pieces import extract
from .pigments import colour_index, measure
from .proportion import body_measures


def prepare(
    source, folder, model_dir, *, style=None, observations=None, strength=1.0, profile="reference", scene=None
):
    source = Path(source)
    folder = Path(folder)
    if not 0 <= strength <= 1.18:
        raise ValueError("Guide strength must be in [0,1.18]")
    if profile not in ("reference", "gentle"):
        raise ValueError("Invalid profile")
    notes = read(observations) if observations else None
    if notes and notes.get("source_sha256") != digest(source):
        raise ValueError("Mismatched observations")
    if style and digest(source) == digest(style):
        raise ValueError("Use different sources for character and style")
    models = models_at(model_dir)
    folder.mkdir(exist_ok=False, parents=True)
    if notes:
        write(folder / "vision.json", notes)
    ref_info = None
    work = [("style", style), ("character", source)] if style else [("character", source)]
    for role, path in work:
        out = folder / role
        out.mkdir()
        master, raw, maps, info = observe(path, models)
        save(out / "working.png", raw)

        def show(arr):
            pic = Image.fromarray(arr)
            base = Image.new("RGB", pic.size, (250, 250, 252))
            base.paste(pic, mask=pic.getchannel("A"))
            return base

        plate = show(raw)
        plate.save(out / "plate.png")
        face = info["face"]
        if "box_xywh" in face:
            x, y, w, h = face["box_xywh"]
            roi = (
                max(0, int(x - 0.33 * w)),
                max(0, int(y - 0.55 * h)),
                min(raw.shape[1], int(x + 1.33 * w)),
                min(raw.shape[0], int(y + 1.2 * h)),
            )
            kx, ky = info["analysis_to_native"]
            crop = master.crop((int(roi[0] * kx), int(roi[1] * ky), int(roi[2] * kx), int(roi[3] * ky)))
            crop.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            show(np.asarray(crop)).save(out / "portrait.png")
        measure(raw, maps, info, out)
        save(out / "material_id.png", maps["labels"])
        save(out / "depth.png", np.uint16(np.clip(maps["depth"] * 65535, 0, 65535)))
        if role == "character":
            info["colors"] = colour_index(master, out)
        info["body"] = body_measures(info, raw, maps["labels"])
        if (
            ref_info
            and profile == "reference"
            and strength > 0
            and all(i["body"]["state"] == "measured" for i in (info, ref_info))
        ):
            from .native import maps as source_map

            g, grid = source_map(info, ref_info, notes or {"source_sha256": info["source_sha256"]}, strength)
        else:
            g = plan(info, ref_info, min(1, strength))
            grid = mapping(g)
            if ref_info and profile == "reference":
                g["body_fallback"] = "no safe full-body landmarks or strength zero"

        write(out / "geometry.json", g)
        selected = notes if role == "character" else None
        items = extract(master, raw, maps, info, out, grid, selected)
        detail_metrics(out, items)
        if role == "character":
            # The guide, face crop and all overlays sample the same inverse field.
            np.savez_compressed(out / "inverse_map.npz", x=grid[0], y=grid[1])
            if "eye_mid" in face:
                import cv2

                m, n = face["eye_mid"]
                radius = face["face_width"]
                iy, ix = np.unravel_index(np.argmin((grid[0] - m) ** 2 + (grid[1] - n) ** 2), grid[0].shape)
                tl = (max(0, ix - round(radius)), max(0, iy - round(radius)))
                br = (min(raw.shape[1], ix + round(radius)), min(raw.shape[0], iy + round(radius * 0.76)))
                rx, ry = info["analysis_to_native"]
                scale = min(rx, ry, 4)
                shape = (round((br[0] - tl[0]) * scale), round((br[1] - tl[1]) * scale))
                crop = np.s_[tl[1] : br[1], tl[0] : br[0]]
                local = [
                    (cv2.resize(arr[crop], shape, interpolation=cv2.INTER_LINEAR) + 0.5) * k - 0.5
                    for arr, k in zip(grid, [rx, ry], strict=True)
                ]
                bx = max(0, int(local[0].min()) - 2)
                by = max(0, int(local[1].min()) - 2)
                cut = master.crop((bx, by, int(local[0].max()) + 3, int(local[1].max()) + 3))
                face_image = reshape_rgba(np.array(cut), (local[0] - bx, local[1] - by))
                show(face_image).save(out / "face-guide.png")
            if ref_info:
                # The native master never uses the preview as texture input.
                from .native import native_fields, sample

                rendered = sample(master, tuple(native_fields(grid, master.size)))
                save(out / "source-fit.png", rendered)
                full = show(rendered)
                full.thumbnail((1500, 2500), Image.Resampling.LANCZOS)
                full.save(out / "source-fit-light.png")
                info["source_resamplings"] = 1
                del full, rendered
        with Image.open(out / "guide.png") as pic:
            show(np.array(pic)).save(out / "guide-light.png")
        board(out, items, info, selected)
        swatches(out, master, info)
        info["cutouts"] = len(items)
        write(out / "reading.json", info)
        if role == "style":
            ref_info = info
        del raw, maps, master, grid
    mode = "transfer" if style else "protect"
    request = prepare_prompt(folder, mode, info, ref_info, notes)
    if scene:
        from .occlusion import separate

        graph = separate(source, scene, folder / "original-layers")
        request["occlusion_file"] = "original-layers/relations.json"
        request["occlusion_edges"] = graph["relations"]
        constraints = read(folder / request["occlusion_file"])
        request["front_before_back"] = [[e["front"], e["back"]] for e in constraints]
        request["brief"] += "\nVisible layer order, front over back. Do not draw speculative hidden pixels.\n"
        request["brief"] += "\n".join(
            e["front"] + " > " + e["back"] + "  " + e.get("evidence", "") for e in constraints
        )
        write(folder / "generation.json", request)
    write(
        folder / "manifest.json",
        {
            "version": 1,
            "mode": mode,
            "files": {
                p.relative_to(folder).as_posix(): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()
            },
        },
    )
    return request


def verify(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for name, sha in manifest["files"].items():
        p = folder / name
        if p.is_symlink() or not p.resolve().is_relative_to(folder.resolve()) or digest(p) != sha:
            raise ValueError("Preparation package changed: " + name)
    info = read(folder / "character/reading.json")
    if read(folder / "generation.json")["character_sha256"] != info["source_sha256"]:
        raise ValueError("Mismatched generation brief")
    return info
