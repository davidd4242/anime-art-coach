"""Source-bound, spatially local layer relationships over an existing inventory."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_grid import expand

from . import (
    adaptive_order,
    boundary_review,
    hidden_curves,
    layer_anatomy,
    layer_archive,
    layer_order,
    layer_vision,
    material_ownership,
    reading_review,
    scene_pass,
    semantic_pass,
    semantic_split,
)
from . import visible_parts as vp
from .observe import digest, read, save, write
from .reading_views import FAMILY_COLOURS

LEGACY = "local-surfaces-1"
VERSION = "local-surfaces-2"
FILES = (
    "owner.png",
    "material.png",
    "flags.png",
    "protect.png",
    "carrier_hint.png",
    "surfaces.json",
    "relations.json",
    "bridges.json",
    "continuations.svg",
    "overview.png",
    "relations.csv",
    "vision/decisions.json",
)


def _preview(view, owners, family, flags, rows, arcs):
    """A diagnostic map only. Thin marks refer to local boundaries, never a filled hidden part."""
    w, h = view.size
    k = min(1, 1800 / max(w, h))
    shape = round(h * k), round(w * k)
    colors = FAMILY_COLOURS[reading_review._project(family, shape)]
    m = reading_review._project(owners, shape)
    focus = reading_review._project(flags, shape)
    border = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), "u1")) > 0
    colors[border] = [78, 94, 112]
    colors[(focus & layer_anatomy.CHANGED) > 0] = [46, 144, 182]
    colors[(focus & layer_anatomy.BOUNDARY) > 0] = [212, 135, 32]
    colors[(focus & layer_anatomy.DISPUTED) > 0] = [177, 39, 81]
    image = Image.fromarray(colors)
    draw = ImageDraw.Draw(image)
    for arc in arcs:
        points = hidden_curves.sample(arc["hidden_cubic"], np.linspace(0, 1, 48)) * k
        draw.line([tuple(xy) for xy in points], fill="#00D9C4", width=3)
    for row in rows:
        if row.get("vision_card"):
            x, y = np.rint(np.array(row["banks"][0]) * k).astype(int)
            pos = (int(x), int(y))
            font = ImageFont.load_default(size=18)
            label = str(row["id"])
            a, b, c, d = draw.textbbox(pos, label, font=font, anchor="mm")
            draw.rounded_rectangle((a - 5, b - 4, c + 5, d + 4), radius=4, fill="#15364A")
            draw.text(pos, label, font=font, anchor="mm", fill="white")
    return image


def _record_relationships(nodes, rows):
    """Host links are descriptive. A printed/attached detail is not a new hidden surface."""
    hosts = defaultdict(Counter)
    for row in rows:
        if row["state"] == "attachment" and row["front"] is not None:
            hosts[row["front"]][row["back"]] += row["samples"]
    for item in nodes:
        item["attached_to"] = [
            {"surface": i, "boundary_samples": n} for i, n in hosts[item["id"]].most_common()
        ]


def _protection(view, flags, carrier, ownership):
    """Retain a native shadow warning even if one flank was split off.

    The changed surface no longer corroborates that warning, so it belongs
    only in the veto. It cannot become evidence for the visible paint below.
    """
    block = (flags & (layer_anatomy.CHANGED | layer_anatomy.DISPUTED | layer_anatomy.HIDDEN)) != 0
    block |= carrier == 2
    inherited = None
    if ownership is not None:
        block |= ownership.veto
        if np.any(flags & layer_anatomy.CHANGED):
            native = layer_anatomy.light_carriers(view, view["part_id"])
            inherited = (native == 2) & ~block
            block |= inherited
    return block, inherited


def _export(
    folder,
    view,
    owners,
    material,
    flags,
    rows,
    arcs,
    nodes,
    bones,
    splits,
    geometry,
    ora,
    ownership,
    boundaries,
    world=None,
):
    _record_relationships(nodes, rows)
    ownership.attach(nodes, owners)
    protected = layer_archive.guide_mask(owners.shape, arcs)
    flags[protected] |= layer_anatomy.HIDDEN
    layer_order.mark_seams(flags, owners, rows, max(2, round(view.width * 2.0)))
    carrier = layer_anatomy.light_carriers(view, owners)
    save(folder / "carrier_hint.png", carrier)
    block, inherited = _protection(view, flags, carrier, ownership)
    if boundaries is not None:
        block |= boundaries.veto
    if world is not None:
        block |= world.veto
    for name, plane in [
        ("owner", owners),
        ("material", material),
        ("flags", flags),
        ("protect", np.uint8(block) * 255),
    ]:
        save(folder / (name + ".png"), plane)
    write(
        folder / "surfaces.json",
        {
            "surfaces": nodes,
            "skeleton": bones,
            "new_surfaces": splits,
            "role_semantics": "Visible colour samples; underlying paint and blending modes are not known.",
        },
    )
    write(
        folder / "relations.json",
        {
            "contacts": rows,
            "hair_contacts": geometry["hair_contacts"],
            "scope": "Orders apply only at the indicated local seam. No global z-order.",
        },
    )
    write(folder / "bridges.json", arcs)
    layer_archive.save_paths(folder / "continuations.svg", view.size, arcs)
    _preview(view, owners, material, flags, rows, arcs).save(folder / "overview.png")
    with (folder / "relations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        table = csv.writer(f)
        table.writerow(
            [
                "id",
                "grid",
                "surface_A",
                "surface_B",
                "material_A",
                "material_B",
                "old_front",
                "front",
                "back",
                "state",
                "cue",
                "review",
                "evidence",
            ]
        )
        for r in rows:
            table.writerow(
                [
                    r["id"],
                    r["grid"],
                    *r["parts"],
                    *r["families"],
                    r["original_front"],
                    r["front"],
                    r["back"],
                    r["state"],
                    r["cue"],
                    int(r["review"]),
                    " / ".join(d["cue"] for d in r["evidence"]),
                ]
            )
    return (
        layer_archive.export(folder / "visible.ora", view, owners, nodes, arcs) if ora else None,
        {
            "lit": int(np.count_nonzero(carrier == 1)),
            "shade": int(np.count_nonzero(carrier == 2)),
            "inherited_shadow_veto_only": 0 if inherited is None else int(inherited.sum()),
        },
    )


def build(
    source,
    inspection,
    output,
    *,
    audit=None,
    ora=False,
    budget=3,
    model=None,
    port=11434,
    clothing_models=None,
    previous=None,
    refine=False,
    semantic_deck=None,
    ballot=None,
    scene_settings=None,
):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new layer directory")
    if model and not budget:
        raise ValueError("Set a positive review budget for local vision")
    if scene_settings is not None and (
        previous is None or model or budget or semantic_deck is not None or refine
    ):
        raise ValueError("One source-bound whole scene pass starts from an existing layer map")
    if (semantic_deck is None) != (ballot is None) or (
        semantic_deck is not None and (previous is None or refine or model or budget)
    ):
        raise ValueError(
            "Semantic review requires a saved scene, frozen cards, one ballot and no additional vision calls"
        )
    if refine:
        if previous is not None:
            raise ValueError("Choose a saved scene or a new one")
        output.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=output.parent, prefix=".initial-") as stage:
            scene = Path(stage) / "scene"
            build(source, inspection, scene, audit=audit, clothing_models=clothing_models, budget=0)
            return build(
                source, inspection, output, previous=scene, ora=ora, budget=budget, model=model, port=port
            )
    if previous is not None and (audit or clothing_models):
        raise ValueError("A saved scene already binds its audit and clothing opinion")
    view = reading_review.Reading(source, inspection)
    geometry = read(view.folder / "structure.json")
    landmarks = read(view.folder / "landmarks.json")
    audit_hash = digest(Path(audit) / "review.json") if audit else None
    secondary = reading_review.load_review(view, audit)["structure"] if audit else {}
    boundaries = None
    semantics = None
    world = None
    if previous is None:
        ownership = material_ownership.Ownership(clothing_models)
        family, owners, flags, splits, bones, limbs = layer_anatomy.analyse(
            view, landmarks, ownership=ownership
        )
        nodes = layer_anatomy.inventory(view, family, owners, splits, bones, limbs)
        del limbs
        arcs = hidden_curves.build(view, geometry, family, owners, bones)
        rows = layer_order.build(view, geometry, landmarks, family, owners, nodes, arcs, secondary)
    else:
        prior = LayerMap(view, previous)
        audit_hash = prior.report["review_sha256"]
        if scene_settings is not None:
            family, owners, flags, splits, bones, nodes, arcs, rows, ownership, boundaries, world = (
                scene_pass.evaluate(view, prior, landmarks, scene_settings)
            )
        elif semantic_deck is None:
            family, owners, flags, splits, bones, nodes, arcs, rows, ownership, boundaries = (
                boundary_review.refine(view, prior, landmarks)
            )
        else:
            family, owners, flags, splits, bones, nodes, arcs, rows, ownership, boundaries, semantics = (
                semantic_pass.evaluate(view, prior, landmarks, semantic_deck, ballot)
            )
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".layers-") as base:
        out = Path(base) / "result"
        out.mkdir()
        vision = layer_vision.run(view, owners, rows, out, budget=budget, model=model, port=port)
        cards = {item["id"]: item for item in vision["items"]}
        for row in rows:
            if row["id"] in cards:
                item = cards[row["id"]]
                row.update(vision_card=item["card"], vision_state=item["status"])
        layers, carriers = _export(
            out,
            view,
            owners,
            family,
            flags,
            rows,
            arcs,
            nodes,
            bones,
            splits,
            geometry,
            ora,
            ownership,
            boundaries,
            world,
        )
        ownership_report = ownership.save(out)
        extra = {}
        if boundaries is not None:
            extra["boundary_review"] = boundaries.save(out, view, owners, rows)
        if semantics is not None:
            extra["semantics"] = semantics.save(out)
        if world is not None:
            extra["world"] = world.save(out)
        version = boundary_review.VERSION if boundaries is not None else VERSION
        if semantics is not None:
            version = semantic_pass.VERSION
        if world is not None:
            version = extra["world"]["version"]
        files = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
        report = {
            "version": version,
            **extra,
            "read_only": True,
            "authorizes_edit": False,
            "size": list(view.size),
            "source_sha256": view.source_hash,
            "inspection_sha256": view.stamp,
            "review_sha256": audit_hash,
            "visibility": "native pixels only",
            "spatial_order": "local contacts by fine grid cell",
            "material_names": vp.FAMILIES,
            "flags": layer_anatomy.FLAGS,
            "ownership": ownership_report,
            "counts": {
                "surfaces": len(nodes),
                "split_surfaces": len(splits),
                "visible": int((view.image[:, :, 3] > 0).sum()),
                "changed_material": int(np.count_nonzero(family != view["material"])),
                "bridge_hypotheses": len(arcs),
                "contacts": len(rows),
                "resolved_from_unknown": sum(
                    r["original_front"] is None and r["front"] is not None for r in rows
                ),
                "withheld_old_order": sum(
                    r["original_front"] is not None and r["front"] is None for r in rows
                ),
                "orders": dict(Counter(r["state"] for r in rows)),
                "vision": dict(Counter(item["status"] for item in vision["items"])),
                "colour_layers": layers,
                "light_carriers": carriers,
                "review_pixels": int(np.count_nonzero(flags)),
            },
            "files": files,
        }
        write(out / "scene.json", report)
        if previous is not None:
            from .boundary_contract import validate_upgrade

            # Enforce the parent contract against *decoded* output before
            # publishing the directory. A stale mask cannot be confirmed.
            if world is not None:
                scene_pass.validate(prior, LayerMap(view, out))
            elif semantics is not None:
                semantic_pass.validate(prior, LayerMap(view, out))
                if (
                    digest(Path(semantic_deck) / "cards.json") != semantics.meta["deck_sha256"]
                    or digest(Path(ballot)) != semantics.meta["answers_sha256"]
                ):
                    raise ValueError("Visual evidence changed during publication")
            else:
                validate_upgrade(prior, LayerMap(view, out), view)
        view.check()
        if audit and digest(Path(audit) / "review.json") != audit_hash:
            raise ValueError("Review changed while reading")
        if previous is not None and (
            digest(prior.path / "scene.json") != boundaries.stamp
            or any(digest(prior.path / path) != expected for path, expected in prior.report["files"].items())
        ):
            raise ValueError("Previous scene changed while reading")
        if output.exists():
            raise FileExistsError("Layer directory appeared during processing")
        out.rename(output)
    return report


def _check_cycles(rows):
    edges = defaultdict(lambda: defaultdict(set))
    for row in rows:
        a, b = row["front"], row["back"]
        if a is None and b is None:
            continue
        if {a, b} != set(row["parts"]) or a == b:
            raise ValueError("Contact does not reference its visible pair")
        table = edges[row["grid"]]
        todo = [b]
        done = set()
        while todo:
            item = todo.pop()
            if item in done:
                continue
            if item == a:
                raise ValueError("Cyclic ordering within one patch")
            done.add(item)
            todo.extend(table[item])
        table[a].add(b)


class LayerMap:
    """Strictly bound, read-only index for point queries and narrowing existing selections."""

    def __init__(self, view, path):
        self.view = view
        self.path = Path(path)
        self.stamp = digest(self.path / "scene.json")
        data = read(self.path / "scene.json")
        if (
            data.get("version")
            not in (VERSION, LEGACY, boundary_review.VERSION, semantic_pass.VERSION, *scene_pass.VERSIONS)
            or data.get("source_sha256") != view.source_hash
            or data.get("inspection_sha256") != view.stamp
            or data.get("size") != list(view.size)
            or data.get("authorizes_edit") is not False
            or data.get("read_only") is not True
        ):
            raise ValueError("Layer map is for a different image or reading")
        required = set(FILES)
        if data["version"] in scene_pass.VERSIONS:
            required.update(scene_pass.FILES)
        elif "world" in data or any((self.path / name).exists() for name in scene_pass.FILES):
            raise ValueError("Missing whole-image receipt")
        if data["version"] == semantic_pass.VERSION:
            required.update(semantic_pass.FILES)
        elif "semantics" in data or any((self.path / n).exists() for n in semantic_pass.FILES):
            raise ValueError("Missing semantic review receipt")
        if data["version"] in (boundary_review.VERSION, semantic_pass.VERSION, *scene_pass.VERSIONS):
            required.update(boundary_review.FILES)
        elif "boundary_review" in data or any((self.path / n).exists() for n in boundary_review.FILES):
            raise ValueError("Missing boundary review receipt")
        if data["version"] != LEGACY:
            required.update(material_ownership.FILES)
        elif "ownership" in data or any((self.path / p).exists() for p in material_ownership.FILES):
            raise ValueError("Unexpected ownership record for a legacy layer map")
        if data["counts"]["colour_layers"] is not None:
            required.add("visible.ora")
        for name in data["files"]:
            if name not in required and not (
                name.startswith("vision/contact-") and name[15:-4].isdigit() and name.endswith(".png")
            ):
                raise ValueError("Unexpected layer asset")
        if required - set(data["files"]):
            raise ValueError("Missing layer asset")
        for name, value in data["files"].items():
            p = self.path / name
            if not p.resolve().is_relative_to(self.path.resolve()) or digest(p) != value:
                raise ValueError("Changed layer evidence: " + name)
        self.report = data
        self.owners = reading_review.plane(self.path / "owner.png")
        self.material = reading_review.plane(self.path / "material.png")
        self.flags = reading_review.plane(self.path / "flags.png")
        self.veto = reading_review.plane(self.path / "protect.png") > 0
        self.carrier = reading_review.plane(self.path / "carrier_hint.png")
        if any(
            m.shape != view.size[::-1]
            for m in (self.owners, self.material, self.flags, self.veto, self.carrier)
        ):
            raise ValueError("Layer dimensions changed")
        self.nodes = {r["id"]: r for r in read(self.path / "surfaces.json")["surfaces"]}
        self.ownership = (
            material_ownership.Ownership.load(self.path, view, self.material, data["ownership"])
            if data["version"] != LEGACY
            else None
        )
        relations = read(self.path / "relations.json")
        self.rows = relations["contacts"]
        self.hair = relations["hair_contacts"]
        self.arcs = read(self.path / "bridges.json")
        self.boundaries = (
            boundary_review.Review.load(self)
            if data["version"] in (boundary_review.VERSION, semantic_pass.VERSION, *scene_pass.VERSIONS)
            else None
        )
        self.routes = self.boundaries.routes if self.boundaries is not None else []
        self.world = scene_pass.World.load(self) if data["version"] in scene_pass.VERSIONS else None
        self.fragments = (
            dict(self.world.data["contacts"]["groups"]) if data["version"] == scene_pass.OCCLUSION else {}
        )
        self.validate()
        self.semantic = (
            semantic_pass.Semantics.load(self) if data["version"] == semantic_pass.VERSION else None
        )
        self.group_regions = {}
        self.groups = (
            semantic_split.group_hints(self, self.semantic.answers, regions=self.group_regions)
            if self.semantic
            else {}
        )

    def validate(self):
        if self.owners.dtype != np.uint16 or self.material.dtype != np.uint8 or self.carrier.max() > 2:
            raise ValueError("Layer indices have the wrong type or range")
        if (
            len(self.nodes) != self.report["counts"]["surfaces"]
            or len(self.rows) != self.report["counts"]["contacts"]
        ):
            raise ValueError("Incomplete surface or contact records")
        counts = np.bincount(self.owners.ravel())
        if set(np.flatnonzero(counts)[np.flatnonzero(counts) != 0]) != set(self.nodes):
            raise ValueError("Inconsistent surface inventory")
        source = np.zeros(len(counts), "u2")
        material = np.zeros(len(counts), "u1")
        for key, node in self.nodes.items():
            if node["pixels"] != counts[key] or sum(node["roles"].values()) != node["pixels"]:
                raise ValueError("Inconsistent visible coverage")
            source[key] = node["source_part"]
            material[key] = vp.FAMILIES.index(node["material"])
            if self.ownership is not None:
                if sum(node["appearance_pixels"].values()) != counts[key]:
                    raise ValueError("Inconsistent appearance inventory")
                for ref in node["support_candidates"] + node["attached_to"]:
                    host = self.nodes.get(ref["surface"])
                    if host is None or host["id"] == key or ref["class"] != host["material"]:
                        raise ValueError("Invalid attachment host")
        if not np.array_equal(source[self.owners], self.view["part_id"]):
            raise ValueError("A virtual layer crossed the original segmentation")
        if np.any((self.owners > 0) & (material[self.owners] != self.material)):
            raise ValueError("Inconsistent surface material")
        if not np.array_equal(
            (self.flags & layer_anatomy.CHANGED) > 0, self.material != self.view["material"]
        ):
            raise ValueError("Missing change alert")
        required, self.inherited = _protection(self.view, self.flags, self.carrier, self.ownership)
        if self.boundaries is not None:
            required |= self.boundaries.veto
        if self.world is not None:
            required |= self.world.veto
        if not np.array_equal(self.veto, required):
            raise ValueError("The layer veto changed")
        if self.ownership is not None:
            expected = 0 if self.inherited is None else int(self.inherited.sum())
            if self.report["counts"]["light_carriers"]["inherited_shadow_veto_only"] != expected:
                raise ValueError("Incorrect inherited shadow count")
        _check_cycles(self.rows)
        if len({r["id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Duplicate contact IDs")
        for row in self.rows:
            for identity, (x, y) in zip(row["parts"], row["banks"], strict=True):
                self.view.grid.locate(x, y)
                if identity not in self.nodes or self.owners[y, x] != identity:
                    raise ValueError("A bank lost its visible owner")
        for arc in self.arcs:
            control = np.asarray(arc["hidden_cubic"])
            if (
                control.shape != (4, 2)
                or not np.isfinite(control).all()
                or np.any(np.abs(control) > 2 * max(self.view.size))
                or arc.get("authorizes_edit") is not False
            ):
                raise ValueError("Invalid hidden curve")
            x, y = hidden_curves.raster_points(control).T
            if (
                x.min() < 0
                or y.min() < 0
                or x.max() >= self.view.size[0]
                or y.max() >= self.view.size[1]
                or not np.all(self.owners[y, x] == arc["front"])
            ):
                raise ValueError("A proposed continuation escaped its occluder")
        if not np.array_equal(
            layer_archive.guide_mask(self.owners.shape, self.arcs), (self.flags & layer_anatomy.HIDDEN) > 0
        ):
            raise ValueError("Missing hidden-path veto")

    def pair(self, x, y, u, v):
        """Compare two nearby samples. A remote crossing cannot settle this crossing."""
        first, last = self.point(x, y), self.point(u, v)
        answer = {
            "points": [[x, y], [u, v]],
            "state": "unknown",
            "front_point": None,
            "authorizes_edit": False,
            "review": True,
        }
        owners = [int(self.owners[y, x]), int(self.owners[v, u])]
        if self.report["version"] == scene_pass.OCCLUSION:
            from . import occlusion_trace

            answer["visible_path"] = occlusion_trace.describe(self, (x, y), (u, v))
        if not all(owners):
            return dict(answer, reason="unassigned_or_paper")
        locks = [int(self.view["lock_id"][y, x]), int(self.view["lock_id"][v, u])]
        hair = first["material"] == last["material"] == "hair"
        if hair and not all(locks):
            return dict(answer, reason="missing_visible_track")
        if hair and locks[0] == locks[1]:
            return dict(answer, state="same_visible_track", track_id=locks[0])
        if not hair and owners[0] == owners[1]:
            return dict(answer, state="same_surface", surface_id=owners[0])
        field, keys, links = ("tracks", locks, self.hair) if hair else ("parts", owners, self.rows)
        tx, ty = (x + u) * 0.5, (y + v) * 0.5
        limit = min(0.08 * self.view.size[1], max(0.026 * self.view.size[1], 0.72 * np.hypot(x - u, y - v)))
        nearby = []
        for link in links:
            if set(link[field]) != set(keys):
                continue
            l, t, r, b = link["box"]
            m, n = np.mean(link["banks"], axis=0) if "banks" in link else ((l + r) / 2, (t + b) / 2)
            gap = np.hypot(tx - m, ty - n)
            if gap <= limit:
                nearby.append((gap, link))
        if not nearby:
            if not hair and self.routes:
                return adaptive_order.indirect_query(self, answer, owners, [tx, ty], limit)
            return dict(answer, reason="no_local_contact")
        nearby.sort(key=lambda item: item[0])
        distance, link = nearby[0]
        answer.update(kind=field, ids=keys, grid=link["grid"], distance=round(float(distance), 2))
        if any(
            item["front"] != link["front"] and d <= distance + 2 * self.view.width for d, item in nearby[1:]
        ):
            return dict(answer, reason="competing_contacts")
        front = link.get("front")
        if front is not None and front in keys:
            answer["front_point"] = 1 + keys.index(front)
        if hair:
            answer.update(state=link["order"], reason="hair_boundary", ink_guard=link["local_ink_guard"])
        else:
            answer.update(state=link["state"], contact=link["id"], reason=link["cue"], review=link["review"])
            if "occlusion" in link:
                answer["native_evidence"] = link["occlusion"]
            if "conflict_reason" in link:
                answer["conflict_reason"] = link["conflict_reason"]
        return answer

    def restrict(self, scope, surface, contact):
        if surface is not None and contact:
            raise ValueError("Choose one surface or one bank")
        if contact:
            number, which = contact
            row = next((item for item in self.rows if item["id"] == int(number)), None)
            if not row or which not in ("front", "back"):
                raise ValueError("Specify a contact number and front or back")
            if row["front"] is None:
                return "unverified_order"
            surface = row[which]
            l, t, r, b = expand(row["box"], self.view.size, 0.25)
            scope[:t] = False
            scope[b:] = False
            scope[:, :l] = False
            scope[:, r:] = False
        if surface is not None:
            if surface not in self.nodes:
                raise ValueError("Use a visible surface from this layer map")
            scope &= self.owners == surface
        return None if scope.any() else "conflicting_hints"

    def point(self, x, y):
        grid = self.view.grid.locate(x, y)
        key = int(self.owners[y, x])
        host = self.groups.get(key)
        if host:
            (ys, xs), island = self.group_regions[key]
            if not island[y - ys.start, x - xs.start]:
                host = None
        nearby = []
        for row in self.rows:
            l, t, r, b = row["box"]
            if key in row["parts"] and l <= x < r and t <= y < b:
                nearby.append({k: row[k] for k in ("id", "front", "back", "cue", "state", "review")})
        return {
            "xy": [x, y],
            "grid": grid,
            "surface": self.nodes.get(key),
            "role": self.view.report["paint_names"][self.view["paint"][y, x]],
            "visible_flanks": {0: None, 1: "base", 2: "shadow"}[self.carrier[y, x]],
            "material": vp.FAMILIES[self.material[y, x]],
            "native_material": vp.FAMILIES[self.view["material"][y, x]],
            "ownership": None if self.ownership is None else self.ownership.point(x, y),
            "layer_veto": bool(self.veto[y, x]),
            "boundary_warnings": self.boundaries.point(x, y) if self.boundaries is not None else [],
            "visual_decision": self.semantic.point(x, y) if self.semantic is not None else None,
            "possible_host": host,
            **({"continuous_fragment_of": self.fragments.get(key)} if self.fragments else {}),
            "recognition": self.world.point(x, y) if self.world is not None else None,
            "inherited_shadow_veto_only": self.inherited is not None and bool(self.inherited[y, x]),
            "flags": [s for k, s in layer_anatomy.FLAGS.items() if self.flags[y, x] & k],
            "order_windows": nearby,
            "authorizes_edit": False,
        }


def verify(source, inspection, folder, points=(), pairs=(), *, previous=None, risks=0, junctions=False):
    if type(risks) is not int or not 0 <= risks <= 20:
        raise ValueError("Choose 0 to 20 local review items")
    view = reading_review.Reading(source, inspection)
    model = LayerMap(view, folder)
    layers = model.report["counts"]["colour_layers"]
    if layers is not None and layer_archive.verify(Path(folder) / "visible.ora", view.image) != layers:
        raise ValueError("Incorrect number of OpenRaster layers")
    result = {
        "read_only": True,
        "authorizes_edit": False,
        "verified_ora_layers": layers,
        "scene_sha256": model.stamp,
        "points": [model.point(x, y) for x, y in points],
        "pairs": [model.pair(*coords) for coords in pairs],
    }
    if model.semantic:
        result["possible_hosts"] = list(model.groups.values())
    if model.world is not None:
        result["recognition"] = model.world.data["meta"]
    if junctions:
        from .junction_trace import audit

        result["junctions"] = audit(view, model)
    if previous is not None:
        from .boundary_contract import validate_upgrade

        parent = LayerMap(view, previous)
        if model.world is not None:
            result["upgrade"] = scene_pass.validate(parent, model)
        elif model.semantic is not None:
            result["upgrade"] = semantic_pass.validate(parent, model)
        else:
            result["upgrade"] = validate_upgrade(parent, model, view)
    if risks:
        if model.boundaries is None:
            raise ValueError("Use review-boundaries before requesting local alerts")
        first, extras = {}, []
        for case in model.boundaries.regions:
            if case["surface"] in first:
                extras.append(case)
            else:
                first[case["surface"]] = case
        result["risks"] = (list(first.values()) + extras)[:risks]
    view.check()
    return result
