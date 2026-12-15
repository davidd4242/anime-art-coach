"""Second-pass native evidence without a second segmentation run."""

from __future__ import annotations

import copy
import csv
from collections import Counter

import cv2
import numpy as np
from scipy.ndimage import find_objects
from studio_grid import expand

from . import (
    adaptive_order,
    boundary_limbs,
    layer_anatomy,
    paint_native,
    surface_context,
)
from . import boundary_fields as bf
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp
from .observe import read, save, write
from .reading_review import _project, plane

VERSION = "local-surfaces-3"
FILES = (
    "boundary_flags.png",
    "prior_veto.png",
    "boundary_review.json",
    "boundary_review.csv",
    "boundary_overview.png",
)


def _reasons(value):
    return [name for bit, name in bf.REASONS.items() if value & bit]


def _receipts(mask):
    result = Counter()
    for key, n in enumerate(np.bincount(mask.ravel())):
        if n:
            for label in _reasons(key):
                result[label] += int(n)
    return dict(result)


def _split(view, scene, f, ownership, flags):
    """Lift inside the previous native part only. Preserve all protected content."""
    shape = scene.owners.shape
    material = scene.material.copy()
    owners = scene.owners.copy()
    valid = (_project(f.owner, shape) == owners) & (owners > 0) & (view.raw[..., 3] >= 230)
    review = _project(f.risk, shape)
    # An uncertain projection can warn at a visible wispy fringe, but
    # cannot borrow the next part's class or count as a grounded detection.
    ambiguous = (review != 0) & ~valid & (owners > 0) & (view.raw[..., 3] > 0)
    review[~valid] = 0
    review[ambiguous] = bf.AMBIGUOUS
    if not f.offer.any():
        return material, owners, review, []
    target = _project(f.offer, shape)
    allowed = valid & (target != 0) & ~scene.veto & (owners == view["part_id"])
    allowed &= (view["lock_id"] == 0) & (view["feature_id"] == 0) & (view["motif_id"] == 0)
    allowed &= (view["paint"] != paint.LINE) & (view["paint"] != paint.HIGHLIGHT)
    allowed &= (view["paint_evidence"] != paint_native.ISOLATED) & ((view["review"] & 56) == 0)
    allowed &= scene.carrier == 0
    mark = (
        (view["paint"] == paint.LINE)
        | (view["paint"] == paint.HIGHLIGHT)
        | (view["paint_evidence"] == paint_native.ISOLATED)
    )
    fringe = (view["paint"] == paint.TRANSITION) | (view["paint"] == paint.UNCERTAIN)
    allowed &= ~(fringe & bf.grow(mark, 1))
    allowed &= (ownership.alt == 0) & (review != 0) & ((review & bf.AMBIGUOUS) == 0)
    serial = int(owners.max())
    results = []
    for old, sl in enumerate(find_objects(np.where(allowed, owners, 0)), 1):
        if sl is None:
            continue
        selected = allowed[sl] & (owners[sl] == old)
        for tag in np.unique(target[sl][selected]):
            where = selected & (target[sl] == tag)
            for win, region, (left, top, width, height, n) in vp.islands(
                where, max(6, round(0.0000025 * owners.size))
            ):
                x0 = sl[1].start + left
                y0 = sl[0].start + top
                # Only a true competing candidate on the same carrier
                # vetoes a whole island. Feathered projection guards do not.
                neighbour = np.s_[max(0, y0 - 1) : y0 + height + 1, max(0, x0 - 1) : x0 + width + 1]
                conflicts = (
                    ((review[neighbour] & bf.AMBIGUOUS) != 0) & valid[neighbour] & (owners[neighbour] == old)
                )
                if conflicts.any():
                    shell = np.zeros_like(conflicts)
                    xoff, yoff = int(x0 > 0), int(y0 > 0)
                    shell[yoff : yoff + height, xoff : xoff + width] = region
                    if np.any(bf.grow(shell, 1) & conflicts):
                        continue
                if serial >= 65534:
                    raise ValueError("Too many boundary fragments")
                serial += 1
                owners[sl][win][region] = serial
                material[sl][win][region] = tag
                flags[sl][win][region] |= layer_anatomy.CHANGED
                ownership.cues[sl][win][region] |= ev.REVIEW | ev.APPLIED
                ownership.alt[sl][win][region] = tag
                ownership.look[sl][win][region] = ev.LOOKUP[tag]
                results.append(
                    {"id": serial, "source_part": old, "material": vp.FAMILIES[int(tag)], "pixels": n}
                )
    return material, owners, review, results


def _regions(view, signals, owners):
    """Report compact spatial cases, not a separate ticket for each ink pixel."""
    scale = min(1.0, 1400 / max(view.size))
    shape = tuple(max(1, round(x * scale)) for x in view.size[::-1])
    small = _project(signals, shape)
    radius = max(1, round(view.width * scale * 1.5))
    parts = _project(owners, shape)
    grounded = (small & (255 ^ bf.AMBIGUOUS)) != 0
    strip = bf.grow(grounded, radius)
    entries = []
    ratio = np.array(view.size) / np.array(shape[::-1])
    for sl, m, (x, y, _, _, _) in vp.islands(strip, 4):
        pixels = m & grounded[sl]
        # Report one actual support per item, even when two owners share a seam.
        for code in np.unique(parts[sl][pixels]):
            chosen = pixels & (parts[sl] == code)
            iy, ix = np.nonzero(chosen)
            distance = (ix - np.median(ix)) ** 2 + (iy - np.median(iy)) ** 2
            j = int(distance.argmin())
            point = np.floor((np.array([x + ix[j], y + iy[j]]) + 0.5) * ratio).astype(int).tolist()
            bounds = np.r_[
                np.floor([x + ix.min(), y + iy.min()] * ratio),
                np.ceil([x + ix.max() + 1, y + iy.max() + 1] * ratio),
            ].astype(int)
            bounds[2:] = np.minimum(bounds[2:], view.size)
            bounds = bounds.tolist()
            entries.append(
                {
                    "anchor": point,
                    "grid": view.grid.locate(*point),
                    "surface": int(code),
                    "box": bounds,
                    "crop": list(expand(bounds, view.size, 0.25)),
                    "samples": int(chosen.sum()),
                    "reasons": _reasons(np.bitwise_or.reduce(small[sl][chosen])),
                }
            )
    return sorted(entries, key=lambda item: (-item["samples"], item["anchor"]))


def _map(view, signals):
    shape = tuple(max(1, round(x * min(1.0, 1600 / max(view.size)))) for x in view.size[::-1])
    selected = _project(signals, shape)
    rgb = np.full((*shape, 3), [226, 234, 236], "u1")
    original = _project(view.raw, shape)
    solid = original[..., 3] > 0
    level = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)
    rgb[solid] = np.uint8(29 + level[solid, None] * 0.80)
    rgb[selected > 0] = [190, 72, 77]
    rgb[(selected & (bf.TETHER | bf.LIMB)) != 0] = [75, 91, 185]
    rgb[(selected & (bf.APPENDAGE | bf.STRAND)) != 0] = [13, 143, 130]
    return rgb


class Review:
    def __init__(self, signals, prior, stamp):
        self.signals = signals
        self.prior = prior
        self.stamp = stamp
        self.routes = []

    @property
    def veto(self):
        return self.prior | (self.signals != 0)

    def save(self, folder, view, owners, rows):
        entries = _regions(view, self.signals, owners)
        with (folder / FILES[3]).open("w", encoding="utf-8-sig", newline="") as stream:
            table = csv.writer(stream)
            table.writerow(
                ["grid", "surface", "x", "y", "box", "crop_with_25_percent_context", "samples", "reasons"]
            )
            for e in entries:
                table.writerow(
                    [
                        e["grid"],
                        e["surface"],
                        *e["anchor"],
                        e["box"],
                        e["crop"],
                        e["samples"],
                        " / ".join(e["reasons"]),
                    ]
                )
        save(folder / FILES[0], self.signals)
        save(folder / FILES[1], np.uint8(self.prior) * 255)
        save(folder / FILES[4], _map(view, self.signals))
        self.routes = adaptive_order.indirect(view, owners, rows)
        info = {
            "previous_sha256": self.stamp,
            "counts": _receipts(self.signals),
            "regions": len(entries),
            "projection_guard_only": int(np.count_nonzero(self.signals == bf.AMBIGUOUS)),
            "previous_veto_pixels": int(self.prior.sum()),
            "signal_pixels": int(np.count_nonzero(self.signals)),
            "recovered_contacts": sum(bool(r.get("recovered")) for r in rows),
            "paired_reviews": sum("bank_review" in r for r in rows),
            "inferred_pairs": len(self.routes),
            "authorizes_edit": False,
        }
        write(
            folder / FILES[2],
            {
                "info": info,
                "signal_bits": bf.REASONS,
                "scope": "Visible support only. Indirect relations are hypotheses, never direct contacts.",
                "regions": entries,
                "indirect": self.routes,
            },
        )
        return info

    @classmethod
    def load(cls, scene):
        d = read(scene.path / FILES[2])
        info = d["info"]
        signals, mask = (plane(scene.path / p) for p in FILES[:2])
        if (
            any(m.shape != scene.owners.shape or m.dtype != np.uint8 for m in (signals, mask))
            or np.any((mask != 0) & (mask != 255))
            or np.any((signals > 0) & (scene.owners == 0))
        ):
            raise ValueError("Invalid local boundary map")
        if (
            info != scene.report.get("boundary_review")
            or info.get("authorizes_edit") is not False
            or info["counts"] != _receipts(signals)
            or info["signal_pixels"] != np.count_nonzero(signals)
            or info["projection_guard_only"] != np.count_nonzero(signals == bf.AMBIGUOUS)
            or info["previous_veto_pixels"] != np.count_nonzero(mask)
            or info["regions"] != len(d["regions"])
            or info["inferred_pairs"] != len(d["indirect"])
            or d["signal_bits"] != {str(k): v for k, v in bf.REASONS.items()}
        ):
            raise ValueError("Boundary evidence does not match the scene")
        obj = cls(signals, mask > 0, info["previous_sha256"])
        obj.routes = d["indirect"]
        obj.regions = d["regions"]
        for case in obj.regions:
            i, j = case["anchor"]
            if (
                scene.view.grid.locate(i, j) != case["grid"]
                or scene.owners[j, i] != case["surface"]
                or (int(signals[j, i]) & (255 ^ bf.AMBIGUOUS)) == 0
                or list(expand(case["box"], scene.view.size, 0.25)) != case["crop"]
            ):
                raise ValueError("Invalid review anchor or crop")
        table = {r["id"]: r for r in scene.rows}
        for row in obj.routes:
            a, b = row["contacts"]
            x, m, y = row["front"], row["via"], row["back"]
            if (
                row.get("authorizes_edit") is not False
                or row.get("review") is not True
                or a not in table
                or b not in table
                or len({x, m, y}) != 3
                or (table[a]["front"], table[a]["back"], table[b]["front"], table[b]["back"]) != (x, m, m, y)
            ):
                raise ValueError("Invalid indirect order")
            for point, key in zip(row["banks"] + row["span"], (x, y, m, m), strict=True):
                i, j = point
                scene.view.grid.locate(i, j)
                if scene.owners[j, i] != key:
                    raise ValueError("Disconnected indirect banks")
            p, q = np.asarray(row["span"])
            xx, yy = np.rint(np.linspace(p, q, int(np.max(np.abs(p - q))) + 1)).astype(int).T
            if np.any(scene.owners[yy, xx] != m) or np.any(scene.view.raw[yy, xx, 3] < 230):
                raise ValueError("Interrupted common carrier")
        return obj

    def point(self, x, y):
        return _reasons(int(self.signals[y, x]))


def refine(view, base, landmarks):
    if base.ownership is None or base.boundaries is not None:
        raise ValueError("Use a matching local-surfaces-2 scene, once only")
    f = bf.Fields(view, base, landmarks)
    bf.unsupported_edges(f)
    bf.mixed_boundaries(f)
    bf.head_edges(f)
    bf.details(f)
    bf.surrounded_details(f)
    bf.occluded_tips(f)
    boundary_limbs.analyse(f)
    surface_context.analyse(f, base, view)
    ownership = copy.copy(base.ownership)
    for name in ["alt", "cues", "look"]:
        setattr(ownership, name, getattr(ownership, name).copy())
    flags = base.flags.copy()
    family, owners, signals, new = _split(view, base, f, ownership, flags)
    previous = read(base.path / "surfaces.json")
    bones = previous["skeleton"]
    splits = previous["new_surfaces"] + new
    limbs = _project(f.limbs, view.size[::-1])
    nodes = layer_anatomy.inventory(view, family, owners, splits, bones, limbs)
    del limbs, f
    rows = adaptive_order.refine(view, owners, family, base.rows, nodes, landmarks, base.arcs)
    review = Review(signals, base.veto, base.stamp)
    return family, owners, flags, splits, bones, nodes, base.arcs, rows, ownership, review
