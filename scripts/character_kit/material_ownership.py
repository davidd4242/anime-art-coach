"""Separate a surface's visible class, optical appearance and local support.

The record explains decisions without asserting knowledge of the hidden layers,
the artist's intent or any particular real-world fibre.
"""

from __future__ import annotations

import numpy as np
import studio_models

from . import material_details, material_wear
from . import material_regions as ev
from . import visible_parts as vp
from .observe import read, save, write
from .reading_review import _project, plane

VERSION = "visible-ownership-1"
FILES = ("ownership.json", "ownership_flags.png", "appearance.png", "proposal.png", "clothing_vote.png")


def _counts(mask, names):
    return {
        name: int(n)
        for name, n in zip(names, np.bincount(mask.ravel(), minlength=len(names)), strict=True)
        if n
    }


def _summary(cues):
    return {name: int(np.count_nonzero(cues & bit)) for bit, name in ev.CUES.items()}


class Ownership:
    def __init__(self, directory=None):
        self.directory = directory

    def resolve(self, view, marks, family, owner, lab, tone, bones, limbs, chosen):
        f = ev.Fields(view, family, owner, lab, tone, chosen, self.directory)
        material_details.appearance(f)
        ev.continuous_fields(f)
        ev.strand_continuity(f)
        material_wear.lower_limbs(f, bones, limbs)
        material_details.suspended(f)
        material_details.pleats(f, marks)
        material_details.nested(f)
        f.decide(chosen)
        self.straps = bool(np.any(f.cues & ev.STRAP))
        self.model_hash = f.model_hash
        self.work_shape = f.shape
        shape = view.size[::-1]
        # The optical maps can be finer than the part inventory. Never
        # spread evidence onto the wrong side of an original native contour.
        valid = (_project(f.owner, shape) == view["part_id"]) & (view["part_id"] > 0)
        valid &= (_project(f.family, shape) == view["material"]) & (view.raw[..., 3] >= 230)
        self.cues = _project(f.cues, shape)
        self.alt = _project(f.alt, shape)
        self.look = _project(f.look, shape)
        self.parser = _project((f.parser.astype("u2") << 8) | f.confidence, shape)
        for field in [self.cues, self.alt, self.look, self.parser]:
            field[~valid] = 0

    def align(self, view, edges, proposed):
        if self.straps and max(view.size) > max(self.work_shape):
            radius = min(16, int(np.ceil(1.4 * max(view.size) / max(self.work_shape))))
            material_wear.align_skin(view, self, edges, proposed, radius)

    def finish(self, view, family):
        changed = family != view["material"]
        self.cues[changed] |= ev.APPLIED | ev.REVIEW
        self.cues[(self.alt != 0) & ~changed] |= ev.WITHHELD
        # An unconfirmed class never supplies the default appearance.
        unspecified = (self.look == ev.UNKNOWN) & (view["part_id"] > 0)
        self.look[unspecified] = ev.LOOKUP[family[unspecified]]

    @property
    def veto(self):
        return (self.cues & ev.REVIEW) != 0

    def detail_mask(self, kind, material):
        """Return only the supported pixels, even on a much larger original part."""
        bit, target = ev.DETAIL_CUES[kind]
        return ((self.cues & bit) != 0) & (material == target) & ((self.cues & ev.CONFLICT) == 0)

    def attach(self, nodes, owners):
        """Name a support only with an observed contact. A neighbour need not be behind."""
        by_id = {n["id"]: n for n in nodes}
        for row in nodes:
            x, y, r, b = row["box"]
            sl = np.s_[y:b, x:r]
            mask = owners[sl] == row["id"]
            row["appearance_pixels"] = _counts(self.look[sl][mask], ev.LOOKS)
            tags = self.cues[sl][mask]
            row["ownership_review_pixels"] = int(np.count_nonzero(tags & ev.REVIEW))
            row["attachment_type"] = None
            for name, (bit, kind) in ev.DETAIL_CUES.items():
                if (
                    row["material"] == vp.FAMILIES[kind]
                    and np.mean((tags & bit != 0) & (tags & ev.CONFLICT == 0)) > 0.5
                ):
                    row["attachment_type"] = name
                    break
            for contact in row["attached_to"]:
                contact["class"] = by_id[contact["surface"]]["material"]
                contact["basis"] = "local_order_contact"
            # Keep the support of a pleated band or a small pendant distinct
            # from its visual class. No generated depth vote or global order.
            mode = row["attachment_type"]
            row["support_candidates"] = []
            if mode not in ("pleated_panel", "hanging_detail", "nested_detail"):
                continue
            halo = max(2, round(0.009 * max(owners.shape)))
            win = np.s_[max(0, y - halo) : b + halo, max(0, x - halo) : r + halo]
            local = owners[win]
            near = ev.rim(local == row["id"], halo)
            accepted = ("hair",) if mode == "pleated_panel" else ("cloth", "trim")
            ids, counts = np.unique(local[near], return_counts=True)
            for j in np.argsort(-counts):
                key = int(ids[j])
                if key and by_id[key]["material"] in accepted and counts[j] >= 0.09 * near.sum():
                    row["support_candidates"].append(
                        {
                            "surface": key,
                            "class": by_id[key]["material"],
                            "basis": "visible_neighbour",
                            "fraction": round(float(counts[j] / near.sum()), 4),
                            "sets_order": False,
                        }
                    )

    def save(self, folder):
        for name, field in zip(FILES[1:], (self.cues, self.look, self.alt, self.parser), strict=True):
            save(folder / name, field)
        report = {
            "version": VERSION,
            "working_size": list(self.work_shape[::-1]),
            "model_sha256": self.model_hash,
            "appearance": ev.LOOKS,
            "cues": ev.CUES,
            "counts": _summary(self.cues),
            "clothing_classes": studio_models.LABELS,
            "clothing_encoding": "high byte: ATR class, low byte: rounded 255 x top score. Zero means unavailable.",
            "proposal": "0 means no single alternative. A proposal is applied only where the APPLIED bit is set.",
            "limits": "Appearance is inferred from the visible carrier and local optical cues. Contact alone does not imply depth.",
            "authorizes_edit": False,
        }
        write(folder / FILES[0], report)
        return {"model_sha256": self.model_hash, "counts": report["counts"]}

    @classmethod
    def load(cls, folder, view, family, receipt):
        info = read(folder / FILES[0])
        obj = cls()
        obj.cues, obj.look, obj.alt, obj.parser = [plane(folder / name) for name in FILES[1:]]
        for field, dtype in [(obj.cues, "u2"), (obj.look, "u1"), (obj.alt, "u1"), (obj.parser, "u2")]:
            if field.shape != family.shape or field.dtype != np.dtype(dtype):
                raise ValueError("Invalid native ownership plane")
        model = info["model_sha256"]
        obj.model_hash = model
        obj.work_shape = tuple(info["working_size"][::-1])
        if (
            info["version"] != VERSION
            or info.get("authorizes_edit") is not False
            or model not in (None, studio_models.MODELS["parts"][2])
            or (model is None and obj.parser.any())
            or info["appearance"] != list(ev.LOOKS)
            or info["cues"] != {str(k): v for k, v in ev.CUES.items()}
            or info["clothing_classes"] != list(studio_models.LABELS)
            or receipt != {"model_sha256": model, "counts": info["counts"]}
            or info["counts"] != _summary(obj.cues)
        ):
            raise ValueError("Inconsistent ownership manifest")
        if (
            obj.look.max() >= len(ev.LOOKS)
            or obj.alt.max() >= len(vp.FAMILIES)
            or (obj.parser >> 8).max() >= len(ev.ATR)
            or np.any(((obj.cues | obj.parser | obj.alt | obj.look) != 0) & (view["part_id"] == 0))
        ):
            raise ValueError("Invalid surface evidence")
        changed = family != view["material"]
        if (
            not np.array_equal(changed, (obj.cues & ev.APPLIED) != 0)
            or np.any(changed & (obj.alt != family))
            or not np.array_equal((obj.alt != 0) & ~changed, (obj.cues & ev.WITHHELD) != 0)
            or not np.array_equal(obj.veto, (obj.alt != 0) | ((obj.cues & ev.CONFLICT) != 0))
            or np.any((obj.alt != 0) & (obj.alt == view["material"]))
        ):
            raise ValueError("A material proposal lost its provenance or veto")
        return obj

    def point(self, x, y):
        packed = int(self.parser[y, x])
        bits = int(self.cues[y, x])
        tag = int(self.alt[y, x])
        return {
            "appearance": ev.LOOKS[self.look[y, x]],
            "proposal": vp.FAMILIES[tag] if tag else None,
            "status": "changed" if bits & ev.APPLIED else ("withheld" if bits & ev.REVIEW else "retained"),
            "cues": [name for flag, name in ev.CUES.items() if flag & bits],
            "clothing_parser": None
            if packed == 0
            else {"class": studio_models.LABELS[packed >> 8], "score": round((packed & 255) / 255, 3)},
        }
