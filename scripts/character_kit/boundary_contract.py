"""Read-only contract between a local-surfaces-2 scene and its boundary upgrade.

Pure in-memory checks. Nothing here opens an image or a file: the caller hands
over the two already loaded LayerMap objects and the Reading both are bound to.
Every pixel the upgrade touched must be a fresh split inside an untouched
native part, carry structural boundary evidence, sit under the new veto and
avoid all protected paint. Any violation raises ValueError.
"""

from __future__ import annotations

import numpy as np

from . import boundary_fields as bf
from . import layer_anatomy, paint_native
from . import material_regions as ev
from . import reading_paint as paint

CONTRACT = "boundary-upgrade-1"
# Kept local to avoid an import cycle with virtual_layers / boundary_review;
# tests pin them to the real module constants.
FROM_VERSION = "local-surfaces-2"
TO_VERSION = "local-surfaces-3"
OPAQUE = 230
# Native review bits: detached appendage, translucent edge, unresolved overlap.
VIEW_REVIEW = 8 | 16 | 32
STRUCTURE = bf.OFFSET | bf.ENCLOSED | bf.LAYERED | bf.APPENDAGE | bf.TETHER | bf.LIMB | bf.STRAND
PROVENANCE = ev.APPLIED | ev.REVIEW
BLOCK = 1 << 21  # pixels per row block

FORBIDDEN = (
    "old_veto",
    "transparent",
    "translucent_or_overlap_review",
    "locked_strand",
    "eye_feature",
    "motif",
    "highlight",
    "line",
    "isolated_bright",
    "old_lit_carrier",
    "old_inherited_shadow",
    "withheld_proposal",
    "unowned",
    "prior_split",
    "reused_surface_id",
    "no_structure",
    "ambiguous_owner",
    "outside_new_veto",
    "missing_provenance",
    "material_without_split",
    "ownership_without_split",
)


class ContractError(ValueError):
    """A pixel-level violation. The full serialisable report is attached."""

    def __init__(self, report):
        self.report = report
        super().__init__("Boundary upgrade broke its contract: " + ", ".join(report["failures"]))


def _bind(before, after, view):
    w, h = (int(v) for v in view.size)
    for label, scene, version in (("before", before, FROM_VERSION), ("after", after, TO_VERSION)):
        r = scene.report
        if r.get("version") != version:
            raise ValueError(f"The {label} scene is not {version}")
        if r.get("source_sha256") != view.source_hash or r.get("inspection_sha256") != view.stamp:
            raise ValueError(f"The {label} scene is bound to another source or inspection")
        if list(r.get("size") or ()) != [w, h]:
            raise ValueError(f"The {label} scene has another image size")
        if r.get("read_only") is not True or r.get("authorizes_edit") is not False:
            raise ValueError(f"The {label} scene claims edit authority")
        bound = getattr(scene, "view", None)
        if (
            bound is not None
            and bound is not view
            and (
                bound.source_hash != view.source_hash
                or bound.stamp != view.stamp
                or tuple(bound.size) != (w, h)
            )
        ):
            raise ValueError(f"The {label} scene was read through another view")
    if getattr(before, "boundaries", None) is not None:
        raise ValueError("The previous scene already carries a boundary review")
    if getattr(after, "boundaries", None) is None:
        raise ValueError("The upgraded scene has no boundary review")
    if before.ownership is None or after.ownership is None:
        raise ValueError("Both scenes need an ownership record")
    stamp = getattr(before, "stamp", None)
    if not stamp or stamp != after.boundaries.stamp:
        raise ValueError("The upgrade is not bound to this previous scene")
    receipt = after.report.get("boundary_review")
    if (
        not isinstance(receipt, dict)
        or receipt.get("previous_sha256") != stamp
        or receipt.get("authorizes_edit") is not False
    ):
        raise ValueError("The boundary receipt is not bound to this previous scene")
    if before.report.get("review_sha256") != after.report.get("review_sha256"):
        raise ValueError("The upgrade switched its structural review")
    if (before.report.get("ownership") or {}).get("model_sha256") != (
        after.report.get("ownership") or {}
    ).get("model_sha256"):
        raise ValueError("The upgrade switched its clothing model")
    planes = {
        "before.owners": before.owners,
        "before.material": before.material,
        "before.flags": before.flags,
        "before.veto": before.veto,
        "before.carrier": before.carrier,
        "after.owners": after.owners,
        "after.material": after.material,
        "after.flags": after.flags,
        "after.veto": after.veto,
        "after.boundaries.signals": after.boundaries.signals,
        "after.boundaries.prior": after.boundaries.prior,
    }
    for label, scene in (("before", before), ("after", after)):
        for name in ("alt", "cues", "look"):
            planes[f"{label}.ownership.{name}"] = getattr(scene.ownership, name)
    inherited = getattr(before, "inherited", None)
    if inherited is not None:
        planes["before.inherited"] = inherited
    for name in (
        "material",
        "part_id",
        "lock_id",
        "feature_id",
        "motif_id",
        "paint",
        "review",
        "paint_evidence",
    ):
        planes["view." + name] = view[name]
    for label, a in planes.items():
        if np.ndim(a) != 2 or np.shape(a) != (h, w):
            raise ValueError(f"{label} does not match the image size")
    if np.ndim(view.raw) != 3 or np.shape(view.raw)[:2] != (h, w) or np.shape(view.raw)[2] < 4:
        raise ValueError("The view pixels do not match the image size")
    return w, h, receipt


def _block(s, before, after, view, top):
    """Return named masks for one row block. All arrays are views or block-sized."""
    bo, ao = before.owners[s], after.owners[s]
    bm, am = before.material[s], after.material[s]
    bv = np.asarray(before.veto[s], bool)
    av = np.asarray(after.veto[s], bool)
    prior = np.asarray(after.boundaries.prior[s], bool)
    sig = np.asarray(after.boundaries.signals[s]).astype(np.int64)
    b_own, a_own = before.ownership, after.ownership
    own = (b_own.alt[s] != a_own.alt[s]) | (b_own.cues[s] != a_own.cues[s]) | (b_own.look[s] != a_own.look[s])
    owner = bo != ao
    mat = bm != am
    changed = owner | mat | own
    a_cues = np.asarray(a_own.cues[s]).astype(np.int64)
    b_cues = np.asarray(b_own.cues[s]).astype(np.int64)
    inherited = getattr(before, "inherited", None)
    provenance = (
        ((a_cues & PROVENANCE) == PROVENANCE)
        & (a_own.alt[s] == am)
        & (am != view["material"][s])
        & ((np.asarray(after.flags[s]).astype(np.int64) & layer_anatomy.CHANGED) != 0)
    )
    rules = {
        "old_veto": bv,
        "transparent": view.raw[s][..., 3] < OPAQUE,
        "translucent_or_overlap_review": (np.asarray(view["review"][s]).astype(np.int64) & VIEW_REVIEW) != 0,
        "locked_strand": view["lock_id"][s] != 0,
        "eye_feature": view["feature_id"][s] != 0,
        "motif": view["motif_id"][s] != 0,
        "highlight": view["paint"][s] == paint.HIGHLIGHT,
        "line": view["paint"][s] == paint.LINE,
        "isolated_bright": view["paint_evidence"][s] == paint_native.ISOLATED,
        # Lit and shaded flanks observed around a highlight in the old map.
        "old_lit_carrier": before.carrier[s] != 0,
        "old_inherited_shadow": np.zeros(bo.shape, bool)
        if inherited is None
        else np.asarray(inherited[s], bool),
        "withheld_proposal": (b_own.alt[s] != 0) | ((b_cues & (ev.REVIEW | ev.CONFLICT)) != 0),
        "unowned": (bo == 0) | (ao == 0),
        "prior_split": bo != view["part_id"][s],
        "reused_surface_id": owner & (ao <= top),
        "no_structure": (sig & STRUCTURE) == 0,
        "ambiguous_owner": (sig & bf.AMBIGUOUS) != 0,
        "outside_new_veto": ~av,
        "missing_provenance": owner & ~provenance,
        "material_without_split": mat & ~owner,
        "ownership_without_split": own & ~owner,
    }
    return {
        "changed": changed,
        "owner": owner,
        "mat": mat,
        "own": own,
        "bv": bv,
        "av": av,
        "prior": prior,
        "sig": sig,
        "ao": ao,
        "rules": rules,
    }


def validate_upgrade(before, after, view) -> dict:
    """Check that ``after`` (local-surfaces-3) is a safe local upgrade of ``before``.

    Returns a JSON-serialisable report. Raises ValueError for a binding error and
    ContractError (a ValueError) for any pixel-level violation.
    """
    w, h, receipt = _bind(before, after, view)
    top = int(np.max(before.owners)) if before.owners.size else 0
    forbidden = dict.fromkeys(FORBIDDEN, 0)
    evidence = {name: 0 for name in bf.REASONS.values()}
    totals = dict.fromkeys(
        (
            "changed_pixels",
            "owner_changed_pixels",
            "material_changed_pixels",
            "ownership_changed_pixels",
            "old_veto_pixels",
            "new_veto_pixels",
            "added_veto_pixels",
            "lost_veto_pixels",
            "prior_mismatch_pixels",
            "forbidden_pixels",
        ),
        0,
    )
    new_ids = set()
    rows = max(1, BLOCK // max(1, w))
    for y0 in range(0, h, rows):
        m = _block(np.s_[y0 : min(h, y0 + rows)], before, after, view, top)
        changed = m["changed"]
        bad = np.zeros(changed.shape, bool)
        for name, rule in m["rules"].items():
            hit = changed & rule
            forbidden[name] += int(np.count_nonzero(hit))
            bad |= hit
        totals["changed_pixels"] += int(np.count_nonzero(changed))
        totals["owner_changed_pixels"] += int(np.count_nonzero(m["owner"]))
        totals["material_changed_pixels"] += int(np.count_nonzero(m["mat"]))
        totals["ownership_changed_pixels"] += int(np.count_nonzero(m["own"]))
        totals["old_veto_pixels"] += int(np.count_nonzero(m["bv"]))
        totals["new_veto_pixels"] += int(np.count_nonzero(m["av"]))
        totals["added_veto_pixels"] += int(np.count_nonzero(m["av"] & ~m["bv"]))
        totals["lost_veto_pixels"] += int(np.count_nonzero(m["bv"] & ~m["av"]))
        totals["prior_mismatch_pixels"] += int(np.count_nonzero(m["prior"] != m["bv"]))
        totals["forbidden_pixels"] += int(np.count_nonzero(bad))
        for bit, name in bf.REASONS.items():
            evidence[name] += int(np.count_nonzero(changed & ((m["sig"] & bit) != 0)))
        new_ids.update(int(k) for k in np.unique(m["ao"][m["owner"]]))
    failures = [name for name in FORBIDDEN if forbidden[name]]
    if totals["lost_veto_pixels"]:
        failures.append("lost_veto")
    if totals["prior_mismatch_pixels"]:
        failures.append("prior_veto_mismatch")
    if receipt.get("previous_veto_pixels", totals["old_veto_pixels"]) != totals["old_veto_pixels"]:
        failures.append("receipt_veto_count")
    nodes = getattr(after, "nodes", None)
    if nodes is not None and any(k not in nodes for k in new_ids):
        failures.append("unlisted_new_surface")
    report = {
        "contract": CONTRACT,
        "read_only": True,
        "authorizes_edit": False,
        "from_version": FROM_VERSION,
        "to_version": TO_VERSION,
        "previous_sha256": before.stamp,
        "source_sha256": view.source_hash,
        "inspection_sha256": view.stamp,
        "size": [w, h],
        **totals,
        "new_surfaces": len(new_ids),
        "forbidden_changes": forbidden,
        "changed_evidence": evidence,
        "failures": failures,
        "passed": not failures,
    }
    if failures:
        raise ContractError(report)
    return report
