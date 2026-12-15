"""Contract for projecting a re-recognition into the scene: recognition may re-judge anything that is
visible, editing protection may never shrink.

``validate_projection`` separates the two concerns:

* Recognition is checked by ``semantic_guard.validate_update`` with *empty* pre-recognition masks
  (``original_veto`` and ``locked`` never limit what may be re-judged) and with ``changed > 0`` as the
  strict new veto. That reuses its exact checks: owner change == class change == ``changed != 0``,
  no background pixel touched, one decision per new surface id above the old maximum, a single source
  owner per surface, matching class, pixel count, box and ``changed`` id. This is only an independent
  audit of the recognition step and never stands in for the real write protection.
* Protection is checked here: every ``original_veto | locked | changed > 0`` pixel must be in
  ``new_veto``. Extra tightening is allowed and reported. Old owners may be re-judged completely and
  retire.

Errors raise ``ValueError``; a success returns JSON-native counts.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import semantic_guard

_BLOCK = 256


def _mask(name, a, shape):
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.bool_ or a.shape != shape:
        raise ValueError(f"{name} must be a 2-D bool array of shape {shape}")


def validate_projection(
    original_owner, original_class, original_veto, new_owner, new_class, new_veto, changed, locked, decisions
) -> dict:
    if not isinstance(original_owner, np.ndarray) or original_owner.ndim != 2:
        raise ValueError("original_owner must be a 2-D uint16 array")
    shape = original_owner.shape
    for name, a in (("original_veto", original_veto), ("new_veto", new_veto), ("locked", locked)):
        _mask(name, a, shape)
    if not isinstance(changed, np.ndarray) or changed.shape != shape or changed.dtype != np.uint16:
        raise ValueError(f"changed must be a 2-D uint16 array of shape {shape}")
    empty = np.broadcast_to(np.False_, shape)
    problems = []
    try:
        audit = semantic_guard.validate_update(
            original_owner,
            original_class,
            empty,
            new_owner,
            new_class,
            changed != 0,
            changed,
            empty,
            decisions,
        )
    except ValueError as exc:
        audit = None
        problems.append(f"recognition: {exc}")
    if audit is not None:
        surfaces = [int(d["surface"]) for d in sorted(decisions, key=lambda d: int(d["id"]))]
        if any(b <= a for a, b in itertools.pairwise(surfaces)):
            problems.append(f"surfaces must increase with decision id, got {surfaces}")
    tally = dict.fromkeys(
        ("on_veto", "on_locked", "lost_veto", "lost_locked", "unvetoed", "extra", "veto"), 0
    )
    for r0 in range(0, shape[0], _BLOCK):
        sl = slice(r0, min(r0 + _BLOCK, shape[0]))
        chg, ov, lk, nv = changed[sl] != 0, original_veto[sl], locked[sl], new_veto[sl]
        tally["on_veto"] += int(np.count_nonzero(chg & ov))
        tally["on_locked"] += int(np.count_nonzero(chg & lk))
        tally["lost_veto"] += int(np.count_nonzero(ov & ~nv))
        tally["lost_locked"] += int(np.count_nonzero(lk & ~ov & ~nv))
        tally["unvetoed"] += int(np.count_nonzero(chg & ~ov & ~lk & ~nv))
        tally["extra"] += int(np.count_nonzero(nv & ~(ov | lk | chg)))
        tally["veto"] += int(np.count_nonzero(nv))
    for key, text in (
        ("lost_veto", "original veto pixels dropped from new veto"),
        ("lost_locked", "locked pixels missing from new veto"),
        ("unvetoed", "changed pixels missing from new veto"),
    ):
        if tally[key]:
            problems.append(f"{tally[key]} {text}")
    if problems:
        raise ValueError("; ".join(problems))
    retired = sorted(set(np.unique(original_owner).tolist()) - set(np.unique(new_owner).tolist()) - {0})
    return {
        "changed_pixels": audit["changed_pixels"],
        "recognized_on_veto": tally["on_veto"],
        "recognized_on_locked": tally["on_locked"],
        "lost_veto_pixels": tally["lost_veto"] + tally["lost_locked"] + tally["unvetoed"],
        "forbidden_changes": audit["forbidden_changes"],
        "new_veto_pixels": tally["veto"],
        "extra_veto_pixels": tally["extra"],
        "surfaces": audit["surfaces"],
        "retired_owners": [int(v) for v in retired],
        "old_max_id": audit["old_max_id"],
    }
