"""Select high-reliability directed contact examples from a saved v6 local order table."""

from __future__ import annotations

import math
from collections import defaultdict

MIN_SAMPLES = 6
MIN_SCORE = 1.8
MIN_MARGIN = 1.2
SCORE_SAT = 4.5
SAMPLE_SAT = 48.0

NATIVE_MEASURED = frozenset({"continuous_contour", "depth_consensus", "narrow_depth_step"})
MEASURED_SOURCES = frozenset({"native", "contour", "cast", "bridge", "depth", "scale"})
STRONG_MEASURED = frozenset({"native", "contour", "cast", "bridge"})
REVIEW_SOURCES = frozenset({"review", "suggestion", "suggested", "recovered"})
BAD_FAMILIES = frozenset({"", "outside", "unknown"})
REJECT_STATES = frozenset(
    {
        "unknown",
        "unverified",
        "attachment",
        "changed_surface",
        "new_seam",
        "suggested",
        "review",
        "prior",
        "cycle",
    }
)
REJECT_CUES = frozenset(
    {
        "insufficient_support",
        "conflicting_order",
        "conflicting_cues",
        "depth_with_local_conflict",
        "local_cycle",
        "attached_detail",
        "attachment_context",
        "possible_inlay",
        "changed_surface",
        "new_seam",
        "order_reversal",
        "local_attachment",
        "enclosed_trim",
        "narrow_overlaid_strand",
        "fringe_across_face",
        "hem_at_visible_limb",
        "cuff_on_common_limb",
        "repeated_attachment_border",
    }
)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _strength(value):
    """Ignore malformed or non-finite rows without lending them a vote."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return math.nan
    try:
        return float(value)
    except OverflowError:
        return math.nan


def _measured_quality(row: dict, a: int, b: int, front: int, cue: str, orig_cue: str | None) -> float | None:
    evidence = row.get("evidence")
    if evidence is None:
        if cue not in NATIVE_MEASURED or (orig_cue is not None and orig_cue not in NATIVE_MEASURED):
            return None
        score = {"continuous_contour": 2.2, "depth_consensus": 2.1, "narrow_depth_step": 1.8}[cue]
        return min(1.0, score / SCORE_SAT) * (0.85 if cue == "narrow_depth_step" else 1.0)

    if not isinstance(evidence, list) or not evidence:
        return None
    by_src: dict[str, float] = {}
    for item in evidence:
        if not isinstance(item, dict):
            return None
        src = str(item.get("source", ""))
        item_cue = str(item.get("cue", ""))
        if src in REVIEW_SOURCES or item_cue == "attachment_context":
            return None
        w = _strength(item.get("weight", 0.0))
        if not math.isfinite(w) or w < 0.0:
            return None
        target = item.get("front")
        if target not in (a, b):
            return None
        if target != front:
            if w > 1e-6:
                return None
            continue
        if src == "native" and orig_cue is not None and orig_cue not in NATIVE_MEASURED:
            continue
        if src in MEASURED_SOURCES:
            by_src[src] = max(by_src.get(src, 0.0), w)

    if not (set(by_src) & STRONG_MEASURED):
        return None
    total = sum(by_src.values())
    if total < MIN_SCORE:
        return None
    quality = min(1.0, total / SCORE_SAT)
    if len(by_src) == 1 and (orig_cue == "narrow_depth_step" or cue == "narrow_depth_step"):
        quality *= 0.85
    return quality


def _drop_local_cycles(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    """Reject any edge participating in a directed cycle within its own grid patch."""
    by_grid: dict[str, dict[int, set[int]]] = defaultdict(lambda: defaultdict(set))
    for rec in candidates:
        a, b = rec["parts"]  # type: ignore[misc]
        f = int(rec["front"])  # type: ignore[arg-type]
        back = b if f == a else a
        by_grid[str(rec["grid"])][f].add(back)

    kept: list[dict[str, object]] = []
    for rec in candidates:
        a, b = rec["parts"]  # type: ignore[misc]
        f = int(rec["front"])  # type: ignore[arg-type]
        back = b if f == a else a
        adj = by_grid[str(rec["grid"])]
        stack = [back]
        seen: set[int] = set()
        cyclic = False
        while stack:
            node = stack.pop()
            if node == f:
                cyclic = True
                break
            if node not in seen:
                seen.add(node)
                stack.extend(adj.get(node, ()))
        if not cyclic:
            kept.append(rec)
    return kept


def select(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return high-reliability directed contact witnesses without merging IDs."""
    candidates: list[dict[str, object]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        if any(
            row.get(flag)
            for flag in ("review", "recovered", "bank_review", "suggested", "from_review", "prior_only")
        ):
            continue
        if row.get("verified") is False:
            continue
        parts = row.get("parts")
        families = row.get("families")
        row_id = row.get("id")
        grid = row.get("grid")
        front = row.get("front")
        samples = row.get("samples")
        if (
            not isinstance(parts, (list, tuple))
            or len(parts) != 2
            or not all(_is_int(p) and p > 0 for p in parts)
            or parts[0] == parts[1]
            or not isinstance(families, (list, tuple))
            or len(families) != 2
            or not all(isinstance(f, str) and f.strip() not in BAD_FAMILIES for f in families)
            or not _is_int(row_id)
            or not isinstance(grid, str)
            or not grid.strip()
            or not _is_int(front)
            or front not in parts
            or not _is_int(samples)
            or samples < MIN_SAMPLES
        ):
            continue
        a, b = int(parts[0]), int(parts[1])
        other = b if front == a else a
        if row.get("back") is not None and row.get("back") != other:
            continue
        if "original_front" in row and row["original_front"] != front:
            continue
        state = str(row.get("state", ""))
        orig_state = row.get("original_state")
        cue = str(row.get("cue", ""))
        orig_cue = None if row.get("original_cue") is None else str(row["original_cue"])
        if state in REJECT_STATES or (orig_state is not None and str(orig_state) in REJECT_STATES):
            continue
        if cue in REJECT_CUES or (orig_cue is not None and orig_cue in REJECT_CUES):
            continue
        scores = row.get("scores")
        if scores is not None:
            if not isinstance(scores, (list, tuple)) or len(scores) != 2:
                continue
            s0, s1 = _strength(scores[0]), _strength(scores[1])
            if not (math.isfinite(s0) and math.isfinite(s1)) or min(s0, s1) > 1e-6:
                continue
            win = s0 if front == a else s1
            if win < MIN_SCORE:
                continue
        margin = row.get("margin")
        if margin is not None:
            m_val = _strength(margin)
            if not math.isfinite(m_val) or m_val < MIN_MARGIN:
                continue
        quality = _measured_quality(row, a, b, int(front), cue, orig_cue)
        if quality is None:
            continue
        support_factor = min(1.0, math.sqrt(samples / SAMPLE_SAT))
        weight = round(min(1.0, max(0.0, quality * (0.4 + 0.6 * support_factor))), 4)
        if weight <= 0.0:
            continue
        candidates.append(
            {
                "parts": [a, b],
                "families": [families[0].strip(), families[1].strip()],
                "front": int(front),
                "weight": float(weight),
                "grid": grid.strip(),
                "id": int(row_id),
            }
        )
    return _drop_local_cycles(candidates)
