"""Select unresolved contacts for a one-shot visual review card."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np


def _finite_unit(val: Any) -> float | None:
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x) or x < 0.0 or x > 1.0:
        return None
    return x


def _parse(row: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    cid = row.get("id")
    if isinstance(cid, bool) or not isinstance(cid, (int, np.integer)) or int(cid) <= 0:
        return None
    parts = row.get("parts")
    families = row.get("families")
    xy = row.get("xy")
    if (
        not isinstance(parts, (list, tuple))
        or len(parts) != 2
        or not isinstance(families, (list, tuple))
        or len(families) != 2
        or not isinstance(xy, (list, tuple, np.ndarray))
        or len(xy) != 2
    ):
        return None
    p0, p1 = str(parts[0]), str(parts[1])
    if p0 == p1:
        return None
    f0, f1 = str(families[0]).strip().lower(), str(families[1]).strip().lower()
    if not f0 or not f1:
        return None
    x, y = _finite_unit(xy[0]), _finite_unit(xy[1])
    ink = _finite_unit(row.get("ink"))
    peer = _finite_unit(row.get("peer_confidence"))
    shape = _finite_unit(row.get("shape_confidence"))
    try:
        samples = int(row.get("samples"))
        paired = int(row.get("paired"))
        delta_e = float(row.get("delta_e"))
    except (TypeError, ValueError):
        return None
    if (
        x is None
        or y is None
        or ink is None
        or peer is None
        or shape is None
        or not np.isfinite(delta_e)
        or delta_e < 0.0
        or samples < 6
        or paired < 3
        or (delta_e < 4.0 and ink < 0.15)
        or (shape >= 0.92 and peer >= 0.92)
    ):
        return None
    paired_eff = min(paired, samples)
    support = 0.5 * (samples / (samples + 16.0)) + 0.5 * (paired_eff / (paired_eff + 8.0)) * (
        0.4 + 0.6 * (paired_eff / samples)
    )
    s_color = delta_e / (delta_e + 14.0)
    clarity = 0.6 * max(s_color, 0.85 * ink) + 0.4 * (0.6 * s_color + 0.4 * ink)
    quality = 0.45 * support + 0.55 * clarity
    if quality < 0.32:
        return None
    peer_term = 0.30 + 0.70 * peer
    review_need = 1.0 - 0.75 * (shape**1.8)
    base = quality * (0.50 * peer_term + 0.50 * review_need)
    if base < 0.28:
        return None
    return {
        "id": int(cid),
        "parts_key": tuple(sorted((p0, p1))),
        "fam_key": tuple(sorted((f0, f1))),
        "xy": (x, y),
        "base": float(base),
        "tie": (-round(float(base), 9), -samples, -paired_eff, -round(delta_e, 6), round(x, 6), round(y, 6)),
    }


def choose(candidates: Iterable[Mapping[str, Any]], limit: int = 6) -> list[int]:
    """Deterministically pick up to limit (0..8) unresolved contact IDs for visual review."""
    if isinstance(limit, bool):
        raise ValueError("limit must be an integer")  # noqa: TRY004 - invalid selection settings
    cap = max(0, min(8, int(limit)))
    if cap == 0 or not candidates:
        return []

    by_id: dict[int, dict[str, Any]] = {}
    for row in candidates:
        item = _parse(row)
        if item is None:
            continue
        prev = by_id.get(item["id"])
        if prev is None or item["tie"] < prev["tie"]:
            by_id[item["id"]] = item

    pool = list(by_id.values())
    selected: list[dict[str, Any]] = []
    used_parts: set[tuple[str, str]] = set()
    fam_counts: dict[tuple[str, str], int] = {}

    while pool and len(selected) < cap:
        best_item: dict[str, Any] | None = None
        best_key: tuple[float, int] | None = None
        for item in pool:
            if item["parts_key"] in used_parts:
                continue
            if selected:
                d = min(
                    float(np.hypot(item["xy"][0] - s["xy"][0], item["xy"][1] - s["xy"][1])) for s in selected
                )
                if d < 0.05 and fam_counts.get(item["fam_key"], 0) > 0:
                    continue
                spatial = 0.35 + 0.65 * min(1.0, d / 0.28)
            else:
                spatial = 1.0
            coverage = 1.0 / (1.0 + 0.65 * fam_counts.get(item["fam_key"], 0))
            utility = item["base"] * spatial * coverage
            if selected and utility < 0.24:
                continue
            key = (-round(utility, 9), item["id"])
            if best_key is None or key < best_key:
                best_key = key
                best_item = item
        if best_item is None:
            break
        selected.append(best_item)
        used_parts.add(best_item["parts_key"])
        fam_counts[best_item["fam_key"]] = fam_counts.get(best_item["fam_key"], 0) + 1
        pool = [c for c in pool if c["id"] != best_item["id"] and c["parts_key"] != best_item["parts_key"]]

    return [item["id"] for item in selected]
