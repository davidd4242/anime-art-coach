"""Compare two independent readings in image space. IDs never cross image versions."""

from __future__ import annotations

import itertools
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from .observe import read


def _front(row):
    if row["front"] is None:
        return None
    return row["families"][row["parts"].index(row["front"])]


def contacts(original, smaller, scale, radius):
    """Only compare the nearest local seam with the same pair of visible families."""
    groups = defaultdict(list)
    for remote in smaller:
        mid = (np.mean(remote["banks"], axis=0) + 0.5) * scale - 0.5
        groups[tuple(sorted(remote["families"]))].append((mid, remote))
    for local in original:
        mid = np.mean(local["banks"], axis=0)
        available = groups[tuple(sorted(local["families"]))]
        best = min(available, key=lambda r: np.linalg.norm(r[0] - mid), default=None)
        chosen = best[1] if best is not None and np.linalg.norm(best[0] - mid) <= radius else None
        here = _front(local)
        there = _front(chosen) if chosen else None
        if here is None:
            status = "native_unresolved"
        elif there is None:
            status = "missing_support"
        elif here != there:
            status = "order_reversal"
        elif "attachment" in (local["state"], chosen["state"]):
            status = "attachment_only"
        else:
            status = "consistent"
        yield {
            "id": local["id"],
            "front": here,
            "other_front": there,
            "status": status,
            "counterpart": chosen["id"] if chosen else None,
        }


def _segments(rows, scale, tracks):
    for item in rows:
        coords = item["axis"] if tracks else [item["start"], item["end"]]
        if len(coords) < 2:
            continue
        points = (np.asarray(coords) + 0.5) * scale - 0.5
        for a, b in itertools.pairwise(points):
            line = b - a
            length = np.linalg.norm(line)
            if length > 1e-6:
                yield item["id"], a, b, line / length


def axes(original, smaller, scale, radius, *, tracks):
    """Nearest segment first; a parallel but more distant line cannot rescue the reading."""
    segments = list(_segments(smaller, scale, tracks))
    counts = defaultdict(Counter)
    if segments:
        starts = np.array([s[1] for s in segments])
        ends = np.array([s[2] for s in segments])
        headings = np.array([s[3] for s in segments])
        index = cKDTree((starts + ends) * 0.5)
        limit = radius + 0.5 * np.max(np.linalg.norm(ends - starts, axis=1))
        for key, a, b, direction in _segments(original, 1, tracks):
            mid = (a + b) * 0.5
            near = index.query_ball_point(mid, limit)
            if not near:
                continue
            edge = ends[near] - starts[near]
            relative = mid - starts[near]
            weight = (edge * relative).sum(1) / (edge**2).sum(1)
            gaps = np.linalg.norm(relative - np.clip(weight, 0, 1)[:, None] * edge, axis=1)
            j = int(gaps.argmin())
            if gaps[j] <= radius:
                cosine = abs(np.sum(direction * headings[near[j]]))
                counts[key]["consistent" if cosine >= np.sqrt(0.75) else "different_axis"] += 1
    for row in original:
        key = row["id"]
        total = max(1, len(row["axis"]) - 1) if tracks else 1
        match = counts[key]["consistent"]
        wrong = counts[key]["different_axis"]
        status = (
            "consistent" if 2 * match > total else ("different_axis" if wrong > match else "missing_support")
        )
        yield {"id": key, "samples": total, "aligned": match, "different_axis": wrong, "status": status}


def compare(native, other, scale, height):
    a, b = [read(folder / "landmarks.json") for folder in (native, other)]
    primary, lower = [read(folder / "structure.json") for folder in (native, other)]
    checks = {}
    for key, left, right, tol in [
        ("joints", a["joints"], b["joints"], 0.027),
        ("face", a["face"]["features"], b["face"]["features"], 0.01),
    ]:
        rows = []
        for name in sorted(set(left) | set(right)):
            one = left.get(name, {})
            two = right.get(name, {})
            delta = None
            if not one.get("grid") or not two.get("grid"):
                status = "missing_support"
            else:
                delta = float(
                    np.linalg.norm(np.asarray(one["xy"]) + 0.5 - (np.asarray(two["xy"]) + 0.5) * scale)
                )
                if delta > height * tol:
                    status = "different_position"
                elif key == "joints" and (one.get("state") != "projected" or two.get("state") != "projected"):
                    status = "inferred"
                else:
                    status = "consistent"
            rows.append({"id": name, "status": status, "gap": round(delta, 2) if delta is not None else None})
        checks[key] = rows
    checks["order"] = list(contacts(primary["contacts"], lower["contacts"], scale, 0.012 * height))
    checks["tracks"] = list(axes(primary["tracks"], lower["tracks"], scale, 0.01 * height, tracks=True))
    checks["fold_edges"] = list(axes(primary["folds"], lower["folds"], scale, 0.012 * height, tracks=False))
    return {
        "items": checks,
        "counts": {k: dict(Counter(r["status"] for r in v)) for k, v in checks.items()},
        "scope": "Local support on two scales, before mechanics. No override of the original.",
    }
