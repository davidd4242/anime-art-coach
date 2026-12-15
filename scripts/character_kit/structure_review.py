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


def local_hypotheses(folder, geometry, face, comparisons):
    """Offer local attachment hypotheses only where the native order abstained.

    A visible endpoint and a boundary spanning the same appendage are
    stronger evidence than the generic fact that clothing can cover skin.
    Keep disagreements and inlays explicit. These rows never modify the
    original contact table, paint masks, ownership or repair constraints.
    """
    parts = {row["id"]: row for row in read(folder / "parts.json")}
    output = []
    attachments = defaultdict(list)
    for seam in geometry["contacts"]:
        if seam["cue"] in ("depth_consensus", "narrow_depth_step", "continuous_contour"):
            attachments[tuple(sorted(seam["parts"]))].append(seam)
    for seam, check in zip(geometry["contacts"], comparisons, strict=True):
        if seam["front"] is not None or seam["cue"] == "conflicting_cues":
            continue
        families = seam["families"]
        if len(set(families)) < 2 or "unknown" in families:
            continue
        ids = dict(zip(families, seam["parts"], strict=True))
        l, t, r, b = seam["box"]
        x, y = np.mean(seam["banks"], axis=0)
        votes = seam["junction_votes"]
        proposals = []
        rules = []

        def add(name, rule, proposals=proposals, rules=rules):
            proposals.append(name)
            rules.append(rule)

        inlay = seam["cue"] == "possible_inlay"
        if check["other_front"] is not None and not inlay:
            add(check["other_front"], "second_scale_seam")
        if max(votes) >= 2 and max(votes) >= 4 * min(votes) and not inlay:
            add(families[int(np.argmax(votes))], "uninterrupted_contour")
        if "trim" in ids:
            host = next(name for name in families if name != "trim")
            detail = parts[ids["trim"]]
            support = parts[ids[host]]
            u, v, j, k = detail["box"]
            a, c, d, e = support["box"]
            overlap = max(0, min(d, j) - max(a, u)) * max(0, min(e, k) - max(c, v))
            if inlay:
                # A repeated border of the same short attachment can turn back
                # on itself. Do not propagate a remote ordering along a large sash.
                radius = min(0.75 * np.hypot(j - u, k - v), 1.65 * np.sqrt(detail["pixels"]))
                witnesses = [
                    s
                    for s in attachments[tuple(sorted(seam["parts"]))]
                    if np.linalg.norm(np.mean(s["banks"], axis=0) - [x, y]) <= radius
                ]
                if (
                    len(witnesses) >= 2
                    and all(s["front"] == ids["trim"] for s in witnesses)
                    and check["other_front"] in (None, "trim")
                ):
                    add("trim", "repeated_attachment_border")
            if (
                seam["cue"] != "possible_inlay"
                and detail["pixels"] < 0.24 * support["pixels"]
                and overlap > 0.55 * (j - u) * (k - v)
                and seam["samples"] >= 0.28 * np.sqrt(detail["pixels"])
            ):
                add("trim", "enclosed_trim")
        if set(families) == {"face", "hair"} and face.get("eyes"):
            eyelid = max(eye["box"][3] for eye in face["eyes"])
            eyes = [eye["box"] for eye in face["eyes"]]
            bounds = parts[ids["hair"]]["box"]
            if y <= eyelid and min(e[0] for e in eyes) <= x <= max(e[2] for e in eyes) and bounds[1] < y:
                add("hair", "fringe_inside_face")
        if "leg" in ids and ("cloth" in ids or "shoe" in ids):
            layer = "cloth" if "cloth" in ids else "shoe"
            x0, top, x1, bottom = parts[ids["leg"]]["box"]
            segment_width = max(1, x1 - x0)
            reach = max(2, 0.14 * min(segment_width, (bottom - top)))
            start = abs(y - top) if layer == "cloth" else abs(y - bottom)
            surface = parts[ids[layer]]["box"]
            spans = surface[1] < y - reach if layer == "cloth" else surface[3] > y + reach
            if (
                spans
                and (r - l) > 0.65 * (b - t)
                and r - l > min(0.16 * segment_width, 1.8 * reach)
                and start <= reach
            ):
                add(layer, "transverse_clothing_edge")
        if not proposals or len(set(proposals)) > 1:
            continue
        lead = proposals[0]
        differences = [v for v in seam["depth_differences"] if v is not None]
        opposed = [v for v in differences if (v if lead == families[0] else -v) < -0.03]
        if opposed and (len(opposed) > 1 or not any(t == "uninterrupted_contour" for t in rules)):
            continue
        front = ids[lead]
        output.append(
            {
                "id": seam["id"],
                "front": front,
                "back": next(i for i in seam["parts"] if i != front),
                "front_family": lead,
                "evidence": rules,
                "grid": seam["grid"],
                "state": "review_only",
            }
        )
    return output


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
    alternatives = local_hypotheses(native, primary, a["face"], checks["order"])
    return {
        "items": checks,
        "suggested_contacts": alternatives,
        "counts": {k: dict(Counter(r["status"] for r in v)) for k, v in checks.items()},
        "scope": "Local support on two scales, before mechanics. No override of the original.",
    }
