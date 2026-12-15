"""Score a completed inventory against independent, source-bound visual probes.

The inference module does not import this file or accept probe coordinates.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import itertools

from character_kit import inspection
from character_kit import reading_paint as paint
from character_kit import visible_parts as parts
from character_kit.observe import read, write


def _match_joints(expected, observed, scale, limit):
    if not expected or not observed:
        return [None] * len(expected)
    distance = np.linalg.norm(
        np.asarray(expected)[:, None] - ((np.asarray(observed)[None, :] + 0.5) / scale - 0.5), axis=2
    )
    # Prefer more correct matches over smaller residuals for already distant pairs.
    row, col = linear_sum_assignment(distance + (distance > limit) * 1e5)
    result = [None] * len(expected)
    for i, j in zip(row, col, strict=True):
        result[i] = (int(j), float(distance[i, j]))
    return result


def _segment_query(segment, lines, radius):
    a, b = np.array(segment).reshape(2, 2)
    axis = b - a
    size = np.linalg.norm(axis)
    if size <= 0:
        raise ValueError("Zero-length segment")
    if not lines:
        return {"state": "absent"}
    segments = np.array(lines)
    xy = segments[:, 0]
    d = segments[:, 1] - xy
    delta = (b + a) * 0.5 - xy
    length = np.maximum(np.linalg.norm(d, axis=1), 1e-8)
    t = np.clip((delta * d).sum(1) / length**2, 0, 1)
    gap = np.linalg.norm(delta - t[:, None] * d, axis=1)
    k = int(np.argmin(gap))
    if gap[k] > radius:
        return {"state": "absent", "gap": round(float(gap[k]), 2)}
    cos = abs(d[k] @ axis) / (size * length[k])
    angle = float(np.degrees(np.arccos(np.clip(cos, 0, 1))))
    return {
        "state": "hit" if angle <= 30 else "angle",
        "error_deg": round(angle, 2),
        "gap": round(float(gap[k]), 2),
    }


def _which_order(ids, cls, relations, expect, scale, height):
    a, b, *xy = expect
    pts = np.array(xy).reshape(2, 2)
    (x, y), (u, v) = np.floor((pts + 0.5) * scale).astype(int)
    ka, kb = int(ids[y, x]), int(ids[v, u])
    if not ka or not kb or parts.FAMILIES[cls[y, x]] != a or parts.FAMILIES[cls[v, u]] != b:
        return "ownership"
    candidates = [r for r in relations if set(r["parts"]) == {ka, kb}]
    if not candidates:
        return "unknown"
    # Match by the closest local contact to the annotated transect,
    # independently of the predicted order or its confidence.
    banks = np.array([r["banks"] for r in candidates]).mean(1)
    mid = np.array([x + u, y + v]) * 0.5
    error = np.linalg.norm(banks - mid, axis=1)
    k = int(error.argmin())
    if error[k] > max(height * 0.026, 0.72 * np.hypot(x - u, y - v)):
        return "unknown"
    pick = candidates[k]
    if pick["front"] is None:
        return "unknown"
    if pick["front"] == kb:
        return "reversed"
    return "attachment" if pick["state"] == "attachment" else "depth_or_contour"


def _summary(rows):
    out = {}
    for key in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == key]
        out[key] = {
            "n": len(subset),
            "hit": sum(int(r["hit"]) for r in subset),
            "states": dict(Counter(r["state"] for r in subset)),
        }
    return out


def _validate(grid, checks):
    if len(grid) != 2 or not all(type(n) is int and n >= 1 for n in grid):
        raise ValueError("Invalid evaluation grid")

    def point(xy):
        if len(xy) != 2 or not all(type(v) is int and 0 <= v < limit for v, limit in zip(xy, grid)):
            raise ValueError(f"Probe outside grid: {xy}")

    classes = set(parts.FAMILIES[1:-1])
    if set(checks) - classes - {"paint", "landmarks", "eye_state", "locks", "fold", "order"}:
        raise ValueError("Unknown group of probes")
    for key in classes:
        for xy in checks.get(key, []):
            point(xy)
    for group in ("landmarks", "paint"):
        for key, values in checks.get(group, {}).items():
            if group == "paint" and key not in paint.TONES[1:-1]:
                raise ValueError("Unknown paint label")
            for xy in values:
                point(xy)
    for key in ("locks", "fold"):
        for line in checks.get(key, []):
            point(line[:2])
            point(line[2:])
    for a, b, *line in checks.get("order", []):
        if a not in classes or b not in classes or a == b:
            raise ValueError("Invalid material pair")
        point(line[:2])
        point(line[2:])


def evaluate(report, geom, landmarks, planes, expected):
    if report["source_sha256"] != expected["sha256"] or report["size"] != expected["size"]:
        raise ValueError("Probes are for a different original")
    _validate(expected["grid"], expected["checks"])
    w, h = report["size"]
    gw, gh = expected["grid"]
    scale = np.array([w / gw, h / gh])
    checks = expected["checks"]
    cls = planes["material"]
    tone = planes["paint"]
    rows = []

    def add(group, label, xy, state, hit, **extra):
        rows.append(dict(group=group, expected=label, probe=xy, state=state, hit=bool(hit), **extra))

    for key in parts.FAMILIES[1:-1]:
        for p in checks.get(key, []):
            x, y = np.floor((np.array(p) + 0.5) * scale).astype(int)
            predicted = parts.FAMILIES[cls[y, x]]
            state = (
                "hit" if predicted == key else "missing" if predicted in ("unknown", "outside") else "wrong"
            )
            add(
                "material",
                key,
                p,
                state,
                state == "hit",
                prediction=predicted,
                review=int(planes["review"][y, x]),
            )
    face = landmarks["face"]
    for which, points in checks.get("landmarks", {}).items():
        facial = which in ("eye", "nose", "mouth")
        features = face["features"] if facial else landmarks["joints"]
        names = [
            key
            for key, r in features.items()
            if (key.split("_")[0] == which if facial else key.endswith("_" + which))
            and r.get("grid") is not None
            and r.get("state") != "uncertain"
        ]
        candidates = [features[key]["xy"] for key in names]
        delta = (0.012 if facial else 0.04) * gh
        matches = _match_joints(points, candidates, scale, delta)
        for point, match in zip(points, matches, strict=True):
            name = names[match[0]] if match else None
            hit = match is not None and match[1] <= delta
            state = (
                "absent" if match is None else features[name].get("state", "measured") if hit else "distant"
            )
            add(
                "face" if facial else "joint",
                which,
                point,
                state,
                hit,
                prediction=name,
                error=None if not match else round(match[1], 2),
            )
    eyes = sorted(face["eyes"], key=lambda e: e["box"][0])
    for j, state in enumerate(checks.get("eye_state", [])):
        reading = eyes[j] if j < len(eyes) else None
        observed = (
            "missing"
            if not reading
            else "closed"
            if reading["closed_or_narrow"]
            else "open"
            if "iris" in reading
            else "uncertain"
        )
        source = {"basis": "cross_scale_review"} if reading and reading.get("source") == "cross_scale" else {}
        add("eyes", state, j, observed, observed == state, **source)
    tracks = []
    for row in geom["tracks"]:
        p = (np.asarray(row["axis"]) + 0.5) / scale - 0.5
        tracks.extend(itertools.pairwise(p))
    folds = [(np.array([row["start"], row["end"]]) + 0.5) / scale - 0.5 for row in geom["folds"]]
    for task, lines, reach in [("locks", tracks, 0.014), ("fold", folds, 0.016)]:
        for line in checks.get(task, []):
            item = _segment_query(line, lines, reach * gh)
            state = item.pop("state")
            add(task, "axis", line, state, state == "hit", **item)
    for pair in checks.get("order", []):
        answer = _which_order(planes["part_id"], cls, geom["contacts"], pair, scale, h)
        add("order", pair[0] + ">" + pair[1], pair[2:], answer, answer in ("depth_or_contour", "attachment"))
    for key, points in checks.get("paint", {}).items():
        code = paint.TONES.index(key)
        for p in points:
            x, y = np.floor((np.array(p) + 0.5) * scale).astype(int)
            narrow = key in ("line", "highlight")
            r = round(0.003 * h) if narrow else 1
            patch = tone[max(0, y - r) : y + r + 1, max(0, x - r) : x + r + 1]
            owner = int(np.bincount(patch.ravel()).argmax())
            hit = (patch == code).any() if narrow else owner == code
            add(
                "paint",
                key,
                p,
                "hit" if hit else "miss",
                hit,
                centre=paint.TONES[tone[y, x]],
                modal=paint.TONES[owner],
            )
    per_class = {}
    group = [row for row in rows if row["group"] == "material"]
    for name in parts.FAMILIES[1:-1]:
        tp = sum(r["hit"] and r["expected"] == name for r in group)
        fp = sum(not r["hit"] and r["prediction"] == name for r in group)
        fn = sum(not r["hit"] and r["expected"] == name for r in group)
        per_class[name] = {"tp": tp, "fp": fp, "fn": fn}
    return {
        "source_sha256": report["source_sha256"],
        "grid": [gw, gh],
        "summary": _summary(rows),
        "material": per_class,
        "items": rows,
    }


def score(source, folder, probe_file):
    inspection.verify(source, folder)
    planes = {}
    for code in ("material", "paint", "part_id", "review"):
        with Image.open(folder / (code + ".png")) as pic:
            planes[code] = np.array(pic)
    report, geom, landmarks = [read(folder / (x + ".json")) for x in ("inspection", "structure", "landmarks")]
    from character_kit.observe import digest

    record = evaluate(report, geom, landmarks, planes, read(probe_file))
    return dict(
        record, probes_sha256=digest(probe_file), inspection_sha256=digest(folder / "inspection.json")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "folder", "probes", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new score file")
    record = score(args.source, args.folder, args.probes)
    write(args.output, record)
    print({key: (v["hit"], v["n"]) for key, v in record["summary"].items()})
