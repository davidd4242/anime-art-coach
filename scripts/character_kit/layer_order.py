"""Resolve an order per visible contact. Never impose one depth sort on the whole person."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from . import layer_anatomy as anatomy
from . import reading_paint as paint
from . import visible_parts as vp


def _edges(owner, box, ids):
    """Neighbour pairs in a bounded section, always oriented from ids[0] to ids[1]."""
    l, t, r, b = box
    fragment = owner[t:b, l:r]
    samples = []
    for a, c, dx, dy in [(fragment[:, :-1], fragment[:, 1:], 1, 0), (fragment[:-1], fragment[1:], 0, 1)]:
        for sign in (1, -1):
            i, j = ids if sign > 0 else ids[::-1]
            y, x = np.nonzero((a == i) & (c == j))
            if len(x):
                samples.append(
                    np.column_stack(
                        (
                            x + l + (sign < 0) * dx,
                            y + t + (sign < 0) * dy,
                            np.full(len(x), dx * sign),
                            np.full(len(y), dy * sign),
                        )
                    )
                )
    if not samples:
        return np.empty((0, 4), int)
    points = np.vstack(samples)
    return points[np.linspace(0, len(points) - 1, min(96, len(points))).astype(int)]


def _side(view, owner, key, x, y, dx, dy):
    """Check the light step perpendicular to the seam, stopping at a second boundary."""
    h, w = owner.shape
    span = view.width
    near = max(2, round(1.65 * span))
    far = max(near + 3, round(min(h * 0.024, span * 10)))
    steps = np.arange(far + 1)
    xx = x[:, None] + dx[:, None] * steps
    yy = y[:, None] + dy[:, None] * steps
    inside = (xx >= 0) & (yy >= 0) & (xx < w) & (yy < h)
    ix = yy.clip(0, h - 1), xx.clip(0, w - 1)
    connected = np.logical_and.accumulate(inside & (owner[ix] == key) & (view.raw[ix][:, :, 3] > 225), axis=1)
    depth = view["inverse_depth"][ix] / 65535.0
    tones = view["paint"][ix]
    valid = connected & np.isin(tones, [paint.BASE, paint.SHADOW, paint.TRANSITION])
    # Small distances lose the coloured outline. Larger distances must
    # remain inside this same visible strip, never across a detached patch.
    inner = valid & (steps >= max(1, near // 2)) & (steps <= near + 1)
    outer = valid & (steps >= max(near + 2, round(far * 0.64)))
    active = inner.any(1) & (outer.sum(1) >= 2)
    result = {
        "extent": round(float(np.median(connected.sum(1))), 2),
        "supported": int(active.sum()),
        "rays": len(x),
        "cast_fraction": 0.0,
        "bank": None,
        "median_drop": None,
        "inverse_depth": None,
    }
    if inner.any():
        yi, xi = np.nonzero(inner)
        p = len(yi) // 2
        result["bank"] = [int(xx[yi[p], xi[p]]), int(yy[yi[p], xi[p]])]
    if not active.any():
        return result
    lab = cv2.cvtColor(view.raw[ix][:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)

    def mean(array, where):
        return (array * where).sum(1)[active] / np.maximum(1, where.sum(1)[active])

    before = np.column_stack([mean(channel, inner) for channel in cv2.split(lab)])
    after = np.column_stack([mean(channel, outer) for channel in cv2.split(lab)])
    drop = after[:, 0] - before[:, 0]
    tint = np.linalg.norm(after[:, 1:] - before[:, 1:], axis=1)
    in_shadow = mean(tones == paint.SHADOW, inner)
    far_shadow = mean(tones == paint.SHADOW, outer)
    dark = (drop > 4.5) & (drop < 41) & (tint < 16) & ((in_shadow > far_shadow + 0.25) | (drop > 9))
    result.update(
        cast_fraction=round(float(dark.mean()), 4),
        median_drop=round(float(np.median(drop)), 2),
        inverse_depth=round(float(np.median(mean(depth, outer))), 4),
    )
    return result


def _profiles(view, owner, row):
    points = _edges(owner, row["box"], row["parts"])
    if not len(points):
        return []
    x, y, dx, dy = points.T
    a, b = row["parts"]
    return [_side(view, owner, a, x, y, -dx, -dy), _side(view, owner, b, x + dx, y + dy, dx, dy)]


def contour_vote(owners, row, span):
    """Which of two outlines continues through a local T junction?

    A continuous contour subtends nearly half a circle, while the
    terminating side occupies a smaller arc. Require a *single* connected
    arc at two radii. Never carry a vote around the rest of the part.
    """
    edges = _edges(owners, row["box"], row["parts"])
    if len(edges) < 5:
        return None
    x, y, dx, dy = edges.T
    theta = np.arange(48) * np.pi / 24
    u, v = x + dx * 0.5, y + dy * 0.5
    a, b = row["parts"]
    signed = []
    for radius in (max(4, span * 3), max(8, span * 6)):
        px = np.rint(u[:, None] + radius * np.cos(theta)).astype(int)
        py = np.rint(v[:, None] + radius * np.sin(theta)).astype(int)
        valid = ((px >= 0) & (px < owners.shape[1]) & (py >= 0) & (py < owners.shape[0])).all(1)
        ring = owners[py.clip(0, len(owners) - 1), px.clip(0, owners.shape[1] - 1)]
        first, second = ring == a, ring == b
        m, n = first.sum(1), second.sum(1)
        third = (~first & ~second).sum(1)
        for code in (first, second):
            valid &= np.count_nonzero(code != np.roll(code, 1, axis=1), axis=1) == 2
        valid &= (third >= 6) & (third <= 24) & (np.minimum(m, n) >= 4)
        # A silhouette contributes less evidence than a third painted surface.
        strength = np.where((ring == 0).sum(1) >= third * 0.8, 0.6, 1.0)
        gap = abs(24 - n) - abs(24 - m)
        valid &= (np.minimum(abs(24 - n), abs(24 - m)) <= 4) & (np.abs(gap) >= 7)
        signed.append(np.where(valid, np.sign(gap) * strength, 0))
    votes = np.where(signed[0] * signed[1] > 0, signed[0], 0)
    count_a, count_b = float(votes[votes > 0].sum()), float(-votes[votes < 0].sum())
    if max(count_a, count_b) < 1.8 or max(count_a, count_b) < 3 * min(count_a, count_b):
        return None
    return a if count_a > count_b else b, round(max(count_a, count_b), 2)


def _pose_edges(row, table, face, span):
    """Read local geometry of a forehead, cuff, hem or wearable attachment."""
    names = row["families"]
    ids = row["parts"]
    host = dict(zip(names, ids, strict=True))
    l, t, r, b = row["box"]
    x, y = np.mean(row["banks"], axis=0)
    if set(names) == {"hair", "face"}:
        eyes = face.get("eyes", [])
        if eyes:
            a, _, u, _ = table[host["face"]]["box"]
            upper = table[host["hair"]]["box"][1]
            if a <= x < u and upper < y - 2 * span and y <= max(v["box"][3] for v in eyes):
                yield host["hair"], "fringe_across_face", 2.4
    if "trim" in host:
        ornament = table[host["trim"]]
        parent = table[next(i for i in ids if i != ornament["id"])]
        a, c, u, v = ornament["box"]
        q, g, s, z = parent["box"]
        overlap = max(0, min(u, s) - max(a, q)) * max(0, min(v, z) - max(c, g))
        small = ornament["pixels"] < 0.32 * parent["pixels"]
        if (
            small
            and overlap > 0.60 * (u - a) * (v - c)
            and row["samples"] >= 0.15 * np.sqrt(ornament["pixels"])
        ):
            yield ornament["id"], "local_attachment", 1.5
    if "hair" in host and ("cloth" in host or "arm" in host):
        hair = table[host["hair"]]
        other = table[next(i for i in ids if i != hair["id"])]
        a, c, u, v = hair["box"]
        if (r - l) < 0.55 * (b - t) and (u - a) < 0.36 * (v - c) and hair["pixels"] < 0.2 * other["pixels"]:
            # One narrow wisp entirely inside a garment is more plausible
            # on top than a hole shaped like the wisp, but it needs support.
            q, g, s, z = other["box"]
            if q < x < s and g < y < z and (q < a < u < s or g < c < v < z):
                yield hair["id"], "narrow_overlaid_strand", 1.25
    skin = next((n for n in names if n in ("leg", "arm")), None)
    cloth = next((n for n in names if n in ("cloth", "shoe")), None)
    if not skin or not cloth:
        return
    bare = table[host[skin]]
    panel = table[host[cloth]]
    a, c, u, v = bare["box"]
    q, g, s, z = panel["box"]
    # Inspect an observed opening only, not a whole arm or leg. A hand
    # above cloth must not be reversed by a generic clothing prior.
    width = max(2, min(v - c, u - a))
    reach = max(span * 4, width * 0.28)
    top = abs(y - c) < reach and g < y - reach and v > y + reach
    bottom = abs(y - v) < reach and z > y + reach and c < y - reach
    lateral = (abs(x - a) < reach and q < x - reach) or (abs(x - u) < reach and s > x + reach)
    cross = (r - l) > 0.60 * (b - t) and (r - l) >= max(2, span * 2)
    if skin == "leg" and cross and ((cloth == "shoe" and bottom) or (cloth == "cloth" and top)):
        yield panel["id"], "hem_at_visible_limb", 2.25
    elif skin == "arm" and cloth == "cloth" and (top or bottom or lateral):
        limb = {p["bone"] for p in bare["supports"] if p["direct"]}
        garment = {p["bone"] for p in panel["supports"] if p["direct"]}
        if limb & garment:
            yield panel["id"], "cuff_on_common_limb", 1.25


def _obstructions(row, curves, radius):
    for arc in curves:
        if arc["front"] not in row["parts"]:
            continue
        back = next(k for k in row["parts"] if k != arc["front"])
        for key, xy in zip(arc["behind"], arc["crossings"], strict=True):
            x, y = xy
            l, t, r, b = row["box"]
            if key == back and l - radius <= x < r + radius and t - radius <= y < b + radius:
                yield arc["front"], arc["id"]


def _native_rows(view, owners, family, geometry, splits):
    group = geometry["contacts"]
    for source in group:
        ids = [int(owners[y, x]) for x, y in source["banks"]]
        classes = [vp.FAMILIES[family[y, x]] for x, y in source["banks"]]
        if not all(ids) or ids[0] == ids[1] or classes[0] == classes[1]:
            continue
        same = ids == source["parts"] and classes == source["families"]
        row = {k: source[k] for k in ("id", "box", "grid", "banks", "samples")}
        row.update(
            parts=ids,
            families=classes,
            original_front=source["front"] if same else None,
            original_state=source["state"] if same else "changed_surface",
            original_cue=source["cue"] if same else "changed_surface",
        )
        yield row
    # When a connected patch split from an original owner, the original
    # contact table has no row for that newly exposed local boundary.
    for j, piece in enumerate(splits, 1):
        child, parent = piece["id"], piece["source_part"]
        if parent == 0:
            continue
        x, y, r, b = piece["box"]
        box = [max(0, x - 1), max(0, y - 1), min(owners.shape[1], r + 1), min(owners.shape[0], b + 1)]
        points = _edges(owners, box, [child, parent])
        if len(points) < 4:
            continue
        a, c, dx, dy = map(int, points[len(points) // 2])
        classes = [vp.FAMILIES[family[c, a]], vp.FAMILIES[family[c + dy, a + dx]]]
        if classes[0] == classes[1]:
            continue
        yield {
            "id": max((item["id"] for item in group), default=0) + j,
            "parts": [child, parent],
            "families": classes,
            "banks": [[a, c], [a + dx, c + dy]],
            "box": box,
            "grid": view.grid.locate(a, c),
            "samples": len(points),
            "original_front": None,
            "original_state": "new_seam",
            "original_cue": "new_seam",
        }


def decide(row):
    """One vote per independent evidence family. Abstain on balanced opposite evidence."""
    a, b = row["parts"]
    votes = {a: {}, b: {}}
    for hint in row["evidence"]:
        selected = votes[hint["front"]]
        key = hint["source"]
        selected[key] = max(selected.get(key, 0), hint["weight"])
    scores = [round(sum(votes[key].values()), 3) for key in (a, b)]
    k = int(scores[1] > scores[0])
    leader = b if k else a
    margin = round(scores[k] - scores[1 - k], 3)
    primary = row["original_front"]
    status = "unknown"
    front = None
    cue = "insufficient_support"
    if primary is not None:
        front = primary
        status = row["original_state"]
        cue = row["original_cue"]
        if leader != primary and margin >= 1.8:
            cue = "conflicting_order"
            front = None
            status = "unknown"
    elif scores[k] >= 2.1 and margin >= 1.15:
        sources = set(votes[leader])
        # A language model, a single attachment guess or an isolated depth
        # sample is never the sole basis for an order.
        strong = bool(sources & {"bridge", "terminal", "cast", "contour"})
        if strong or len(sources) >= 2:
            front = leader
            status = "attachment" if "attachment" in sources else "hypothesis"
            cue = max((h for h in row["evidence"] if h["front"] == leader), key=lambda e: e["weight"])["cue"]
    if front is None and scores[0] and scores[1]:
        cue = "conflicting_order"
    row.update(
        front=front,
        back=None if front is None else (b if front == a else a),
        state=status,
        cue=cue,
        scores=scores,
        margin=margin,
        review=front is None or status == "attachment" or min(scores) >= 1.0 or row["original_front"] is None,
    )


def local_dag(rows):
    """Acyclic within each grid patch; opposite orders in distinct patches are valid."""
    by_grid = defaultdict(list)
    for row in rows:
        if row["front"] is not None:
            by_grid[row["grid"]].append(row)
    for items in by_grid.values():
        adjacency = defaultdict(set)
        for row in sorted(
            items,
            key=lambda r: (
                bool(r.get("recovered") or r.get("bank_review")),
                -r["margin"],
                -r["samples"],
                r["id"],
            ),
        ):
            a, b = row["front"], row["back"]
            pending = [b]
            reached = set()
            while pending:
                key = pending.pop()
                if key not in reached:
                    pending.extend(adjacency[key])
                    reached.add(key)
            if a in reached:
                row.update(front=None, back=None, state="unknown", cue="local_cycle", review=True)
            else:
                adjacency[a].add(b)


def build(view, geometry, landmarks, family, owners, nodes, curves, review):
    table = {item["id"]: item for item in nodes}
    split = [v for v in nodes if v["id"] != v["source_part"]]
    rows = list(_native_rows(view, owners, family, geometry, split))
    reference = {r["id"]: r for r in review.get("items", {}).get("order", [])}
    suggestions = {r["id"]: r for r in review.get("suggested_contacts", [])}
    for row in rows:
        row["evidence"] = []
        a, b = row["parts"]
        if row["original_front"]:
            row["evidence"].append(
                {
                    "source": "native",
                    "cue": row["original_cue"],
                    "front": row["original_front"],
                    "weight": 2.1,
                }
            )
        if row["original_state"] not in ("new_seam", "changed_surface"):
            previous = reference.get(row["id"], {})
            if previous.get("other_front") in row["families"]:
                front = row["parts"][row["families"].index(previous["other_front"])]
                row["evidence"].append(
                    {"source": "scale", "cue": "independent_view", "front": front, "weight": 1.0}
                )
            if row["id"] in suggestions:
                suggestion = suggestions[row["id"]]
                if suggestion["front"] in (a, b) and any(
                    k != "second_scale_seam" for k in suggestion["evidence"]
                ):
                    row["evidence"].append(
                        {
                            "source": "attachment",
                            "cue": "attachment_context",
                            "front": suggestion["front"],
                            "weight": 1.25,
                        }
                    )
        profiles = _profiles(view, owners, row)
        row["profiles"] = profiles
        curved = contour_vote(owners, row, view.width)
        if curved:
            lead, strength = curved
            row["evidence"].append(
                {
                    "source": "contour",
                    "cue": "two_radius_termination",
                    "front": lead,
                    "weight": 2.15 if strength >= 3.5 else 1.45,
                    "support": strength,
                }
            )
        if profiles:
            for k, r in enumerate(profiles):
                opposite = profiles[1 - k]
                if (
                    r["supported"] >= max(5, 0.28 * r["rays"])
                    and r["cast_fraction"] >= 0.5
                    and r["cast_fraction"] - opposite["cast_fraction"] >= 0.38
                    and r["median_drop"] > 4
                ):
                    reliable = opposite["supported"] >= max(3, 0.18 * r["rays"])
                    row["evidence"].append(
                        {
                            "source": "cast",
                            "cue": "shadow_fades_from_edge",
                            "front": row["parts"][1 - k],
                            "weight": 2.25 if reliable else 1.25,
                        }
                    )
            left, right = [p["inverse_depth"] for p in profiles]
            if (
                left is not None
                and right is not None
                and abs(left - right) > 0.035
                and not row["original_front"]
            ):
                row["evidence"].append(
                    {
                        "source": "depth",
                        "cue": "interior_depth",
                        "front": a if left > right else b,
                        "weight": 0.85,
                    }
                )
        for front, cue, weight in _pose_edges(row, table, landmarks["face"], view.width):
            source = "terminal" if weight >= 2.1 else "attachment"
            row["evidence"].append({"source": source, "cue": cue, "front": front, "weight": weight})
        for front, idx in _obstructions(row, curves, round(4 * view.width)):
            row["evidence"].append(
                {
                    "source": "bridge",
                    "cue": "occluded_continuation",
                    "front": front,
                    "weight": 2.4,
                    "curve_id": idx,
                }
            )
        decide(row)
    local_dag(rows)
    return rows


def mark_seams(flags, owners, rows, span):
    """Highlight only the observed seam corridor, never the whole contact rectangle."""
    kernel = vp.disk(span)
    for row in rows:
        if not row["review"]:
            continue
        x, y, r, b = row["box"]
        sl = np.s_[y:b, x:r]
        region = owners[sl]
        left = region == row["parts"][0]
        right = region == row["parts"][1]
        near = (cv2.dilate(np.uint8(left), kernel) > 0) & (cv2.dilate(np.uint8(right), kernel) > 0)
        bad = row["cue"] in ("local_cycle", "conflicting_order")
        flags[sl][near & (left | right)] |= anatomy.DISPUTED if bad else anatomy.BOUNDARY
