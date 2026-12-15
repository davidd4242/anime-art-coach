"""Re-evaluate direct crossings after the visible material map has settled."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import chain

import cv2
import numpy as np

from . import adaptive_order, layer_order, scene_contacts, scene_spans
from .reading_review import _project


def _reference(row, f):
    a, b = row["parts"]
    banks = (np.asarray(row["banks"]) + 0.5) * f.scale - 0.5
    curve = None
    if not row.get("bank_review", {}).get("taper"):
        observed = {
            r["front"] for r in row["evidence"] if r["source"] in ("bridge", "contour") and r["weight"] >= 1.4
        }
        if len(observed) == 1:
            curve = observed.pop()
    hosts = {a if e["front"] == b else b for e in row["evidence"] if e["source"] == "attachment"}
    return {
        "id": row["id"],
        "parts": row["parts"],
        "banks": banks.tolist(),
        "front": row["front"],
        "curve": curve,
        "host": hosts.pop() if len(hosts) == 1 else None,
    }


def _native_bank(view, owners, row, scale):
    """A contact created only by downsampling cannot become direct evidence."""
    a, b = row["parts"]
    centre = (np.mean(row["banks"], axis=0) + 0.5) / scale - 0.5
    radius = max(3, round(2.0 / min(scale)))
    l, t = np.maximum(0, np.floor(centre - radius).astype(int))
    r, end = np.minimum(view.size, np.ceil(centre + radius + 1).astype(int))
    edges = layer_order._edges(owners, (l, t, r, end), (a, b))
    if not len(edges):
        return None
    gap = np.linalg.norm(edges[:, :2] + 0.5 * edges[:, 2:] - centre, axis=1)
    i = int(gap.argmin())
    if gap[i] > radius:
        return None
    x, y, dx, dy = map(int, edges[i])
    if min(view.raw[y, x, 3], view.raw[y + dy, x + dx, 3]) < 230:
        return None
    return [[x, y], [x + dx, y + dy]]


def _surviving_contact(view, owners, section, scale):
    """Check the rest of a measured short span if its midpoint disappeared.

    A downsampled contact may include an occluder. Require the named
    native surfaces to touch directly along a connected run. Measure both
    interiors again, independently of the original projected midpoint.
    """
    span = float(view.width)
    margin = int(np.ceil(max(4 * span, 2 / min(scale))))
    l, t = np.maximum(0, np.floor(section["box"][:2] / scale).astype(int))
    r, b = np.minimum(view.size, np.ceil(section["box"][2:] / scale).astype(int))
    if min(r - l, b - t) < 1 or max(r - l, b - t) > 0.08 * max(view.size):
        return None
    x0, y0 = max(0, l - margin), max(0, t - margin)
    sl = np.s_[y0 : b + margin, x0 : r + margin]
    own = owners[sl]
    raw = view.raw[sl]
    a, z = section["parts"]
    active = raw[..., 3] >= 230
    masks = [(own == k) & active for k in (a, z)]
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    banks = [masks[i] & (cv2.dilate(masks[1 - i].astype("u1"), cross) > 0) for i in (0, 1)]
    zone = np.zeros_like(active)
    zone[t - y0 : b - y0, l - x0 : r - x0] = True
    contact = zone & (banks[0] | banks[1])
    if not contact.any():
        return None
    _, cc = cv2.connectedComponents(np.uint8(contact), connectivity=8)
    centre = (np.mean(section["banks"], axis=0) + 0.5) / scale - 0.5 - [x0, y0]
    ys, xs = np.nonzero(contact)
    k = np.argmin(np.hypot(xs - centre[0], ys - centre[1]))
    run = cc == cc[ys[k], xs[k]]
    pairs = min(int((bank & run).sum()) for bank in banks)
    if pairs < max(2, round(span)):
        return None
    yy, xx = np.ogrid[: own.shape[0], : own.shape[1]]
    near = np.hypot(xx - xs[k], yy - ys[k]) <= margin
    colours = []
    for mask in masks:
        _, label = cv2.connectedComponents(mask.astype("u1"), connectivity=4)
        portion = label[mask & run]
        side = label == np.bincount(portion).argmax()
        dist = cv2.distanceTransform(np.uint8(side), cv2.DIST_L2, 5)
        support = side & near & (dist >= max(1.0, span * 0.6))
        if support.sum() < max(8, span**2):
            return None
        rgb = raw[support, :3]
        lab = cv2.cvtColor(rgb[None].astype("f") / 255, cv2.COLOR_RGB2Lab)[0]
        colours.append(np.median(lab, axis=0))
    gap = float(np.linalg.norm(colours[0] - colours[1]))
    if gap < max(12.0, section["delta_e"] * 0.5):
        return None
    # Select a measured neighbour pair from the supported component only.
    hits = layer_order._edges(np.where(run, own, 0), (0, 0, own.shape[1], own.shape[0]), [a, z])
    if not len(hits):
        return None
    i = int(np.argmin(np.linalg.norm(hits[:, :2] + hits[:, 2:] * 0.5 - centre, axis=1)))
    x, y, dx, dy = map(int, hits[i])
    x += int(x0)
    y += int(y0)
    section["evidence"]["native_span"] = {
        "side_samples": pairs,
        "interior_delta_e": round(gap, 2),
        "review": True,
        "method": "direct_four_neighbour",
    }
    return [[x, y], [x + dx, y + dy]]


def _admit(row, verdict, measurement):
    """A new order needs support at this very seam, independent of a category prior."""
    front = verdict["front"]
    prior = row["front"]
    if not front or front == prior or row["cue"] == "local_cycle":
        return False
    sources = set(verdict["sources"])
    fresh_host = "host" in sources and measurement["evidence"]["host_source"] in ("physical", "both")
    if "depth" not in sources and not fresh_host:
        return False
    if row.get("bank_review", {}).get("taper") and not ("depth" in sources and "host" in sources):
        return False
    # A lone depth discontinuity can be paint. Require a second
    # independent local observation to reverse a confirmed order.
    if prior is not None and (
        len(sources.intersection(("curve", "depth", "host"))) < 2 or verdict["confidence"] < 0.81
    ):
        return False
    if verdict["confidence"] < 0.78 or (measurement["ink"] < 0.15 and measurement["delta_e"] < 5):
        return False
    if any(
        ev["front"] != front and ev["source"] in ("cast", "bridge", "contour") and ev["weight"] >= 1.4
        for ev in row["evidence"]
    ):
        return False
    back = next(i for i in row["parts"] if i != front)
    strength = round(2.1 + verdict["confidence"] * 0.35, 4)
    row.update(
        front=front,
        back=back,
        review=True,
        state="attachment" if "host" in sources else "hypothesis",
        cue="scene_" + verdict["reason"],
        margin=strength,
        scores=[strength if q == front else 0.0 for q in row["parts"]],
    )
    row["evidence"].append(
        {
            "source": "whole_scene",
            "cue": row["cue"],
            "front": front,
            "weight": strength,
            "reasons": verdict["sources"],
        }
    )
    return True


def _new_row(view, record, banks, code, labels, scale):
    limits = np.array(view.size)
    l, t = np.maximum(0, np.floor(record["box"][:2] / scale).astype(int))
    r, b = np.minimum(limits, np.ceil(record["box"][2:] / scale).astype(int))
    l, t = np.minimum((l, t), np.min(banks, axis=0))
    r, b = np.maximum((r, b), np.max(banks, axis=0) + 1)
    return {
        "id": code,
        "parts": record["parts"],
        "banks": banks,
        "families": [labels[q] for q in record["parts"]],
        "box": list(map(int, (l, t, r, b))),
        "grid": view.grid.locate(*banks[0]),
        "samples": record["samples"],
        "front": None,
        "back": None,
        "state": "unknown",
        "cue": "measured_adjacency",
        "review": True,
        "original_state": "unknown",
        "original_cue": "new_contact",
        "original_front": None,
        "margin": 0.0,
        "scores": [0.0, 0.0],
        "evidence": [],
        "recovered": True,
    }


def _extend(view, f, owners, local, rows, table, nodes, labels, last, edits, measured):
    """Fit separate witnesses along a continuous fringe or garment opening."""
    for section in chain(
        scene_spans.measure(f, local, labels, nodes),
        scene_spans.constrained(f, local, labels, nodes, measured),
    ):
        banks = _native_bank(view, owners, section, f.scale)
        if banks is None and section["evidence"].get("paired", 0) >= 4:
            banks = _surviving_contact(view, owners, section, f.scale)
        if not banks:
            continue
        key = tuple(section["parts"])
        origin = np.mean(banks, axis=0)
        nearest = min(
            table[key], key=lambda r: np.linalg.norm(np.mean(r["banks"], axis=0) - origin), default=None
        )
        if nearest:
            distance = np.linalg.norm(np.mean(nearest["banks"], axis=0) - origin)
            if distance < max(view.width * 3, 0.008 * view.size[1]):
                continue
            if nearest["front"] not in (None, section["front"]) and distance < 0.035 * view.size[1]:
                continue
        last += 1
        row = _new_row(view, section, banks, last, labels, f.scale)
        front = section["front"]
        back = next(i for i in key if i != front)
        cue = section["evidence"]["terminal"]
        row.update(
            front=front,
            back=back,
            state="attachment" if cue == "mounted_detail" else "hypothesis",
            cue=cue,
            margin=2.12,
            scores=[2.12 if i == front else 0.0 for i in key],
            evidence=[{"source": "terminal", "front": front, "weight": 2.12, "cue": cue}],
            scene_witness=section,
        )
        rows.append(row)
        table[key].append(row)
        edits.append({"id": last, "before": None, "proposed": front})


def _follow_seam(previous, revised, row, pen):
    """Move a displaced witness along the *same surviving* four-neighbour seam.

    Look for an actual edge that was present before and after the split.
    Never jump between two unconnected crossings or across a new object.
    """
    if row["front"] is None or all(
        revised[y, x] == k for (x, y), k in zip(row["banks"], row["parts"], strict=True)
    ):
        return row
    a, b = row["parts"]
    midpoint = np.mean(row["banks"], axis=0)
    pad = max(4 * pen, 0.018 * max(previous.shape))
    l, t = np.maximum(0, np.floor(midpoint - pad).astype(int))
    r, bot = np.minimum(previous.shape[::-1], np.ceil(midpoint + pad).astype(int) + 1)
    sl = np.s_[t:bot, l:r]
    old = previous[sl]
    new = revised[sl]
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    edge = ((old == a) & (cv2.dilate(np.uint8(old == b), kernel) > 0)) | (
        (old == b) & (cv2.dilate(np.uint8(old == a), kernel) > 0)
    )
    if not edge.any():
        return row
    _, cc = cv2.connectedComponents(edge.astype("u1"), connectivity=8)
    y, x = np.nonzero(edge)
    distance = np.hypot(x + l - midpoint[0], y + t - midpoint[1])
    i = int(distance.argmin())
    if distance[i] > max(4, 3 * pen):
        return row
    component = cc == cc[y[i], x[i]]
    stable = np.where(component & (old == new), old, 0)
    points = layer_order._edges(stable, (0, 0, r - l, bot - t), (a, b))
    if len(points) < max(4, round(2 * pen)):
        return row
    offsets = np.linalg.norm(points[:, :2] + 0.5 * points[:, 2:] + [l, t] - midpoint, axis=1)
    idx = int(offsets.argmin())
    if offsets[idx] > pad:
        return row
    x, y, dx, dy = map(int, points[idx])
    x += int(l)
    y += int(t)
    moved = deepcopy(row)
    moved["previous_banks"] = row["banks"]
    moved["banks"] = [[x, y], [x + dx, y + dy]]
    a0, a1, a2, a3 = moved["box"]
    moved["box"] = [
        min(a0, x, x + dx),
        min(a1, y, y + dy),
        max(a2, x + 1, x + dx + 1),
        max(a3, y + 1, y + dy + 1),
    ]
    return moved


def update(view, f, prior_rows, owners, material, nodes, marks, arcs, reclassified):
    labels = {n["id"]: n["material"] for n in nodes}
    if reclassified:
        prior_rows = [_follow_seam(f.original.owners, owners, r, view.width) for r in prior_rows]
        for row in prior_rows:
            if "previous_banks" in row:
                row["grid"] = view.grid.locate(*row["banks"][0])
    rows = (
        adaptive_order.refine(view, owners, material, prior_rows, nodes, marks, arcs)
        if reclassified
        else deepcopy(prior_rows)
    )
    index = {r["id"]: r for r in rows}
    table = defaultdict(list)
    for row in rows:
        row.pop("vision_card", None)
        row.pop("vision_state", None)
        table[tuple(sorted(row["parts"]))].append(row)
    refs = [_reference(row, f) for row in rows]
    local = _project(owners, f.shape)
    measured = scene_contacts.analyse(local, f.lab, f.depth, f.ink, f.pen, labels, f.profile, refs)
    last = max([0, *index, *(r["id"] for r in prior_rows)])
    stats = Counter()
    edits = []
    for value in measured:
        vote = value["verdict"]
        stats[vote["reason"]] += 1
        candidate = index.get(value["reference"])
        if vote["front"] is None or value["samples"] < 4:
            continue
        banks = _native_bank(view, owners, value, f.scale)
        if banks is None:
            continue
        key = tuple(sorted(value["parts"]))
        pos = np.mean(banks, axis=0)
        if any(
            r["front"] not in (None, vote["front"])
            and np.linalg.norm(np.mean(r["banks"], axis=0) - pos) < 0.04 * view.size[1]
            for r in table[key]
            if r is not candidate
        ):
            # Never displace a known, nearby contact merely by attaching
            # a new, closer row with the opposite sign.
            continue
        if candidate is None:
            near = min(
                table[key], key=lambda r: np.linalg.norm(np.mean(r["banks"], axis=0) - pos), default=None
            )
            if near and np.linalg.norm(np.mean(near["banks"], axis=0) - pos) <= max(
                5 * view.width, 0.012 * view.size[1]
            ):
                # A close seam rejected by the physical matcher is ambiguous.
                # Do not transfer a verdict between nearby crossings.
                continue
        if candidate is None:
            candidate = _new_row(view, value, banks, last + 1, labels, f.scale)
        if candidate.get("scene_witness"):
            continue
        # Separate crossings may have different orders. If a single long
        # measurement matched contradictory references, don't propagate it.
        existing = {
            index[n]["front"] for n in value["evidence"]["references"] if index[n]["front"] is not None
        }
        if len(existing) > 1:
            continue
        previous = candidate["front"]
        if not _admit(candidate, vote, value):
            continue
        if candidate["id"] not in index:
            rows.append(candidate)
            table[key].append(candidate)
            index[candidate["id"]] = candidate
            last += 1
        candidate["scene_witness"] = value
        edits.append({"id": candidate["id"], "before": previous, "proposed": vote["front"]})
    _extend(view, f, owners, local, rows, table, nodes, labels, last, edits, measured)
    index = {r["id"]: r for r in rows}
    layer_order.local_dag(rows)
    for item in edits:
        item["after"] = index[item["id"]]["front"]
    # Rejected span hypotheses are audit records, not closer alternative
    # witnesses that should hide a valid neighbouring observation.
    known = {r["id"] for r in prior_rows}
    rows = [r for r in rows if r["id"] in known or "scene_witness" not in r or r["front"] is not None]
    return rows, {
        "measured": len(measured),
        "outcomes": dict(stats),
        "decisions": edits,
        "relocated": sum("previous_banks" in r for r in rows),
    }
