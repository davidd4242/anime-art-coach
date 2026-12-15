"""Local ordering on connected visible banks. No whole-image depth sort."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy

import cv2
import numpy as np

from . import layer_order
from . import reading_paint as paint
from . import visible_parts as vp
from .pen_taper import taper_vote


def _normal(owners, row, span):
    """Subpixel normal at observed edges; never average across a third owner."""
    a, b = row["parts"]
    pts = layer_order._edges(owners, row["box"], [a, b])
    if len(pts) < 5:
        return None
    x, y, dx, dy = pts.T
    p = x + 0.5 * dx
    q = y + 0.5 * dy
    sigma = min(6, max(1.0, 1.4 * span))
    pad = round(sigma * 4) + 1
    l, t = max(0, x.min() - pad), max(0, y.min() - pad)
    win = owners[t : y.max() + pad + 1, l : x.max() + pad + 1]
    field = np.float32(win == b) - np.float32(win == a)
    soft = cv2.GaussianBlur(field, (0, 0), sigma)
    gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1)

    def vector(g):
        return 0.5 * (g[y - t, x - l] + g[y + dy - t, x + dx - l])

    u, v = vector(gx), vector(gy)
    size = np.maximum(1e-6, np.hypot(u, v))
    u /= size
    v /= size
    use = (u * dx + v * dy > 0.38) & (size > 0.08)
    if np.count_nonzero(use) < 5:
        return None
    return tuple(s[use] for s in (p, q, u, v))


def _band(view, owners, key, centre, direction, span):
    """Adapt reach to each local half-width; stop at the first different pixel."""
    p, q = centre
    dx, dy = direction
    low = max(1, round(0.85 * span))
    # Leave enough samples after a two-pixel keyline on a small canvas.
    # The first encounter with another surface still limits every ray.
    size = max(12, min(72, round(min(owners.shape[0] * 0.036, 16 * span + 4))))
    offsets = np.arange(size) + 0.53
    h, w = owners.shape
    x = np.rint(p[:, None] + dx[:, None] * offsets).astype(int)
    y = np.rint(q[:, None] + dy[:, None] * offsets).astype(int)
    ix = y.clip(0, h - 1), x.clip(0, w - 1)
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h) & (owners[ix] == key) & (view.raw[ix][..., 3] >= 230)
    run = np.logical_and.accumulate(inside, axis=1)
    length = run.sum(axis=1)
    tone = view["paint"][ix]
    # Ink is never a light/shadow sample. Reserve the remote bank too.
    good = run & np.isin(tone, [paint.BASE, paint.SHADOW, paint.TRANSITION])
    reach = (length * 0.67)[:, None]
    inner = good & (offsets >= low) & (offsets <= np.minimum(low + 2 * span + 1, reach * 0.48))
    outer = good & (offsets >= np.maximum(reach * 0.58, low + 2)) & (offsets < reach)
    valid = inner.any(axis=1) & (outer.sum(axis=1) >= 2)

    def avg(values, mask):
        return np.sum(values * mask, axis=1) / np.maximum(1, mask.sum(axis=1))

    depth = view["inverse_depth"][ix].astype("f") / 65535.0
    lab = cv2.cvtColor(view.raw[ix][:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    steps = [avg(layer, outer) - avg(layer, inner) for layer in cv2.split(lab)]
    tint = np.hypot(steps[1], steps[2])
    shade = avg(tone == paint.SHADOW, inner) - avg(tone == paint.SHADOW, outer)
    directional = (steps[0] > 4.5) & (steps[0] < 37) & (tint < 11) & (shade > 0.23)
    # Compare extrapolated intercepts at the seam. An unbroken slope has
    # different far means on either side but the same intercept.
    dist = (x - p[:, None]) * dx[:, None] + (y - q[:, None]) * dy[:, None]
    a, b = avg(dist, inner), avg(dist, outer)
    za, zb = avg(depth, inner), avg(depth, outer)
    intercept = za - a * (zb - za) / np.maximum(0.5, b - a)
    linezone = run & (offsets <= max(2.0, 2.25 * span))
    dark = np.where(linezone, lab[..., 0], np.inf).argmin(axis=1)
    row_indices = np.arange(len(dark))
    return {
        "valid": valid,
        "distance": length,
        "cast": directional,
        "depth": zb,
        "intercept": intercept,
        "slope": np.abs(za - zb),
        "bank_colour": np.column_stack([avg(channel, outer) for channel in cv2.split(lab)]),
        "rim_colour": lab[row_indices, dark],
        "rim_mark": tone[row_indices, dark] == paint.LINE,
    }


def _ink_affinity(left, right, valid):
    """An outline tinted with one surface's pigment can corroborate a step.

    Ignore black contours, pale rim lights and regions with the same chroma.
    Pigment affinity does not define depth on its own.
    """
    banks = np.stack([q["bank_colour"][valid] for q in (left, right)], axis=1)
    rims = np.stack([q["rim_colour"][valid] for q in (left, right)], axis=1)
    tags = np.stack([q["rim_mark"][valid] for q in (left, right)], axis=1)
    ix = np.arange(len(rims)), rims[..., 0].argmin(axis=1)
    stroke = rims[ix]
    visible = (stroke[:, 0] + 2 < banks[:, :, 0].min(axis=1)) | tags[ix]
    visible &= np.linalg.norm(stroke[:, 1:], axis=1) > 11
    distance = np.linalg.norm(banks[:, :, 1:] - stroke[:, None, 1:], axis=2)
    separated = np.linalg.norm(banks[:, 1, 1:] - banks[:, 0, 1:], axis=1) > 16
    distinct = np.abs(distance[:, 0] - distance[:, 1]) > 9
    eligible = visible & separated & distinct
    support = distance.argmin(axis=1)
    counts = np.bincount(support[eligible], minlength=2)
    chosen = int(counts.argmax())
    if counts[chosen] < max(4, len(banks) * 0.62) or counts[1 - chosen] > 0.10 * len(banks):
        return None
    return chosen


def _tapered(view, centre, normal, span):
    """Keep the pen-width calculation local, including the true image edges."""
    x, y = centre
    px = max(0.75, min(12.0, float(span)))
    pad = int(np.ceil(10 * px)) + 4
    l, t = max(0, int(np.floor(x.min())) - pad), max(0, int(np.floor(y.min())) - pad)
    r, b = int(np.ceil(x.max())) + pad + 1, int(np.ceil(y.max())) + pad + 1
    sl = np.s_[t:b, l:r]
    ink = (view["paint"][sl] == paint.LINE) & (view.raw[sl][..., 3] >= 230)
    return bool(taper_vote(ink, (x - l, y - t), normal, px))


def _short_silhouette(left, right, ok, span):
    """A near-neutral stroke across a very short contact.

    There is no hue vote in a monochrome drawing. Require a coherent rim,
    one particularly dark bank continuing into it, and a distinctly lighter
    one. This is only a check on a separately measured large depth jump.
    """
    if ok.sum() < 6 or ok.mean() < 0.75:
        return None
    values = np.stack([r["bank_colour"][ok] for r in (left, right)], axis=1)
    rims = np.stack([r["rim_colour"][ok] for r in (left, right)], axis=1)
    ink = np.logical_or(left["rim_mark"][ok], right["rim_mark"][ok])
    reach = np.minimum(left["distance"][ok], right["distance"][ok])
    dark = values[:, :, 0].argmin(1)
    low = values[:, :, 0].min(1)
    high = values[:, :, 0].max(1)
    edge = rims[:, :, 0].min(1)
    neutral = np.linalg.norm(rims[:, :, 1:], axis=2).min(1) < 10
    supported = ink & neutral & (reach > 4 * span) & (low < 44) & (high - low > 32)
    supported &= (edge < low + 3) & (low - edge < 23)
    count = np.bincount(dark[supported], minlength=2)
    if count.max() < 0.75 * len(ink) or count.min():
        return None
    return int(count.argmax())


def observe(view, owners, row):
    normal = _normal(owners, row, view.width)
    if normal is None:
        return {"decision": "too_short"}
    x, y, u, v = normal
    a, b = row["parts"]
    left = _band(view, owners, a, (x, y), (-u, -v), view.width)
    right = _band(view, owners, b, (x, y), (u, v), view.width)
    ok = left["valid"] & right["valid"]
    record = {"decision": "narrow_or_interrupted", "rays": len(ok), "paired": int(ok.sum())}
    if ok.sum() < max(5, 0.30 * len(ok)):
        return record
    diff = (left["depth"] - right["depth"])[ok]
    step = float(np.median(diff))
    rough = 1.4826 * float(np.median(np.abs(diff - step)))
    tilt = float(np.median(left["slope"][ok] + right["slope"][ok]))
    consistency = float(np.mean(np.sign(diff) == np.sign(step)))
    # Large smooth gradients in a single surface are not depth steps.
    robust = abs(step) / max(0.007, rough + tilt)
    residual = float(np.median((left["intercept"] - right["intercept"])[ok]))
    real_step = np.sign(step) * residual > max(0.008, 0.30 * abs(step))
    near = (
        (a if step > 0 else b)
        if real_step and abs(step) > 0.019 and robust > 1.18 and consistency > 0.79
        else None
    )
    casts = [float(bank["cast"][ok].mean()) for bank in (left, right)]
    shade = None
    if max(casts) > 0.41 and abs(casts[0] - casts[1]) > 0.32:
        shade = b if casts[0] > casts[1] else a
    taper = _tapered(view, (x, y), (u, v), view.width)
    ink = _ink_affinity(left, right, ok) if not taper and abs(step) > 0.08 and near else None
    silhouette = None
    if (
        not taper
        and ink is None
        and row.get("recovered")
        and row["samples"] <= max(12, 4 * view.width)
        and abs(step) > 0.18
        and np.sign(step) * residual > 0.035
        and consistency > 0.9
        and robust > 1.25
    ):
        edge = _short_silhouette(left, right, ok, view.width)
        if edge is not None and edge == int(step < 0):
            near = silhouette = row["parts"][edge]
    record.update(
        decision="unresolved",
        depth_front=near,
        cast_front=shade,
        ink_front=None if ink is None else row["parts"][ink],
        silhouette_front=silhouette,
        taper=taper,
        depth_step=round(step, 4),
        residual_step=round(residual, 4),
        depth_support=round(robust, 3),
        direction_fraction=round(consistency, 3),
        casts=[round(c, 3) for c in casts],
        spans=[round(float(np.median(s["distance"][ok])), 2) for s in (left, right)],
    )
    if near and shade and shade != near:
        record["decision"] = "conflicting_depth_and_shadow"
    if ink is not None and row["parts"][ink] != near:
        record["decision"] = "conflicting_depth_and_ink"
    return record


def reinforce(row, check):
    """Combine like with like. A second depth reading is still only one vote."""
    if row["front"] is not None or row["cue"] in ("local_cycle", "conflicting_order"):
        return
    if check["decision"] != "unresolved":
        return
    trial = deepcopy(row)
    if check["taper"]:
        trial["evidence"] = [e for e in trial["evidence"] if e["source"] != "contour"]
    for key, source, weight, cue in [
        ("depth_front", "depth", 1.32, "depth_normalized_by_bank_variation"),
        ("cast_front", "cast", 1.64, "uninterrupted_shadow_band"),
        ("ink_front", "pigment", 1.05, "tinted_contour_matches_bank"),
        ("silhouette_front", "contour", 1.05, "short_continuous_silhouette"),
    ]:
        front = check[key]
        if front is None:
            continue
        trial["evidence"].append({"front": front, "source": source, "weight": weight, "cue": cue})
    layer_order.decide(trial)
    winner = trial["front"]
    support = {e["source"] for e in trial["evidence"] if e["front"] == winner}
    opposition = {e["source"] for e in trial["evidence"] if e["front"] != winner}
    if (
        winner is None
        or len(support) < 2
        or not support & {"depth", "cast"}
        or opposition & {"contour", "terminal", "bridge", "cast", "depth", "pigment"}
    ):
        return
    if check["taper"] and "cast" not in support:
        return
    trial["review"] = True
    check["decision"] = "corroborated"
    row.update(trial)


def _fresh(view, owners, family, rows, min_size, *, last_id=0):
    """Recover real missing contacts, including new edges of a split.

    Keep the same query anchors for pairs already present. Candidates are
    formed exclusively from opaque, 4-connected boundaries.
    """
    existing = {tuple(sorted(r["parts"])) for r in rows}
    h, w = owners.shape
    blocks = defaultdict(list)
    step = max(20, round(0.055 * h))
    for dy, dx in ((0, 1), (1, 0)):
        for t in range(0, h - dy, 384):
            b = min(t + 384, h - dy)
            sl = np.s_[t:b, 0 : w - dx]
            other = np.s_[t + dy : b + dy, dx:w]
            p, q = owners[sl], owners[other]
            ok = (p != q) & (p > 0) & (q > 0) & (family[sl] != family[other])
            ok &= (view.raw[sl][..., 3] >= 230) & (view.raw[other][..., 3] >= 230)
            y, x = np.nonzero(ok)
            if not len(x):
                continue
            first = p[y, x].astype("i8")
            second = q[y, x].astype("i8")
            y += t
            flip = first > second
            keys = np.minimum(first, second) * 65536 + np.maximum(first, second)
            cells = (y // step) * (w // step + 1) + (x // step)
            index = keys * (1 + (h // step + 1) * (w // step + 1)) + cells
            order = np.argsort(index, kind="stable")
            points = np.column_stack([x + dx * flip, y + dy * flip, x + dx * ~flip, y + dy * ~flip])
            for win in np.split(order, np.flatnonzero(np.diff(index[order])) + 1):
                key = int(keys[win[0]])
                pair = divmod(key, 65536)
                if pair not in existing:
                    blocks[(pair, int(cells[win[0]]))].append(points[win])
    code = max(last_id, max((r["id"] for r in rows), default=0))
    for (pair, _), pieces in sorted(blocks.items()):
        p = np.vstack(pieces)
        if len(p) < min_size:
            continue
        # Bound the contact to one island; do not join two remote corners
        # that merely lie inside the same grid cell.
        a = p[:, :2].min(axis=0)
        idx = p[:, :2] - a
        mask = np.zeros(tuple(idx.max(axis=0)[::-1] + 1), "u1")
        mask[idx[:, 1], idx[:, 0]] = 1
        _, components = cv2.connectedComponents(mask, connectivity=8)
        cluster = components[idx[:, 1], idx[:, 0]]
        keep = int(np.bincount(cluster).argmax())
        edge = p[cluster == keep]
        extent = np.linalg.norm(np.ptp(edge.reshape(-1, 2), axis=0))
        if len(edge) < min_size or extent < max(view.width, 0.6 * min_size):
            continue
        xy = edge.reshape(-1, 2)
        box = np.r_[xy.min(0), xy.max(0) + 1].tolist()
        m = np.median(edge[:, :2], axis=0)
        banks = edge[np.linalg.norm(edge[:, :2] - m, axis=1).argmin()].reshape(2, 2).tolist()
        code += 1
        yield {
            "id": code,
            "parts": list(pair),
            "families": [vp.FAMILIES[family[y, x]] for x, y in banks],
            "banks": banks,
            "box": box,
            "grid": view.grid.locate(*banks[0]),
            "samples": len(edge),
            "front": None,
            "state": "native_contact",
            "cue": "new_native_edge",
        }


def refine(view, owners, family, base, nodes, marks, arcs):
    rows = []
    for item in base:
        if any(owners[y, x] != key for (x, y), key in zip(item["banks"], item["parts"], strict=True)):
            continue
        row = deepcopy(item)
        for key in ("vision_state", "vision_card"):
            row.pop(key, None)
        rows.append(row)
    additional = list(
        _fresh(
            view,
            owners,
            family,
            rows,
            max(6, round(view.width * 2)),
            last_id=max((r["id"] for r in base), default=0),
        )
    )
    # The explicit table already includes all retained parent-child contacts.
    stable = [dict(n, source_part=n["id"]) for n in nodes]
    recovered = layer_order.build(view, {"contacts": additional}, marks, family, owners, stable, arcs, {})
    for r in recovered:
        r["recovered"] = True
        r["review"] = True
    rows.extend(recovered)
    for row in rows:
        if row["front"] is not None or row["cue"] in ("local_cycle", "conflicting_order"):
            continue
        check = observe(view, owners, row)
        reinforce(row, check)
        row["bank_review"] = check
    layer_order.local_dag(rows)
    return rows


def _bank_pixels(view, owners, row, key):
    edges = layer_order._edges(owners, row["box"], row["parts"])
    if not len(edges):
        return None
    x, y, dx, dy = edges.T
    if key == row["parts"][1]:
        x = x + dx
        y = y + dy
        dx = -dx
        dy = -dy
    valid = (view.raw[y, x, 3] >= 230) & (view.raw[y + dy, x + dx, 3] >= 230)
    if valid.sum() < 4:
        return None
    return np.stack((x[valid], y[valid], dx[valid], dy[valid]), axis=1)


def _witness(view, owners, first, second, limit):
    """Connect two observed seams only along an uninterrupted common carrier."""
    a, m, b = first["front"], first["back"], second["back"]
    x = _bank_pixels(view, owners, first, m)
    y = _bank_pixels(view, owners, second, m)
    if x is None or y is None:
        return None
    step = x[:, None, :2] - y[None, :, :2]
    d2 = (step**2).sum(axis=2)
    # Search close pairs first. Stop at the first optical obstruction.
    indices = np.flatnonzero((d2 > 0) & (d2 <= limit**2))
    if not len(indices):
        return None
    # Along parallel boundaries there can be many equally short segments.
    # Keep the witness near the actual contacts, away from remote corners.
    centre_a, centre_b = [np.mean(s["banks"], axis=0) for s in (first, second)]
    along = np.linalg.norm(x[:, :2] - centre_a, axis=1)[:, None] + np.linalg.norm(y[:, :2] - centre_b, axis=1)
    order = indices[np.lexsort((along.ravel()[indices], d2.ravel()[indices]))[:16]]
    for ix in order:
        i, j = divmod(int(ix), len(y))
        p, q = x[i, :2], y[j, :2]
        path = np.rint(np.linspace(p, q, int(np.max(np.abs(p - q))) + 1)).astype(int)
        xx, yy = path.T
        if np.any(owners[yy, xx] != m) or np.any(view.raw[yy, xx, 3] < 230):
            continue
        # Inspect observed bank depths, without trusting the interpolated
        # depth at a narrow keyline or an extrapolated value behind it.
        endpoints = [(p + x[i, 2:]).tolist(), (q + y[j, 2:]).tolist()]
        depths = []
        for (u, v), code in zip(endpoints, (a, b), strict=True):
            r = max(3, round(4 * view.width))
            sl = np.s_[max(0, v - r) : v + r + 1, max(0, u - r) : u + r + 1]
            valid = (owners[sl] == code) & (view.raw[sl][..., 3] >= 230)
            depths.append(np.median(view["inverse_depth"][sl][valid]) / 65535.0)
        if depths[0] - depths[1] < 0.048:
            continue
        centre = np.mean(path, axis=0)
        return {
            "contacts": [first["id"], second["id"]],
            "front": a,
            "via": m,
            "back": b,
            "banks": endpoints,
            "span": [p.tolist(), q.tolist()],
            "grid": view.grid.locate(*np.rint(centre).astype(int).tolist()),
            "depth_gap": round(float(depths[0] - depths[1]), 4),
            "review": True,
            "authorizes_edit": False,
        }
    return None


def indirect(view, owners, rows):
    """Separate, query-only two-hop hypotheses. Never feed them back as contacts."""
    by_front = defaultdict(list)
    by_pair = defaultdict(list)
    mid = {}
    h = owners.shape[0]
    limit = max(round(6 * view.width), round(0.032 * h))
    for row in rows:
        mid[row["id"]] = np.mean(row["banks"], axis=0)
        by_pair[tuple(sorted(row["parts"]))].append(row)
        if row["front"] and row["margin"] >= 1.15 and row["samples"] >= 4:
            by_front[row["front"]].append(row)

    def doubtful(a, b, centre, exclude=False):
        for row in by_pair[tuple(sorted([a, b]))]:
            if np.linalg.norm(mid[row["id"]] - centre) < limit * 1.55 and (
                exclude or (row["front"] is not None and row["front"] != a)
            ):
                return True
        return False

    found = []
    for origins in by_front.values():
        for first in origins:
            a, m = first["front"], first["back"]
            for second in by_front.get(m, []):
                b = second["back"]
                fam_a = first["families"][first["parts"].index(a)]
                fam_b = second["families"][second["parts"].index(b)]
                if a == b or fam_a == fam_b or first["state"] == second["state"] == "attachment":
                    continue
                if np.linalg.norm(mid[first["id"]] - mid[second["id"]]) > 2.75 * limit:
                    continue
                witness = _witness(view, owners, first, second, limit)
                if not witness:
                    continue
                centre = np.mean(witness["span"], axis=0)
                if doubtful(a, b, centre, True) or doubtful(a, m, centre) or doubtful(m, b, centre):
                    continue
                found.append(witness)
    return found


def indirect_query(scene, answer, ids, centre, limit):
    near = []
    for item in scene.routes:
        if {item["front"], item["back"]} != set(ids):
            continue
        distance = float(np.linalg.norm(np.mean(item["banks"], axis=0) - centre))
        if distance <= limit:
            near.append((distance, item))
    if not near:
        return dict(answer, reason="no_local_contact")
    if len({r["front"] for _, r in near}) > 1:
        return dict(answer, reason="competing_indirect_orders")
    gap, row = min(near, key=lambda pair: pair[0])
    return dict(
        answer,
        state="indirect",
        kind="parts",
        ids=ids,
        reason="two_local_contacts",
        front_point=ids.index(row["front"]) + 1,
        via=row["via"],
        contacts=row["contacts"],
        distance=round(gap, 2),
        grid=row["grid"],
        review=True,
        authorizes_edit=False,
    )
