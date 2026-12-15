"""Select a small, spatially diverse set of visual questions, before inference.

The two points of a question mark actual pixels, never the expected classes.
No filenames, examples, evaluation grids or reference answers are inputs.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, find_objects
from studio_grid import expand

from . import boundary_fields as bf
from . import layer_anatomy as la
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp
from .reading_review import _project


@dataclass(frozen=True)
class Proposal:
    kind: str
    anchors: tuple
    box: tuple
    owners: tuple
    priority: float
    neighbour: int = 0
    contact: int = 0


def _point(eligible, focus=None):
    """Local maximum on a real colour bank, preferring interiors."""
    if not eligible.any():
        return None
    dist = cv2.distanceTransform(np.pad(np.uint8(eligible), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.nonzero(eligible)
    score = dist[y, x]
    if focus is not None:
        score = np.minimum(score, 0.12 * min(eligible.shape)) - 0.27 * np.hypot(x - focus[0], y - focus[1])
    i = int(score.argmax())
    return int(x[i]), int(y[i])


def _bounds(mask, offset, ratio, size):
    x, y, w, h = cv2.boundingRect(np.uint8(mask))
    a = np.floor((np.asarray(offset) + [x, y]) * ratio).astype(int)
    b = np.minimum(size, np.ceil((np.asarray(offset) + [x + w, y + h]) * ratio).astype(int))
    return tuple(np.r_[a, b].tolist())


def _xy(point, offset, ratio):
    return tuple(np.floor((np.asarray(offset) + point + 0.5) * ratio).astype(int).tolist())


def _misplaced(view, scene):
    """Seek exterior pigment which continues into a *single* segmented object.

    An interior white reflection has no independently visible continuation.
    Avoid choosing it just because it contrasts with the rest of its carrier.
    """
    side = max(view.size)
    shape = tuple(max(1, round(x * min(1, 1580 / side))) for x in view.size[::-1])
    ratio = np.asarray(view.size) / shape[::-1]
    ids = _project(scene.owners, shape)
    material = _project(scene.material, shape)
    raw = _project(view.raw, shape)
    lab = cv2.cvtColor(raw[..., :3].astype("f") / 255.0, cv2.COLOR_RGB2Lab)
    available = (raw[..., 3] >= 230) & (ids != 0) & (_project(view["feature_id"], shape) == 0)
    tone = _project(view["paint"], shape)
    interior = available & ~np.isin(tone, [paint.LINE, paint.HIGHLIGHT])
    free = interior & ~_project(scene.veto, shape) & (_project(view["lock_id"], shape) == 0)
    free &= (_project(view["motif_id"], shape) == 0) & ((_project(view["review"], shape) & 56) == 0)
    reach = max(4, round(0.012 * max(shape)))
    for key, sl in enumerate(find_objects(ids), 1):
        if sl is None:
            continue
        y, x = sl
        w, h = x.stop - x.start, y.stop - y.start
        if min(w, h) < 5 or max(w, h) > 0.32 * max(shape):
            continue
        cls = vp.FAMILIES.index(scene.nodes[key]["material"])
        if cls not in (vp.TRIM, vp.ARM, vp.LEG, vp.CLOTH, vp.HAIR, vp.SHOE):
            continue
        l, t = max(0, x.start - reach), max(0, y.start - reach)
        win = np.s_[t : y.stop + reach, l : x.stop + reach]
        mask = ids[win] == key
        inside = mask & interior[win]
        outside = interior[win] & ~mask & (material[win] != cls) & (material[win] != vp.UNKNOWN)
        if inside.sum() < 40 or outside.sum() < 12:
            continue
        z = lab[win]
        dist, match = distance_transform_edt(~outside, return_indices=True)
        # Use a robust centre; a raised collar or bow may contain many
        # shadows while a sliver of underlying cloth slips through its edge.
        colour = np.median(z[inside], axis=0)
        delta = np.linalg.norm(z - colour, axis=2)
        principal = inside & (delta <= max(10, np.percentile(delta[inside], 45)))
        if principal.sum() < 16:
            continue
        outer = z[tuple(match)]
        same = np.linalg.norm(z - outer, axis=2)
        neighbour = ids[win][tuple(match)]
        weak = inside & (same < 14) & (delta > 18) & (dist < reach)
        if weak.sum() < 4:
            continue
        for host in np.unique(neighbour[weak]):
            support = weak & (neighbour == host)
            if support.sum() < 4:
                continue
            target = np.median(z[support], axis=0)
            spread = np.linalg.norm(z - target, axis=2)
            candidate = inside & (spread < 18) & (spread + 9 < delta)
            if not candidate.any():
                continue
            n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(candidate), connectivity=4)
            hits = np.bincount(cc[support], minlength=n)
            for code in np.flatnonzero(hits[1:] >= 3) + 1:
                area = int(stats[code, 4])
                if area < max(5, inside.sum() * 0.002) or area > 0.41 * inside.sum():
                    continue
                patch = cc == code
                if dist[patch].min() > 3.1 or np.median(same[patch & support]) > 10:
                    continue
                admissible = patch & free[win]
                if admissible.sum() < 4:
                    continue
                b = _point(admissible)
                a = _point(principal, b)
                if a is None or b is None or np.linalg.norm(np.subtract(a, b)) < 3:
                    continue
                contrast = float(np.linalg.norm(np.median(z[patch], axis=0) - colour))
                if contrast < 23:
                    continue
                # Prefer a broad exterior support, an optically distinct
                # centre, and an interpretable shape over one-pixel leaks.
                width = min(stats[code, 2], stats[code, 3])
                score = (
                    np.log1p(min(900, area))
                    * min(1, width / 5)
                    * min(1, hits[code] / max(5, area * 0.52))
                    * min(1.7, contrast / 42)
                    / (1 + 0.055 * np.median(same[patch & support]))
                )
                anchors = (_xy(a, (l, t), ratio), _xy(b, (l, t), ratio))
                yield Proposal(
                    "shared_label",
                    anchors,
                    _bounds(mask, (l, t), ratio, view.size),
                    (key, key),
                    float(score),
                    int(host),
                )


def _contact(view, scene):
    """Choose the coloured interiors of the two owners of an unresolved seam."""
    length = max(view.size)
    for row in scene.rows:
        if row["front"] is not None or row["samples"] < 5 or row["cue"] == "local_cycle":
            continue
        if "unknown" in row["families"] or "face" in row["families"] and "hair" not in row["families"]:
            continue
        centre = np.mean(row["banks"], axis=0)
        radius = max(12, round(0.024 * length))
        l, t = np.maximum(0, np.floor(centre - radius).astype(int))
        r, b = np.minimum(view.size, np.ceil(centre + radius).astype(int))
        sl = np.s_[t:b, l:r]
        anchors = []
        ids = scene.owners[sl]
        eligible = (
            (view.raw[sl][..., 3] >= 230)
            & (view["feature_id"][sl] == 0)
            & ~np.isin(view["paint"][sl], [paint.LINE, paint.HIGHLIGHT])
        )
        for key in row["parts"]:
            p = _point((ids == key) & eligible, centre - [l, t])
            if p is None:
                break
            anchors.append((int(l + p[0]), int(t + p[1])))
        if len(anchors) != 2 or np.linalg.norm(np.subtract(*anchors)) < max(5, view.width * 2):
            continue
        check = row.get("bank_review", {})
        primary = len({i["source"] for i in row["evidence"] if i["source"] != "vision"})
        physiology = any(s in row["families"] for s in ("arm", "leg", "hair"))
        score = np.log1p(min(200, row["samples"])) * (
            1 + 0.22 * physiology + 0.22 * (primary == 1) + 0.15 * (check.get("paired", 0) > 6)
        )
        yield Proposal(
            "contact",
            tuple(anchors),
            (int(l), int(t), int(r), int(b)),
            tuple(row["parts"]),
            float(score),
            contact=row["id"],
        )


def _islands(view, scene):
    """Review a possible attachment, or an outlying skin fragment, as a whole."""
    shape = scene.owners.shape
    h = max(shape)
    for k, node in scene.nodes.items():
        if node["material"] not in ("trim", "arm", "leg", "shoe", "cloth", "face"):
            continue
        x0, y0, x1, y1 = node["box"]
        w, h0 = x1 - x0, y1 - y0
        if max(w, h0) > 0.155 * h or min(w, h0) < max(4, h * 0.004) or node["pixels"] < 0.000045 * h * h:
            continue
        pad = max(5, round(0.016 * h))
        l, t = max(0, x0 - pad), max(0, y0 - pad)
        sl = np.s_[t : y1 + pad, l : x1 + pad]
        ids = scene.owners[sl]
        m = ids == k
        clear = (
            (view.raw[sl][..., 3] >= 230)
            & (view["feature_id"][sl] == 0)
            & ~np.isin(view["paint"][sl], [paint.LINE, paint.HIGHLIGHT])
        )
        if (view["feature_id"][sl][m] > 0).any() or not (m & clear).any():
            continue
        # Use a distance field for the surround, avoiding a large disk on
        # a high-resolution illustration.
        rim = ~m & (cv2.distanceTransform(np.uint8(~m), cv2.DIST_L2, 5) < pad) & clear & (ids > 0)
        if not rim.any():
            continue
        host = int(np.bincount(ids[rim]).argmax())
        if scene.nodes[host]["material"] == node["material"]:
            continue
        f = scene.ownership.parser[sl]
        vote = ev.ATR[f >> 8]
        dis = (f & 255) >= 132
        original = vp.FAMILIES.index(node["material"])
        disagreement = float(np.mean(dis[m] & (vote[m] != original) & (vote[m] != 0)))
        risky = float(np.mean(scene.boundaries.signals[sl][m] != 0))
        outer = float(np.mean(ids[rim] == host))
        if disagreement < 0.29 and risky < 0.13:
            continue
        if outer < 0.26:
            continue
        # Distant repeated ornaments do not form one component.
        a = _point(m & clear)
        b = _point((ids == host) & clear, a)
        if b is None:
            continue
        score = (
            (disagreement + 0.45 * risky)
            * (0.35 + outer)
            * np.log1p(min(node["pixels"] / (h * h) * 1e6, 2400))
        )
        yield Proposal(
            "island", ((a[0] + l, a[1] + t), (b[0] + l, b[1] + t)), (x0, y0, x1, y1), (k, host), score, host
        )


def _disagreements(view, scene):
    """Question an actual structural disagreement, even on a protected plane.

    One dense area must not spend the entire review budget. Use relative
    support within a local window and let different kinds of conflict compete.
    Anchors are native pixel centres, including on odd-sized images.
    """
    factor = min(1.0, 1400 / max(view.size))
    shape = tuple(max(1, round(s * factor)) for s in view.size[::-1])
    ratio = np.asarray(view.size) / shape[::-1]
    ids = _project(scene.owners, shape)
    native = _project(view.raw, shape)
    identity = _project(scene.material, shape)
    visible = (ids > 0) & (native[..., 3] >= 230) & (_project(view["feature_id"], shape) == 0)
    visible &= ~np.isin(_project(view["paint"], shape), [paint.LINE, paint.HIGHLIGHT])
    flags = _project(scene.flags, shape)
    cues = _project(scene.ownership.cues, shape)
    edges = _project(scene.boundaries.signals, shape)
    packed = _project(scene.ownership.parser, shape)
    vote = ev.ATR[packed >> 8]
    parser = ((packed & 255) >= 184) & (vote != 0) & (vote != identity)
    structural = (edges & (255 ^ bf.AMBIGUOUS)) != 0
    pending = ((cues & (ev.CONFLICT | ev.WITHHELD | ev.REVIEW)) != 0) & ((cues & ev.APPLIED) == 0)
    disputed = (flags & (la.DISPUTED | la.POSITION | la.WEAR | la.STRAND)) != 0
    weight = structural.astype("f") + pending + disputed + 0.5 * parser
    disputed = visible & (weight >= 1)
    # Ignore antialias fringes and fill small holes only for grouping.
    grouped = bf.grow(disputed, max(1, round(view.width * factor)))
    radius = max(16, round(0.028 * max(shape)))
    for sl, region, _ in vp.islands(grouped, 8):
        marks = region & disputed[sl]
        for key in np.unique(ids[sl][marks]):
            hit = marks & (ids[sl] == key)
            if hit.sum() < 6:
                continue
            a = _point(hit)
            x, y = sl[1].start + a[0], sl[0].start + a[1]
            # Leave room for the second bank beyond a broad warning.
            reach = min(2 * radius, radius + min(hit.shape) // 2)
            l, t = max(0, x - reach), max(0, y - reach)
            win = np.s_[t : y + reach + 1, l : x + reach + 1]
            owners = ids[win]
            active = visible[win]
            own = owners == key
            rival = active & ~own & (identity[win] != identity[y, x])
            if not rival.any():
                continue
            b = _point(rival, (x - l, y - t))
            u, v = b[0] + l, b[1] + t
            host = int(ids[v, u])
            if np.hypot(u - x, v - y) < max(3, view.width * factor * 2):
                continue
            body = disputed[win] & own
            density = float(np.mean(weight[win][body]))
            coverage = body.sum() / max(1, (own & active).sum())
            strength = np.log1p(body.sum()) * density * np.sqrt(coverage)
            anchors = (_xy((x, y), (0, 0), ratio), _xy((u, v), (0, 0), ratio))
            box = _bounds(own | (owners == host), (l, t), ratio, view.size)
            yield Proposal("conflict", anchors, box, (int(key), host), float(strength), host)


def select(view, scene, budget=4, focus=None, surface=None, *, priority="balanced"):
    if type(budget) is not int or not 1 <= budget <= 8:
        raise ValueError("Use one to eight local questions")
    if (
        priority not in ("balanced", "conflicts", "diverse")
        or priority != "balanced"
        and (surface is not None or focus is not None)
    ):
        raise ValueError("Selection priorities are available for automatic selection only")
    if surface is not None:
        if focus is not None or type(surface) is not int or surface not in scene.nodes:
            raise ValueError("Choose either a visible surface or a point pair")
        options = sorted(
            (p for p in _misplaced(view, scene) if p.owners[0] == surface), key=lambda p: -p.priority
        )
        out = []
        for item in options:
            l, t, r, b = item.box
            if all(
                np.linalg.norm(np.subtract(item.anchors[1], old.anchors[1]))
                > max(3 * view.width, 0.16 * min(r - l, b - t))
                for old in out
            ):
                out.append(item)
            if len(out) == budget:
                break
        return out
    if focus is not None:
        x, y, u, v = map(int, focus)
        for point in [(x, y), (u, v)]:
            view.grid.locate(*point)
        ids = (int(scene.owners[y, x]), int(scene.owners[v, u]))
        if not all(ids) or (x, y) == (u, v):
            raise ValueError("Choose two distinct visible source points")
        if np.hypot(x - u, y - v) > 0.25 * max(view.size):
            raise ValueError("Focus points must be local")
        size = max(10, round(0.024 * max(view.size)))
        rect = (
            max(0, min(x, u) - size),
            max(0, min(y, v) - size),
            min(view.size[0], max(x, u) + size + 1),
            min(view.size[1], max(y, v) + size + 1),
        )
        return [Proposal("focus", ((x, y), (u, v)), rect, ids, 1.0)]
    pools = {}
    for kind, items in (
        ("shared_label", _misplaced(view, scene)),
        ("contact", _contact(view, scene)),
        ("island", _islands(view, scene)),
    ):
        pools[kind] = sorted(items, key=lambda e: (-e.priority, e.owners, e.anchors))
    out = []
    schedule = [
        "shared_label",
        "contact",
        "island",
        "shared_label",
        "contact",
        "island",
        "shared_label",
        "contact",
    ]
    if priority in ("conflicts", "diverse"):
        pools["conflict"] = sorted(
            _disagreements(view, scene), key=lambda p: (-p.priority, p.owners, p.anchors)
        )
        if priority == "diverse":
            from .semantic_schedule import pick

            return pick([item for group in pools.values() for item in group], budget, view.size)
        schedule = [
            "conflict",
            "contact",
            "shared_label",
            "conflict",
            "island",
            "contact",
            "conflict",
            "shared_label",
        ]
    for kind in schedule * 2:
        for item in pools[kind]:
            origin = np.mean(item.anchors, axis=0)
            ids = set(item.owners)
            if any(
                set(p.owners) == ids
                or np.linalg.norm(np.mean(p.anchors, axis=0) - origin) < 0.048 * max(view.size)
                for p in out
            ):
                continue
            if any(
                p.kind == item.kind
                and tuple(scene.nodes[i]["material"] for i in p.owners)
                == tuple(scene.nodes[i]["material"] for i in item.owners)
                and len(out) < 3
                for p in out
            ):
                continue
            out.append(item)
            break
        if len(out) >= budget:
            break
    return out


def crop_box(item, size):
    """Expand the diagnosed part by 25% on every side, then include both seeds."""
    width, height = size
    x, y = np.asarray(item.anchors).T
    pad = max(3, round(0.004 * max(size)))
    l, t, r, b = item.box
    region = [
        max(0, min(l, int(x.min()) - pad)),
        max(0, min(t, int(y.min()) - pad)),
        min(width, max(r, int(x.max()) + pad + 1)),
        min(height, max(b, int(y.max()) + pad + 1)),
    ]
    return list(expand(region, size, 0.25))
