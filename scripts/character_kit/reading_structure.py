"""Local evidence of occlusion, flow and garment supports. No global z-stack."""

from __future__ import annotations

import cv2
import fold_study
import hair_surface
import lock_flow
import numpy as np
import paint_automation
from studio_grid import Grid

from . import reading_folds
from .visible_parts import FAMILIES, TRIM, UNKNOWN, disk


def _junctions(owners, x, y, a, b, reach):
    """Compare uninterrupted arcs around a T junction at two radii.

    On the continuous side, one part should occupy roughly half a disc.
    A background gap is not a third painted surface.
    """
    if not len(y):
        return 0, 0
    step = max(1, len(y) // 100)
    x = x[::step, None]
    y = y[::step, None]
    angle = np.arange(32) * np.pi / 16
    winner = None
    for radius in (reach, reach * 2):
        xx = x + np.rint(np.cos(angle) * radius).astype(int)
        yy = y + np.rint(np.sin(angle) * radius).astype(int)
        inside = (xx >= 0) & (yy >= 0) & (xx < owners.shape[1]) & (yy < owners.shape[0])
        ring = owners[yy.clip(0, len(owners) - 1), xx.clip(0, owners.shape[1] - 1)]
        other = (ring != a) & (ring != b) & (ring != 0)
        reliable = (
            inside.all(1) & (other.sum(1) >= 5) & ((ring == 0).sum(1) <= 1) & ~np.any(ring == UNKNOWN, axis=1)
        )
        result = np.zeros(len(x), int)
        for lead, follow in ((a, b), (b, a)):
            arc = ring == lead
            changes = np.count_nonzero(arc != np.roll(arc, 1, axis=1), axis=1)
            n = arc.sum(1)
            m = (ring == follow).sum(1)
            supported = reliable & (n >= 13) & (n <= 19) & (m >= 4) & (n >= m + 4) & (changes == 2)
            result[supported] = lead
        winner = result if winner is None else np.where(winner == result, result, 0)
    return int((winner == a).sum()), int((winner == b).sum())


def _depth_vote(owners, depth, x, y, dx, dy, a, b, reach):
    # The source pairs are recorded at the smaller *coordinate*. The
    # smaller region ID can be on either side of this edge.
    ax, ay = x + (dx < 0), y + (dy < 0)
    bx, by = x + (dx > 0), y + (dy > 0)
    za, va = hair_surface._depth(owners, depth, ax, ay, -dx, -dy, a, reach)
    zb, vb = hair_surface._depth(owners, depth, bx, by, dx, dy, b, reach)
    inside = (
        (ax - dx * reach >= 0)
        & (ax - dx * reach < owners.shape[1])
        & (ay - dy * reach >= 0)
        & (ay - dy * reach < len(owners))
    )
    inside &= (
        (bx + dx * reach >= 0)
        & (bx + dx * reach < owners.shape[1])
        & (by + dy * reach >= 0)
        & (by + dy * reach < len(owners))
    )
    diff = (za - zb)[va & vb & inside]
    if len(diff) < max(4, 0.18 * len(y)):
        return 0, None, len(diff)
    delta = float(np.median(diff))
    consistent = float((np.sign(delta) * diff > 0.012).mean())
    vote = (a if delta > 0 else b) if abs(delta) > 0.025 and consistent > 0.73 else 0
    return vote, round(delta, 4), len(diff)


def contacts(ids, family, depth, width):
    """Per-contact decisions. Disjoint stretches can have opposite order."""
    review = np.zeros_like(ids, bool)
    results = []
    scale = max(2, round(0.04 * width))
    segment = max(18, round(0.72 * width))
    counts = np.bincount(ids.ravel())
    for group in hair_surface._contacts(ids):
        a, b = map(int, group[0, :2])
        x, y, dx, dy = group[:, 2:].T
        ca = int(family[y[0] + int(dy[0] < 0), x[0] + int(dx[0] < 0)])
        cb = int(family[y[0] + int(dy[0] > 0), x[0] + int(dx[0] > 0)])
        if ca == cb:
            continue
        # Partition by locality and connectivity; do not use a remote
        # crossing of the same two objects to resolve a different one.
        cells = (y // segment) * (1 + ids.shape[1] // segment) + x // segment
        for cell in np.unique(cells):
            ii = np.flatnonzero(cells == cell)
            if len(ii) < max(5, scale):
                continue
            ox, oy = int(x[ii].min()), int(y[ii].min())
            line = np.zeros((int(y[ii].max()) - oy + 1, int(x[ii].max()) - ox + 1), "u1")
            line[y[ii] - oy, x[ii] - ox] = 1
            n, cc = cv2.connectedComponents(line)
            keys = cc[y[ii] - oy, x[ii] - ox]
            for j in range(1, n):
                pos = ii[keys == j]
                if len(pos) < max(5, scale):
                    continue
                xx, yy = x[pos], y[pos]
                near, d1, n1 = _depth_vote(ids, depth, xx, yy, dx[pos], dy[pos], a, b, scale)
                far, d2, n2 = _depth_vote(ids, depth, xx, yy, dx[pos], dy[pos], a, b, scale * 3)
                # Splitting a frill from a skirt does not create a third
                # material at a skin edge. Require three actual families.
                va, vb = _junctions(family, xx, yy, ca, cb, scale)
                junction = a if va >= 2 and va >= 3 * vb else b if vb >= 2 and vb >= 3 * va else 0
                votes = {v for v in (near, far, junction) if v}
                lead = None
                note = "insufficient_support"
                clash = len(votes) > 1
                if clash:
                    note = "conflicting_cues"
                    # If both depth transects strongly agree and only a
                    # short fragment contradicts them, retain a flagged
                    # provisional direction, never an unqualified one.
                    fraction = (va + vb) / max(1, len(xx[:: max(1, len(xx) // 100)]))
                    if near and near == far and min(abs(d1), abs(d2)) > 0.15 and fraction < 0.20:
                        lead = near
                        note = "depth_with_local_conflict"
                elif junction:
                    lead = junction
                    note = "continuous_contour"
                elif far and (near or abs(d2) > 0.055):
                    lead = far
                    note = "depth_consensus"
                elif near and n2 < 4 and abs(d1) > 0.055:
                    lead = near
                    note = "narrow_depth_step"
                # A small enclosed ornament is a plausible visible
                # attachment. Keep it distinct from a depth observation.
                if TRIM in (ca, cb):
                    trim = a if ca == TRIM else b
                    under = b if trim == a else a
                    small = counts[trim] < min(0.24 * counts[under], 0.65 * width**2)
                    if (
                        small
                        and votes.issubset({trim})
                        and len(group) > 0.9 * np.sqrt(counts[trim])
                        and not lead
                    ):
                        lead = trim
                        note = "attached_detail"
                    elif small and lead == under:
                        lead = None
                        note = "possible_inlay"
                if lead is None or clash or note == "attached_detail":
                    review[yy, xx] = True
                anchor = int(np.argmin((xx - xx.mean()) ** 2 + (yy - yy.mean()) ** 2))
                mid = pos[anchor]
                one = [int(x[mid] + (dx[mid] < 0)), int(y[mid] + (dy[mid] < 0))]
                two = [int(x[mid] + (dx[mid] > 0)), int(y[mid] + (dy[mid] > 0))]
                results.append(
                    {
                        "id": len(results) + 1,
                        "parts": [a, b],
                        "families": [FAMILIES[ca], FAMILIES[cb]],
                        "box": [
                            int(xx.min()),
                            int(yy.min()),
                            min(ids.shape[1], int(xx.max() + 2)),
                            min(len(ids), int(yy.max() + 2)),
                        ],
                        "banks": [one, two],
                        "front": lead,
                        "back": None if lead is None else b if lead == a else a,
                        "state": "unknown"
                        if lead is None
                        else "attachment"
                        if note == "attached_detail"
                        else "hypothesis",
                        "cue": note,
                        "samples": len(pos),
                        "depth_differences": [d1, d2],
                        "depth_samples": [n1, n2],
                        "junction_votes": [va, vb],
                    }
                )
    return results, cv2.dilate(np.uint8(review), disk(max(1, scale * 0.35))) > 0


def structure(raw, maps, info, family, ids, names, ink):
    grid = Grid(*ids.shape[::-1])
    joints = info.get("joints", {})
    depth = maps["depth"]
    rgb = raw[:, :, :3].astype("f") / 255
    width = max(16, info.get("face", {}).get("face_width", info["body_xywh"][3] * 0.105))
    pins = fold_study.anchors(joints, {})
    sleeve = np.isin(ids, [i for i, name in names.items() if name == "sleeve"])
    folds = fold_study.folds(rgb, ids, names, depth, ink, pins, grid, sleeve)
    marks, patterns = motifs(raw, family, width)
    folds, excluded = screen_folds(folds, raw, ids, marks, width)
    valleys = reading_folds.pleats(raw, ids, names, marks, width)
    if joints:
        paint_automation.cloth_supports(folds, pins, ids, {"joints": joints}, grid)
    for edge in folds:
        # A geometric alignment cannot establish the true tension in cloth.
        evidence = edge["support"] in pins and edge["agreement"] >= 0.50
        edge["state"] = "support_hypothesis" if evidence else "edge_only"
    locks, tracks = lock_flow.trace_locks(rgb, ids, names, grid, profiles=True)
    lock_flow.complete_sections(locks, tracks, ids, ink, depth)
    smooth_axes(tracks, locks, width)
    crossings = lock_flow.crossing_guard(rgb, locks, tracks)
    order, boundaries = hair_surface.boundaries(locks, tracks, depth, ink, grid)
    seams, review = contacts(ids, family, depth, width)
    return (
        {
            "pins": pins,
            "folds": folds,
            "tracks": tracks,
            "hair_contacts": order,
            "contacts": seams,
            "motifs": patterns,
            "excluded_edges": excluded,
            "pleats": valleys,
        },
        locks,
        review | crossings,
        boundaries,
        marks,
    )


def smooth_axes(tracks, locks, width):
    """Follow the whole observed strip, bounding each section by its lock ID."""
    from flow_spline import smooth

    for row in tracks:
        raw = np.array(row["axis"], float)
        if len(raw) < 4:
            continue
        primary = int(row["scan_axis"] == "y")
        coord = raw[:, primary]
        if np.any(np.diff(coord) <= 0):
            continue
        across = raw[:, 1 - primary]
        span_count = max(1, round(np.ptp(coord) / max(12, 0.38 * width)))
        fit = smooth(coord, across, span_count, regularize=0.11)
        limit = np.float64(row["width_profile"]) * 0.33
        offset = np.clip((fit(coord) - across) * 0.65, -limit, limit)
        # Depositing each fitted point independently can leave a zigzag
        # beside an occluding hair pin. Relax its neighbours jointly, with
        # a box constraint for the contiguous run at *each* cross-section.
        view = locks if primary == 1 else locks.T
        low, high = across.copy(), across.copy()
        for j, (r, c) in enumerate(zip(coord.astype(int), across.astype(int), strict=True)):
            span = view[r]
            if span[c] != row["id"]:
                continue
            valid = span == row["id"]
            left = np.flatnonzero(~valid[:c])
            right = np.flatnonzero(~valid[c + 1 :])
            low[j] = max(left[-1] + 1 if len(left) else 0, c - limit[j])
            high[j] = min(c + right[0] if len(right) else len(span) - 1, c + limit[j])
        target = across + offset
        current = np.clip(target, low, high)
        t = (coord[1:-1] - coord[:-2]) / (coord[2:] - coord[:-2])
        for _ in range(18):
            between = (1 - t) * current[:-2] + t * current[2:]
            current[1:-1] = np.clip((target[1:-1] + 6 * between) / 7, low[1:-1], high[1:-1])
        refined = raw.copy()
        refined[:, 1 - primary] = current
        row["observed_axis"] = row["axis"]
        row["axis"] = refined.round(3).tolist()
        row["spans"] = span_count


def motifs(raw, family, width):
    """Repeated, closed colour islands can be prints, not new fold supports."""
    from .visible_parts import CLOTH, islands

    lab = cv2.cvtColor(raw[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    ground = (family == CLOTH) | (family == TRIM)
    radius = max(4, round(0.11 * width))
    marks = np.zeros_like(family, "u2")
    if not ground.any():
        return marks, []
    candidates = []
    for op in [cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT]:
        score = cv2.morphologyEx(chroma, op, disk(radius))
        for sl, m, (x, y, w, h, n) in islands(ground & (score > 6), max(6, 0.001 * width**2), margin=radius):
            if (
                n > 0.095 * width**2
                or max(w, h) > 0.6 * width
                or min(w, h) < 0.02 * width
                or n < 0.24 * w * h
            ):
                continue
            ring = (cv2.dilate(np.uint8(m), disk(0.035 * width)) > 0) & ~m
            if not ring.any() or np.mean(ground[sl][ring]) < 0.87:
                continue
            color = np.median(lab[sl][m], 0)
            values = lab[sl][ring & ground[sl]]
            ref = np.median(values, 0)
            if np.median(np.linalg.norm(values - ref, axis=1)) > 7 or np.linalg.norm(ref[1:] - color[1:]) < 6:
                continue
            candidates.append((sl, m, [x, y, x + w, y + h], n, color, ref, op))
    records = []
    for i, (sl, mask, box, n, color, ref, op) in enumerate(candidates):
        matches = []
        for j, (_, _, other, count, tint, base, method) in enumerate(candidates):
            if i == j or op != method or not 0.5 < count / n < 2:
                continue
            if np.linalg.norm(tint - color) > 6 or np.linalg.norm(ref - base) > 10:
                continue
            if np.linalg.norm(np.subtract(box[:2], other[:2])) < 0.09 * width:
                continue
            matches.append(j)
        if not matches:
            continue
        no = len(records) + 1
        marks[sl][mask] = no
        records.append(
            {"id": no, "box": box, "similar_count": len(matches), "status": "repeated_colour_candidate"}
        )
    return marks, records


def screen_folds(folds, raw, ids, marks, width):
    """Retain evidence of printed and bound edges separately from structural folds."""
    approximate = cv2.dilate(np.uint8(marks > 0), disk(0.025 * width)) > 0
    lab = cv2.cvtColor(raw[:, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    kept, other = [], []
    for row in folds:
        a, b = np.array(row["start"]), np.array(row["end"])
        path = np.linspace(a, b, 19)[2:-2]
        x, y = np.rint(path).astype(int).T
        reason = None
        if np.mean(approximate[y, x]) >= 0.28:
            reason = "repeated_motif"
        else:
            normal = (b - a)[::-1] * [1, -1] / max(1, np.linalg.norm(b - a))
            offset = normal * max(3, 0.046 * width)
            lx, ly = np.rint(path - offset).astype(int).T
            rx, ry = np.rint(path + offset).astype(int).T
            l = (ly.clip(0, len(ids) - 1), lx.clip(0, ids.shape[1] - 1))
            r = (ry.clip(0, len(ids) - 1), rx.clip(0, ids.shape[1] - 1))
            good = (ids[l] == row["part_id"]) & (ids[r] == row["part_id"])
            if good.sum() >= 8:
                gap = np.median(np.linalg.norm((lab[l] - lab[r])[good, 1:], axis=1))
                if gap > 21:
                    reason = "colour_boundary"
        if reason:
            other.append(
                {"start": row["start"], "end": row["end"], "reason": reason, "part_id": row["part_id"]}
            )
        else:
            row["id"] = len(kept) + 1
            kept.append(row)
    return kept, other
