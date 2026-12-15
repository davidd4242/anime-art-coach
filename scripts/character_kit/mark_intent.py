"""Conservative evidence about visible brush marks. Never grants permission to edit."""

from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree
from studio_grid import Grid

from . import paint_native as pn
from . import reading_paint as paint
from . import visible_parts as vp

DECISIONS = ("outside", "preserve", "uncertain", "suspect")
OUT, PRESERVE, UNSURE, SUSPECT = range(4)
REASONS = (
    "outside",
    "continuous_pigment",
    "shadow_or_warm_turn",
    "ink_or_silhouette",
    "supported_reflection",
    "eye_detail",
    "repeated_motif",
    "insufficient_evidence",
    "unresolved_light_stroke",
    "light_stroke_across_owners",
    "isolated_flat_intrusion",
    "pigment_boundary_conflict",
    "coherent_light_group",
    "adjacent_matching_mark",
    "unverified_track_crossing",
    "possible_light_mark_read_as_base",
)
CHOICES = np.uint8(
    [OUT] + [PRESERVE] * 6 + [UNSURE] * 3 + [SUSPECT, UNSURE, PRESERVE, UNSURE, UNSURE, UNSURE]
)


def _profile(mask, rgb, families, locks, owner, protected, stroke, ink, width):
    """Measure the complete component and its two banks, not one white pixel.

    A crest of variable colour or a tapered glint may be a deliberate mark.
    Even an anomalous flat stroke is only a candidate for visual review.
    """
    y, x = np.nonzero(mask)
    basis, length, aspect = _shape(x, y)
    line = np.column_stack((x, y))
    proj = np.einsum("ij,j->i", line - line.mean(0), basis)
    side = np.array([-basis[1], basis[0]])
    transverse = np.einsum("ij,j->i", line - line.mean(0), side)
    middle = np.abs(proj) <= length * 0.28
    tips = np.abs(proj) >= length * 0.35
    taper = (
        float((np.std(transverse[tips]) + 0.25) / (np.std(transverse[middle]) + 0.25))
        if middle.any() and tips.any()
        else 0
    )
    radius = max(1, round(width))
    adjacent = (cv2.dilate(mask.astype("u1"), np.ones((3, 3), "u1")) > 0) & ~mask
    ring = (cv2.dilate(mask.astype("u1"), vp.disk(radius * 4)) > 0) & ~mask
    local = np.median(rgb[mask, :3], axis=0)
    fill = rgb[mask, :3].astype("f")
    flatness = float(np.percentile(np.linalg.norm(fill - local, axis=1), 90))
    # A low-amplitude drift along the stroke can be coherent despite an
    # appreciable end-to-end RGB difference. A colour jump is not such a ramp.
    fit = fill.mean(0) + proj[:, None] * (np.einsum("i,ij->j", proj, fill) / max(1e-8, np.sum(proj**2)))
    scatter = float(np.percentile(np.linalg.norm(fill - fit, axis=1), 90))
    core = int(np.bincount(owner[mask]).argmax())
    # Evaluate both flanks. A bright border on only one dark bank is not a scar.
    sides = []
    for sign in (-1, 1):
        pts = np.rint(line + sign * side * (max(1.0, mask.sum() / max(1, length) * 0.65) + radius)).astype(
            int
        )
        px, py = pts.T
        keep = (px >= 0) & (px < mask.shape[1]) & (py >= 0) & (py < mask.shape[0])
        px, py = px[keep], py[keep]
        ok = ~mask[py, px] & (owner[py, px] == core) & (rgb[py, px, 3] == 255) & ~ink[py, px]
        if ok.sum() < max(2, len(x) * 0.45):
            break
        sides.append(np.median(rgb[py[ok], px[ok], :3], axis=0))
    bank_gap = float(np.linalg.norm(sides[0] - sides[1])) if len(sides) == 2 else None
    bank_jump = min(float(np.linalg.norm(local - q)) for q in sides) if len(sides) == 2 else None
    nearby = int((ring & stroke).sum())
    touching = bool(np.any(adjacent & (protected | ink | (rgb[:, :, 3] != 255))))
    one_part = bool(core and np.all(owner[mask] == core))
    track_ids = np.unique(locks[mask])
    family = int(np.bincount(families[mask]).argmax())
    supported = one_part and family == vp.HAIR and not np.any(locks[mask] == 0)
    solid = bool(np.all(rgb[mask, 3] == 255))
    # Inspect longitudinal cut-offs separately from the lateral banks. A
    # feathered tip or a continuing highlight fails this stronger test.
    end_jumps = []
    for sign in (-1, 1):
        outer = sign * proj >= np.max(sign * proj) - max(1, radius)
        coords = np.rint(line[outer] + sign * basis * (radius + 2)).astype(int)
        px, py = coords.T
        if np.any((px < 0) | (py < 0) | (px >= mask.shape[1]) | (py >= mask.shape[0])):
            break
        if np.any((owner[py, px] != core) | ink[py, px] | stroke[py, px] | (rgb[py, px, 3] != 255)):
            break
        end_jumps.append(
            float(np.linalg.norm(np.median(fill[outer], axis=0) - np.median(rgb[py, px, :3], axis=0)))
        )
    ends = min(end_jumps) if len(end_jumps) == 2 else 0.0
    strong_ends = ends > 45 and bank_jump is not None and ends >= 0.65 * bank_jump
    detached = bool(
        adjacent.any()
        and np.mean(owner[adjacent] == core) >= 0.94
        and not touching
        and (nearby == 0 or (strong_ends and not np.any(adjacent & stroke)))
    )
    suspect = (
        supported
        and solid
        and detached
        and len(track_ids) <= 2
        and aspect >= 3.4
        and length >= max(7, 6 * width)
        and (flatness < 5 or (strong_ends and flatness < 15 and scatter < 6.5))
        and taper >= 0.61
        and bank_gap is not None
        and bank_gap < 26
        and bank_jump > 42
        and local.min() >= 175
        and np.ptp(local) <= 50
        and not np.any(protected[mask])
    )
    return {
        "family": vp.FAMILIES[family],
        "part_id": core,
        "single_part": one_part,
        "tracks": track_ids.tolist(),
        "axis": [round(float(i), 4) for i in basis],
        "length": round(length, 2),
        "aspect": round(aspect, 2),
        "median_rgb": np.rint(local).astype(int).tolist(),
        "colour_spread": round(flatness, 2),
        "longitudinal_scatter": round(scatter, 2),
        "weaker_end_contrast": round(ends, 2),
        "end_width_ratio": round(taper, 3),
        "nearby_light_pixels": nearby,
        "touches_detail": touching,
        "detached": detached,
        "bank_gap": None if bank_gap is None else round(bank_gap, 2),
        "weaker_bank_contrast": None if bank_jump is None else round(bank_jump, 2),
        "cue": 10 if suspect else 9 if not supported else 8,
    }


def _shape(x, y):
    line = np.column_stack((x, y)).astype("f")
    line -= line.mean(0)
    values, axes = np.linalg.eigh(np.einsum("ni,nj->ij", line, line) / len(line))
    direction = axes[:, -1]
    return (
        direction,
        float(np.ptp(np.einsum("ij,j->i", line, direction))),
        float(np.sqrt((values[1] + 0.25) / (max(0, values[0]) + 0.25))),
    )


def _continuous(record, contacts):
    """Require direct positive contact evidence across each split, never just matching hue."""
    ids = record["tracks"]
    if len(ids) == 1:
        return ids[0] > 0
    if len(ids) != 2 or not all(ids):
        return False
    x, y, r, b = record["box"]
    evidence = []
    for row in contacts:
        if sorted(row["tracks"]) != ids:
            continue
        left, top, right, bottom = row["box"]
        if left < r and top < b and x <= right and y <= bottom:
            evidence.append(row["order"] == "continuous" and not row["local_ink_guard"])
    return bool(evidence) and all(evidence)


def _groups(records, width):
    """Look for a local family of parallel, laterally separated marks.

    Uniform paint on its own is weak evidence. A deliberate row of flat
    highlights can have exactly the same colour and width as an artefact.
    """
    marks = [
        r
        for r in records
        if r.get("length", 0) >= max(4, 3 * width)
        and r.get("aspect", 0) > 2.3
        and r["single_part"]
        and r["family"] == "hair"
        and r["decision"] != "preserve"
    ]
    if len(marks) < 2:
        return {}
    xy = np.array([r["anchor"] for r in marks])
    index = cKDTree(xy)
    found = {}
    for i, row in enumerate(marks):
        u, v = row["axis"]
        reach = max(15 * width, min(65 * width, row["length"] * 1.8))
        ids = []
        for j in index.query_ball_point(xy[i], reach):
            other = marks[j]
            if j == i or other["part_id"] != row["part_id"]:
                continue
            dx, dy = xy[i] - xy[j]
            if (
                abs(dx * u + dy * v) > 0.65 * max(row["length"], other["length"])
                or abs(dx * v - dy * u) < 1.8 * width
            ):
                continue
            if not 0.32 < row["length"] / other["length"] < 3.2:
                continue
            a, b = other["axis"]
            if abs(a * u + b * v) < 0.88:
                continue
            if np.linalg.norm(np.subtract(row["median_rgb"], other["median_rgb"])) < 28:
                ids.append(other["id"])
        if ids:
            found[row["id"]] = sorted(ids)
    return found


def _embedded(raw, planes, width):
    """Detect closed pale slivers that a parser may have made into separate hair.

    Require a coloured surround all the way around the sliver, so cropping
    a white lock at a material boundary does not invent a stroke. No lock
    assignment or artist's intent is inferred from this disagreement.
    """
    family, painted = planes["material"], planes["paint"]
    lowest = np.minimum(np.minimum(raw[:, :, 0], raw[:, :, 1]), raw[:, :, 2])
    highest = np.maximum(np.maximum(raw[:, :, 0], raw[:, :, 1]), raw[:, :, 2])
    pale = (lowest >= 180) & (highest - lowest <= 50) & (raw[:, :, 3] >= 230)
    possible = pale & (family == vp.HAIR)
    found = np.zeros_like(possible)
    if not possible.any():
        return found
    _, cc, stats, _ = cv2.connectedComponentsWithStats(possible.astype("u1"), connectivity=4)
    lengths = np.max(stats[:, 2:4], axis=1)
    small = (lengths >= max(7, 6 * width)) & (stats[:, 4] >= 6) & (stats[:, 4] <= lengths * 4 * width)
    small[0] = False
    h, w = found.shape
    for idx in np.flatnonzero(small):
        x, y, a, b, _ = map(int, stats[idx])
        if not x or not y or x + a >= w or y + b >= h:
            continue
        sl = np.s_[y - 1 : y + b + 1, x - 1 : x + a + 1]
        m = cc[sl] == idx
        original = planes["paint_evidence"][sl][m] == pn.ISOLATED
        if not np.all(original | (painted[sl][m] == paint.BASE)) or original.all():
            continue
        body = planes["part_id"][sl]
        key = body[m][0]
        if not key or not np.all(body[m] == key):
            continue
        edge = (cv2.dilate(m.astype("u1"), np.ones((3, 3), "u1")) > 0) & ~m
        if np.any(
            edge & (pale[sl] | (body != key) | (raw[sl][:, :, 3] != 255) | (painted[sl] == paint.LINE))
        ):
            continue
        if np.percentile((highest[sl] - lowest[sl])[edge], 20) < 52:
            continue
        yy, xx = np.nonzero(m)
        _, length, ratio = _shape(xx, yy)
        if ratio >= 3.5 and m.sum() / (length + 1) <= 3.2 * width:
            found[sl][m] = True
    return found


def analyse(raw, planes, width, contextual, *, contacts=()):
    """Return a reason plane, a stroke index and facts for every isolated light component."""
    tone = planes["paint"]
    tags = planes["paint_evidence"]
    h, w = tone.shape
    grid = Grid(w, h)
    reasons = np.uint8([0, 1, 2, 4, 3, 7, 7])[tone]
    reasons[(tone != paint.OUT) & (tags == pn.LIMITED)] = 7
    reasons[contextual & (tone != paint.OUT)] = 11
    eye = (planes["feature_id"] != 0) | (tags == pn.GLINT)
    motif = planes["motif_id"] != 0
    protected = eye | motif
    reasons[motif & (tone != paint.OUT)] = 6
    reasons[eye & (tone != paint.OUT)] = 5
    embedded = _embedded(raw, planes, width)
    selected = (tags == pn.ISOLATED) | embedded
    ink = tone == paint.LINE
    light = (tone == paint.HIGHLIGHT) | selected
    n, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(selected), connectivity=4)
    records = []
    if n > 65536:
        raise ValueError("Too many isolated light strokes for this inspection")
    margin = max(6, round(width * 6))
    for idx in range(1, n):
        l, t, a, b, count = map(int, stats[idx])
        x, y = max(l - margin, 0), max(t - margin, 0)
        sl = np.s_[y : t + b + margin, x : l + a + margin]
        mask = ids[sl] == idx
        ys, xs = np.nonzero(mask)
        mid = int(np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2))
        anchor = [int(xs[mid] + x), int(ys[mid] + y)]
        record = {
            "id": idx,
            "box": [l, t, l + a, t + b],
            "pixels": count,
            "anchor": anchor,
            "grid": grid.locate(*anchor),
        }
        if count >= 4:
            facts = _profile(
                mask,
                raw[sl],
                planes["material"][sl],
                planes["lock_id"][sl],
                planes["part_id"][sl],
                protected[sl],
                light[sl],
                ink[sl],
                width,
            )
            reason = facts.pop("cue")
            record.update(facts)
        else:
            reason = 8
        if np.any(embedded[sl][mask]):
            extent = int(np.count_nonzero(tags[sl][mask] != pn.ISOLATED))
            record["additional_base_pixels"] = extent
            if extent > count * 0.35:
                reason = 15
        if np.any(protected[sl][mask]):
            reason = 5 if np.any(eye[sl][mask]) else 6
        reasons[sl][mask] = reason
        record.update(reason=REASONS[reason], decision=DECISIONS[CHOICES[reason]])
        records.append(record)
    neighbours = _groups(records, width)
    for record in records:
        if "tracks" not in record or record["decision"] == "preserve":
            continue
        peers = neighbours.get(record["id"], [])
        record["related_strokes"] = peers
        record["track_supported"] = _continuous(record, contacts)
        decision = None
        if len(peers) >= 2 and record["track_supported"]:
            decision = 12
        elif record["decision"] == "suspect":
            if not record["track_supported"]:
                decision = 14
            elif peers:
                decision = 13
        if decision is not None:
            left, top, right, bottom = record["box"]
            sl = np.s_[top:bottom, left:right]
            reasons[sl][ids[sl] == record["id"]] = decision
            record.update(reason=REASONS[decision], decision=DECISIONS[CHOICES[decision]])
    return reasons, ids.astype("uint16"), records
