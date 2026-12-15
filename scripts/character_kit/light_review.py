"""Independent photometric check of closed pale strokes. Never produces an edit mask."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from studio_grid import Grid

from . import colourspace, mark_intent, reading_review
from . import visible_parts as vp
from .observe import digest, save, write


def _ends(x, y, axis):
    """Count occupied cross-section widths at both caps and near the centre."""
    dx, dy = x - x.mean(), y - y.mean()
    along = axis[0] * dx + axis[1] * dy
    section = (along - along.min()) / max(1.0, np.ptp(along))
    counts = np.histogram(section, np.linspace(0, 1, 6))[0]
    return min(int(counts[0]), int(counts[-1])) / max(1.0, float(np.mean(counts[1:4])))


def _continuation(x, y, axis, span, minimum, maximum, owner):
    """Test the corridor beyond both tips, allowing a short dip and a gentle turn."""
    pos = np.column_stack([x, y]).astype("f")
    projection = np.einsum("ij,j->i", pos, axis)
    key = owner[y[0], x[0]]
    perpendicular = np.array([-axis[1], axis[0]])
    reach = max(8, round(min(36 * span, max(10 * span, np.ptp(projection) * 1.4))))
    along = np.arange(1, reach + 1)[:, None]
    radius = np.ceil(span + along * 0.23).astype(int)
    offset = np.arange(-int(radius.max()), int(radius.max()) + 1)[None, :]
    votes = []
    for sign in (-1, 1):
        tip = pos[projection * sign >= np.max(projection * sign) - 0.8].mean(0)
        xx, yy = [
            np.rint(tip[j] + sign * along * axis[j] + offset * perpendicular[j]).astype(int) for j in (0, 1)
        ]
        ok = (abs(offset) <= radius) & (xx >= 0) & (xx < owner.shape[1]) & (yy >= 0) & (yy < owner.shape[0])
        xx = xx.clip(0, owner.shape[1] - 1)
        yy = yy.clip(0, owner.shape[0] - 1)
        ok &= (owner[yy, xx] == key) & (minimum[yy, xx] > 160) & ((maximum[yy, xx] - minimum[yy, xx]) < 77)
        # Demand continuity along, not just a large transverse white patch.
        chain = ok.any(axis=1) & (ok.sum(axis=1) <= max(4, round(4 * span)))
        votes.append(round(float(chain.mean()), 3))
    return votes


def _surface(raw, mask, rim):
    """Predict a carrier colour from the immediate rim with one robust local plane.

    This fit is a test only. It cannot be used for writeback, especially where
    the semantic model reports multiple or unobserved hair tracks.
    """
    y, x = np.nonzero(rim)
    yy, xx = np.nonzero(mask)

    def design(u, v):
        return np.column_stack(
            (np.ones(len(u)), (u - x.mean()) / max(1, np.ptp(x)), (v - y.mean()) / max(1, np.ptp(y)))
        )

    X = design(x, y)
    obs = colourspace.decode(raw[rim, :3]).astype("f8")
    weights = np.ones(len(obs))
    for _ in range(3):
        w = np.sqrt(weights[:, None])
        coeff, _, rank, _ = np.linalg.lstsq(X * w, obs * w, rcond=None)
        if rank < 3:
            return None
        residual = np.linalg.norm(obs - np.einsum("ij,jk->ik", X, coeff), axis=1)
        weights = 1 / np.maximum(0.04, residual)
    pred = np.einsum("ij,jk->ik", design(xx, yy), coeff).clip(0, 1)
    inside = colourspace.decode(raw[mask, :3]).astype("f8")
    delta = np.linalg.norm(colourspace.lab(pred) - colourspace.lab(inside), axis=1)
    bank_error = float(np.percentile(residual, 80))
    return float(np.percentile(delta, 15)), bank_error


def _scan(raw, planes, span):
    # Form components before looking at part IDs. A parser can split a
    # painted stripe across several locks or confuse a white insert with it.
    r, g, b, a = cv2.split(raw)
    minimum = np.minimum(np.minimum(r, g), b)
    maximum = np.maximum(np.maximum(r, g), b)
    light = (minimum >= 175) & ((maximum - minimum) <= 54) & (a == 255)
    _, cc, stats, _ = cv2.connectedComponentsWithStats(light.astype("u1"), connectivity=4)
    lengths = np.max(stats[:, 2:4], axis=1)
    selected = (lengths >= max(7, 5 * span)) & (stats[:, 4] >= 8) & (stats[:, 4] < lengths * max(5, 4 * span))
    selected[0] = False
    h, w = light.shape
    grid = Grid(w, h)
    rows = []
    for i in np.flatnonzero(selected):
        l, t, width, height, count = map(int, stats[i])
        if l < 2 or t < 2 or l + width > w - 2 or t + height > h - 2:
            continue
        box = [l, t, l + width, t + height]
        sl = np.s_[t - 2 : t + height + 2, l - 2 : l + width + 2]
        mask = cc[sl] == i
        families = planes["material"][sl]
        label = int(np.bincount(families[mask]).argmax())
        if label not in (vp.HAIR, vp.SHOE, vp.CLOTH) or (families[mask] == label).mean() < 0.95:
            continue
        if np.any(planes["feature_id"][sl][mask]) or np.any(planes["motif_id"][sl][mask]):
            continue
        y, x = np.nonzero(mask)
        axis, length, aspect = mark_intent._shape(x, y)
        if aspect < 2.8 or length < 5 * span:
            continue
        ratio = _ends(x, y, axis)
        edge = (cv2.dilate(mask.astype("u1"), np.ones((3, 3), "u1")) > 0) & ~mask
        if not edge.any() or np.any(edge & ((a[sl] != 255) | light[sl])):
            continue
        surround = (maximum[sl] - minimum[sl])[edge]
        # A white forelock passing over a light field is not an isolated break.
        if (families[edge] == label).mean() < 0.93 or np.percentile(surround, 15) < 42:
            continue
        test = _surface(raw[sl], mask, edge)
        if test is None:
            continue
        change, fit_error = test
        idx = np.argmin((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
        xy = [int(l - 2 + x[idx]), int(t - 2 + y[idx])]
        ids = np.unique(planes["part_id"][sl][mask])
        tracks = np.unique(planes["lock_id"][sl][mask])
        beyond = _continuation(x + l - 2, y + t - 2, axis, span, minimum, maximum, planes["part_id"])
        stroke = {
            "id": len(rows) + 1,
            "component": int(i),
            "box": box,
            "anchor": xy,
            "grid": grid.locate(*xy),
            "pixels": count,
            "length": round(length, 2),
            "axis": np.round(axis, 4).tolist(),
            "aspect": round(aspect, 3),
            "end_ratio": round(ratio, 3),
            "tip_support": beyond,
            "delta_e76_p15": round(change, 3),
            "rim_error_p80": round(fit_error, 4),
            "family": vp.FAMILIES[label],
            "median_rgb": np.rint(np.median(raw[sl][mask, :3], axis=0)).astype(int).tolist(),
            "single_part": bool(len(ids) == 1 and ids[0]),
            "part_id": int(ids[0]) if len(ids) == 1 else 0,
            "tracks": tracks.tolist(),
            "decision": "uncertain",
        }
        rows.append(stroke)
    return rows, cc


def examine(raw, planes, review, span):
    """Keep model intent, optical outliers, and human approval as independent signals."""
    rows, cc = _scan(raw, planes, span)
    related = mark_intent._groups(rows, span)
    if len(rows) > 65535:
        raise ValueError("Too many light components")
    index = np.zeros(cc.shape, "u2")
    for item in rows:
        ident = item.pop("component")
        l, t, r, b = item["box"]
        sl = np.s_[t:b, l:r]
        mask = cc[sl] == ident
        choice = review["decision"][sl][mask]
        prior = review["stroke_id"][sl][mask]
        item["previous_strokes"] = [int(n) for n in np.unique(prior) if n]
        item["previous_decision"] = mark_intent.DECISIONS[int(np.bincount(choice).argmax())]
        peers = related.get(item["id"], [])
        colour = item["delta_e76_p15"] >= 12 and item["rim_error_p80"] <= 0.16
        item["related"] = peers
        if peers:
            status = "related_dabs"
        elif max(item["tip_support"]) >= 0.6 or min(item["tip_support"]) >= 0.34:
            status = "continuing_stroke"
        elif item["end_ratio"] < 0.56:
            status = "tapered"
        elif not colour:
            status = "weak_contrast_or_uneven_rim"
        elif not item["single_part"]:
            status = "ownership_conflict"
        else:
            status = "abrupt_light_trace"
            index[sl][mask] = item["id"]
        item["evidence"] = status
        item["alert"] = status == "abrupt_light_trace"
        item["authorizes_edit"] = False
        del item["decision"]
    return index, rows


def run(source, atlas, audit, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Choose a new optical check directory")
    view = reading_review.Reading(source, atlas)
    proof = Path(audit) / "review.json"
    stamp = digest(proof)
    evidence = reading_review.load_review(view, audit)
    index, rows = examine(view.raw, view, evidence, view.width)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".optical-") as tmp:
        folder = Path(tmp) / "audit"
        folder.mkdir()
        save(folder / "alert_id.png", index)
        write(folder / "profiles.json", rows)
        record = {
            "read_only": True,
            "authorizes_edit": False,
            "source_sha256": view.source_hash,
            "inspection_sha256": view.stamp,
            "review_sha256": stamp,
            "size": list(view.size),
            "alerts": [r["id"] for r in rows if r["alert"]],
            "profiles": len(rows),
            "limit": "Closed pale strokes on a coloured surface. Optical discontinuity does not establish intent.",
            "files": {f: digest(folder / f) for f in ["alert_id.png", "profiles.json"]},
        }
        write(folder / "optical.json", record)
        view.check()
        if output.exists() or digest(proof) != stamp:
            raise ValueError("Review or destination changed")
        folder.rename(output)
    return record
