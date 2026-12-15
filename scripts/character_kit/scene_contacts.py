"""Single entry point: measure every visible contact, carry old local findings over, and judge it.

``analyse(owners, lab, depth, ink, pen, labels, profile, references)``

1. ``contact_scan.scan_edges`` measures every spatially separate contact. Only these rows are ever
   returned, so a reference without a real contact produces nothing.
2. Each old reference is matched by position, never by a global ordering of the pair: within
   ``max(3, 2 * pen)`` px of its banks' midpoint the real a-b edge midpoints are read from ``owners``;
   the row (same pair) whose box holds the nearest of them wins, and among rows equally near the
   shorter contact wins. Still tied, or nothing close: unmatched. A row takes ``previous``, ``host``
   and ``curve`` only when every reference matched to it agrees; ``reference`` is the nearest one.
3. Independent physical host evidence: a small ornament piece (trim / extra) whose visible boundary
   mostly touches one clearly larger carrier (cloth / hair / arm / leg) along real edges (drawn line
   or colour step). It needs the area ratio, the contact share of its own perimeter and real-edge
   length; the category only gates which parts may play the roles. A disagreement between this and
   an old host gives no host.
4. ``scene_order.resolve`` judges every row; the VLM prior stays inside ``resolve`` and is reported
   there as its own source, separate from ``evidence`` (what was measured or inherited).

Old veto masks are not used. Inputs are not modified. Output is JSON-native.
"""

from __future__ import annotations

import math
from collections import defaultdict
from numbers import Integral

import numpy as np

from .contact_scan import scan_edges
from .scene_order import _category, resolve

_ORNAMENT = {"trim", "extra"}
_CARRIER = {"cloth", "hair", "arm", "leg"}
_MAX_AREA_RATIO = 0.2
_MIN_AREA = 4
_MIN_CONTACT_SHARE = 0.5
_REAL_SHARE = 0.5
_TIE_PX = 0.5


def _id(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) else None


def _parse_refs(references):
    if references is None:
        return []
    if not isinstance(references, list):
        raise ValueError("references must be a list")  # noqa: TRY004 - uniformly reject invalid evidence with ValueError
    out, seen = [], set()
    for k, ref in enumerate(references):
        if not isinstance(ref, dict):
            raise ValueError(f"reference {k} must be a dict")  # noqa: TRY004 - uniformly reject invalid evidence with ValueError
        rid, parts = _id(ref.get("id")), ref.get("parts")
        if rid is None or rid in seen:
            raise ValueError(f"reference {k}: id must be a unique integer")
        if (
            not isinstance(parts, (list, tuple))
            or len(parts) != 2
            or any(_id(p) is None or p <= 0 for p in parts)
            or parts[0] == parts[1]
        ):
            raise ValueError(f"reference {k}: parts must be two distinct positive ids")
        banks = np.asarray(ref.get("banks"), dtype=float)
        if banks.shape != (2, 2) or not np.isfinite(banks).all():
            raise ValueError(f"reference {k}: banks must be two finite (x, y) points")
        seen.add(rid)
        out.append(
            {
                "id": rid,
                "pair": (min(parts), max(parts)),
                "mid": banks.mean(axis=0),
                "front": _id(ref.get("front")),
                "host": _id(ref.get("host")),
                "curve": _id(ref.get("curve")),
            }
        )
    return out


def _edge_points(owners, a, b, centre, radius):
    """Midpoints of real a-b pixel edges within ``radius`` of ``centre`` (pixel-index frame)."""
    h, w = owners.shape
    cx, cy = centre
    l, r = max(0, math.floor(cx - radius) - 1), min(w, math.ceil(cx + radius) + 2)
    t, bt = max(0, math.floor(cy - radius) - 1), min(h, math.ceil(cy + radius) + 2)
    win = owners[t:bt, l:r]
    pts = []
    for u, v, dx, dy in ((win[:, :-1], win[:, 1:], 0.5, 0.0), (win[:-1, :], win[1:, :], 0.0, 0.5)):
        ys, xs = np.nonzero(((u == a) & (v == b)) | ((u == b) & (v == a)))
        pts.append(np.column_stack([xs + l + dx, ys + t + dy]))
    pts = np.vstack(pts) if pts else np.empty((0, 2))
    dist = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    keep = dist <= radius
    return pts[keep], dist[keep]


def _match(owners, rows, candidates, ref, radius):
    if not candidates:
        return None
    pts, dist = _edge_points(owners, *ref["pair"], ref["mid"], radius)
    if not len(pts):
        return None
    near = []
    for i in candidates:
        l, t, r, b = rows[i]["box"]
        inside = (pts[:, 0] >= l) & (pts[:, 0] <= r - 1) & (pts[:, 1] >= t) & (pts[:, 1] <= b - 1)
        if inside.any():
            near.append((float(dist[inside].min()), int(rows[i]["samples"]), i))
    if not near:
        return None
    best = min(d for d, _, _ in near)
    tied = sorted((s, d, i) for d, s, i in near if d <= best + _TIE_PX)
    if len(tied) > 1 and tied[0][0] == tied[1][0]:
        return None
    return tied[0][2], round(tied[0][1], 4)


def _real(row):
    return row["ink"] >= 0.3 or (row["delta_e"] >= 6.0 and row["same"] <= 0.5)


def _physical_hosts(owners, rows, labels, pen):
    """{ornament id: (host id, area ratio, contact share)} from areas, perimeters and real contacts."""
    n = int(owners.max()) + 1 if owners.size else 1
    area = np.bincount(owners.ravel(), minlength=n)
    perimeter = np.zeros(n, dtype=np.int64)
    for u, v in ((owners[:, :-1], owners[:, 1:]), (owners[:-1, :], owners[1:, :])):
        diff = u != v
        perimeter += np.bincount(u[diff], minlength=n) + np.bincount(v[diff], minlength=n)
    contact = defaultdict(lambda: [0, 0])
    for row in rows:
        a, b = row["parts"]
        for s, h in ((a, b), (b, a)):
            contact[s, h][0] += row["samples"]
            contact[s, h][1] += row["samples"] if _real(row) else 0
    found = defaultdict(list)
    for (s, h), (total, real) in contact.items():
        if _category(labels, s) not in _ORNAMENT or _category(labels, h) not in _CARRIER:
            continue
        if area[s] < _MIN_AREA or area[s] > _MAX_AREA_RATIO * area[h]:
            continue
        share = total / max(int(perimeter[s]), 1)
        if share < _MIN_CONTACT_SHARE or real < max(8.0, 2.0 * pen) or real < _REAL_SHARE * total:
            continue
        found[s].append((h, round(float(area[s] / area[h]), 4), round(float(share), 4)))
    return {s: hits[0] for s, hits in found.items() if len(hits) == 1}


def _agreed(values, parts):
    picked = {v for v in values if v in parts}
    return picked.pop() if len(picked) == 1 else None


def analyse(owners, lab, depth, ink, pen, labels, profile, references):
    rows = scan_edges(owners, lab, depth, ink, pen)
    own = np.asarray(owners).astype(np.uint16, copy=False)
    refs = _parse_refs(references)
    radius = max(3.0, 2.0 * float(pen))
    by_pair = defaultdict(list)
    for i, row in enumerate(rows):
        by_pair[tuple(row["parts"])].append(i)
    matched = defaultdict(list)
    for ref in refs:
        hit = _match(own, rows, by_pair.get(ref["pair"], []), ref, radius)
        if hit is not None:
            matched[hit[0]].append((hit[1], ref["id"], ref))
    hosts = _physical_hosts(own, rows, labels, float(pen))
    enriched, evidence, nearest = [], [], []
    for i, row in enumerate(rows):
        a, b = row["parts"]
        hits = sorted(matched.get(i, []), key=lambda m: (m[0], m[1]))
        old = [m[2] for m in hits]
        ref_host = _agreed([r["host"] for r in old], (a, b))
        phys = (
            hosts.get(a)
            if hosts.get(a, (None,))[0] == b
            else hosts.get(b)
            if hosts.get(b, (None,))[0] == a
            else None
        )
        phys_host = None if phys is None else phys[0]
        if ref_host is not None and phys_host is not None and ref_host != phys_host:
            host, host_source = None, "conflict"
        else:
            host = ref_host if ref_host is not None else phys_host
            host_source = (
                "both"
                if ref_host is not None and phys_host is not None
                else "reference"
                if ref_host is not None
                else "physical"
                if phys_host is not None
                else None
            )
        info = {
            "previous": _agreed([r["front"] for r in old], (a, b)),
            "host": host,
            "curve": _agreed([r["curve"] for r in old], (a, b)),
        }
        enriched.append(dict(row, **info))
        evidence.append(
            dict(
                info,
                host_source=host_source,
                references=[m[1] for m in hits],
                match_distance=hits[0][0] if hits else None,
                area_ratio=None if phys is None else phys[1],
                contact_share=None if phys is None else phys[2],
            )
        )
        nearest.append(hits[0][1] if hits else None)
    verdicts = resolve(enriched, labels, profile)
    return [
        dict(row, reference=ref, verdict=verdict, evidence=ev)
        for row, ref, verdict, ev in zip(rows, nearest, verdicts, evidence)
    ]
