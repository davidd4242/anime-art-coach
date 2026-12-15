"""Challenge an isolated classification with the geometry of its own parent.

A detached facial fragment above the eyelids, a finger just outside a cuff,
or a garment fragment threaded through a chain of trim can have quite similar
colours. Use adjacency and articulation before looking at the local palette.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.ndimage import find_objects

from . import material_regions as ev
from . import visible_parts as vp
from .boundary_fields import ENCLOSED, LAYERED, LIMB, TETHER, grow


def _pin(f, sl, m, ring, face_area, features):
    if len(f.eyes) != 2 or m.sum() > 0.11 * face_area or features[sl][m].any():
        return
    near = f.family[sl][ring]
    if np.mean(near == vp.HAIR) < 0.88 or np.any(near == vp.ARM):
        return
    eyes = np.asarray(f.eyes)
    width = np.linalg.norm(eyes[0] - eyes[1])
    if width < 8:
        return
    yy, xx = np.nonzero(m)
    pos = np.array([xx.mean() + sl[1].start, yy.mean() + sl[0].start])
    # Present a serious alternative only above the eye line, never on a
    # disconnected ear, eye corner, nose, or a skin window under bangs.
    if pos[1] > np.min(eyes[:, 1]) - 0.28 * width or np.linalg.norm(pos - eyes.mean(0)) > 2.1 * width:
        return
    if max(np.ptp(xx), np.ptp(yy)) > 0.55 * width or np.mean(f.skin[sl][m]) > 0.18:
        return
    interior = f.l[sl][m]
    border = f.l[sl][ring]
    relief = np.ptp(interior) > 64 and np.mean(f.ink[sl][m | ring]) > 0.07
    separate = abs(np.median(interior) - np.median(border)) > 24
    if relief or separate:
        f.note(sl, m, ENCLOSED, vp.TRIM if relief and separate else None)


def _cuff(f, sl, m, ring, node):
    # A limb can terminate at the exposed outline. With a projected-only
    # forearm the cuff may be plausible, but it never authorizes a change.
    region = f.family[sl]
    garment = np.mean(region[ring] == vp.CLOTH)
    air = np.mean(region[ring] == vp.OUT)
    support = [s for s in node["supports"] if s["bone"].endswith("forearm") and s["overlap"] > 0.47]
    if not support or garment < 0.065 or air < 0.30:
        return
    rosy = (f.a[sl] > 3) & (f.b[sl] > -3) & (f.l[sl] > 130)
    if np.mean(rosy[m]) > 0.43 and np.mean(f.ink[sl][m]) > 0.07:
        f.note(sl, m, LIMB)


def _attached(f, sl, m, ring, node, links):
    """Check an interrupted trim run with a different panel immediately behind it."""
    nearby = f.family[sl]
    trim = ring & (nearby == vp.TRIM)
    fabric = ring & (nearby == vp.CLOTH)
    if np.mean(trim[ring]) < 0.075 or np.mean(fabric[ring]) < 0.52:
        return
    if len(links) < 2 or len(np.unique(f.owner[sl][trim])) < 2:
        return
    inside = np.median(f.lab[sl][m], axis=0)
    host = np.median(f.lab[sl][fabric], axis=0)
    attachment = np.median(f.lab[sl][trim], axis=0)
    separation = np.linalg.norm(inside - host)
    if separation < 38 or np.linalg.norm(inside - attachment) > 0.40 * separation:
        return
    # A connected piece of the sleeve can darken naturally near the cuff.
    # Require conflicting projected chains and multiple observed connections
    # to prefer the trim interpretation over a supported sleeve.
    chains = {s["bone"].rsplit("_", 1)[-1] for s in node["supports"] if s["direct"] and s["overlap"] > 0.2}
    opposed = bool(chains & {"arm", "forearm"}) and bool(chains & {"thigh", "calf"})
    area = m.sum()
    yy, xx = np.nonzero(m)
    width, height = np.ptp(xx) + 1, np.ptp(yy) + 1
    elongated = max(width, height) > 1.45 * min(width, height) and area < 0.77 * width * height
    consistent = np.mean(f.skin[sl][m]) < 0.08 and np.mean(f.barrier[sl][m]) < 0.48
    lift = opposed and elongated and consistent and separation > 66 and len(links) >= 3
    f.note(sl, m, TETHER, vp.TRIM if lift else None)


def _inlay(f, sl, m, ring, was_inferred):
    """A high-chroma inlay may belong to its support even on patterned boots."""
    field = f.family[sl]
    if np.mean(field[ring] == vp.SHOE) < 0.85 or np.mean(f.vote[sl][m] == vp.SHOE) < 0.48:
        return
    if np.mean(was_inferred[sl][m]) < 0.52:
        return
    # A rim or tiny bright reflection suggests a buckle. Keep its class
    # available and flag the ambiguity rather than painting through it.
    f.note(sl, m, ENCLOSED)


def _ribbon_over_limb(f, sl, m, ring):
    field = f.family[sl]
    clothes = field == vp.CLOTH
    if np.mean(clothes[ring]) < 0.54:
        return
    cloth_hole = grow(~m & clothes, 1) & m
    # A painted tie continuing into a bead or knot has multiple crisp rim
    # samples. Small flat isolated prints have no sustained interior.
    ink = f.ink[sl]
    if np.sum(cloth_hole & grow(ink, 1)) < max(6, 0.14 * cloth_hole.sum()):
        return
    if np.mean(cloth_hole[m]) > 0.23 and np.mean(f.vote[sl][m] == vp.CLOTH) > 0.52:
        f.note(sl, m & grow(ink, f.unit * 2), LAYERED)


def analyse(f, scene, view):
    anchors = ev.coverage(view["feature_id"] != 0, f.shape, 0.02)
    inferred = ev.coverage((view["review"] & 4) != 0, f.shape, 0.5)
    margin = max(3, round(0.005 * f.height))
    face_area = int(np.count_nonzero(f.family == vp.FACE))
    attached = defaultdict(set)
    for r in scene.rows:
        if r["front"] and "trim" in r["families"] and scene.nodes[r["front"]]["material"] == "trim":
            attached[r["back"]].add(r["front"])
    for k, window in enumerate(find_objects(f.owner), 1):
        if window is None:
            continue
        row = scene.nodes[k]
        tag = row["material"]
        if tag not in ("trim", "face", "cloth"):
            continue
        (y, x) = window
        w, h = x.stop - x.start, y.stop - y.start
        if max(w, h) > 0.135 * f.height or min(w, h) < 3:
            continue
        sl = np.s_[max(0, y.start - margin) : y.stop + margin, max(0, x.start - margin) : x.stop + margin]
        m = (f.owner[sl] == k) & f.solid[sl]
        if m.sum() < max(9, 0.000009 * f.height**2):
            continue
        ring = ev.rim(m, max(2, round(0.003 * f.height)))
        if not ring.any():
            continue
        if tag == "face":
            _pin(f, sl, m, ring, face_area, anchors)
        elif tag == "cloth":
            _attached(f, sl, m, ring, row, attached[k])
        else:
            _cuff(f, sl, m, ring, row)
            _inlay(f, sl, m, ring, inferred)
            _ribbon_over_limb(f, sl, m, ring)
