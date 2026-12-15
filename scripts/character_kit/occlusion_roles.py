"""Reconsider an apparent ornament when the visible limb continues through it."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from . import boundary_fields as bf
from . import ornament_shape
from . import visible_parts as vp
from .role_review import _face_zone
from .scene_regions import _offer, _representative, _window


def complete_panel(support, pixels, rivals):
    """Recover sampling gaps on a single well-supported connected surface."""
    labels, count = ndimage.label(support)
    size = np.bincount(labels.ravel(), minlength=count + 1)
    votes = np.bincount(labels[pixels], minlength=count + 1)
    blocked = np.bincount(labels[rivals], minlength=count + 1) > 0
    expand = (votes >= size * 0.88) & (votes >= 8) & ~blocked
    expand[0] = False
    return pixels | expand[labels]


def panels(f):
    """A full panel may have its own border and still be part of a sleeve.

    Require a broad interior, contact with the limb and independent colour,
    anatomy or garment evidence. A narrow cord, a radial clasp and an eye
    cannot pass solely because a clothing parser grouped them into a sleeve.
    """
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for source, box in enumerate(f.boxes, 1):
        if box is None or f.owner_size[source] < max(28, 14 * f.pen**2):
            continue
        sl = _window(f.shape, box, max(3, round(3 * f.pen)))
        family = f.family[sl]
        own = (f.ids[sl] == source) & f.visible[sl]
        core = own & f.interior[sl]
        if not core.any() or family[core][0] != vp.TRIM:
            continue
        x, y = _representative(core)
        pt = x + sl[1].start, y + sl[0].start
        if own.sum() > 0.013 * f.visible.size:
            continue
        ring = (cv2.dilate(own.astype("u1"), cross) != 0) & ~own
        arm = int(np.sum(ring & (family == vp.ARM)))
        fabric = int(np.sum(ring & (family == vp.CLOTH)))
        if max(arm, fabric) < max(5, 3.0 * f.pen):
            continue
        # Preserve self-contained badges and narrow ornaments.
        if (
            np.sqrt(core.sum()) < 4.8 * f.pen
            or cv2.distanceTransform(np.uint8(own), cv2.DIST_L2, 5).max() < 1.9 * f.pen
        ):
            continue
        shape = ornament_shape.describe(f.lab[sl], f.ink[sl], own, f.pen)
        parser = f.other[sl][core]
        skin = float(f.skin_tone[sl][core].mean())
        pigment = float((f.fabric_gap[sl][core] < 6).mean())
        near = float((f.arm[sl][core] < 1.4).mean())
        sleeve = f.context(pt, ("sleeve", "frill", "bodice", "drape"))
        separate = f.context(pt, ("jewel", "flower", "belt", "strap", "bow"))
        if source in f.original.attached and separate > 0.8 and sleeve < 0.5:
            continue
        cloth = float((parser == vp.CLOTH).mean())
        anime = float(f.vote("cloth")[sl][core].mean())
        # A hand can be raised near the head. Count the two edges of an
        # actual fitted panel before using the coarse head ellipse as a veto.
        # A detached bracelet may agree with both parsers and the cloth
        # palette but has no material bridge to the garment itself.
        sewn = (
            fabric >= max(8 * f.pen, 0.25 * ring.sum())
            and arm >= max(4 * f.pen, 0.02 * ring.sum())
            and near > 0.75
            and pigment > 0.63
            and cloth > 0.72
            and anime > 0.8
            and skin < 0.2
            and separate < 0.5
        )
        exposed = (
            source not in f.original.attached
            and arm > 0.45 * ring.sum()
            and fabric >= 4 * f.pen
            and skin > 0.8
            and f.vote("skin")[sl][core].mean() > 0.8
            and near >= 0.45
            and (parser == vp.ARM).mean() >= 0.45
            and shape["radial"] < 0.14
            and shape["fold"] > 0.25
        )
        if not (sewn or exposed) and (
            f.cranium[pt[1], pt[0]]
            or shape["radial"] > 0.27
            or (shape["enclosed"] > 0.82 and shape["fold"] < 0.25)
        ):
            continue
        inkless = int(np.sum(ring & f.solid[sl] & (family == vp.ARM)))
        proof = {
            **shape,
            "arm": arm,
            "cloth": fabric,
            "anatomy": near,
            "garment": sleeve,
            "skin": skin,
            "palette": pigment,
            "panel_continuity": float(sewn),
            "skin_continuity": float(exposed),
        }
        if (
            fabric >= max(6, 3 * f.pen)
            and arm >= max(5, 3 * f.pen)
            and skin < 0.4
            and cloth >= 0.64
            and anime >= 0.58
        ):
            if max(near, sleeve, shape["fold"]) < 0.48 or (
                pigment < 0.3 and sleeve < 0.6 and shape["fold"] < 0.4
            ):
                continue
            score = (
                0.45
                + 0.13 * cloth
                + 0.12 * anime
                + 0.10 * max(near, sleeve)
                + 0.12 * max(pigment, shape["fold"])
            )
            yield from _offer(
                f, sl, own, vp.CLOTH, "sleeve_panel", score, {**proof, "parser": cloth, "anime": anime}
            )
        elif exposed or (
            fabric >= 6
            and inkless >= 3
            and skin > 0.67
            and near > 0.5
            and np.mean(parser == vp.ARM) > 0.55
            and shape["enclosed"] < 0.6
        ):
            human = float(np.mean(parser == vp.ARM))
            support = float(f.vote("skin")[sl][core].mean())
            # A hand can hang below the hip. Require observed continuation
            # into bare arm pixels instead of excluding everything below it.
            if support < 0.4 or (f.below[pt[1], pt[0]] and near < 0.8 and not (exposed and inkless >= 3)):
                continue
            score = 0.43 + 0.14 * human + 0.14 * skin + 0.10 * support + 0.11 * near
            yield from _offer(
                f, sl, own, vp.ARM, "arm_at_opening", score, {**proof, "parser": human, "anime": support}
            )


def fringe(f):
    """Follow the same *connected paint* into a mislabelled forehead or headpiece.

    A foreground tuft can be embedded in a much larger face-shaped surface
    even when both coarse parsers agree on 'face'. Require a live path into
    a hair interior, with no eye, brow, outline, pale glint or third object.
    """
    eyes = f.original.landmarks.get("face", {}).get("eyes", ())
    if len([e for e in eyes if e.get("box")]) != 2:
        return
    zone = _face_zone(f)
    host = f.interior & (f.family == vp.HAIR)
    clean = f.interior & zone & ((f.structure & (bf.APPENDAGE | bf.ENCLOSED)) == 0)
    guess = clean & np.isin(f.family, [vp.FACE, vp.TRIM]) & (f.hair_gap < 6)
    # Silver/white bangs may overlap the face in Lab. Only extend such
    # pixels when a multi-view hair vote and a terminating line agree.
    hair_votes = f.vote("hair")
    pale = (hair_votes >= 0.74) & (f.hair_gap < 3.5) & (f.vote("skin") <= 0.25)
    guess &= (f.near_hair <= 0.24 * f.face_width) & ((f.hair_gap + 4 < f.skin_gap) | pale)
    if not guess.any():
        return
    step = max(2, round(f.pen * 1.5))
    minimum = max(7, round(2 * f.pen**2))
    for win, region, _ in vp.islands(guess, minimum, margin=step + 2):
        ids = f.ids[win]
        for code in np.unique(ids[region]):
            m = region & (ids == code)
            source = int(code)
            if m.sum() < minimum or m.sum() > 0.34 * f.owner_size[source]:
                continue
            labels = f.cells[win]
            adjacent = host[win] & (
                cv2.dilate(m.astype("u1"), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
            )
            eligible = np.unique(labels[adjacent & (labels > 0)])
            # An identical swatch on the far side of a contour is not
            # continuity. Require the original cell to cross this very edge.
            if not len(eligible):
                continue
            for cell in eligible:
                src = m & (labels == cell)
                link = adjacent & (labels == cell)
                if src.sum() < minimum or link.sum() < max(3, round(f.pen)):
                    continue
                chunks, _ = ndimage.label(src)
                close = cv2.dilate(link.astype("u1"), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))) > 0
                on = np.unique(chunks[close & src])
                src &= np.isin(chunks, on)
                if src.sum() < minimum:
                    continue
                pigments = f.lab[win]
                gap = float(
                    np.linalg.norm(np.median(pigments[src], axis=0) - np.median(pigments[link], axis=0))
                )
                if gap > 7:
                    continue
                y, x = np.nonzero(src)
                elong = np.hypot(np.ptp(x), np.ptp(y))
                if elong < max(3 * f.pen, 0.035 * f.face_width):
                    continue
                continuity = min(1.0, float(link.sum()) / np.sqrt(src.sum()))
                if continuity < 0.4:
                    continue
                location = f.context((x.mean() + win[1].start, y.mean() + win[0].start), ("hair", "braid"))
                distance = float(np.median(f.skin_gap[win][src] - f.hair_gap[win][src]))
                skin_contrast = max(0, min(1, distance / 16))
                support = float(np.mean((f.other[win][src] == vp.HAIR) | (hair_votes[win][src] >= 0.5)))
                contour = 0.0
                if distance < 4 or f.skin_tone[win][src].mean() > 0.15:
                    rim = (cv2.dilate(src.astype("u1"), vp.disk(1)) > 0) & ~src & ~host[win]
                    contour = float(np.count_nonzero(rim & f.ink[win]) / max(1, int(rim.sum())))
                    if contour < 0.22 or pale[win][src].mean() < 0.72 or gap > 4 or continuity < 0.55:
                        continue
                if support < 0.25 and (distance < 11 or gap > 4 or continuity < 0.65):
                    continue
                score = (
                    0.58
                    + 0.1 * continuity
                    + 0.115 * max(skin_contrast, contour)
                    + 0.08 * support
                    + 0.07 * location
                )
                yield from _offer(
                    f,
                    win,
                    src,
                    vp.HAIR,
                    "foreground_hair",
                    score,
                    {
                        "cell_contact": link.sum(),
                        "continuity": continuity,
                        "skin_separation": distance,
                        "hair_delta": gap,
                        "context": location,
                        "return_edge": contour,
                        "independent_parsers": support,
                    },
                )
