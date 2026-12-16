"""Independent observations and permissions for local pigment repairs.

A proposed region can include weak tails. Its edit core is frozen before a
reviewer sees the image. Only classification or abstention can change later.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import (
    boundary_evidence,
    colour_defects,
    colour_patch,
    colourspace,
    pigment_evidence,
    pigment_light,
    pigment_margin,
    pigment_model,
    shade_planes,
    spill_faces,
    spill_unmix,
    stroke_support,
)
from .pigment_scan import Frame, bounds, distance, grow, norm, surface

HARD_KEEP = frozenset(("ink_rim", "repeated_texture", "aligned_highlight_group"))
MIXED = frozenset(("spot", "shadow"))


@dataclass
class Region:
    box: tuple
    frame: Frame
    mask: np.ndarray
    core: np.ndarray
    linear: np.ndarray
    donor: tuple | None
    receiver: tuple | None

    @classmethod
    def read(cls, scene, rgba, row):
        x, y, r, b = row["box"]
        window = bounds(scene.valid.shape, row["box"], max(24, int(np.ceil(max(r - x, b - y) * 0.65))))
        sub = scene.window(window)
        sl = np.s_[window[1] : window[3], window[0] : window[2]]
        points = [
            colour_patch._translate(row.get(k), window[:2], sub.valid.shape)
            for k in ("donor_xy", "receiver_xy")
        ]
        mask = colour_defects._place(row, window)
        core = colour_defects._place({**row, "mask": row["core"]}, window)
        return cls(window, sub, mask, core, colourspace.decode(rgba[sl][..., :3]), *points)

    def signals(self):
        f = self.frame
        return f.lab, self.mask, f.valid, f.ink, f.pen


def _without(row, *keys):
    return {k: v for k, v in row.items() if k not in keys}


def _crop(mask, window, tight):
    x, y, r, b = tight
    l, t = window[:2]
    return mask[y - t : b - t, x - l : r - l].copy()


def _residual(region):
    """Estimate the local paint vector on a robust exterior surface."""
    f, m = region.frame, region.mask
    fit = surface(f, m)
    if fit is None:
        return None
    field, _, _, noise = fit
    offset = f.lab - field
    interior = distance(m)
    body = m & (interior >= min(2.0, interior.max()))
    shift = np.median(offset[body], axis=0)
    length = float(norm(shift))
    if length < 1:
        return None
    projection = np.sum(offset * shift, axis=-1) / (length**2)
    error = norm(offset - shift * projection[..., None])
    return shift, projection, error, float(noise), offset[..., 0]


def _dark_fragment(frame, mask, shift, alpha, error):
    """Separate a short, wide colour trough from a continuing contour.

    Only a complete component, including any part outside the first
    estimate, can testify to its direction. The outer part remains read-only.
    """
    fragment = np.zeros_like(mask)
    if shift[0] >= -10 or norm(shift[1:]) < 12:
        return fragment
    consistent = (alpha > 0.6) & (alpha < 1.35) & (error < 0.1 * norm(shift)) & (frame.lab[..., 0] >= 14)
    if (consistent & mask & ~frame.ink).sum() < 0.50 * mask.sum():
        return fragment
    _, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(frame.ink))
    for key in np.unique(cc[mask & frame.ink]):
        x, y, w, h, size = stats[key]
        part = cc == key
        if (
            min(x, y, mask.shape[1] - x - w, mask.shape[0] - y - h) > 0
            and size >= 1.6 * frame.pen * max(w, h)
            and (part & mask).sum() >= 0.8 * size
            and consistent[part].all()
        ):
            fragment |= part
    return fragment


def _refine(region, edge, kind):
    """Recover thin, internally supported paint without granting rights to the halo."""
    f, m = region.frame, region.mask
    core = region.core.copy()
    offset = _residual(region)
    added = np.zeros_like(m)
    details = {"added_core": 0, "added_observation": 0, "shape": "unchanged"}
    if offset is None or m.sum() < 8:
        return m, core, details
    shift, alpha, error, noise, light_residual = offset
    length = float(norm(shift))
    details.update(
        light_shift=float(shift[0]),
        chroma_shift=float(norm(shift[1:])),
        noise=noise,
        coherent=float(np.mean((error[m] < max(2.8, 2 * noise)) & (alpha[m] > 0.15) & (alpha[m] < 1.45))),
    )
    usable = f.valid & ~f.ink
    stable = usable & (error < min(5.0, 2.2 * noise + 0.9 + 0.05 * length)) & (alpha > 0.18) & (alpha < 1.27)
    # A second estimate uses the enlarged observed area. The initial
    # observation never confers permission to edit its external extension.
    if core.sum() < 0.89 * m.sum() and length > max(5.0, 4 * noise):
        features = pigment_margin._refine_features(f, m)
        if features is not None:
            values, zone = features
            confidence = np.zeros_like(alpha)
            confidence[zone] = pigment_model.inside(values)
            interior = distance(m)
            # Only add pixels well supported *inside* the existing region.
            # At a seam require the same direction and a clear donor margin.
            own = stable & m & grow(core) & (confidence > 0.986) & (interior > 1.2)
            if kind == "bleed":
                # A narrow brushstroke has very little 2-pixel interior.
                # Verify a partially covered sample on both its predicted
                # colour ray and its measured host, before touching the rim.
                own |= (
                    stable
                    & m
                    & grow(core, 2)
                    & (confidence > 0.95)
                    & (alpha >= 0.23)
                    & (error < max(2.8, noise * 2.5))
                )
                own &= ~grow(edge["donor"], 2)
            # A rough host or very dark pigment can suppress the learned
            # margin. Only trust a strong, connected interior return.
            if kind in ("shadow", "bleed"):
                own |= (
                    m
                    & grow(core)
                    & stable
                    & (alpha > 0.46)
                    & (alpha < 1.19)
                    & (error < max(2.3, 1.65 * noise))
                    & (confidence >= 0.84)
                    & ~grow(edge["donor"], 2)
                )
                if noise > 1 and length > 5.0 * noise:
                    # With visible grain, the fitted mean is a noisy
                    # estimate. A high local posterior must still agree
                    # on the sign, scale and direction of the stain.
                    own |= (
                        m
                        & usable
                        & grow(core, 2)
                        & (confidence > 0.92)
                        & (alpha > 0.21)
                        & (alpha < 1.2)
                        & (error < min(4.5, 3.1 * noise))
                        & ~grow(edge["donor"], 2)
                    )
            if kind == "bleed":
                # A strong colour spill may graze a crease without changing
                # L*. Allow its chromatic taper to continue along the same
                # surface. Never turn a low-confidence dark rim into paint.
                chromatic = norm(shift[1:])
                if chromatic > max(8, 4 * abs(shift[0])):
                    light_error = np.abs(light_residual)
                    taper = (
                        m
                        & usable
                        & (alpha > 0.10)
                        & (alpha < 1.20)
                        & (confidence > 0.95)
                        & (light_error <= max(1.5, 1.6 * noise))
                        & ~edge["donor"]
                        & (error < np.minimum(5.5, 0.25 * chromatic + noise))
                    )
                    # Traverse a small number of neighbouring pixels, never
                    # hop across an unobserved gap.
                    frontier = core | own
                    for _ in range(max(2, round(f.pen * 3))):
                        frontier |= grow(frontier) & taper
                    own |= frontier & ~core
                weak_rim = (interior <= 1) & (f.lab[..., 0] < 28) & (confidence < 0.98)
                own &= ~weak_rim
            core |= own
            if kind == "bleed" and edge["reason"] not in (
                "parallel_shadow",
                "outlined_band",
                "foreign_colour",
            ):
                # The taper can restart after a weak, almost colourless
                # pixel. Measure the decreasing fringe for inspection only.
                likely = (
                    usable
                    & ~m
                    & ~edge["donor"]
                    & (confidence > 0.30)
                    & (alpha > 0.075)
                    & (alpha < 0.94)
                    & (error < min(4, max(2.4, 2.5 * noise)))
                )
                extension = m.copy()
                for _ in range(3):
                    extension |= grow(extension) & likely
                added = extension & ~m
    if kind == "bleed":
        fragment = _dark_fragment(f, m, shift, alpha, error) & ~edge["donor"]
        core |= fragment & m
        added |= fragment & ~m
    if kind == "bleed" and length > 5 and edge["state"] == "spill" and edge["donor"].any():
        path = stroke_support.follow(*region.signals())
        tips = path["extra"] & stable & ~grow(edge["donor"], max(2, round(1.4 * f.pen))) & (alpha < 0.93)
        for p in (region.donor, region.receiver):
            if p is not None:
                tips[p[1], p[0]] = False
        supported = tips & grow(m, max(2, round(f.pen * 2.5)))
        if path["score"] >= 0.64 and 0 < supported.sum() <= 0.18 * m.sum():
            added |= supported
        details.update(shape=path["reason"], tail_score=path["score"], axis=path["axis"])
    if added.any():
        for p in (region.donor, region.receiver):
            if p is not None:
                added[p[1], p[0]] = False
        if added.sum() > 0.18 * m.sum():
            added = np.zeros_like(m)
    details.update(added_core=int((core & ~region.core).sum()), added_observation=int(added.sum()))
    return m | added, core, details


def _pigment_axis(region):
    """Check perceptual displacement separately from a linear-light mixture.

    A match here cannot authorize linear unmixing. It can still support
    a same-side repair when the actual mixture is nonlinear.
    """
    if region.donor is None or region.receiver is None:
        return 0.0
    lab = region.frame.lab
    src, dst = [lab[y, x] for x, y in (region.donor, region.receiver)]
    vector = src - dst
    magnitude = float(norm(vector))
    if magnitude < 10 or norm(vector[1:]) < 5:
        return 0.0
    # The feathered ends contain mostly host colour. Read the interior
    # to judge direction and keep the full extent for surface validation.
    inside = distance(region.mask)
    middle = region.mask & (inside > 1.0)
    offset = lab[middle if middle.sum() >= max(6, 0.25 * region.mask.sum()) else region.mask] - dst
    opacity = np.sum(offset * vector, axis=1) / magnitude**2
    deviation = norm(offset - opacity[:, None] * vector)
    ok = (opacity > 0.08) & (opacity < 0.96) & (deviation < max(3.5, magnitude * 0.10))
    return float(np.mean(ok))


def inspect(scene, rgba, item):
    """Measure material, predicted illumination and pigment independently."""
    region = Region.read(scene, rgba, item)
    f = region.frame
    mask = region.mask
    signals = region.signals()
    planes = shade_planes.analyse(*signals)
    pigment = pigment_light.assess(*signals, planes)
    edge = boundary_evidence.assess(*signals, region.donor, region.receiver)
    shape, inner, trace = _refine(region, edge, item["kind"])
    ownership = item["evidence"].get("ownership", {})
    if item["source"] == "reciprocal_seam":
        shape, inner = region.mask, region.core
        trace.update(added_core=0, added_observation=0)
    elif ownership.get("strong") and item["kind"] == "bleed" and item["source"] != "ink_crossing":
        shape, inner = spill_faces.extend(f, shape, inner, region.donor, region.receiver)
        trace["added_core"] = int((inner & ~region.core).sum())
        trace["added_observation"] = int((shape & ~mask).sum())
    # An inferred bank is evidence, not an alternative source of truth.
    mix = {}
    if item["kind"] == "bleed":
        rgb = spill_unmix.solve(region.linear, mask, f.valid, f.ink, f.pen, region.donor, region.receiver)
        supported = rgb["fit"] & mask
        mix = {
            "score": rgb["score"],
            "reason": rgb["reason"],
            "supported": rgb["supported"],
            "fraction": float(supported.sum() / mask.sum()),
            "axis_fraction": _pigment_axis(region),
            "median_alpha": float(np.median(rgb["alpha"][supported])) if supported.any() else None,
        }
    dark = planes["darkness"]
    box, trim = pigment_evidence.tight(shape, region.box)
    detail = {
        "lighting": _without(planes, "darkness"),
        "shading_fraction": float(dark[mask].mean()) if planes["supported"] else None,
        "pigment": pigment,
        "crossing": _without(edge, "donor", "receiver"),
        "mixing": mix,
        "geometry": trace,
    }
    _, labels = cv2.connectedComponents(np.uint8(f.valid & ~f.ink), connectivity=4)
    counts = np.bincount(labels[mask].ravel())
    same = (labels == int(1 + np.argmax(counts[1:]))) if len(counts) > 1 else np.zeros_like(mask)
    maps = {
        "surface": same,
        "darkness": dark,
        "ink": f.ink,
        "donor": edge["donor"],
        "receiver": edge["receiver"],
    }
    if mix:
        maps["opacity"] = rgb["alpha"]
    row = {
        **item,
        "box": list(box),
        "mask": trim,
        "core": _crop(inner, region.box, box),
        "context25": list(region.box),
        "layers": detail,
        "maps": maps,
    }
    row["ask"] = needs_review(row)
    return row


def needs_review(row):
    e = row["layers"]
    if row["review_only"] or row["confidence"] is None or row["confidence"] < 0.995:
        return True
    if row["kind"] == "bleed":
        return (
            e["crossing"]["state"] != "spill"
            or not e["mixing"]["supported"]
            or bool(e["geometry"]["added_observation"])
        )
    return (
        e["pigment"]["kind"] != row["kind"]
        or e["pigment"]["anomaly"] < 0.62
        or row["probabilities"].get(row["kind"], 0) < 0.99
    )


def _dark_strokes(frame):
    """Reconsider only isolated, coloured troughs with two actual exterior banks."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(frame.ink.astype("u1"))
    for i in range(1, len(stats)):
        x, y, w, h, n = map(int, stats[i])
        if not (12 <= n <= 480 and min(w, h) >= 2 and max(w, h) >= 4 * frame.pen and n >= 1.45 * max(w, h)):
            continue
        box = bounds(frame.valid.shape, (x, y, x + w, y + h), 20)
        l, t, r, b = box
        if min(x - l, y - t, r - x - w, b - y - h) < 4:
            continue
        window = frame.window(box)
        seed = labels[t:b, l:r] == i
        if np.median(window.lab[seed, 0]) < 22:
            continue
        sub = Frame(window.lab, window.valid, window.ink & ~seed, window.edge, frame.pen)
        detail = pigment_evidence.describe(sub, seed)
        if detail is None:
            continue
        feat, donor, receiver = detail
        if donor is None or receiver is None or feat[pigment_evidence.COLOUR_FIT] < 0.94:
            continue
        if feat[pigment_evidence.CHROMA_SHIFT] < 3 or feat[pigment_evidence.LIGHT_SHIFT] > -4:
            continue
        tight, cut = pigment_evidence.tight(seed, box)
        yield {
            "box": tight,
            "mask": cut,
            "source": "isolated_ridge",
            "values": feat,
            "donor_xy": colour_defects._xy(donor, l, t),
            "receiver_xy": colour_defects._xy(receiver, l, t),
        }


def _second_look(p):
    """Low-contrast / textured hosts often yield low presence but a very clear cause."""
    f, scores = p["values"], p["probabilities"]
    light = f[pigment_evidence.LIGHT_SHIFT]
    chroma = f[pigment_evidence.CHROMA_SHIFT]
    if scores["shadow"] > 0.97 and p["confidence"] >= 0.85:
        return abs(light) < 0.5 * chroma and chroma > 5
    return (
        scores["bleed"] >= 0.98
        and p["donor_xy"] is not None
        and f[pigment_evidence.DONOR_SUPPORT] >= 24
        and f[pigment_evidence.COLOUR_FIT] >= 0.72
        and f[pigment_evidence.HOST_SECTORS] < 8
        and (
            p["confidence"] >= 0.78
            or (p["confidence"] >= 0.55 and f[pigment_evidence.LEVEL] < 28 and chroma >= 10 and light < -10)
        )
    )


def _reserve(frame, hypotheses, accepted):
    """Explore an alternate narrow stroke only with cross-bank and direction evidence."""
    ridges = list(_dark_strokes(frame))
    pigment_model.rank(ridges)
    candidates = [
        x
        for x in [*ridges, *hypotheses]
        if (
            x["confidence"] >= 0.80
            and x["probabilities"]["bleed"] > 0.98
            and x["values"][pigment_evidence.COLOUR_FIT] > 0.94
            and x["donor_xy"] is not None
        )
        or _second_look(x)
        or _dark_return(x)
    ]
    seen = list(accepted)
    for p in sorted(candidates, key=lambda x: -x["confidence"]):
        if any(pigment_model.overlap(p, r) > 0.2 for r in seen):
            continue
        row = colour_defects._resolve(frame, p)
        if row["kind"] not in ("shadow", "bleed") or (row["kind"] == "bleed" and row["donor_xy"] is None):
            continue
        if colour_defects._is_fold(frame, p, row) or colour_defects._glint(p["values"]):
            continue
        extra = p["confidence"] < 0.78 and not _second_look(p)
        if row["evidence"]["direction"]["reason"] in ("ambiguous_direction", "reversed_direction"):
            continue
        if row["evidence"]["core_ratio"] < 0.62 or row["evidence"]["intent"]["reason"] in HARD_KEEP:
            continue
        row.update(review_only=True, secondary=True)
        if extra:
            row["weak_return"] = True
        seen.append(row)
        yield spill_faces.orient(frame, row)


def find(rgba, *, include_reserve=True):
    """Freeze observations before seeing any visual answers or clean references."""
    f = Frame.read(rgba)
    vectors = list(pigment_evidence.features(f))
    primary = colour_defects.select(f, vectors, rgba=rgba)
    out = [inspect(f, rgba, row) for row in primary]
    if include_reserve:
        for row in _reserve(f, vectors, primary):
            q = inspect(f, rgba, row)
            evidence = q["layers"]
            if row.get("weak_return"):
                if _supported_return(q):
                    out.append(q)
                continue
            if row["kind"] == "shadow":
                if evidence["geometry"].get("coherent", 0) >= 0.8 and (
                    evidence["lighting"]["supported"]
                    or row["evidence"]["shade"]["shadow"]
                    or (row["probabilities"]["shadow"] > 0.98 and row["confidence"] > 0.85)
                ):
                    out.append(q)
            elif (
                evidence["geometry"].get("coherent", 0) >= 0.65
                and evidence["geometry"].get("chroma_shift", 0) >= 4
                and evidence["crossing"]["reason"]
                in ("detached_from_donor", "mixed_profiles", "too_few_profiles", "detached")
                and max(evidence["mixing"]["fraction"], evidence["mixing"]["axis_fraction"]) >= 0.64
            ) or (
                evidence["mixing"]["supported"]
                and evidence["mixing"]["fraction"] > 0.62
                and evidence["crossing"]["state"] != "separate"
                and (evidence["crossing"]["state"] == "spill" or q["source"] == "isolated_ridge")
            ):
                out.append(q)
    return sorted(out, key=lambda r: (r["box"][1], r["box"][0], r["kind"]))


def _dark_return(item):
    """A dark pigment mixed into a coloured surface can be split into short ink ridges."""
    f = item["values"]
    return (
        item["confidence"] >= 0.15
        and item["probabilities"]["bleed"] > 0.99
        and item["donor_xy"] is not None
        and f[pigment_evidence.COLOUR_FIT] > 0.83
        and f[pigment_evidence.CHROMA_SHIFT] > 6
        and f[pigment_evidence.LIGHT_SHIFT] < -5
    )


def _supported_return(row):
    ev = row["evidence"]
    detail = row["layers"]
    return bool(
        row["kind"] == "bleed"
        and ev.get("ownership", {}).get("strong")
        and ev["intent"]["reason"] == "isolated_spot"
        and ev["pixel_support"] >= 0.95
        and detail["geometry"].get("coherent", 0) > 0.9
        and detail["mixing"].get("supported")
        and detail["mixing"].get("axis_fraction", 0) > 0.9
        and row["core"].sum() > 0.85 * row["mask"].sum()
        and detail["crossing"]["reason"] in ("consistent_profiles", "mixed_profiles")
    )


def _mixture_support(row):
    layers = row["layers"]
    mixed = layers["mixing"]
    return (
        (
            (mixed.get("supported", False) and mixed.get("fraction", 0) >= 0.54)
            or (mixed.get("reason") == "off_color" and mixed.get("axis_fraction", 0) >= 0.65)
        )
        and layers["geometry"].get("coherent", 0) >= 0.68
        and row["probabilities"].get("bleed", 0) >= 0.95
    )


def _two_bank_agreement(row):
    """Demand independent agreement before resolving a shadow/bleed conflict."""
    evidence = row["layers"]
    mixing = evidence["mixing"]
    return bool(
        row["kind"] == "bleed"
        and not row.get("secondary")
        and (row["confidence"] or 0) >= 0.97
        and row["evidence"].get("intent", {}).get("reason") == "isolated_spot"
        and mixing.get("supported", False)
        and mixing["fraction"] >= 0.88
        and mixing["axis_fraction"] >= 0.95
        and 0.12 <= mixing["median_alpha"] <= 0.84
        and evidence["geometry"].get("coherent", 0) >= 0.85
        and row["core"].sum() >= 0.86 * row["mask"].sum()
    )


def _supported_spill(row):
    """A high precision, independent contact check for a slightly detached brush stroke."""
    evidence = row["evidence"]
    owner = evidence.get("ownership", {})
    mix = row["layers"]["mixing"]
    return bool(
        row["kind"] == "bleed"
        and owner.get("strong")
        and (row["confidence"] or 0) >= 0.97
        and not row.get("secondary")
        and row["probabilities"].get("bleed", 0) >= 0.98
        and evidence.get("intent", {}).get("reason") == "isolated_spot"
        and row["layers"]["geometry"].get("coherent", 0) >= 0.75
        and mix.get("axis_fraction", 0) >= 0.90
        and mix.get("fraction", 0) >= 0.54
        and mix.get("supported")
        and row["core"].sum() >= 0.80 * row["mask"].sum()
    )


def _hard_restriction(row, vote=None):
    ev = row["evidence"]
    light = row["layers"]["pigment"]
    boundary = row["layers"]["crossing"]
    if ev.get("intent", {}).get("reason") in HARD_KEEP:
        return "protected_stroke"
    if light["reason"] in ("highlight", "contact_shadow", "separate_material") and row["kind"] != "bleed":
        return "protected_lighting"
    layers = row["layers"]
    # An isolated tint can exist entirely inside a real shadow. When the
    # geometry disagrees with the class, require independent evidence for
    # the illumination layer before issuing any write recommendation.
    if (
        row["kind"] == "shadow"
        and not layers["lighting"]["supported"]
        and row["probabilities"].get("shadow", 0) < 0.98
        and light["anomaly"] < 0.62
        and (not vote or vote["issue"] != "shadow")
    ):
        return "unconfirmed_shadow_layer"
    if (
        row["kind"] == "spot"
        and row["review_only"]
        and ev.get("shade", {}).get("shadow")
        and layers["lighting"]["supported"]
        and (layers["shading_fraction"] or 0) > 0.85
        and row["probabilities"].get("spot", 0) < 0.88
    ):
        return "ambiguous_dark_bank"
    if row["kind"] == "bleed":
        if row["source"] == "reciprocal_seam":
            return None if row["core"].any() else "empty_core"
        if ev.get("ownership", {}).get("margin", 0) < -0.22:
            return "disputed_direction"
        if row["donor_xy"] is None or row["receiver_xy"] is None:
            return "missing_faces"
        # An isolated tint can follow the mixing axis by accident. Without
        # a connected source, require a reliable inversion or clear evidence
        # of the donor on the other side of the ink. A weak extended rim
        # without that separation stays read-only.
        owner = ev.get("ownership", {})
        if owner and not ev.get("direction", {}).get("bleed"):
            across = owner.get("across", 0)
            if layers["mixing"].get("score", 0) < 0.25 and across < 0.30:
                return "inconclusive_mixture"
            if across <= 0 and layers["geometry"].get("added_core", 0) and ev.get("core_ratio", 0) < 0.85:
                return "unconfirmed_fringe"
        if (
            boundary["reason"] == "mixed_profiles"
            and ev.get("shade", {}).get("shadow")
            and layers["mixing"].get("score", 0) < 0.25
            and not (_supported_spill(row) and ev["ownership"]["across"] > 0.05)
        ):
            return "ambiguous_source_at_shadow"
        if boundary["reason"] in (
            "bad_witness",
            "missing_witness",
            "reversed_direction",
            "antialias_fringe",
            "closed_outline",
            "no_contrast",
            "foreign_colour",
            "outlined_band",
            "parallel_shadow",
        ):
            return "unresolved_boundary"
        if boundary["state"] == "separate" and row["source"] != "ink_crossing":
            # A painted outline can leave a short gap between the stain and
            # its source. Never waive an outline, reversed or parallel shadow
            # veto on the strength of a plausible colour alone.
            corroborated = vote and vote["issue"] == "bleed" and vote["confidence"] != "low"
            if boundary["reason"] not in ("detached_from_donor", "detached") or not (
                _mixture_support(row)
                and (
                    corroborated
                    or _supported_spill(row)
                    or ev.get("direction", {}).get("bleed")
                    or (vote and _two_bank_agreement(row))
                )
            ):
                return "unresolved_boundary"
    if not row["core"].any():
        return "empty_core"
    return None


def _compatible_cause(row, vote):
    """The visual answer describes appearance. The repair class selects a sampling layer."""
    kind = row["kind"]
    layers = row["layers"]
    geometry = layers["geometry"]
    if vote["issue"] not in MIXED:
        return False
    if kind == "bleed":
        # A stain shaped like a shadow can still have a well observed donor.
        return bool(
            (row["evidence"].get("direction", {}).get("bleed") or _two_bank_agreement(row))
            and _mixture_support(row)
            and (row["confidence"] or 0) >= 0.97
        )
    if kind not in MIXED or geometry.get("chroma_shift", 0) < 3:
        return False
    evidence = row["evidence"].get("shade", {})
    location = vote["light"] in ("shade", "transition")
    follows_shade = evidence.get("shadow", False) or (
        layers["lighting"]["supported"] and (layers["shading_fraction"] or 0) > 0.55
    )
    strength = row["probabilities"][kind]
    if kind == "shadow":
        # Keep a chromatic spot on a dark bank on that bank. Merely
        # seeing a spot is not evidence for changing to a bright sample.
        # When the local lighting is disputed but the measured shift
        # is almost entirely chromatic, both observations still support
        # a stain. Use the more conservative luminance-preserving route.
        isolated_tint = (
            not row["review_only"]
            and vote["confidence"] == "high"
            and row["evidence"].get("intent", {}).get("reason") == "isolated_spot"
            and layers["pigment"]["anomaly"] >= 0.75
            and strength >= 0.95
            and geometry.get("coherent", 0) >= 0.8
            and abs(geometry.get("light_shift", 100)) < 0.18 * geometry["chroma_shift"]
        )
        if isolated_tint:
            return True
        return (strength >= 0.88 and (follows_shade or location)) or (
            strength > 0.60 and follows_shade and location and vote["confidence"] == "high"
        )
    return (
        strength >= 0.95
        and not follows_shade
        and layers["pigment"]["kind"] == "spot"
        and layers["pigment"]["alignment"] < pigment_light.LOOSE
    )


def decide(row, vote=None):
    """Return a classification, disposition and code. Never accept coordinates in a vote."""
    kind = row["kind"]
    evidence = row["layers"]
    mark = evidence["pigment"]
    flags = evidence["geometry"]
    blocked = _hard_restriction(row, vote)
    probable = row["confidence"] or 0.0
    compatible = False
    if vote:
        if vote["issue"] == "intent" and vote["confidence"] == "high":
            return kind, "protect", "visual_intent"
        if vote["confidence"] == "low" or vote["issue"] in ("uncertain", "intent"):
            return kind, "review", "insufficient_visual_support"
        if vote["surface"] in ("unknown", "background") or vote["light"] in ("unknown", "reflection"):
            return kind, "review", "unclear_surface"
        if vote["issue"] != kind:
            if row["review_only"] and mark["kind"] == "intent":
                return kind, "review", "possible_intent_conflict"
            compatible = _compatible_cause(row, vote)
            if not compatible:
                return kind, "review", "visual_conflict"
    if blocked:
        return kind, "review", blocked
    if row.get("weak_return") and _supported_return(row):
        if vote and vote["issue"] == "bleed" and vote["confidence"] == "high":
            return kind, "ready", "confirmed_contact"
        return kind, "review", "incomplete_pigment_evidence"
    if row["source"] == "reciprocal_seam":
        measured = row["evidence"]
        if measured["fraction"] >= 0.9 and measured["sections"] >= 12:
            return kind, "ready", "reciprocal_surface_contact"
        if vote and vote["issue"] == "bleed" and vote["confidence"] == "high":
            return kind, "ready", "confirmed_exchange"
        return kind, "review", "short_seam"
    if _supported_spill(row):
        return kind, "ready", "consistent_surface_contact"
    if vote and _two_bank_agreement(row) and (compatible or vote["issue"] == "bleed"):
        return kind, "ready", "observed_mixture_on_host"
    if (
        row.get("secondary")
        and vote
        and vote["issue"] == kind == "bleed"
        and vote["confidence"] == "medium"
        and probable >= 0.55
        and flags.get("coherent", 0) > 0.94
        and flags.get("chroma_shift", 0) > 12
        and evidence["mixing"].get("axis_fraction", 0) > 0.93
        and evidence["mixing"].get("fraction", 0) > 0.70
        and _mixture_support(row)
        and row["core"].sum() >= 0.9 * row["mask"].sum()
    ):
        return kind, "ready", "confirmed_dark_mixture"
    if row.get("secondary") and (not vote or vote["confidence"] != "high"):
        return kind, "review", "alternate_stroke"
    if not row["review_only"]:
        if compatible:
            return kind, "ready", "visual_anomaly_with_physical_layer"
        return kind, "ready", "visual_agreement" if vote else "consistent_geometry"
    if not vote or vote["confidence"] != "high":
        return kind, "review", "needs_visual_evidence"
    if row["source"] in ("ink_crossing", "diffuse_cast"):
        return kind, "ready", "visual_structure"
    if row.get("secondary") and kind == "bleed":
        if vote["issue"] != "bleed" or not _mixture_support(row):
            return kind, "review", "uncorroborated_secondary"
        if (
            probable >= 0.78
            or (
                probable >= 0.55
                and flags.get("coherent", 0) >= 0.9
                and evidence["mixing"].get("axis_fraction", 0) >= 0.75
            )
        ) and (row["core"].sum() >= 0.76 * row["mask"].sum()):
            return kind, "ready", "secondary_from_two_banks"
        return kind, "review", "insufficient_core"
    if probable < 0.87 or row["core"].sum() < 0.8 * row["mask"].sum():
        return kind, "review", "insufficient_core"
    if kind == "bleed":
        boundary = evidence["crossing"]
        if not (boundary["state"] == "spill" or _mixture_support(row)):
            return kind, "review", "unconfirmed_donor"
        if boundary["state"] == "separate" and not _mixture_support(row):
            return kind, "review", "separate_surface"
    elif (mark["kind"] == "intent" and flags.get("coherent", 0) < 0.85) or flags.get("chroma_shift", 0) < 3.0:
        return kind, "review", "insufficient_chroma"
    elif kind == "shadow" and not (
        evidence["lighting"]["supported"]
        or row["evidence"].get("shade", {}).get("shadow")
        or (vote["light"] in ("shade", "transition") and row["probabilities"]["shadow"] >= 0.98)
    ):
        return kind, "review", "no_shadow_support"
    return kind, "ready", "visual_anomaly_with_physical_layer" if compatible else "corroborated_visual_review"
