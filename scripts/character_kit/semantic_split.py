"""Convert visible model decisions into bounded, reversible native label splits.

A vision answer never supplies an image, freehand mask, path or a source ID.
Each label change still has to be connected to one of the marked pixels and
independently corroborated by pigment across an existing edge or a parsed limb.
"""

from __future__ import annotations

from copy import copy

import cv2
import numpy as np

from . import layer_anatomy, paint_native, pigment_witness, seed_partition
from . import material_regions as ev
from . import reading_paint as paint
from . import visible_parts as vp


def protected(view, previous):
    """The optical guard is independent of the language model."""
    guard = (view.raw[..., 3] < 230) | (view["part_id"] == 0) | (view["lock_id"] != 0)
    guard |= (view["feature_id"] != 0) | (view["motif_id"] != 0) | (previous.carrier != 0)
    guard |= (view["review"] & 56) != 0
    marks = (
        (view["paint"] == paint.LINE)
        | (view["paint"] == paint.HIGHLIGHT)
        | (view["paint_evidence"] == paint_native.ISOLATED)
    )
    soft = (view["paint"] == paint.TRANSITION) | (view["paint"] == paint.UNCERTAIN)
    return guard | marks | (soft & (cv2.dilate(np.uint8(marks), vp.disk(1)) > 0))


def _connected(mask, pt):
    x, y = pt
    if not mask[y, x]:
        return np.zeros_like(mask, bool)
    _, cc = cv2.connectedComponents(np.uint8(mask), connectivity=4)
    return cc == cc[y, x]


def _window(crop, anchors):
    a, b, c, d = crop
    centre = np.rint(np.mean(anchors, axis=0)).astype(int)
    r = seed_partition.MAX_WINDOW_SIDE // 2
    x, y = centre
    left = max(a, min(x - r, c - 2 * r))
    top = max(b, min(y - r, d - 2 * r))
    return [int(left), int(top), int(min(left + 2 * r, c)), int(min(top + 2 * r, d))]


def _colour(lab, valid, pt, radius):
    x, y = pt
    left, top = max(0, x - radius), max(0, y - radius)
    win = np.s_[top : y + radius + 1, left : x + radius + 1]
    local = lab[win].astype("f")
    noise = np.linalg.norm(local - lab[y, x], axis=2)
    bank = local[valid[win] & (noise < 11)]
    if not len(bank):
        return lab[y, x]
    return np.median(bank, axis=0)


def _external(lab, owners, material, parent, region, reference, target, valid, radius):
    """Prove the hypothesized intrusion touches pigment of the proposed host.

    An enclosed glint, a trim motif and a detached object in the same palette
    all fail the test. The contact must cross the existing label boundary.
    """
    ring = ev.rim(region, radius)
    bank = (owners != parent) & (owners != 0) & (material == target) & valid & ring
    if bank.sum() < 4:
        return 0, 0
    dist = np.linalg.norm(lab - reference, axis=2)
    support = bank & (dist < 13.0)
    if support.sum() < 4:
        return 0, 0
    keys, n = np.unique(owners[support], return_counts=True)
    key = int(keys[n.argmax()])
    # Trace the optical connection *for evidence only*. A safe interior
    # may be separated from its host by the prior review band. Its colour
    # can still be observed; none of those guarded pixels is reassigned.
    linked = support & (owners == key)
    allowed = valid & ((owners == parent) | (owners == key)) & (dist < 18)
    for _ in range(radius):
        linked = (cv2.dilate(np.uint8(linked), vp.disk(1)) != 0) & allowed
    return key, int((linked & region).sum())


def _anatomy(base, parent, target):
    suffix = {vp.ARM: ("forearm", "upper_arm"), vp.LEG: ("thigh", "calf"), vp.SHOE: ("calf",)}.get(target)
    return bool(
        suffix
        and any(
            s["direct"] and s["bone"].endswith(suffix) and s["overlap"] > 0.23
            for s in base.nodes[parent]["supports"]
        )
    )


def _visible_skin(view, base, sl, positive, part, target, parent):
    """Find this subject's skin through an opening in a band or a shoe.

    Look on opposing sides of the aperture as well as at the measured
    anatomy. Do not let a bright white hole on neutral cloth stand for skin.
    """
    if target not in (vp.ARM, vp.LEG) or not _anatomy(base, parent, target):
        return False, False
    if positive[1] < 2 or positive[2] < -3 or np.linalg.norm(positive[1:]) < 4:
        return False, False
    step = max(1, round(max(view.size) / 720))
    s = np.s_[::step, ::step]
    eligible = np.isin(base.material[s], [vp.FACE, vp.ARM, vp.LEG]) & (view.raw[s][..., 3] >= 230)
    eligible &= (view["paint"][s] == paint.BASE) & (view["feature_id"][s] == 0)
    palette = view.raw[s][eligible, :3]
    if len(palette) < 20:
        return False, False
    ref = cv2.cvtColor(palette[:, None, :].astype("f") / 255, cv2.COLOR_RGB2Lab)[:, 0, :]
    match = np.linalg.norm(ref[:, 1:] - positive[1:], axis=1) < 6
    match &= np.abs(ref[:, 0] - positive[0]) < 17
    if match.mean() < 0.08:
        return False, False
    yy, xx = np.nonzero(part)
    x, y = int(np.median(xx)) + sl[1].start, int(np.median(yy)) + sl[0].start
    reach = max(10, round(max(view.size) * 0.051))
    l, t = max(0, x - reach), max(0, y - reach)
    win = np.s_[t : y + reach + 1, l : x + reach + 1]
    bank = (
        (base.material[win] == target) & (view.raw[win][..., 3] >= 230) & (view["paint"][win] != paint.LINE)
    )
    if bank.sum() < 10:
        return True, False
    yy, xx = np.nonzero(bank)
    lab = cv2.cvtColor(view.raw[win][bank, :3][:, None, :].astype("f") / 255, cv2.COLOR_RGB2Lab)[:, 0, :]
    good = np.linalg.norm(lab - positive, axis=1) < 13
    xx = xx[good] + l - x
    yy = yy[good] + t - y
    # Opposite angular sectors must each contain several independent samples.
    hist = np.histogram(np.arctan2(yy, xx), bins=12, range=(-np.pi, np.pi))[0]
    observed = hist >= max(4, round(part.sum() * 0.035))
    return True, bool(np.any(observed & np.roll(observed, 6)))


def _proposal(current, decision):
    """Choose one bank to split. Never let a single answer replace both."""
    stated = [vp.FAMILIES.index(decision[key]) for key in ("A", "B")]
    if decision["confidence"] != "clear" or decision["cue"] == "ambiguous" or vp.UNKNOWN in stated:
        return None, "uncertain"
    if decision["front"] == "unclear" or decision["cue"] == "print":
        return None, "no_separate_visible_object"
    if decision["front"] == "same" and stated[0] != stated[1]:
        return None, "inconsistent_visual_answer"
    if stated[0] == stated[1] and decision["front"] != "same":
        return None, "same_class"
    mismatch = [i for i in range(2) if current[i] != stated[i]]
    if not mismatch:
        return None, "agrees_with_banks"
    if len(mismatch) != 1:
        return None, "missing_stable_bank"
    i = mismatch[0]
    if stated[i] in (vp.FACE, vp.EXTRA) or current[i] in (vp.FACE, vp.EXTRA, vp.OUT, vp.UNKNOWN):
        return None, "no_independent_identity"
    return (i, stated[i]), "candidate"


def _independent_patch(view, base, sl, own, identity, parent, current, i, target, decision):
    """A separate patch on an exposed limb has a short outline on bare skin.

    Do not treat the top of a long sock or a stripe on a skirt as one.
    A complete compact footprint and visible pen relief must corroborate
    the model before chromatic contrast can be considered secondary.
    """
    limb = current[1 - i]
    if (
        target != vp.TRIM
        or decision["front"] != "AB"[i]
        or decision["cue"] not in ("attachment", "cut")
        or limb not in (vp.ARM, vp.LEG)
        or current[i] not in (vp.CLOTH, vp.SHOE)
        or not _anatomy(base, parent, limb)
    ):
        return False
    count = int(own.sum())
    if count != base.nodes[parent]["pixels"] or count > 0.0025 * view.size[0] * view.size[1]:
        return False
    _, _, w, h = cv2.boundingRect(own.astype("u1"))
    if min(w, h) < 4 or max(w, h) > 5 * min(w, h) or count < 0.23 * w * h:
        return False
    band = ev.rim(own, max(2, round(view.width * 2)))
    if not band.any() or np.mean(identity[band] == limb) < 0.55:
        return False
    ink = view["paint"][sl] == paint.LINE
    return bool(np.mean(ink[own]) > 0.065 and np.mean(ink[own]) < 0.58)


def segment(view, base, item, decision, guard):
    ids = item["owners"]
    current = [vp.FAMILIES.index(base.nodes[k]["material"]) for k in ids]
    op, reason = _proposal(current, decision)
    status = {"state": reason, "previous": [vp.FAMILIES[c] for c in current]}
    if op is None:
        return status, None
    i, target = op
    parent = ids[i]
    index = item["anchors"]
    rect = _window(item["crop"], index)
    l, t, r, b = rect
    xy = np.asarray(index) - [l, t]
    status.update(window=rect, source=parent, proposed=vp.FAMILIES[target], bank="AB"[i])

    def reject(why):
        return dict(status, state=why), None

    if not (((xy >= 0) & (xy < [r - l, b - t])).all()):
        return reject("window_too_wide")
    pos, neg = xy[i], xy[1 - i]
    sl = np.s_[t:b, l:r]
    owners = base.owners[sl]
    identity = base.material[sl]
    free = ~guard[sl] & ~base.veto[sl]
    if not free[pos[1], pos[0]]:
        return reject("protected_seed")
    own = owners == parent
    domain = own | (owners == ids[1 - i])
    valid = (owners != 0) & (view.raw[sl][..., 3] >= 230) & (view["paint"][sl] != paint.LINE)
    lab = cv2.cvtColor(view.raw[sl][..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
    width = max(1, min(10, round(view.width)))
    positive = _colour(lab, own & valid, pos, 2 * width)
    negative = _colour(lab, (owners == ids[1 - i]) & valid, neg, 2 * width)
    other = owners == ids[1 - i]
    if decision["front"] == "same":
        # An old seam may run through the *same* visible pigment. Use the
        # second bank as corroboration and find real contrary pigment inside
        # the suspect parent, not a made-up edge halfway between the markers.
        diff = np.linalg.norm(lab - positive, axis=2)
        opposite = own & free & (diff > 19)
        if not opposite.any():
            return reject("no_contrasting_parent_core")
        interior = cv2.distanceTransform(np.pad(np.uint8(opposite), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        score = interior * np.minimum(diff, 55)
        y0, x0 = np.unravel_index(score.argmax(), score.shape)
        if interior[y0, x0] < 1.8:
            return reject("no_contrasting_parent_core")
        neg = np.array([x0, y0])
        other = own
        negative = _colour(lab, own & valid, neg, width)
        status["counter_seed"] = [int(l + x0), int(t + y0)]
    contrast = float(np.linalg.norm(positive - negative))
    patch = _independent_patch(view, base, sl, own, identity, parent, current, i, target, decision)
    status["compact_attachment"] = patch
    status["delta_e76"] = round(contrast, 2)
    if contrast < (8 if patch else 15):
        return reject("low_pigment_separation")
    dp = np.linalg.norm(lab - positive, axis=2)
    dn = np.linalg.norm(lab - negative, axis=2)
    # One-sided local optima bound both seeds. A chromatic fringe alone
    # cannot give the opposite bank ownership of the entire crop.
    radius = max(2, round(width * 2.25))
    y, x = np.ogrid[: b - t, : r - l]
    near = np.hypot(x - pos[0], y - pos[1])
    far = np.hypot(x - neg[0], y - neg[1])
    walk = domain & free
    seeds = np.zeros(domain.shape, "u1")
    seeds[walk & own & (near <= radius) & (dp < 11) & (dp + 4 < dn)] = 1
    seeds[walk & other & (far <= radius * 2) & (dn < 14) & (dn + 4 < dp)] = 2
    # Label the *interior* of a small optically bounded basin with
    # corroborated seeds. This handles two disconnected banks separated
    # by a fully inked contour without filling an unseeded component.
    same = _connected(own & walk & (dp < min(19.0, 0.55 * contrast)) & (dp + 5 < dn), pos)
    if same.sum() < max(6, round(width**2)):
        return reject("no_connected_core")
    core = cv2.erode(np.uint8(same), vp.disk(1)) != 0
    seeds[core & (dp < 10) & (near <= max(6 * width, 0.23 * max(walk.shape)))] = 1
    if not np.any(seeds == 1) or not np.any(seeds == 2):
        return reject("missing_safe_seeds")
    labels, margin = seed_partition.partition(lab, domain, seeds, ~walk)
    part = _connected(
        (labels == 1) & own & (margin >= 0.16) & (dp < min(24, 0.66 * contrast)) & (dp + 4 < dn), pos
    )
    # A closed outline disconnects the two seeds. Recover only pigment
    # independently attached to the stable side of the contour, never the
    # entire single-seed component.
    isolated = bool(part.any() and not (part & (seeds == 0)).any())
    if isolated:
        part = _connected(same & (dp < min(15, 0.46 * contrast)), pos)
    status["method"] = "bounded_pigment" if isolated else "two_seed_geodesic"
    n = int(part.sum())
    status.update(partition_pixels=n, walkable=int(walk.sum()), seed_pixels=int(np.count_nonzero(seeds == 1)))
    if n < max(6, round(width * width * 1.25)):
        return reject("tiny_residue")
    if (
        n > base.nodes[parent]["pixels"] * (0.88 if patch else 0.40)
        or n > view.size[0] * view.size[1] * 0.008
    ):
        return reject("insufficient_locality")
    # Crops clipped at the edge of the search window must not introduce
    # an artificial straight seam across an open plane of colour.
    if (
        (l and part[:, 0].any())
        or (t and part[0].any())
        or (r < view.size[0] and part[:, -1].any())
        or (b < view.size[1] and part[-1].any())
    ):
        return reject("cut_by_window")
    # Allow for the projection footprint of a low-resolution owner mask.
    # This bound never controls the area of the newly assigned island.
    reach = max(3, min(28, round(max(5 * view.width, 4 * max(view.size) / 1400))))
    peer, count = _external(lab, owners, identity, parent, part, positive, target, valid, reach)
    support = base.ownership.parser[sl][part]
    parser = float(np.mean((ev.ATR[support >> 8] == target) & ((support & 255) >= 158)))
    fraction = (
        float(np.median((dn[part] - dp[part]) / np.maximum(1, dn[part] + dp[part])))
        if isolated
        else float(np.median(margin[part]))
    )
    status.update(
        continuation_surface=peer,
        continuous_pixels=count,
        clothing_support=round(parser, 4),
        partition_margin=round(fraction, 4),
    )
    aligned = count >= max(3, round(0.31 * np.sqrt(n)))
    status["exterior_continuity"] = aligned
    # For hands and feet, require an independently measured body chain
    # as well as the visual label and clothing parser. No pose-only fills.
    anatomical = _anatomy(base, parent, target)
    skin, opposed = _visible_skin(view, base, sl, positive, part, target, parent)
    status.update(skin_palette=skin, opposing_skin_banks=opposed)
    # Two-sided support can be separated by an actual opaque band.
    aperture = skin and (opposed or parser > 0.55) and current[i] in (vp.TRIM, vp.SHOE, vp.CLOTH)
    if (
        not aligned
        and not (anatomical and parser > 0.72 and n >= 16 and not isolated)
        and not aperture
        and not patch
    ):
        return reject("no_visible_continuation")
    if fraction < 0.35:
        return reject("competing_banks")
    if target == vp.HAIR and (not aligned or parser < 0.45):
        return reject("unsupported_strand")
    if (
        ids[0] == ids[1]
        and decision["front"] == "AB"[i]
        and target in (vp.ARM, vp.LEG, vp.CLOTH)
        and not anatomical
    ):
        return reject("foreground_conflict")
    return dict(status, state="supported"), (sl, part, target, parent)


def _extent(view, base, sl, part, parent):
    """Recover optical context that is *not* a new virtual surface.

    A previous review halo may surround the safe, eroded seed. Expose
    only connected, similar paint for inspection. Never reassign that halo.
    """
    raw = view.raw[sl]
    lab = cv2.cvtColor(raw[..., :3].astype("f") / 255.0, cv2.COLOR_RGB2Lab)
    colour = np.median(lab[part], axis=0)
    reachable = (base.owners[sl] == parent) & (raw[..., 3] >= 230)
    reachable &= (view["feature_id"][sl] == 0) & (view["motif_id"][sl] == 0) & (view["lock_id"][sl] == 0)
    reachable &= ~np.isin(view["paint"][sl], [paint.LINE, paint.HIGHLIGHT])
    reachable &= view["paint_evidence"][sl] != paint_native.ISOLATED
    reachable &= np.linalg.norm(lab - colour, axis=2) < 16
    reach = min(30, max(5, round(8 * view.width)))
    seen = part.copy()
    for _ in range(reach):
        extra = ev.rim(seen, 1) & reachable
        if not extra.any():
            break
        seen |= extra
    return seen


def group_hints(scene, answers, *, regions=None):
    """Read the carrier of a protected detail without merging owner masks.

    A shared vote alone is insufficient. Require a complete small detail,
    a local contact, similar pigment and the very same observed limb.
    This is deliberately kept out of class assignment, scoring and vetoes.
    """
    links = {}
    disputed = set()
    view = scene.view
    for entry in answers:
        vote = entry["decision"]
        split = entry["split"]
        if (
            split["state"] != "protected_seed"
            or vote["front"] != "same"
            or vote["A"] != vote["B"]
            or vote["confidence"] != "clear"
            or vote["cue"] != "continuation"
            or any(g["glint"] for g in entry["glints"])
        ):
            continue
        i = "AB".index(split["bank"])
        x, y = entry["anchors"][i]
        u, v = entry["anchors"][1 - i]
        detail = int(scene.owners[y, x])
        parent = int(scene.owners[v, u])
        if not detail or not parent or detail == parent:
            continue
        a, b = scene.nodes[detail], scene.nodes[parent]
        if b["material"] != vote["A"] or a["pixels"] * 2 > b["pixels"]:
            continue
        left, top, right, bottom = split["window"]
        sl = np.s_[top:bottom, left:right]
        owners = scene.owners[sl]
        body = owners == detail
        if body.sum() != a["pixels"] or _connected(body, (x - left, y - top)).sum() != body.sum():
            continue
        shared = {s["bone"] for s in a["supports"] if s["direct"]} & {
            s["bone"] for s in b["supports"] if s["direct"]
        }
        if not shared or (ev.rim(body, 1) & (owners == parent)).sum() < max(3, round(2 * view.width)):
            continue
        pixels = view.raw[[y, v], [x, u]]
        if min(pixels[:, 3]) < 230:
            continue
        lab = cv2.cvtColor(pixels[None, :, :3].astype("f") / 255, cv2.COLOR_RGB2Lab)[0]
        delta = float(np.linalg.norm(lab[0] - lab[1]))
        if delta > 12:
            continue
        # A coarse owner can itself cross from a garment fold into the
        # skin visible underneath. Anchor the explanation to the actual
        # pigment island, never announce it for the whole old piece.
        bank = view.raw[sl]
        colour = cv2.cvtColor(bank[..., :3].astype("f") / 255, cv2.COLOR_RGB2Lab)
        allowed = body & (bank[..., 3] >= 230) & (np.linalg.norm(colour - lab[0], axis=2) < 12)
        allowed &= ~np.isin(view["paint"][sl], [paint.LINE, paint.HIGHLIGHT])
        allowed &= (view["lock_id"][sl] == 0) & (view["motif_id"][sl] == 0) & (view["feature_id"][sl] == 0)
        island = _connected(allowed, (x - left, y - top))
        if island.sum() < max(6, round(view.width**2)):
            continue
        if regions is not None:
            regions[detail] = (sl, island)
        if detail in links and links[detail]["host_surface"] != parent:
            disputed.add(detail)
        links[detail] = {
            "case": entry["id"],
            "detail_surface": detail,
            "host_surface": parent,
            "host_class": b["material"],
            "shared_support": sorted(shared),
            "delta_e76": round(delta, 2),
            "observation_pixels": int(island.sum()),
            "anchor": [x, y],
            "hypothesis": True,
            "authorizes_edit": False,
        }
    return {i: h for i, h in links.items() if i not in disputed}


def _check_glints(view, base, item):
    """Inspect precise pixels independently of the size of the rendered card."""
    evidence = []
    radius = max(22, min(128, round(18 * view.width)))
    for point, key in zip(item["anchors"], item["owners"], strict=True):
        x, y = point
        l, t = max(0, x - radius), max(0, y - radius)
        window = np.s_[t : y + radius + 1, l : x + radius + 1]
        raw = view.raw[window]
        mask = (base.owners[window] == key) & (raw[..., 3] >= 230)
        ink = view["paint"][window] == paint.LINE
        item_ev = pigment_witness.inspect_glint(raw[..., :3], mask, ink, (x - l, y - t), view.width)
        evidence.append(item_ev)
    return evidence


def revise(view, base, items, votes, *, observed=None):
    guard = protected(view, base)
    material, owners, flags = base.material.copy(), base.owners.copy(), base.flags.copy()
    masks = np.zeros(owners.shape, "u2")
    context = copy(base.ownership)
    context.alt = context.alt.copy()
    context.look = context.look.copy()
    context.cues = context.cues.copy()
    answers = []
    pending = []
    for item, answer in zip(items, votes, strict=True):
        glints = _check_glints(view, base, item)
        status, claim = segment(view, base, item, answer, guard)
        if claim is not None and glints["AB".index(status["bank"])]["glint"]:
            status["state"] = "visible_glint"
            claim = None
        entry = {
            "id": item["id"],
            "kind": item["kind"],
            "anchors": item["anchors"],
            "crop": item["crop"],
            "grid": [view.grid.locate(*xy) for xy in item["anchors"]],
            "decision": answer,
            "glints": glints,
            "card_sha256": item["sha256"],
            "review": True,
            "authorizes_edit": False,
            "split": status,
        }
        answers.append(entry)
        if claim is not None:
            pending.append((entry, claim))
    # Resolve all competing masks before committing any. Ordering the cards
    # differently must never decide which conflicting pixels win.
    for _, (sl, part, _, _) in pending:
        masks[sl][part] += 1
    blocked = masks > 1
    masks.fill(0)
    top = int(owners.max())
    records = []
    for entry, (sl, part, target, parent) in pending:
        if (blocked[sl] & part).any():
            entry["split"]["state"] = "competing_claims"
            continue
        if top >= 65534:
            raise ValueError("Too many semantic surfaces")
        top += 1
        owners[sl][part] = top
        material[sl][part] = target
        flags[sl][part] |= layer_anatomy.CHANGED
        context.alt[sl][part] = target
        context.look[sl][part] = ev.LOOKUP[target]
        context.cues[sl][part] |= ev.APPLIED | ev.REVIEW
        masks[sl][part] = entry["id"]
        if observed is not None:
            footprint = _extent(view, base, sl, part, parent)
            # Competing diagnostic halos are withheld. The effective
            # classification stays authoritative for the supported core.
            prior = observed[sl]
            collide = footprint & (prior != 0)
            prior[footprint] = entry["id"]
            prior[collide] = 255
        entry["split"].update(state="applied", surface=top)
        records.append(
            {
                "id": entry["id"],
                "source": parent,
                "surface": top,
                "material": target,
                "pixels": int(part.sum()),
                "box": entry["split"]["window"],
            }
        )
    if observed is not None:
        observed[observed == 255] = 0
        changed = masks > 0
        observed[changed] = masks[changed]
        counts = np.bincount(observed.ravel(), minlength=len(answers) + 1)
        for record in answers:
            record["optical_pixels"] = int(counts[record["id"]])
    return owners, material, flags, context, masks, records, answers
