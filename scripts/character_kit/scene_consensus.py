"""Independent first reading, local challenges and synchronous reassessment."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from . import material_regions as ev
from . import scene_challenge
from . import visible_parts as vp

ACCEPT = 0.755
MARGIN = 0.095


def _compete(f, claims, scores):
    """Estimate the best and runner-up *different classes* at each pixel."""
    best = np.zeros(f.shape, "f")
    other = np.zeros_like(best)
    winner = np.zeros(f.shape, "i4")
    label = f.family.copy()
    for idx, c in enumerate(claims, 1):
        sl = c.sl
        top = best[sl]
        score = scores[idx - 1]
        if score <= 0:
            continue
        replace = c.mask & (top < score)
        rival = c.mask & (label[sl] != c.target)
        challenger = other[sl]
        challenger[replace & rival] = top[replace & rival]
        second = rival & ~replace
        challenger[second] = np.maximum(challenger[second], score)
        top[replace] = score
        winner[sl][replace] = idx
        label[sl][replace] = c.target
    valid = (best >= ACCEPT) & (best - other >= MARGIN)
    winner[~valid] = 0
    label[~valid] = f.family[~valid]
    return winner, label, (best >= ACCEPT) & ~valid


def _judge(f, c, first, answer):
    proof = c.proof
    positive = negative = 0.0
    signal = "no_second_reading"
    if answer and answer["certainty"] == "clear" and answer["visible"] != "unknown":
        cls = vp.FAMILIES.index(answer["visible"])
        if cls == c.target:
            positive = 0.19
            signal = "independent_agreement"
        elif cls == c.current:
            negative = 0.155
            signal = "supports_original"
        else:
            negative = 0.10
            signal = "different_object"
    # Recompute the surrounding material, explicitly removing support
    # from the disputed pixels themselves. No iterative self-voting.
    l, t, r, b = c.rect
    pad = max(2, round(2.5 * f.pen))
    x, y = max(0, l - pad), max(0, t - pad)
    win = np.s_[y : b + pad, x : r + pad]
    m = np.zeros(first[win].shape, bool)
    m[t - y : b - y, l - x : r - x] = c.mask
    outside = ev.rim(m, pad) & f.visible[win] & (f.ids[win] != c.source)
    support = 0.0
    if outside.any():
        support = float((first[win][outside] == c.target).mean())
        before = float((f.family[win][outside] == c.target).mean())
        if c.kind in ("carrier_continuity", "shared_paint") and before > 0.5 and support < 0.25:
            negative += 0.22
        if support > 0.8 and c.kind == "shared_paint":
            positive += 0.055
    # A broad, coherent stroke cannot be replaced by an isolated semantic
    # suggestion. An ambiguous interpretation is retained as a review item.
    if c.kind == "ornament_relief" and proof["radial"] < 0.3 and proof["structure"] < 0.45:
        negative += 0.15
    if (
        c.kind == "exposed_skin"
        and proof["cloth_agreement"] > 0.9
        and proof["anime"] < 0.25
        and proof["near_skin"] < 0.2
    ):
        negative += 0.2
    if c.kind == "carrier_continuity" and proof["colour_overlap"] < 0.60:
        negative += 0.1
    return float(np.clip(c.score + positive - negative, 0, 1)), signal, round(support, 4)


def settle(f, claims, answers):
    """A second pass may revoke an attractive initial hypothesis."""
    first, initial, initial_ties = _compete(f, claims, [c.score for c in claims])
    judgements = [_judge(f, c, initial, answers.get(i)) for i, c in enumerate(claims)]
    reasons = [scene_challenge.objection(f, c) for c in claims]
    current, _, ties = _compete(
        f, claims, [0 if why else p[0] for why, p in zip(reasons, judgements, strict=True)]
    )
    detail = []
    # Reject tiny, ragged leftovers after competing claims were reconciled.
    for i, c in enumerate(claims, 1):
        local = current[c.sl]
        result = local == i
        if result.any():
            _n, components, stats, _ = cv2.connectedComponentsWithStats(result.astype("u1"), connectivity=4)
            valid = stats[:, 4] >= max(5, round(1.7 * f.pen**2))
            valid[0] = False
            local[result & ~valid[components]] = 0
        before = int((first[c.sl] == i).sum())
        after = int((local == i).sum())
        strength, signal, support = judgements[i - 1]
        state = ("retained" if before else "adopted") if after else ("revoked" if before else "withheld")
        detail.append(
            {
                **c.describe(),
                "id": i,
                "initial_samples": before,
                "final_samples": after,
                "final_score": round(strength, 4),
                "status": state,
                "objection": reasons[i - 1],
                "feedback": signal,
                "neighbour_support": support,
                "answer": answers.get(i - 1),
            }
        )
    report = {
        "status": dict(Counter(r["status"] for r in detail)),
        "first_samples": int(np.count_nonzero(first)),
        "final_samples": int(np.count_nonzero(current)),
        "first_disputed": int(initial_ties.sum()),
        "unsettled": int(ties.sum()),
        "rounds": 2,
    }
    return current, detail, report
