"""Cross-check foreshortened arms using additional source crops and foreground support."""

from __future__ import annotations

import itertools

import numpy as np
from form_pose import JOINTS, _votes


def shoulder_frame(joints):
    keys = ("left_shoulder", "right_shoulder", "left_hip", "right_hip")
    if any(k not in joints or joints[k]["status"] == "uncertain" for k in keys):
        return None
    a, b, c, d = [np.float64(joints[k]["xy"]) for k in keys]
    middle = (a + b) / 2
    span = float(np.linalg.norm(a - b))
    rise = (c[1] + d[1]) / 2 - middle[1]
    if span < 18 or not 0.62 * span < rise < 3.4 * span:
        return None
    return middle, max(span, rise * 0.46)


def _probe(array, segment):
    h, w = array.shape
    x, y = np.rint(segment).astype(int).T
    return array[y.clip(0, h - 1), x.clip(0, w - 1)]


def _route(shoulder, elbow, wrist, support, span):
    """Check the projected chain, allowing the endpoints to hide under clothes."""
    chain = np.array([shoulder, elbow, wrist])
    length = np.linalg.norm(np.diff(chain, axis=0), axis=1) / span
    if length.min() < 0.23 or length.max() > 1.6 or length.max() > 2.6 * length.min():
        return 0.0
    h, w = support.shape
    if (chain < 0).any() or (chain >= [w, h]).any():
        return 0.0
    sections = np.vstack([np.linspace(a, b, 25)[2:-2] for a, b in itertools.pairwise(chain)])
    return float(_probe(support, sections).mean())


def choose_chain(samples, shoulder, support, span, side):
    """Medoid in joint pair space. A single good-looking wrist cannot confirm a pose."""
    proposals = []
    offset = int(side == "right")
    for k, vote in enumerate(samples):
        e, w = vote[2 + offset], vote[4 + offset]
        corridor = _route(shoulder, e[:2], w[:2], support, span)
        if corridor < 0.80 or e[2] < 0.16 or w[2] < 0.065:
            continue
        proposals.append((k, e, w, corridor))
    if not proposals:
        return None
    raw = np.array([[e[:2], w[:2]] for _, e, w, _ in proposals])
    dist = np.linalg.norm(raw[:, None] - raw[None], axis=3).max(axis=2)
    score = np.array([r * min(1.0, 0.65 + 0.3 * e[2] + 0.17 * w[2]) for _, e, w, r in proposals])
    best = np.argmax(np.sum(np.clip(1 - dist / (0.26 * span), 0, 1) * score[None], axis=1))
    keep = dist[best] < 0.21 * span
    ids = [r[0] for r, use in zip(proposals, keep) if use]
    if len(ids) < 4 or len({i // 6 for i in ids}) < 2 or len({i % 2 for i in ids}) < 2:
        return None
    pair = np.median(raw[keep], axis=0)
    scatter = np.percentile(np.linalg.norm(raw[keep] - pair, axis=2), 90, axis=0)
    alignment = _route(shoulder, *pair, support, span)
    if max(scatter) > 0.20 * span or alignment < 0.82:
        return None
    return pair, scatter, ids, alignment


def refine(pose, plate, model, labels, grid):
    """Refine only rejected chains. Never treat a hidden joint as directly seen."""
    joints = pose["joints"]
    frame = shoulder_frame(joints)
    if not frame:
        return
    (cx, cy), span = frame
    # Hair and background provide no arm evidence. Bracelets and sleeve edges can.
    support = np.isin(labels, (1, 10, 11))
    pending = []
    for side in ("left", "right"):
        shoulder, elbow, wrist = [joints[side + "_" + k] for k in ("shoulder", "elbow", "wrist")]
        coverage = _route(shoulder["xy"], elbow["xy"], wrist["xy"], support, span)
        if coverage < 0.73 or "uncertain" in (elbow["status"], wrist["status"]):
            pending.append(side)
    if not pending:
        return
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    network = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    boxes = [
        (round(cx - span * r), round(cy - span * top), round(2 * span * r), round(span * height))
        for r, top, height in ((1.25, 1.45, 2.55), (1.16, 1.45, 2.26), (1.24, 1.12, 2.37))
    ]
    rgb = np.asarray(plate.convert("RGB"))
    samples = np.vstack([_votes(rgb, box, network) for box in boxes])
    pose["upper_body"] = {"boxes_xywh": boxes, "views": len(samples), "chains": {}}
    pose["initial_joints"] = {k: v.copy() for k, v in joints.items()}
    for side in pending:
        shoulder = joints[side + "_shoulder"]["xy"]
        match = choose_chain(samples, shoulder, support, span, side)
        for k in ("elbow", "wrist"):
            joints[side + "_" + k]["status"] = "uncertain"
        if match is None:
            pose["upper_body"]["chains"][side] = {"status": "unresolved"}
            continue
        pair, scatter, used, valid = match
        bent = bool(pair[1, 1] < pair[0, 1] - 0.22 * span)
        pose["upper_body"]["chains"][side] = {
            "status": "inferred",
            "upturned": bent,
            "votes": used,
            "route_support": round(valid, 3),
            "points": np.round(pair, 2).tolist(),
        }
        for pt, spread, key in zip(pair, scatter, ("elbow", "wrist")):
            name = side + "_" + key
            x, y = map(int, np.rint(pt))
            response = float(np.median(samples[used, JOINTS.index(name), 2]))
            joints[name] = {
                "xy": [x, y],
                "cell": grid.locate(x, y),
                "status": "inferred",
                "spread_p90_px": round(float(spread), 2),
                "score": round(response, 4),
                "under": "pending",
                "source": "upper_body",
            }


def update_occlusion(pose, labels, names):
    height, width = labels.shape
    for name, p in pose["joints"].items():
        x, y = p["xy"]
        if 0 <= x < width and 0 <= y < height:
            p["under"] = names[labels[y, x]]
            if p["status"] == "projected" and name.endswith("wrist") and p["under"] not in ("arm", "hand"):
                p["status"] = "occluded"
