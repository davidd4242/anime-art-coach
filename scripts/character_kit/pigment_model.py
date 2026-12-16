"""Small gradient-boosted classifiers. Evaluation is pure NumPy, never pickle."""

from __future__ import annotations

import hashlib
import inspect
import json
import tokenize
from functools import lru_cache
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.special import expit

NAMES = ("spot", "bleed", "shadow")
SCHEMA = 2
CHANNELS = {"review": 106, "margin": 80}


@lru_cache(maxsize=2)
def fingerprint(kind):
    """Bind column order to the measurement code, ignoring comments and layout."""
    from . import pigment_evidence, pigment_margin, pigment_scan

    shared = (
        pigment_scan.Frame.read,
        pigment_scan.surface,
        pigment_scan.dominant,
        pigment_scan.norm,
        pigment_scan.distance,
    )
    specific = {
        "review": (
            pigment_evidence._fraction,
            pigment_evidence._spread,
            pigment_evidence._depths,
            pigment_evidence._side,
            pigment_evidence._arcs,
            pigment_evidence.describe,
        ),
        "margin": (pigment_margin._neighbours, pigment_margin._refine_features),
    }
    digest = hashlib.sha256()
    for fn in shared + specific[kind]:
        for token in tokenize.generate_tokens(StringIO(inspect.getsource(fn)).readline):
            if token.type in (tokenize.NAME, tokenize.OP, tokenize.NUMBER, tokenize.STRING):
                digest.update(token.string.encode() + b"\0")
    return digest.hexdigest()


def _read(kind):
    data = json.loads(Path(__file__).with_name(f"colour_{kind}_weights.json").read_text())
    if (
        data.get("version") != SCHEMA
        or data.get("n") != CHANNELS[kind]
        or data.get("features_sha256") != fingerprint(kind)
    ):
        raise ValueError(f"Incompatible colour {kind} model. Use code and weights from the same release.")
    return data


@lru_cache(maxsize=1)
def parameters():
    return _read("review")


def _tree(x, t):
    if isinstance(t, list):
        idx, threshold, left, right = t
        return np.where(x[:, idx] <= threshold, _tree(x, left), _tree(x, right))
    return t


def rank(samples):
    if not samples:
        return
    data = parameters()
    x = np.stack([r["values"] for r in samples]).astype(np.float64)
    if x.ndim != 2 or x.shape[1] != data["n"] or not np.isfinite(x).all():
        raise ValueError("Invalid local pigment features")

    def scores(label):
        model = data[label]
        return expit(model["start"] + sum(_tree(x, t) for t in model["trees"]))

    p = scores("presence")
    classes = np.stack([scores(k) for k in NAMES], axis=1)
    for rec, main, kind in zip(samples, p, classes, strict=True):
        rec["confidence"] = float(main)
        rec["probabilities"] = dict(zip(NAMES, map(float, kind), strict=True))


def overlap(a, b):
    x, y, r, v = a["box"]
    l, t, u, w = b["box"]
    left, top, right, end = max(x, l), max(y, t), min(r, u), min(v, w)
    if left >= right or top >= end:
        return 0.0
    one = a["mask"][top - y : end - y, left - x : right - x]
    two = b["mask"][top - t : end - t, left - l : right - l]
    return float(np.count_nonzero(one & two) / min(a["mask"].sum(), b["mask"].sum()))


@lru_cache(maxsize=1)
def _contour():
    return _read("margin")


def inside(features):
    model = _contour()
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2 or features.shape[1] != model["n"] or not np.all(np.isfinite(features)):
        raise ValueError("Invalid pigment boundary samples")
    return expit(model["start"] + sum(_tree(features, t) for t in model["trees"]))
