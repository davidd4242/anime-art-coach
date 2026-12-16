"""Optional local training for the colour tools, from numeric feature tables only.

No image paths, part names, coordinates, or artwork are serialized in the
inference model. Requires scikit-learn 1.6.1 only on the training machine.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from character_kit.pigment_model import CHANNELS, NAMES, SCHEMA, _tree, fingerprint


def _samples(files, *, regions):
    x = []
    y = []
    q = []
    for path in sorted(files):
        with np.load(path, allow_pickle=False) as data:
            a = data["x"]
            b = data["y"]
            quality = data["q"] if regions else np.ones_like(b, dtype=float)
            if a.ndim != 2 or b.shape != (len(a),) or quality.shape != b.shape or not len(a):
                raise ValueError("Invalid training table shape")
            if (
                not np.isfinite(a).all()
                or not np.isfinite(quality).all()
                or (quality < 0).any()
                or (quality > 1).any()
            ):
                raise ValueError("Check finite features and unit-interval sample quality")
            x.append(a)
            y.append(b)
            q.append(quality)
    if not x:
        raise ValueError("No training data")
    data, target, quality = map(np.concatenate, (x, y, q))
    if set(np.unique(target)) != set(range(4 if regions else 2)):
        raise ValueError("Missing or unexpected training classes")
    return data, target.astype("i"), quality


def _style_weights(x, target, quality, reference):
    # Compare visible lightness and chroma jumps to the distribution
    # measured on genuine clipped light and shade layers.
    if (
        reference.ndim != 2
        or reference.shape[1] != 2
        or not len(reference)
        or not np.isfinite(reference).all()
    ):
        raise ValueError("Style reference must contain numeric pairs of lightness and chroma jumps")
    gap = np.sum(((x[:, [5, 7]][:, None, :] - reference[None, ...]) / [5.0, 7.0]) ** 2, axis=2)
    regular = 1.0 + np.exp(-0.5 * gap.min(axis=1)) * 0.6
    return np.where(target == 0, regular, 0.3 + 0.7 * quality)


def _model(x, y, weights, *, pixels=False):
    from sklearn.ensemble import HistGradientBoostingClassifier

    fit = HistGradientBoostingClassifier(
        max_iter=125 if not pixels else 146,
        max_leaf_nodes=13 if not pixels else 18,
        learning_rate=0.107 if not pixels else 0.13,
        max_depth=6,
        l2_regularization=0.35,
        min_samples_leaf=14 if not pixels else 45,
        random_state=24517,
        early_stopping=False,
    ).fit(x, y, sample_weight=weights)

    def export(nodes, index=0):
        node = nodes[index]
        if node["is_leaf"]:
            return float(node["value"])
        return [
            int(node["feature_idx"]),
            float(node["num_threshold"]),
            export(nodes, node["left"]),
            export(nodes, node["right"]),
        ]

    model = {
        "start": float(fit._baseline_prediction.item()),
        "trees": [export(t[0].nodes) for t in fit._predictors],
    }
    # The portable JSON evaluator must agree with the trainer, even on
    # examples exactly at a node threshold (float32 vs float64 comparisons).
    points = x[:: max(1, len(x) // 800)].astype("d")
    raw = model["start"] + sum(_tree(points, t) for t in model["trees"])
    if not np.allclose(raw, fit.decision_function(points), atol=1e-8):
        raise ValueError("Portable model failed its replay check")
    return model


def run(regions, contours, reference, output):
    import sklearn

    if sklearn.__version__ != "1.6.1":
        raise ValueError("The numeric tree exporter uses scikit-learn 1.6.1")
    if output.exists():
        raise FileExistsError(output)
    lab_steps = np.asarray(json.loads(reference.read_text()), dtype="d")
    x, y, q = _samples((p for p in regions.glob("*.npz") if not p.name.endswith("margin.npz")), regions=True)
    if x.shape[1] != CHANNELS["review"]:
        raise ValueError("Incompatible region features")
    w = _style_weights(x, y, q, lab_steps)
    data = {"version": SCHEMA, "n": x.shape[1], "presence": _model(x, y > 0, w)}
    active = y > 0
    for i, k in enumerate(NAMES, 1):
        data[k] = _model(x[active], y[active] == i, w[active])
    pixels, labels, _ = _samples(contours.glob("*margin.npz"), regions=False)
    if pixels.shape[1] != CHANNELS["margin"]:
        raise ValueError("Incompatible contour features")
    edges = {"version": SCHEMA, "n": pixels.shape[1], **_model(pixels, labels, None, pixels=True)}
    output.mkdir(parents=True)
    for tag, model in (("review", data), ("margin", edges)):
        model.update(features_sha256=fingerprint(tag), sklearn=sklearn.__version__)
        with (output / f"colour_{tag}_weights.json").open("x") as f:
            f.write(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
    return {
        "class_samples": np.bincount(y).tolist(),
        "channels": x.shape[1],
        "pixels": len(labels),
        "pixel_channels": pixels.shape[1],
        "style_steps": len(lab_steps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("regions", "contours", "reference", "output"):
        parser.add_argument(name, type=Path)
    print(json.dumps(run(**vars(parser.parse_args()))))
