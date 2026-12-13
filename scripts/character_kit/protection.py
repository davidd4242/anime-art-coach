"""Independent colour and shadow checks. Evidence can be collected with either veto off."""

from __future__ import annotations

import cv2
import numpy as np

from .observe import materials
from .pigments import _ramp_measures, proportions


def profile(raw, labels, ink):
    valid = raw[:, :, 3] >= 230
    rgb = raw[:, :, :3].copy()
    lab = cv2.cvtColor(np.float32(rgb) / 255, cv2.COLOR_RGB2Lab)
    zones = materials(labels)
    zones["figure"] = labels != 0
    _, edges = _ramp_measures(lab[:, :, 0].copy(), labels, valid & (labels != 0), ink)
    profiles = {}
    for name, region in zones.items():
        use = region & valid
        if int(use.sum()) < 80:
            continue
        m = lab[use]
        # Independent channel quantiles, not a single average colour;
        # protect minor inks at the tails as well as the flat background.
        quant = np.percentile(m, [10, 25, 50, 75, 90], axis=0)
        profiles[name] = {
            "pixels": len(m),
            "lab_quantiles": np.round(quant, 4).tolist(),
            "edges": proportions(edges, use),
        }
    return profiles


def compare(reference, observed, *, colour=True, shadow=True):
    rows = {}
    for key, source in reference.items():
        check = observed.get(key)
        if not check:
            rows[key] = {"status": "unmeasured"}
            continue
        qt = np.float64(check["lab_quantiles"]) - np.float64(source["lab_quantiles"])
        delta = float(np.median(np.linalg.norm(qt[:, 1:], axis=1)))
        value = abs(float(qt[2, 0]))
        source_hist = np.float64([source["edges"][k] for k in ("hard", "mixed", "soft")])
        observed_hist = np.float64([check["edges"][k] for k in ("hard", "mixed", "soft")])
        enough = source_hist.sum() >= 24
        variation = 0.5 * float(
            np.sum(
                np.abs(
                    (source_hist + 1) / (source_hist.sum() + 3)
                    - (observed_hist + 1) / (observed_hist.sum() + 3)
                )
            )
        )
        loss = observed_hist.sum() / max(1, source_hist.sum())
        drift = bool(delta >= 6 or value >= 12)
        style = bool(enough and (variation > 0.28 or loss < 0.18))
        denied = []
        if drift and colour:
            denied.append("colour")
        if style and shadow:
            denied.append("shadow")
        rows[key] = {
            "median_chroma_delta": round(delta, 3),
            "median_L_delta": round(value, 3),
            "edge_distribution_delta": round(variation, 5) if enough else None,
            "sample_ratio": round(float(loss), 4),
            "original_edges": source["edges"],
            "output_edges": check["edges"],
            "colour_change": drift,
            "shadow_change": style if enough else None,
            "blocked_by": denied,
            "status": "review" if denied else "no_veto",
        }
    return {
        "colour_lock": bool(colour),
        "shadow_lock": bool(shadow),
        "regions": rows,
        "colour_alerts": [k for k, r in rows.items() if "colour" in r.get("blocked_by", [])],
        "shadow_alerts": [k for k, r in rows.items() if "shadow" in r.get("blocked_by", [])],
        "requires_review": any(r["status"] == "review" for r in rows.values()),
    }


def validate_mode(mode, colour, shadow):
    if not (isinstance(colour, bool) and isinstance(shadow, bool)):
        raise TypeError("Use explicit boolean protection settings")
    if mode not in ("transfer", "protect"):
        raise ValueError("Unknown protection mode")
    if mode == "protect" and not (colour and shadow):
        raise ValueError("A character-only run requires both guards")
    return colour, shadow
