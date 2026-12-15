"""Row-block validator for semantic split updates (veto / protected / decision records)."""

from __future__ import annotations

import numpy as np

_BLOCK = 256
_KEYS = ("id", "source", "surface", "material", "pixels", "box")
_SPECS = (
    ("old_owner", np.uint16),
    ("old_material", np.uint8),
    ("old_veto", np.bool_),
    ("new_owner", np.uint16),
    ("new_material", np.uint8),
    ("new_veto", np.bool_),
    ("cases", np.uint16),
    ("protected", np.bool_),
)
_LABELS = {
    "bad_value": "material values outside 0..9",
    "mismatch": "pixels where owner change, material change and cases!=0 disagree",
    "forbidden": "changed pixels on old veto / protected / background",
    "lost": "old veto pixels dropped",
    "unvetoed": "changed pixels missing from new veto",
    "extra_veto": "new veto pixels outside old veto and changes",
}


def _int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")  # noqa: TRY004 - invalid JSON data
    return int(value)


def _parse(decisions, old_max, h, w):
    if not isinstance(decisions, list):
        raise ValueError("decisions must be a list")  # noqa: TRY004 - invalid JSON data
    recs, ids = {}, set()
    for i, d in enumerate(decisions):
        if not isinstance(d, dict) or any(k not in d for k in _KEYS):
            raise ValueError(f"decision {i} must be a dict with keys {_KEYS}")
        did, src, surf, mat, pix = (_int(d[k], f"decision {i}.{k}") for k in _KEYS[:5])
        box = d["box"]
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError(f"decision {i}.box must be [l, t, r, b]")
        l, t, r, b = (_int(v, f"decision {i}.box") for v in box)
        if not 0 < did <= 65535 or did in ids:
            raise ValueError(f"decision {i}: id {did} must be positive, fit uint16 and be unique")
        if not old_max < surf <= 65535 or surf in recs:
            raise ValueError(f"decision {i}: surface {surf} must exceed old max {old_max} and be unique")
        if not 0 < src <= old_max:
            raise ValueError(f"decision {i}: source {src} is not an existing old id")
        if not 1 <= mat <= 8:
            raise ValueError(f"decision {i}: material {mat} must be 1..8")
        if pix <= 0 or not (0 <= l < r <= w and 0 <= t < b <= h):
            raise ValueError(f"decision {i}: pixels must be positive and box inside {w}x{h}")
        ids.add(did)
        recs[surf] = {"id": did, "source": src, "material": mat, "pixels": pix, "box": (l, t, r, b)}
    return recs


def validate_update(
    old_owner, old_material, old_veto, new_owner, new_material, new_veto, cases, protected, decisions
) -> dict:
    arrays = (old_owner, old_material, old_veto, new_owner, new_material, new_veto, cases, protected)
    for (name, dtype), a in zip(_SPECS, arrays):
        if not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != dtype:
            raise ValueError(f"{name} must be a 2-D {np.dtype(dtype).name} array")
        if a.shape != old_owner.shape:
            raise ValueError(f"{name} shape {a.shape} differs from {old_owner.shape}")
    h, w = old_owner.shape
    if h == 0 or w == 0:
        raise ValueError("arrays must be non-empty")
    old_max = int(old_owner.max())
    recs = _parse(decisions, old_max, h, w)
    tally = dict.fromkeys(("changed", *_LABELS), 0)
    stats = {}
    for r0 in range(0, h, _BLOCK):
        sl = slice(r0, min(r0 + _BLOCK, h))
        oo, no, om, nm, ov, nv, cs = (
            old_owner[sl],
            new_owner[sl],
            old_material[sl],
            new_material[sl],
            old_veto[sl],
            new_veto[sl],
            cases[sl],
        )
        chg = oo != no
        tally["bad_value"] += int(np.count_nonzero(om > 9) + np.count_nonzero(nm > 9))
        tally["mismatch"] += int(np.count_nonzero((chg != (om != nm)) | (chg != (cs != 0))))
        tally["changed"] += int(np.count_nonzero(chg))
        tally["lost"] += int(np.count_nonzero(ov & ~nv))
        tally["forbidden"] += int(np.count_nonzero(chg & (ov | protected[sl] | (om == 0))))
        tally["unvetoed"] += int(np.count_nonzero(chg & ~nv))
        tally["extra_veto"] += int(np.count_nonzero(nv & ~ov & ~chg))
        ys, xs = np.nonzero(chg)
        surf = no[ys, xs]
        for u in np.unique(surf).tolist():
            m = surf == u
            y, x = ys[m], xs[m]
            st = stats.setdefault(u, {"n": 0, "box": [w, h, 0, 0], "src": set(), "mat": set(), "case": set()})
            st["n"] += int(np.count_nonzero(m))
            bx = st["box"]
            bx[:] = [
                min(bx[0], int(x.min())),
                min(bx[1], int(y.min()) + r0),
                max(bx[2], int(x.max()) + 1),
                max(bx[3], int(y.max()) + r0 + 1),
            ]
            st["src"].update(np.unique(oo[y, x]).tolist())
            st["mat"].update(np.unique(nm[y, x]).tolist())
            st["case"].update(np.unique(cs[y, x]).tolist())
    problems = [f"{tally[k]} {text}" for k, text in _LABELS.items() if tally[k]]
    problems += [f"surface {u} changed without a decision record" for u in sorted(set(stats) - set(recs))]
    problems += [f"decision surface {u} has no changed pixels" for u in sorted(set(recs) - set(stats))]
    for u in sorted(set(stats) & set(recs)):
        st, rec = stats[u], recs[u]
        (l, t, r, b), bx = rec["box"], st["box"]
        if st["src"] != {rec["source"]}:
            problems.append(f"surface {u}: old owners {sorted(st['src'])} != source {rec['source']}")
        if st["mat"] != {rec["material"]}:
            problems.append(f"surface {u}: materials {sorted(st['mat'])} != {rec['material']}")
        if st["case"] != {rec["id"]}:
            problems.append(f"surface {u}: cases {sorted(st['case'])} != id {rec['id']}")
        if st["n"] != rec["pixels"]:
            problems.append(f"surface {u}: {st['n']} pixels != recorded {rec['pixels']}")
        if bx[0] < l or bx[1] < t or bx[2] > r or bx[3] > b:
            problems.append(f"surface {u}: extent {bx} outside box {[l, t, r, b]}")
    if problems:
        raise ValueError("; ".join(problems))
    return {
        "changed_pixels": tally["changed"],
        "lost_veto_pixels": tally["lost"],
        "forbidden_changes": tally["forbidden"],
        "new_veto_pixels": int(np.count_nonzero(new_veto)),
        "surfaces": len(recs),
        "old_max_id": old_max,
        "height": int(h),
        "width": int(w),
    }
