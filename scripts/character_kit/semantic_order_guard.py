"""Read-only validator for direct contact order preservation across owner updates."""

from __future__ import annotations

import numpy as np

_KEYS = ("id", "parts", "banks", "front")


def _int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")  # noqa: TRY004 - use the same invalid-data exception for JSON and NumPy
    return int(value)


def _check_owners(array, name):
    if not isinstance(array, np.ndarray) or array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be a 2-D integer numpy array")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty")


def _parse_rows(rows, owners, label):
    if not isinstance(rows, (list, tuple)):
        raise ValueError(f"{label} must be a list of contact dicts")  # noqa: TRY004 - use the same invalid-data exception for JSON and NumPy
    h, w = owners.shape
    parsed = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or any(k not in row for k in _KEYS):
            raise ValueError(f"{label}[{i}] must be a dict with keys {_KEYS}")
        rid = _int(row["id"], f"{label}[{i}].id")
        if rid < 0 or rid in parsed:
            raise ValueError(f"{label}[{i}]: id {rid} must be non-negative and unique")
        parts = row["parts"]
        if not isinstance(parts, (list, tuple)) or len(parts) != 2:
            raise ValueError(f"{label}[{i}].parts must be a 2-item sequence")
        p0 = _int(parts[0], f"{label}[{i}].parts[0]")
        p1 = _int(parts[1], f"{label}[{i}].parts[1]")
        if p0 <= 0 or p1 <= 0 or p0 == p1:
            raise ValueError(f"{label}[{i}].parts must be two distinct positive surface ids")
        banks = row["banks"]
        if not isinstance(banks, (list, tuple)) or len(banks) != 2:
            raise ValueError(f"{label}[{i}].banks must be a 2-item sequence")
        coords = []
        for j, pt in enumerate(banks):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ValueError(f"{label}[{i}].banks[{j}] must be [x, y]")
            x = _int(pt[0], f"{label}[{i}].banks[{j}][0]")
            y = _int(pt[1], f"{label}[{i}].banks[{j}][1]")
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError(f"{label}[{i}].banks[{j}] {(x, y)} is outside {w}x{h}")
            coords.append((x, y))
        for j, (part, (x, y)) in enumerate(zip((p0, p1), coords, strict=True)):
            actual = int(owners[y, x])
            if actual != part:
                raise ValueError(
                    f"{label}[{i}] id={rid}: bank[{j}] {(x, y)} has owner {actual}, expected {part}"
                )
        raw_front = row["front"]
        front = None if raw_front is None else _int(raw_front, f"{label}[{i}].front")
        if front is not None and front not in (p0, p1):
            raise ValueError(f"{label}[{i}] id={rid}: front {front} is not in parts {(p0, p1)}")
        if "back" in row:
            raw_back = row["back"]
            back = None if raw_back is None else _int(raw_back, f"{label}[{i}].back")
            expected_back = None if front is None else (p1 if front == p0 else p0)
            if back != expected_back:
                raise ValueError(f"{label}[{i}] id={rid}: back {back} disagrees with front {front}")
        parsed[rid] = {
            "pairs": frozenset(((p0, coords[0]), (p1, coords[1]))),
            "front": front,
        }
    return parsed


def validate_orders(before, after, original_owners, revised_owners) -> dict:
    """Validate direct contact order preservation between original and revised owner maps."""
    _check_owners(original_owners, "original_owners")
    _check_owners(revised_owners, "revised_owners")
    if original_owners.shape != revised_owners.shape:
        raise ValueError(f"revised_owners shape {revised_owners.shape} differs from {original_owners.shape}")
    old_map = _parse_rows(before, original_owners, "before")
    new_map = _parse_rows(after, revised_owners, "after")

    known = retained = retired = resolved = 0
    problems = []
    for rid, old in old_map.items():
        unchanged = all(int(revised_owners[y, x]) == part for part, (x, y) in old["pairs"])
        new = new_map.get(rid)
        was_known = old["front"] is not None
        if was_known:
            known += 1
        if unchanged:
            if new is None:
                problems.append(f"contact {rid} disappeared while its bank owners did not change")
            elif new["pairs"] != old["pairs"]:
                problems.append(f"contact {rid} changed banks or parts while its old banks did not change")
            elif was_known:
                if new["front"] != old["front"]:
                    problems.append(
                        f"contact {rid} changed known front from {old['front']} to {new['front']}"
                    )
                else:
                    retained += 1
            elif new["front"] is not None:
                resolved += 1
        else:
            if new is not None:
                problems.append(f"contact {rid} reused a retired id after bank ownership changed")
            elif was_known:
                retired += 1

    if problems:
        raise ValueError("; ".join(problems))

    new_contacts = sum(1 for rid in new_map if rid not in old_map)
    return {
        "known": int(known),
        "retained": int(retained),
        "retired": int(retired),
        "resolved": int(resolved),
        "new_contacts": int(new_contacts),
    }
