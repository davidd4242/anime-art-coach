"""Projected membrane hypotheses on visible cloth only.

A single illustration gives neither a rest shape nor actual textile parameters.
Use small-strain, plane-stress triangles as a *virtual loading experiment*.
Ridges are unoriented lines perpendicular to the main contraction. These
proposals do not constitute annotations, calibrated forces, or edit masks.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

POISSON = 0.30
# Tilt gravity in the image plane and vary the bend-load approximation.
LOADS = ((0.0, 1.0), (-15.0, 1.0), (15.0, 1.0), (0.0, 0.5), (0.0, 1.5))


def strain_operators(vertices, triangles):
    """Constant-strain triangles. The final Voigt component is engineering shear."""
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    double = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    if not np.isfinite(double).all() or np.any(np.abs(double) < 1e-12):
        raise ValueError("Degenerate cloth triangle")
    v = np.stack([b - c, c - a, a - b], axis=1) / double[:, None, None]
    B = np.zeros((len(a), 3, 6))
    B[:, 0, ::2] = B[:, 2, 1::2] = v[:, :, 1]
    B[:, 1, 1::2] = B[:, 2, ::2] = -v[:, :, 0]
    return B, np.abs(double) * 0.5


def principal(strain):
    """Return doubled ridge angles, principal strains and directional stability.

    Collapsing compression to a non-oriented line prevents 180° sign flips.
    Reject near-isotropic compression and pure dilation instead of inventing
    a direction in a flat or unsupported region.
    """
    xx, yy, shear = np.moveaxis(np.asarray(strain, dtype=float), -1, 0)
    spread = np.hypot(xx - yy, shear)
    low = (xx + yy - spread) / 2
    high = (xx + yy + spread) / 2
    axis = np.stack([xx - yy, shear], axis=-1) / np.maximum(1e-12, spread[..., None])
    separation = np.clip(spread / (np.abs(low) + np.abs(high) + 1e-12), 0, 1)
    reliable = (low < -1e-10) & (separation > 0.16) & (spread > 1e-10)
    return np.where(reliable[..., None], axis, 0.0), low, high, separation


def effective_gravity(acceleration, tilt=0.0):
    """Acceleration of the translating support frame, expressed in g, x right/y down."""
    frame = np.asarray(acceleration, float)
    if frame.shape != (2,) or not np.isfinite(frame).all():
        raise ValueError("Use two finite support acceleration components in g")
    angle = np.deg2rad(tilt)
    return np.array([np.sin(angle), np.cos(angle)]) - frame


def solve(
    vertices,
    triangles,
    clamps,
    pairs=(),
    *,
    tractions=(),
    poisson=POISSON,
    loads=LOADS,
    acceleration=(0.0, 0.0),
):
    """Solve K u = f with fixed material points, separate loads, and no tethers."""
    xy = np.asarray(vertices, float)
    cells = np.asarray(triangles, int)
    constrained = np.unique(np.asarray(clamps, int))
    if len(constrained) < 2 or np.ptp(xy[constrained], axis=0).max() <= 1e-8:
        raise ValueError("Two distinct supported vertices are required")
    if not -1.0 < poisson < 0.5 or not len(cells):
        raise ValueError("Invalid membrane parameters")
    B, area = strain_operators(xy, cells)
    n = 2 * len(vertices)
    indices = (2 * cells[:, :, None] + np.arange(2)).reshape(-1, 6)
    # Unit Young modulus and thickness. Only the strain directions are used.
    D = np.array([[1, poisson, 0], [poisson, 1, 0], [0, 0, (1 - poisson) * 0.5]]) / (1 - poisson**2)
    local = (B.transpose(0, 2, 1) @ D @ B) * area[:, None, None]
    row, col = np.broadcast_arrays(indices[:, :, None], indices[:, None, :])
    K = coo_matrix((local.ravel(), (row.ravel(), col.ravel())), shape=(n, n)).tocsc()
    free = np.ones((len(xy), 2), bool)
    free[constrained] = False
    free = np.flatnonzero(free.ravel())
    if not len(free):
        raise ValueError("No free cloth vertices")
    mass = np.bincount(cells.ravel(), np.repeat(area / 3, 3), minlength=len(xy))
    bend = np.zeros_like(xy)
    for i, j, strength in pairs:
        chord = xy[j] - xy[i]
        distance = np.linalg.norm(chord)
        if distance <= 1e-10 or strength < 0:
            raise ValueError("Invalid bend couple")
        force = mass.sum() * strength * chord / distance
        bend[i] += force
        bend[j] -= force
    for i, load in tractions:
        bend[i] += mass.sum() * np.asarray(load)

    def force_for(body, gain):
        return (mass[:, None] * body + gain * bend).ravel() * 0.01

    load_cases = [force_for(effective_gravity(acceleration, tilt), gain) for tilt, gain in loads]
    if np.any(acceleration):
        # Check both stronger and weaker acceleration, independent of the
        # gravity-tilt and localized joint/hand-load perturbations.
        load_cases.extend(
            force_for(effective_gravity(np.asarray(acceleration) * gain), 1.0) for gain in (0.65, 1.35)
        )
    force = np.column_stack(load_cases)
    u = np.zeros_like(force)
    A = K[free][:, free]
    try:
        u[free] = splu(A).solve(force[free])
    except RuntimeError as exc:
        raise ValueError("Singular cloth panel") from exc
    relative = np.linalg.norm((K @ u - force)[free]) / max(1e-12, np.linalg.norm(force[free]))
    if not np.isfinite(relative) or relative > 1e-6:
        raise ValueError("Unbalanced or disconnected membrane")
    strain = (B @ u[indices]).transpose(0, 2, 1)
    return strain, relative


def summarize(strain):
    vector, low, high, separation = principal(strain)
    centre = vector[:, 0]
    valid = np.linalg.norm(centre, axis=1) > 0.5
    agreement = (vector * centre[:, None, :]).sum(2)
    # Losing compression under a perturbation also counts against robustness.
    angle = 0.5 * np.rad2deg(np.arccos(np.clip(agreement, -1, 1)))
    worst = angle.max(1)
    compression = np.maximum(-low[:, 0], 0)
    normalizer = max(1e-10, float(np.percentile(compression, 70)))
    confidence = separation[:, 0] * np.minimum(1, compression / (0.30 * normalizer))
    confidence *= np.clip(1 - worst / 45, 0, 1)
    confidence[~valid | (worst > 30)] = 0
    return centre, confidence, worst, low[:, 0], high[:, 0]


def visible_cells(owners, step):
    """Every pixel in a retained square, including its border, must belong to one part."""
    if step < 1:
        raise ValueError("Invalid mesh spacing")
    h, w = owners.shape
    ys = np.arange(step // 2, h, step, dtype=int)
    xs = np.arange(step // 2, w, step, dtype=int)
    if len(xs) < 2 or len(ys) < 2:
        return np.zeros((0, 0), "u2"), xs, ys
    window = np.ones((step + 1, step + 1), "u1")
    sample = np.ix_(ys[:-1], xs[:-1])
    lo = cv2.erode(owners, window, anchor=(0, 0))[sample]
    hi = cv2.dilate(owners, window, anchor=(0, 0))[sample]
    return np.where(lo == hi, lo, 0), xs, ys


def panels(owners, step, minimum=10):
    grid, x, y = visible_cells(owners, step)
    for part in np.unique(grid):
        if not part:
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(grid == part), connectivity=4)
        for j in range(1, n):
            if stats[j, 4] < minimum:
                continue
            b, a = np.nonzero(cc == j)
            corner = b * len(x) + a
            ids = corner[:, None] + [0, 1, 1 + len(x), len(x)]
            unique, inverse = np.unique(ids.ravel(), return_inverse=True)
            vertices = np.column_stack([x[unique % len(x)], y[unique // len(x)]])
            squares = inverse.reshape(-1, 4)
            swap = (a + b) % 2 == 1
            squares[swap] = np.roll(squares[swap], -1, axis=1)
            tri = squares[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            yield int(part), vertices, tri


def nearest(xy, point):
    d2 = np.square(xy - point).sum(1)
    j = int(d2.argmin())
    return j, float(np.sqrt(d2[j]))


def bend_pairs(vertices, fixed, joints, height, step):
    """Opposite forces inside a projected flexion, proportional to relative shortening."""
    pairs = []
    details = []
    for side in ("left", "right"):
        names = [side + "_" + kind for kind in ("shoulder", "elbow", "wrist")]
        if any(name not in joints or joints[name]["state"] != "projected" for name in names):
            continue
        s, e, w = [np.asarray(joints[name]["xy"], float) for name in names]
        l1, l2 = np.linalg.norm(s - e), np.linalg.norm(w - e)
        if min(l1, l2) < 0.046 * height:
            continue
        closure = 1 - np.linalg.norm(s - w) / (l1 + l2)
        if closure < 0.045:
            continue
        if nearest(vertices, e)[1] > 0.033 * height:
            continue
        reach = 0.37 * min(l1, l2)
        i, da = nearest(vertices, e + (s - e) * reach / l1)
        j, db = nearest(vertices, e + (w - e) * reach / l2)
        if max(da, db) > min(0.045 * height, reach * 0.8) or i in fixed or j in fixed:
            continue
        if np.linalg.norm(vertices[i] - vertices[j]) < 2 * step:
            continue
        strength = min(0.65, closure * 1.35)
        pairs.append((i, j, strength))
        details.append(
            {
                "joint": names[1],
                "points": [vertices[i].tolist(), vertices[j].tolist()],
                "projected_shortening": round(float(closure), 4),
                "relative_load": round(float(strength), 4),
            }
        )
    return pairs, details


def _waist(vertices, joints, height, step):
    """Only suggest a waist where the cloth outline itself narrows near the trunk."""
    names = [side + "_" + joint for joint in ("shoulder", "hip") for side in ("left", "right")]
    if any(joints.get(k, {}).get("state") not in ("projected", "occluded") for k in names):
        return []
    a, b, c, d = [np.float64(joints[k]["xy"]) for k in names]
    top, bottom = (a + b) * 0.5, (c + d) * 0.5
    dy = bottom[1] - top[1]
    if dy < 0.1 * height or not min(vertices[:, 1]) < top[1] + dy * 0.48 < max(vertices[:, 1]):
        return []
    span = np.linalg.norm(a - b)
    if span < 0.05 * height:
        return []
    rows = []
    for y in np.unique(vertices[:, 1]):
        u = (y - top[1]) / dy
        if not 0.12 < u < 1.2:
            continue
        centre = (1 - u) * top[0] + u * bottom[0]
        xs = vertices[vertices[:, 1] == y, 0]
        xs = xs[abs(xs - centre) < 1.3 * span]
        if len(xs) < 6 or xs[0] >= centre - 0.13 * span or xs[-1] <= centre + 0.13 * span:
            continue
        # Side sleeves separated by air must not set the width of the bodice.
        spans = np.split(xs, np.flatnonzero(np.diff(xs) > 3 * step) + 1)
        trunk = max(spans, key=lambda z: len(z) / (1 + abs(np.median(z) - centre) / span))
        if len(trunk) < 5 or not trunk[0] < centre < trunk[-1]:
            continue
        rows.append((y, float(np.ptp(trunk)), trunk[0], trunk[-1], u))
    if len(rows) < 7:
        return []
    ys, widths, left, right, progress = np.array(rows).T
    candidates = []
    for i, y in enumerate(ys):
        if not 0.36 <= progress[i] <= 0.85:
            continue
        window = abs(ys - y) < max(0.05 * dy, step * 1.6)
        above = (ys < y - 0.09 * dy) & (ys > y - 0.36 * dy)
        below = (ys > y + 0.11 * dy) & (ys < y + 0.38 * dy)
        if min(above.sum(), below.sum(), window.sum()) < 2:
            continue
        waist = np.median(widths[window])
        contrast = min(np.median(widths[above]), np.median(widths[below])) / waist
        if contrast > 1.10 and abs(waist - widths[i]) < step * 3:
            candidates.append((contrast, i))
    if not candidates:
        return []
    _, i = max(candidates)
    return [[(1 - u) * left[i] + u * right[i], ys[i]] for u in (0.18, 0.82)]


def _waist_contacts(vertices, part, joints, owners, families, step):
    """Find upper hems touching a continuous waistband near the torso."""
    shoulders = [
        row["xy"] for n, row in joints.items() if n.endswith("_shoulder") and row["state"] == "projected"
    ]
    hips = [row["xy"] for n, row in joints.items() if n.endswith("_hip") and row["state"] == "projected"]
    if not shoulders or len(hips) != 2 or np.ptp(vertices[:, 0]) < 0.085 * max(owners.shape):
        return []
    y0 = np.mean(shoulders, axis=0)[1]
    y1 = np.mean(hips, axis=0)[1]
    if y1 - y0 < 8 * step:
        return []
    x0, x1 = sorted([p[0] for p in hips])
    lo = y0 + 0.18 * (y1 - y0)
    hi = y1 + 0.06 * (y1 - y0)
    points = []
    for x in np.unique(vertices[:, 0]):
        if not x0 - 6 * step <= x <= x1 + 6 * step:
            continue
        y = vertices[vertices[:, 0] == x, 1].min()
        if not lo <= y <= hi:
            continue
        above = owners[max(0, y - 5 * step) : y, x]
        foreign = above[above != part]
        if len(foreign) and families.get(int(foreign[-1])) in ("trim", "cloth"):
            points.append([x, y])
    if len(points) < 3:
        return []
    groups = np.split(
        np.array(points), np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > step * 2.5) + 1
    )
    return [chunk[len(chunk) // 2].tolist() for chunk in groups if len(chunk) >= 3]


def _hand_loads(vertices, fixed, joints, owners, families, step):
    """A possible sideways pull needs contact near an observed forearm extension."""
    scale = max(owners.shape)
    pulls = []
    details = []
    for side in ("left", "right"):
        names = [side + "_elbow", side + "_wrist"]
        if any(joints.get(n, {}).get("state") != "projected" for n in names):
            continue
        elbow, wrist = [np.array(joints[n]["xy"], float) for n in names]
        span = np.linalg.norm(wrist - elbow)
        if span < 0.05 * scale:
            continue
        direction = (wrist - elbow) / span
        tip = wrist + direction * min(0.044 * scale, 0.36 * span)
        distance = np.linalg.norm(vertices - tip, axis=1)
        for i in np.argsort(distance):
            if distance[i] > 0.031 * scale:
                break
            if i in fixed or (vertices[i] - wrist) @ direction <= 0:
                continue
            x, y = vertices[i]
            neighbourhood = owners[
                max(0, y - 3 * step) : y + 3 * step + 1, max(0, x - 3 * step) : x + 3 * step + 1
            ]
            touch = sum(
                count
                for p, count in zip(*np.unique(neighbourhood, return_counts=True), strict=True)
                if families.get(p) == "arm"
            )
            if touch < 0.06 * neighbourhood.size:
                continue
            axis = vertices[i] - vertices.mean(0)
            if np.linalg.norm(axis) < 0.075 * scale or abs(axis[0]) < 0.55 * np.linalg.norm(axis):
                continue
            load = 0.36 * axis / np.linalg.norm(axis)
            pulls.append((int(i), load))
            details.append(
                {"at": vertices[i].tolist(), "basis": side + "_hand_contact", "load": load.round(5).tolist()}
            )
            break
    return pulls, details


def support_points(vertices, part, name, joints, geometry, owners, cloth, step, families):
    """Project support hypotheses onto this panel. No crease observations are inputs."""
    height = max(owners.shape)
    points = []

    def add(xy, label, limit):
        i, gap = nearest(vertices, xy)
        if gap > limit or any(np.linalg.norm(vertices[i] - vertices[j]) < 2 * step for j, _ in points):
            return
        points.append((i, label))

    is_sleeve = name == "sleeve"
    if is_sleeve:
        for pin in geometry["pins"].values():
            if pin.get("part_id") == part and pin["origin"] == "silhouette":
                add(pin["at"], "narrow_sleeve", 0.04 * height)
    for joint, item in joints.items():
        if item["state"] != "projected":
            continue
        if joint.endswith("_shoulder") and name in ("dress", "bodice", "sleeve", "collar", "top", "scarf"):
            add(item["xy"], joint, 0.071 * height)
        elif is_sleeve and joint.endswith("_wrist"):
            add(item["xy"], joint, 0.033 * height)
        elif joint.endswith("_hip") and name in ("skirt", "pants", "apron"):
            add(item["xy"], joint, 0.056 * height)
    if name in ("dress", "bodice", "skirt", "apron"):
        for p in _waist_contacts(vertices, part, joints, owners, families, step):
            add(p, "waist_contact", step)
        waist = _waist(vertices, joints, height, step)
        for p in waist:
            # An observed attachment may refine a waist hypothesis; it
            # cannot by itself establish a pin in a freely hanging panel.
            attach = []
            for contact in geometry["contacts"]:
                if contact["state"] != "attachment" or contact["back"] != part:
                    continue
                xy = contact["banks"][contact["parts"].index(part)]
                if np.linalg.norm(np.subtract(xy, p)) < 0.023 * height:
                    attach.append(xy)
            if attach:
                add(
                    min(attach, key=lambda q: np.linalg.norm(np.subtract(q, p))),
                    "waist_attachment",
                    2.5 * step,
                )
            else:
                add(p, "waist_outline", 2 * step)
    # Contact with another piece of fabric near the upper edge. Do not
    # use a generic top clamp on islands with no such visual contact.
    if name == "frill" or not points:
        x, y = vertices.T
        top = y.min()
        v = y <= top + max(0.17 * np.ptp(y), 2 * step)
        for dx in np.unique(x[v]):
            i = np.flatnonzero(v & (x == dx))
            i = i[np.argmin(y[i])]
            above = owners[max(0, y[i] - 4 * step) : y[i], dx]
            other = above[above != part]
            if len(other) and int(other[-1]) in cloth:
                add(vertices[i], "upper_seam", step)
    # A single point has a free rotation mode. Pin a small visible patch,
    # not the entire top edge. Reject an intrinsically unsupported island.
    fixed = set()
    result = []
    for index, kind in points:
        members = np.flatnonzero(np.linalg.norm(vertices - vertices[index], axis=1) <= step * 1.15)
        fixed.update(members.tolist())
        result.append({"at": vertices[index].tolist(), "basis": kind, "clamped_vertices": len(members)})
    return sorted(fixed), result


def frame_hypothesis(vertices, pins, step, *, other_loads=False):
    """Compare the lean of a hanging outline to symmetric frame-acceleration trials.

    A drawing cannot determine motion. Require agreement of centroid drift
    and support-to-hem bearing. Do not infer inertia from internal marks,
    the estimated fold axes, or a held or elbow-compressed panel.
    """
    still = {"basis": "gravity_only", "acceleration_g": [0.0, 0.0]}
    if not pins or other_loads:
        return still
    xy = np.array([p["at"] for p in pins], float)
    origin = np.median(xy, axis=0)
    drop = vertices[:, 1].max() - origin[1]
    if drop < 8 * step or np.ptp(xy[:, 1]) > 0.32 * drop or np.ptp(xy[:, 0]) > 0.95 * drop:
        return still
    x, y = vertices.T
    levels = np.unique(y[(y > origin[1] + 0.10 * drop) & (y < origin[1] + 0.92 * drop)])
    centres = []
    for height in levels:
        xs = x[y == height]
        if len(xs) >= 3 and np.max(np.diff(xs)) <= step * 3:
            centres.append([np.median(xs), height])
    if len(centres) < max(7, 0.65 * len(levels)):
        return still
    u, v = np.array(centres).T
    # Robust median of widely spaced section slopes, independent of crop units.
    dv = v[:, None] - v
    span = dv > 0.25 * drop
    if span.sum() < 4:
        return still
    slopes = (u[:, None] - u)[span] / dv[span]
    slope = np.median(slopes)
    bearing = np.median((u[-3:] - origin[0]) / (v[-3:] - origin[1]))
    residual = np.median(np.abs(slopes - slope))
    if residual > 0.23 or slope * bearing <= 0 or abs(np.arctan(slope) - np.arctan(bearing)) > 0.36:
        return still
    target = 0.5 * (np.arctan(slope) + np.arctan(bearing))
    if not 0.18 < abs(target) < 1.04:
        return still
    values = np.array([0.0, -0.25, 0.25, -0.5, 0.5, -0.85, 0.85])
    loss = np.abs(np.arctan(-values) - target) + 0.13 * np.abs(values)
    idx = np.argmin(loss)
    if loss[0] - loss[idx] < 0.10:
        return still
    return {
        "basis": "outline_only_hypothesis",
        "acceleration_g": [float(values[idx]), 0.0],
        "lean_degrees": round(float(np.rad2deg(target)), 2),
        "sections": len(u),
        "slope_mad": round(float(residual), 4),
        "trials": [[float(a), round(float(b), 5)] for a, b in zip(values, loss, strict=True)],
    }


def project(owners, parts, landmarks, geometry, step=None, *, visible=None, acceleration=None):
    """Return compact native triangles with the load evidence that supports them."""
    cloth = {p["id"]: p["part"] for p in parts if p["family"] == "cloth"}
    families = {p["id"]: p["family"] for p in parts}
    if visible is None:
        visible = owners
    if acceleration is not None:
        effective_gravity(acceleration)
    height = max(owners.shape)
    step = step or max(2, round(height / 186))
    joints = landmarks["joints"]
    results = []
    fields = []
    offset = 0
    for part, vertices, tri in panels(owners, step):
        if part not in cloth:
            continue
        name = cloth[part]
        fixed, pins = support_points(vertices, part, name, joints, geometry, visible, cloth, step, families)
        entry = {
            "id": len(results) + 1,
            "part_id": part,
            "name": name,
            "supports": pins,
            "vertex_count": len(vertices),
            "triangles": len(tri),
            "stable": 0,
            "state": "unsupported",
        }
        results.append(entry)
        if len(fixed) < 2:
            continue
        pairs, bends = (
            bend_pairs(vertices, fixed, joints, height, step)
            if name in ("sleeve", "dress", "top")
            else ([], [])
        )
        pulls, grips = (
            _hand_loads(vertices, fixed, joints, visible, families, step)
            if name in ("dress", "skirt", "apron")
            else ([], [])
        )
        motion = (
            frame_hypothesis(vertices, pins, step, other_loads=bool(pairs or pulls))
            if acceleration is None
            else {
                "acceleration_g": np.asarray(acceleration, dtype=float).tolist(),
                "basis": "specified_hypothesis",
            }
        )
        motion["effective_g"] = effective_gravity(motion["acceleration_g"]).tolist()
        try:
            strain, error = solve(
                vertices / height, tri, fixed, pairs, tractions=pulls, acceleration=motion["acceleration_g"]
            )
        except ValueError as exc:
            entry.update(state="unresolved", reason=str(exc))
            continue
        vec, weight, angle, lo, hi = summarize(strain)
        entry.update(
            state="estimated",
            bends=bends,
            grips=grips,
            motion=motion,
            residual=error,
            first_triangle=offset,
            stable=int(np.sum(weight > 0.2)),
        )
        fields.append((vertices[tri], vec, weight, angle, lo, hi, np.full(len(tri), entry["id"], int)))
        offset += len(tri)
    if fields:
        table = [np.concatenate(columns) for columns in zip(*fields, strict=True)]
    else:
        table = (
            [np.empty((0, 3, 2), int), np.empty((0, 2))]
            + [np.empty(0) for _ in range(4)]
            + [np.empty(0, int)]
        )
    data = dict(
        zip(
            ("vertices", "axis2", "quality", "spread_deg", "strain_min", "strain_max", "panel_id"),
            table,
            strict=True,
        )
    )
    return results, data, step
