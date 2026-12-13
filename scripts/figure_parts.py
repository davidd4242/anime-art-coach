"""Automatic figure parsing using AnimeSeg, native paint boundaries and projected limbs."""

from __future__ import annotations

import arm_pose
import cv2
import form_pose
import numpy as np
from studio_grid import PART_NAMES

# AnimeSeg v3 channels 4..9 are kept inside the face guard. 10 and 11 are
# often interchanged on detached sleeves, so geometric checks precede that split.
KINDS = {
    0: "unassigned",
    1: "arm",
    2: "face",
    3: "hair",
    **{k: "face" for k in range(4, 10)},
    10: "dress",
    11: "garment",
}
PART = {n: i for i, n in enumerate(PART_NAMES)}
PART["arm"] = PART_NAMES.index("arm")
PART["leg"] = PART_NAMES.index("leg")


def _pair(session, rgb, box):
    """Two opposite views of a crop. Undo the transform at pixel centres."""
    h, w = rgb.shape[:2]
    x, y, a, b = box
    # Do not allocate a square at source resolution on tall, narrow canvases.
    scale = max(a, b) / 768
    if min(a, b) <= 0:
        raise ValueError("Empty part crop")
    if x >= 0 and y >= 0 and x + a <= w and y + b <= h:
        image = cv2.resize(rgb[y : y + b, x : x + a], (768, 768), interpolation=cv2.INTER_AREA)
        roi = np.s_[:, :]
    else:
        left, top, r, end = max(x, 0), max(y, 0), min(x + a, w), min(y + b, h)
        x0, y0, x1, y1 = map(
            round, ((left - x) / scale, (top - y) / scale, (r - x) / scale, (end - y) / scale)
        )
        x1, y1 = max(x0 + 1, x1), max(y0 + 1, y1)
        roi = np.s_[y0:y1, x0:x1]
        image = np.full((768, 768, 3), 238, np.uint8)
        image[roi] = cv2.resize(rgb[top:end, left:r], (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        x, y, a, b = left, top, r - left, end - top
    z = (image.astype(np.float32) - np.float32([123.675, 116.28, 103.53])) / np.float32(
        [58.395, 57.12, 57.375]
    )
    for flip in (False, True):
        data = z[:, ::-1] if flip else z
        output = session.run(None, {session.get_inputs()[0].name: data.transpose(2, 0, 1)[None]})[0][0]
        if output.shape != (768, 768) or output.min() < 0 or output.max() > 11:
            raise ValueError("Unexpected illustration parser output")
        if flip:
            output = output[:, ::-1]
        label = np.zeros((h, w), np.uint8)
        label[y : y + b, x : x + a] = cv2.resize(
            np.uint8(output[roi]), (a, b), interpolation=cv2.INTER_NEAREST_EXACT
        )
        yield label


def views(plate, visible, model):
    import onnxruntime as ort

    rgb = np.asarray(plate)
    h, w = visible.shape
    x, y, a, b = cv2.boundingRect(np.uint8(visible))
    if min(a, b) < 32:
        return []
    edge = max(a, b)
    bounds = [
        (0, 0, w, h),
        (x + (a - edge) // 2, y + (b - edge) // 2, edge, edge),
        (x, y, a, b),
        (x, y, a, min(b, round(a * 1.18))),
    ]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.log_severity_level = 3
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    return [image for box in bounds for image in _pair(session, rgb, box)]


def fuse(maps, visible):
    """Combine competing predictions without averaging class IDs or crossing alpha."""
    votes = {name: np.zeros(visible.shape, np.uint8) for name in (1, 2, 3, 10, 11)}
    for v in maps:
        votes[2] += (v == 2) | ((v >= 4) & (v <= 9))
        for k in (1, 3, 10, 11):
            votes[k] += v == k
    out = np.zeros(visible.shape, np.uint8)
    count = np.zeros_like(out)
    for k in (2, 3, 1, 10, 11):
        pick = (votes[k] > count) & visible
        out[pick] = k
        count[pick] = votes[k][pick]
    both = votes[10] + votes[11]
    # A garment wins against isolated false hand detections or background noise.
    merge = (both > count) & visible
    out[merge] = np.where(votes[10][merge] >= votes[11][merge], 10, 11)
    count[merge] = both[merge]
    # Fill only narrow inter-view dropouts on visible edges.
    hole = (out == 0) & visible
    if hole.any() and count.any():
        d, nearest = cv2.distanceTransformWithLabels(
            np.uint8(count == 0), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        values = np.zeros(int(nearest.max()) + 1, np.uint8)
        values[nearest[count > 0]] = out[count > 0]
        small = hole & (d <= max(3, min(visible.shape) * 0.009))
        out[small] = values[nearest[small]]
    return out, count, votes


def _segment_distance(xy, a, b):
    v = b - a
    t = np.sum((xy - a) * v, axis=1) / max(1, float(np.sum(v * v)))
    distance = np.linalg.norm(xy - (a + v * np.clip(t, 0, 1)[:, None]), axis=1)
    return distance, t


def _sleeve_score(points, chain, span):
    """Require a broad, laterally separated field on a physically supported arm."""
    shoulder, elbow, wrist = chain
    upper, u = _segment_distance(points, shoulder, elbow)
    lower, v = _segment_distance(points, elbow, wrist)
    core = np.minimum(upper, lower)
    contact = np.linalg.norm(points - elbow, axis=1)
    fraction = float(np.mean(core < 0.43 * span))
    if fraction < 0.54 or np.percentile(contact, 4) > 0.53 * span:
        return 0.0
    if (
        np.mean((lower < 0.30 * span) & (v > 0.05)) < 0.08
        and np.mean((upper < 0.28 * span) & (u > 0.2)) < 0.15
    ):
        return 0.0
    return fraction


def _surfaces(rgb, cloth, depth, ink, span):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0.6)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    core = cloth & (ink < 0.12)
    core &= cv2.dilate(g, kernel) - cv2.erode(g, kernel) < 46
    core &= cv2.dilate(depth, kernel) - cv2.erode(depth, kernel) < 0.060
    r = int(np.clip(round(0.028 * span), 3, 14))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.connectedComponentsWithStats(cv2.morphologyEx(np.uint8(core), cv2.MORPH_OPEN, kernel))


def _cloth_parts(rgb, labels, eligible, depth, ink, pose, frame):
    center, span = frame
    joints = pose["joints"]
    hip_y = np.mean([joints[s + "_hip"]["xy"][1] for s in ("left", "right")])
    _n, cc, stats, _ = _surfaces(rgb, eligible, depth, ink, span)
    radius = max(3, round(0.022 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    pieces = []
    assignments = np.zeros_like(labels)
    for i in np.argsort(-stats[:, 4]):
        x, y, w, h, area = map(int, stats[i])
        if not i or area < 0.035 * span**2 or max(w, h) < 0.30 * span or y > hip_y + 0.72 * span:
            continue
        sy, sx = np.s_[max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius]
        region = cc[sy, sx] == i
        yy, xx = np.nonzero(region)
        stride = max(1, area // 2400)
        xy = np.column_stack((xx[::stride] + sx.start, yy[::stride] + sy.start))
        part = None
        reason = {}
        for side in ("left", "right"):
            limb = [joints.get(side + "_" + k) for k in ("shoulder", "elbow", "wrist")]
            if any(not p or p["status"] == "uncertain" for p in limb):
                continue
            chain = np.float64([p["xy"] for p in limb])
            direction = np.sign(chain[0, 0] - center[0])
            lateral = (xy[:, 0] - center[0]) * direction
            if np.median(lateral) < 0.43 * span or np.mean(lateral < 0.29 * span) > 0.18:
                continue
            score = _sleeve_score(xy, chain, span)
            if score:
                part = "sleeve"
                reason = {"arm": side, "arm_overlap": round(score, 3)}
                break
        if part is None and w > 1.22 * span and w > 2.3 * h and hip_y - 0.24 * span < y < hip_y + 0.68 * span:
            tone = rgb[sy, sx][region][::stride]
            if np.median(tone.min(axis=1)) > 179 and np.median(np.ptp(tone, axis=1)) < 30:
                part = "frill"
        if not part:
            continue
        # Recover narrow folds left out of the smooth interior without spilling
        # into hair, skin or other garments separated by a real gap.
        local = cv2.morphologyEx(np.uint8(region), cv2.MORPH_CLOSE, kernel)
        local = cv2.dilate(local, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0
        local &= eligible[sy, sx] & (assignments[sy, sx] == 0)
        assignments[sy, sx][local] = PART[part]
        pieces.append(dict(part=part, box=[x, y, x + w, y + h], core_pixels=area, **reason))
    labels[assignments > 0] = assignments[assignments > 0]
    return pieces


def _skin_parts(labels, semantic, frame, joints):
    """Keep tall leg regions. Do not project skin through separated stocking cutouts."""
    center, span = frame
    hip_y = np.mean([joints[s + "_hip"]["xy"][1] for s in ("left", "right")])
    mask = semantic == 1
    labels[mask] = PART["arm"]
    labels[
        mask
        & (np.arange(mask.shape[0])[:, None] < center[1] - 0.06 * span)
        & (np.abs(np.arange(mask.shape[1])[None, :] - center[0]) < 0.265 * span)
    ] = PART["neck"]
    n, ids, stats, _ = cv2.connectedComponentsWithStats(np.uint8(mask))
    lower = np.arange(labels.shape[0])[:, None] > hip_y
    labels[mask & lower] = PART["ornament"]
    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])
        if y + h < hip_y or h < 0.29 * span or area < 0.04 * span**2:
            continue
        # Only a skin component supported near a knee or upper leg is retained.
        knee = min(
            (p["xy"] for k, p in joints.items() if k.endswith("_knee") and p["status"] == "projected"),
            key=lambda pt: abs(pt[0] - (x + w / 2)),
            default=None,
        )
        if knee is None or y > knee[1] + span * 0.12 or abs(x + w / 2 - knee[0]) > span * 0.85:
            continue
        sl = np.s_[y : y + h, x : x + w]
        labels[sl][(ids[sl] == i) & lower[y : y + h]] = PART["leg"]
    # Broad clothing or ornaments below both knees belong to legwear.
    knees = [p["xy"][1] for k, p in joints.items() if k.endswith("_knee") and p["status"] == "projected"]
    if len(knees) == 2:
        below = np.arange(labels.shape[0])[:, None] > max(knees) + 0.23 * span
        labels[below & np.isin(labels, [PART["ornament"], PART["dress"]])] = PART["boot"]


def _ribbons(rgb, labels, frame, pose, ink):
    """Isolate the pale fabric around waist accessories, retaining jewellery and print."""
    center, span = frame
    hip = np.mean([pose["joints"][s + "_hip"]["xy"][1] for s in ("left", "right")])
    y = np.arange(labels.shape[0])[:, None]
    region = (labels == PART["ornament"]) & (y > center[1] + 0.55 * span) & (y < hip + 0.15 * span)
    n, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(region))
    for i in range(1, n):
        x, t, w, h, area = map(int, stats[i])
        if area < 0.07 * span**2 or w < 0.33 * span or h < 0.27 * span or abs(x + 0.5 * w - center[0]) > span:
            continue
        sl = np.s_[t : t + h, x : x + w]
        obj = cc[sl] == i
        fabric = (rgb[sl].min(2) > 188) & (np.ptp(rgb[sl], axis=2) < 60) & obj
        if fabric.sum() < area * 0.32:
            continue
        inside = fabric & (ink[sl] < 0.1)
        r = max(1, round(span * 0.009))
        open_mask = cv2.morphologyEx(np.uint8(inside), cv2.MORPH_OPEN, np.ones((r * 2 + 1,) * 2, np.uint8))
        k, lab, s, _ = cv2.connectedComponentsWithStats(open_mask)
        take = s[:, 4] > 0.006 * span**2
        take[0] = False
        cloth = cv2.dilate(np.uint8(take[lab]), np.ones((r * 2 + 1,) * 2, np.uint8)) > 0
        labels[sl][cloth & fabric] = PART["ribbon"]
    # A low-resolution parser can cut a white bow off at a pink stain. Recover
    # its connected, light interior without extending across line art.
    ring = labels == PART["ribbon"]
    if ring.any():
        eligible = np.isin(labels, [PART["dress"], PART["ribbon"], PART["ornament"]])
        eligible &= (rgb.min(2) > 171) & (np.ptp(rgb, axis=2) < 72) & (ink < 0.10)
        d = cv2.distanceTransform(np.uint8(~ring), cv2.DIST_L2, 5)
        eligible &= d < 0.14 * span
        k, components = cv2.connectedComponents(np.uint8(eligible))
        keep = np.bincount(components[ring], minlength=k) >= 0.0009 * span**2
        keep[0] = False
        labels[keep[components]] = PART["ribbon"]


def _enclosed_colour(rgb, semantic, ink):
    """Rejoin a mislabelled stripe only if both ends already continue into hair."""
    hair = semantic == 3
    size = min(semantic.shape)
    count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(semantic == 11))
    radius = max(3, round(0.004 * size))
    changed = 0
    for k in range(1, count):
        x, y, w, h, n = map(int, stats[k])
        if not 0.00014 * size**2 < n < 0.012 * size**2 or h < 1.28 * w:
            continue
        sl = np.s_[max(0, y - radius) : y + h + radius, max(0, x - radius) : x + w + radius]
        mark = cc[sl] == k
        border = (cv2.dilate(np.uint8(mark), np.ones((5, 5), np.uint8)) > 0) & ~mark
        if not border.any() or hair[sl][border].mean() < 0.94 or (ink[sl][mark] > 0.08).mean() > 0.25:
            continue
        colour = rgb[sl].astype(np.float32)
        mid = np.median(colour[mark], axis=0)
        matches = (np.max(abs(colour - mid), axis=2) < 32) & hair[sl]
        distance = cv2.distanceTransform(np.uint8(~matches), cv2.DIST_L2, 5)
        at = np.where(mark)[0]
        above = np.arange(mark.shape[0])[:, None] < np.percentile(at, 30)
        below = np.arange(mark.shape[0])[:, None] > np.percentile(at, 70)
        if all((distance[mark & q] <= radius).mean() > 0.46 for q in (above, below)):
            semantic[sl][mark] = 3
            changed += n
    return changed


def classify(plate, visible, ink, depth, raw, pose):
    """Infer a source-sized part atlas without reading a human guide."""
    semantic, count, votes = fuse(raw, visible)
    _enclosed_colour(np.asarray(plate), semantic, ink)
    labels = np.zeros_like(semantic)
    for k, name in ((1, "arm"), (2, "face"), (3, "hair"), (10, "dress"), (11, "ornament")):
        labels[semantic == k] = PART[name]
    confidence = np.where(
        count >= 4, 0.92, np.where(count >= 2, 0.76, np.where(count > 0, 0.56, 0.48))
    ).astype(np.float32)
    frame = arm_pose.shoulder_frame(pose["joints"])
    pieces = []
    if frame:
        _skin_parts(labels, semantic, frame, pose["joints"])
        cloth = (votes[10] + votes[11] >= max(2, round(0.40 * len(raw)))) & (semantic >= 10)
        pieces = _cloth_parts(np.asarray(plate), labels, cloth, depth, ink, pose, frame)
        _ribbons(np.asarray(plate), labels, frame, pose, ink)
    arm_pose.update_occlusion(pose, labels, PART_NAMES)
    return labels, confidence, semantic, count, pieces


def parse(plate, visible, ink, depth, models, grid):
    raw = views(plate, visible, models["anime_parts"])
    first = raw[0].copy() if raw else np.zeros(visible.shape, np.uint8)
    first[~visible] = 0
    pose = form_pose.body(plate, models["anime_pose"], visible, grid, first, KINDS, illustrated=True)
    arm_pose.refine(pose, plate, models["anime_pose"], first, grid)
    labels, conf, sem, count, pieces = classify(plate, visible, ink, depth, raw, pose)
    return labels, conf, sem, count, pose, {"views": len(raw), "surfaces": pieces}
