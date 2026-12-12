"""Optional local anime face detection and eye windows in source coordinates."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from detail_protection import file_digest

EYE_MODELS = {
    "face": (
        "deepghs/anime_face_detection",
        "784dc4c0bb692351ddcdbe6131a050b17d3025d5",
        "fd860b650a4377046842c3cd80d01b0b408bdfbdb4acee5759630f82c6ef04a9",
    ),
    "eye_landmarks": (
        "hysts/anime-face-detector-hrnetv2",
        "9b3435248b26aeb82e2a8578fe9d86d5d57158af",
        "b0c4de2daac6b23cf9e52938bb12a309fb1b3e747d6502595cc5dd206c821c67",
    ),
}


def verified_files(directory):
    result = {}
    for name, (_, _, digest) in EYE_MODELS.items():
        path = Path(directory) / (name + ".onnx")
        if not path.is_file():
            raise ValueError(
                f"Missing {path}. Install the eye model pack or run tools/prepare_eye_models.py."
            )
        if file_digest(path) != digest:
            raise ValueError(f"SHA-256 mismatch: {path}")
        result[name] = path
    return result


def _session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def faces(rgb, network, side=768):
    """Keep coordinates reversible even when the letterbox rounds to odd sizes."""
    h, w = rgb.shape[:2]
    scale = side / max(h, w)
    a, b = max(1, round(w * scale)), max(1, round(h * scale))
    image = cv2.resize(rgb, (a, b), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    dx, dy = (side - a) // 2, (side - b) // 2
    plate = np.full((side, side, 3), 114, np.uint8)
    plate[dy : dy + b, dx : dx + a] = image
    pixels = (plate.astype(np.float32) / 255).transpose(2, 0, 1)[None]
    predictions = network.run(None, {"images": pixels})[0][0]
    if predictions.shape[0] == 5:
        predictions = predictions.T
    predictions = predictions[predictions[:, 4] > 0.48]
    if not len(predictions):
        return []
    boxes = predictions[:, :4].copy()
    boxes[:, :2] -= boxes[:, 2:] * 0.5
    boxes[:, :2] -= [dx, dy]
    boxes *= [w / a, h / b, w / a, h / b]
    keep = cv2.dnn.NMSBoxes(boxes.tolist(), predictions[:, 4].tolist(), 0.48, 0.38)
    result = []
    for i in keep:
        x, y, width, height = map(float, boxes[int(i)])
        if min(width, height) < 38 or not 0.51 < width / height < 1.8:
            continue
        if not 0 <= x + width / 2 < w or not 0 <= y + height / 2 < h:
            continue
        result.append((x, y, width, height, float(predictions[int(i), 4])))
    return sorted(result, key=lambda b: b[0])


def _predict(rgb, box, network):
    left, top, w, h, _ = box
    side = max(w, h) * 1.375
    mid = np.array([left + w / 2, top + h / 2])
    transform = np.eye(2, 3, dtype=np.float32) * (256 / side)
    transform[:, 2] = 128 - mid * (256 / side)
    tile = cv2.warpAffine(rgb, transform, (256, 256))
    tile = (tile.astype(np.float32) / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32(
        [0.229, 0.224, 0.225]
    )
    values = network.run(None, {"rgb": tile.transpose(2, 0, 1)[None]})[0][0]
    # Only the two six-point eyelid contours are used. Refine each maximum
    # with a 3x3 weighted centroid to reduce jumps during scaling.
    eyes = values[11:23]
    ys, xs = np.unravel_index(eyes.reshape(len(eyes), -1).argmax(1), eyes.shape[1:])
    points = []
    for heat, x, y in zip(eyes, xs, ys):
        low_x, low_y = max(x - 1, 0), max(y - 1, 0)
        weights = np.maximum(heat[low_y : y + 2, low_x : x + 2], 0)
        j, i = np.indices(weights.shape)
        px = low_x + float(np.sum(weights * i)) / max(float(weights.sum()), 1e-7)
        py = low_y + float(np.sum(weights * j)) / max(float(weights.sum()), 1e-7)
        points.append([*((np.array([px, py]) / 64 - 0.5) * side + mid), float(heat[y, x])])
    return np.array(points).reshape(2, 6, 3)


def eye_windows(pair, box, size):
    """Measure lid separation perpendicular to the face angle. A wink gets no pupil."""
    width, height = size
    xy = pair[:, :, :2]
    axis = xy[1].mean(0) - xy[0].mean(0)
    spacing = float(np.linalg.norm(axis))
    if not 0.20 * box[2] < spacing < 0.81 * box[2]:
        return []
    tangent = axis / spacing
    normal = np.array([-tangent[1], tangent[0]])
    results = []
    for pt, marks in zip(xy, pair):
        score = float(np.median(marks[:, 2]))
        span = float(np.ptp(np.sum(pt * tangent, axis=1)))
        if score < 0.42 or not 0.17 * spacing < span < 0.86 * spacing:
            continue
        gaps = np.sum((pt[3:] - pt[:3]) * normal, axis=1)
        aperture = float(np.median(gaps) / span)
        if aperture < -0.12 or aperture > 1.65:
            continue
        pad_x, pad_y = 0.18 * span, 0.21 * span
        x, y = np.floor(pt.min(0) - [pad_x, pad_y]).astype(int)
        r, b = np.ceil(pt.max(0) + [pad_x, pad_y]).astype(int)
        region = (max(0, int(x)), max(0, int(y)), min(width, int(r) + 1), min(height, int(b) + 1))
        if min(region[2] - region[0], region[3] - region[1]) < 12:
            continue
        results.append(
            {
                "box": region,
                "lid_ratio": round(aperture, 3),
                "landmark_peak": round(score, 3),
                "landmarks": np.round(pt, 2).tolist(),
                "closed_or_narrow": aperture < 0.18,
            }
        )
    return results


def locate(plate, files):
    rgb = np.asarray(plate.convert("RGB"))
    found = faces(rgb, _session(files["face"]))
    if not found:
        return []
    network = _session(files["eye_landmarks"])
    result = []
    for face_id, box in enumerate(found, 1):
        pair = _predict(rgb, box, network)
        for rec in eye_windows(pair, box, plate.size):
            rec.update(face_id=face_id, face_score=round(box[-1], 3))
            result.append(rec)
    return result


def draw_evidence(preview, records):
    from PIL import ImageDraw, ImageFont
    from studio_grid import badge

    picture = preview.copy()
    draw = ImageDraw.Draw(picture, "RGBA")
    font = ImageFont.load_default(size=max(10, min(24, picture.width // 65)))
    pen = max(1, round(picture.width / 820))
    for record in records:
        l, t, r, b = record["box"]
        color = "#167F76" if record["stability"]["state"] == "stable" else "#9D4762"
        draw.rectangle((l, t, r - 1, b - 1), outline=color, width=pen)
        for px, py in record.get("locator", {}).get("landmarks", []):
            draw.ellipse((px - pen, py - pen, px + pen, py + pen), fill=color)
        if "pupil_xy" in record and record["stability"]["state"] == "stable":
            px, py = record["pupil_xy"]
            radius = max(3, (r - l) * 0.065)
            draw.ellipse((px - radius, py - radius, px + radius, py + radius), outline="#78FBD6", width=pen)
        badge(draw, l, max(0, t - font.size - 11), record["grid"], font)
    return picture
