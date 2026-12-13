"""Optional single-figure body axes. All coordinates refer to the original canvas."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from detail_protection import file_digest
from PIL import ImageDraw, ImageFont
from studio_models import DEFAULT

URL = (
    "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
    "rtmpose-l_simcc-body7_pt-body7_420e-384x288-3f5a1437_20230504.zip"
)
ARCHIVE_SHA256 = "fed40dcfafdbadaebaa9681569f6594220313bd90f29d8ff039256076745f349"
MODEL_SHA256 = "62425affc6b9edba8f8a65f55f5e278fec5d905d0c90578e0f8503bdf3954587"
JOINTS = tuple(
    side + "_" + part
    for part in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")
    for side in ("left", "right")
)
BONES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7), (6, 8), (8, 10), (7, 9), (9, 11)]


def model_path(directory):
    path = Path(directory) / "pose.onnx"
    if not path.is_file():
        raise ValueError(f'Prepare the body model first: python scripts/form_pose.py "{directory}"')
    if file_digest(path) != MODEL_SHA256:
        raise ValueError(f"Pose model SHA-256 mismatch: {path.name}")
    return path


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "pose.onnx"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            archive = Path(tmp) / "model.zip"
            with urlopen(URL, timeout=180) as response, archive.open("xb") as dst:
                shutil.copyfileobj(response, dst)
            if file_digest(archive) != ARCHIVE_SHA256:
                raise ValueError("Bad pose package checksum")
            with ZipFile(archive) as z:
                (key,) = [k for k in z.namelist() if k.endswith("/end2end.onnx")]
                with z.open(key) as src, (Path(tmp) / "pose.onnx").open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                model_path(tmp).replace(target)
    print(f"Verified {model_path(directory)}")


def _votes(rgb, box, model):
    x, y, w, h = box
    center = np.float32([x + w * 0.5, y + h * 0.5])
    opts = model.get_inputs()[0]
    ny, nx = opts.shape[2:]
    results = []
    for pad in (0.97, 1.09, 1.25):
        scale = min(nx / w, ny / h) / pad
        matrix = np.array(
            [[scale, 0, nx * 0.5 - center[0] * scale], [0, scale, ny * 0.5 - center[1] * scale]], np.float32
        )
        view = cv2.warpAffine(rgb, matrix, (nx, ny), borderValue=(238, 238, 238))
        norm = (view.astype(np.float32) - np.float32([123.675, 116.28, 103.53])) / np.float32(
            [58.395, 57.12, 57.375]
        )
        u, v = model.run(None, {opts.name: np.stack([norm, norm[:, ::-1]]).transpose(0, 3, 1, 2)})
        if not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError("Nonfinite joint scores")
        peaks = np.stack((u.argmax(2) * nx / u.shape[2], v.argmax(2) * ny / v.shape[2]), -1)[:, 5:17]
        scores = np.minimum(u.max(2), v.max(2))[:, 5:17]
        peaks[1, :, 0] = nx - 1 - peaks[1, :, 0]
        pts = (peaks - [0.5 * nx, 0.5 * ny]) / scale + center
        batch = np.concatenate((pts, scores[..., None]), axis=-1)
        batch[1] = batch[1, np.arange(12) ^ 1]
        results.extend(batch)
    return np.stack(results)


def consensus(votes, box, grid, ids, names, *, illustrated=False):
    """Keep detector disagreement. A projection hidden by a sleeve cannot authorize paint."""
    scale = max(box[2:])
    points = {}
    for i, name in enumerate(JOINTS):
        samples = votes[:, i, :2]
        xy = np.median(samples, axis=0)
        x, y = map(int, np.rint(xy))
        score = float(np.median(votes[:, i, 2]))
        spread = float(np.percentile(np.linalg.norm(samples - xy, axis=1), 90))
        inside = 0 <= x < grid.width and 0 <= y < grid.height
        part = names.get(int(ids[y, x]), "unassigned") if inside else "outside"
        state = "projected"
        spread_limit, floor = (0.032, 0.57) if illustrated else (0.055, 0.41)
        if not inside or spread > spread_limit * scale or score < floor:
            state = "uncertain"
        elif (
            name.endswith("wrist")
            and part not in ("arm", "hand")
            or part in ("hair", "braid", "ornament", "face", "unassigned")
            and not name.endswith("hip")
        ):
            state = "occluded"
        points[name] = {
            "xy": [x, y],
            "cell": grid.locate(x, y) if inside else None,
            "status": state,
            "score": round(score, 4),
            "spread_p90_px": round(spread, 2),
            "under": part,
        }
    return points


def body(plate, model, support, grid, ids, names, *, illustrated=False):
    import onnxruntime as ort

    box = cv2.boundingRect(np.uint8(support))
    result = {
        "model": "RTMPose-L body7",
        "sha256": MODEL_SHA256,
        "source_box": box,
        "side": "COCO anatomical side, not screen side",
        "joints": {},
        "view_count": 0,
    }
    if illustrated:
        from illustration_models import MODELS

        result.update(model="Anime RTMPose-X v1", sha256=MODELS["anime_pose"][2])
    if min(box[2:]) < 48:
        result["reason"] = "insufficient subject area"
        return result
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model), opt, providers=["CPUExecutionProvider"])
    votes = _votes(np.asarray(plate.convert("RGB")), box, session)
    result.update(
        joints=consensus(votes, box, grid, ids, names, illustrated=illustrated), view_count=len(votes)
    )
    if illustrated:
        result["views_xy"] = np.round(votes[..., :2], 1).tolist()
        result["joint_order"] = list(JOINTS)
    return result


def pose_preview(plate, report):
    im = plate.copy()
    if not report["joints"]:
        return im
    d = ImageDraw.Draw(im, "RGBA")
    pen = max(2, round(min(plate.size) / 480))
    font = ImageFont.load_default(size=max(11, min(26, pen * 5)))
    points = [report["joints"][k] for k in JOINTS]
    for i, j in BONES:
        if any(points[q]["status"] not in ("projected", "inferred") for q in (i, j)):
            continue
        line = [tuple(points[q]["xy"]) for q in (i, j)]
        if any(points[q]["status"] == "inferred" for q in (i, j)):
            for t in np.arange(0.0, 1.0, 0.11):
                dash = [tuple(line[0] + np.subtract(line[1], line[0]) * u) for u in (t, min(1, t + 0.063))]
                d.line(dash, fill="#ffffff", width=pen + 3)
                d.line(dash, fill="#a5481f", width=pen)
            continue
        d.line(line, fill="#ffffff", width=pen + 3)
        d.line(line, fill="#006e76", width=pen)
    for name, pt in zip(JOINTS, points):
        if pt["cell"] is None or pt["status"] == "uncertain":
            continue
        x, y = pt["xy"]
        color = "#006e76" if pt["status"] == "projected" else "#986019"
        d.ellipse((x - 2 * pen, y - 2 * pen, x + 2 * pen, y + 2 * pen), fill=color, outline="white", width=2)
        title = name.replace("_", " ") + (" ?" if pt["status"] != "projected" else "")
        x0 = x - 3 * pen - font.getlength(title) if x < im.width / 2 else x + 3 * pen
        d.text(
            (max(1, min(x0, im.width - font.getlength(title) - 2)), y - font.size * 0.5),
            title,
            fill=color,
            font=font,
            stroke_width=2,
            stroke_fill="white",
        )
    return im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    try:
        fetch(parser.parse_args().directory)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
