"""Pinned local ONNX assets for studio.py. Only this module's CLI downloads."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import cv2
import numpy as np
from detail_protection import file_digest
from PIL import Image

DEFAULT = Path(__file__).resolve().parents[1] / "models" / "studio"
MODELS = {
    "depth": (
        "onnx-community/depth-anything-v2-small",
        "4472b7362082ad9968fee890ca0f1e5aca36b93d",
        "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
    ),
    "parts": (
        "Xenova/segformer_b2_clothes",
        "cb6ac44e641faa309f29561c1afe08d87ef52631",
        "12aee5578c95cd43706062d9a37e7359b320c147c92c437681c730a580716ef4",
    ),
}
# ATR labels. Merge left/right later; model handedness can flip on mirrored art.
LABELS = (
    "background",
    "hat",
    "hair",
    "eyewear",
    "top",
    "skirt",
    "pants",
    "dress",
    "belt",
    "shoe",
    "shoe",
    "face",
    "leg",
    "leg",
    "arm",
    "arm",
    "bag",
    "scarf",
)


def verified(directory, key):
    path = Path(directory) / (key + ".onnx")
    if not path.is_file():
        raise ValueError(f'Missing {path}. Run python scripts/studio_models.py "{directory}" first.')
    if file_digest(path) != MODELS[key][2]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for key, (repo, revision, digest) in MODELS.items():
        path = directory / (key + ".onnx")
        if not path.exists():
            url = f"https://huggingface.co/{repo}/resolve/{revision}/onnx/model.onnx"
            print(f"Downloading {repo} ...", flush=True)
            with NamedTemporaryFile(dir=directory, delete=False) as handle:
                temp = Path(handle.name)
            try:
                with urlopen(url, timeout=120) as response, temp.open("wb") as out:
                    for chunk in iter(lambda: response.read(1 << 20), b""):
                        out.write(chunk)
                if file_digest(temp) != digest:
                    raise ValueError(f"Invalid download: {repo}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
        print(f"Verified {verified(directory, key)}")


def predict(path, rgb, size, resample):
    import onnxruntime as ort

    pixels = np.asarray(rgb.resize(size, resample), np.float32) / 255
    pixels -= np.float32([0.485, 0.456, 0.406])
    pixels /= np.float32([0.229, 0.224, 0.225])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    result = session.run(None, {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0][0]
    if not np.isfinite(result).all():
        raise ValueError(f"Nonfinite output from {path.name}")
    return result


def depth(path, rgb, visible):
    """Relative inverse depth, 0 outside the subject. Do not compare between files."""
    # Preserve aspect ratio and multiples of 14, with a bound on transformer tokens.
    scale = min(518 / min(rgb.size), 980 / max(rgb.size))
    size = tuple(14 * max(1, round(n * scale / 14)) for n in rgb.size)
    plane = predict(path, rgb, size, Image.Resampling.BICUBIC)
    plane = cv2.resize(plane, rgb.size, interpolation=cv2.INTER_CUBIC)
    if not visible.any():
        return np.zeros_like(plane)
    low, high = np.percentile(plane[visible], [0.5, 99.5])
    plane = np.clip((plane - float(low)) / max(float(high - low), 1e-6), 0, 1)
    plane[~visible] = 0
    return plane


def parts(path, rgb, visible):
    """Resize logits before argmax. Accumulate softmax without a full HxWx18 copy."""
    logits = predict(path, rgb, (512, 512), Image.Resampling.BILINEAR)
    best = np.full(visible.shape, -np.inf, np.float32)
    mass = np.zeros_like(best)
    labels = np.zeros(visible.shape, np.uint8)
    for i, small in enumerate(logits):
        score = cv2.resize(small, rgb.size, interpolation=cv2.INTER_LINEAR)
        labels[score > best] = i
        peak = np.maximum(best, score)
        mass = mass * np.exp(best - peak) + np.exp(score - peak)
        best = peak
    labels[~visible] = 0
    return labels, 1 / mass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=DEFAULT)
    try:
        fetch(parser.parse_args().directory)
    except (OSError, ValueError) as err:
        parser.exit(1, f"{err}\n")
