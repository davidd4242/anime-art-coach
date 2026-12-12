# /// script
# requires-python = "==3.12.*"
# dependencies = [
#   "anime-face-detector==0.1.0", "torch==2.15.0", "torchvision==0.29.2",
#   "onnx==1.23.2", "numpy==2.3.5", "onnxruntime==1.32.0",
# ]
# ///
"""Optional, one-time local ONNX build. Use uv run --script tools/prepare_eye_models.py."""

import argparse
import hashlib
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
import torch
from anime_face_detector._landmark import load_landmark_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eye_locator import EYE_MODELS

LANDMARK_SOURCE_SHA256 = "e71271376406a743c01528a0460637fcc06e72aeeea583f85007cc72dc8b7a4a"


class Export(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net.keypoint_head(self.net.backbone(x))


def check(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name} ({actual}). Use the supplied eye model pack.")


def fetch(path, repo, revision, name, digest):
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}"
    with urlopen(url, timeout=120) as src, path.open("xb") as dst:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            dst.write(chunk)
    check(path, digest)


def convert(source, destination):
    torch.set_num_threads(4)
    torch.manual_seed(42)
    net = Export(load_landmark_model(str(source), device="cpu")).eval()
    sample = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        result = net(sample).numpy()
        torch.onnx.export(
            net,
            sample,
            str(destination),
            opset_version=18,
            external_data=False,
            input_names=["rgb"],
            output_names=["landmarks"],
            dynamo=False,
        )
    session = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
    converted = session.run(None, {"rgb": sample.numpy()})[0]
    np.testing.assert_allclose(converted, result, rtol=1e-4, atol=1e-5)


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        for key, (repo, revision, digest) in EYE_MODELS.items():
            path = directory / (key + ".onnx")
            if path.exists():
                check(path, digest)
            else:
                output = Path(temp) / path.name
                if key == "face":
                    fetch(output, repo, revision, "face_detect_v1.4_n/model.onnx", digest)
                else:
                    weights = Path(temp) / "landmarks.safetensors"
                    fetch(weights, repo, revision, "model.safetensors", LANDMARK_SOURCE_SHA256)
                    convert(weights, output)
                check(output, digest)
                os.replace(output, path)
            print(f"Verified {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT / "models" / "studio")
    try:
        prepare(parser.parse_args().directory)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
