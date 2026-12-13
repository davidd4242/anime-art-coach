"""Install the two optional, fixed-revision ONNX models used for illustrated figures."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from detail_protection import file_digest
from studio_models import DEFAULT

MODELS = {
    "anime_pose": (
        "Stax124/anime-pose-detection",
        "b887e0bf0e14eefb1397f0aacec4f6629963f2eb",
        "b71051258a80da91d2fa98c1eb7f53d3656d64291af80e9458f4e7fbcd03e49e",
        "anime-pose-rtmpose-x-v1.onnx",
    ),
    "anime_parts": (
        "VioletXF/manga-character-parts-coreml",
        "455a6c49d8da28ccdaaa503b292550dea64af747",
        "069458f6b84ef7a55a11105d39309594059b4013c93efd44ead9719e451b6c5e",
        "body-skin.onnx",
    ),
}


def verified(folder, name):
    path = Path(folder) / (name + ".onnx")
    if not path.is_file():
        raise ValueError(
            f'Prepare illustrated-figure weights: python scripts/illustration_models.py "{folder}"'
        )
    if file_digest(path) != MODELS[name][2]:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    return path


def fetch(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, (repo, revision, _, filename) in MODELS.items():
        target = folder / (name + ".onnx")
        if not target.exists():
            print(f"Downloading {repo}/{filename} ...", flush=True)
            with TemporaryDirectory(dir=folder) as scratch:
                url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
                with urlopen(url, timeout=180) as response, (Path(scratch) / target.name).open("xb") as out:
                    shutil.copyfileobj(response, out, length=1024 * 1024)
                verified(scratch, name).replace(target)
        print(f"Verified {verified(folder, name)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=DEFAULT)
    try:
        fetch(parser.parse_args().folder)
    except (OSError, ValueError) as err:
        parser.exit(1, f"{err}\n")
