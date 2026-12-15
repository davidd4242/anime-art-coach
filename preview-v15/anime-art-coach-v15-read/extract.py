"""Extract the unmodified v14 parser to a new local cache; consumes only explicit source images."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import cv2
import numpy as np
import onnxruntime as ort
import PIL

HERE = Path(__file__).resolve().parent
PREDICT = HERE.parent / "anime-art-coach-v15-stage1" / "predict.py"
BASE_HASH = "e789f60c662858ded2c9fb0f5b2ee1dd503f0b5d0a05e5780648735877573324"
REVISION = "8f37eaf477aac37db19453941cc96a2667d9a1f5"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_read(path):
    return json.loads(path.read_bytes())


def load_base():
    require(digest(PREDICT) == BASE_HASH, "Expected the sealed offline Stage 1 extractor")
    spec = importlib.util.spec_from_file_location("aac_extract", PREDICT)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    return engine


def new_destination(path):
    out = path.resolve()
    require(out.parent == HERE and not out.exists(), "New directory name required next to extract.py")
    return out


def source_names(inputs):
    result = {}
    hashes = set()
    for path in inputs:
        src = path.resolve(strict=True)
        name = src.parent.name if src.name.lower() == "input.png" else src.stem
        require(src.suffix.lower() in (".png",".jpg",".jpeg") and
                bool(re.fullmatch(r"[\w-]{1,120}",name)), "Use image names composed of letters, digits, - or _")
        h = digest(src)
        require(h not in hashes and name.casefold() not in [k.casefold() for k in result], "Duplicate source")
        result[name] = src
        hashes.add(h)
    return result


def configure(repo):
    repo = repo.resolve(strict=True)
    git = ["git","--no-optional-locks","-C",str(repo)]
    require(subprocess.check_output(git+["rev-parse","HEAD"],text=True).strip()==REVISION,
            "This reader expects v14")
    require(not subprocess.check_output(git+["status","--porcelain","--","scripts"]), "Unexpected edits to v14 scripts")
    sys.path.insert(0,str(repo / "scripts"))
    cv2.setNumThreads(3)
    return load_base()


def validate_cache(cache, expected, sources):
    path = cache/"manifest.json"
    require(expected and digest(path)==expected, "Cache digest mismatch")
    raw = json_read(path)
    require(raw["predictor_sha256"]==BASE_HASH and raw["source_commit"]==REVISION, "Incompatible extractor")
    for name,src in sources.items():
        require(raw["predictions"][name]["source_sha256"]==digest(src), "Wrong cached image")
        for filename in ("detection.json","classes.png","paint_id.png","depth.png","vote_strength.png","visible.png","parts_id.png"):
            p = (cache/name/filename).resolve(strict=True)
            require(p.is_relative_to(cache) and digest(p)==raw["files"][name+"/"+filename], "Changed cache evidence")
    return raw


def extract(repo, cache, sources, base):
    import eye_locator, illustration_models, studio_models
    models = repo / "models" / "studio"
    weights = {k:illustration_models.verified(models,k) for k in illustration_models.MODELS}
    weights["depth"] = studio_models.verified(models,"depth")
    eyes = eye_locator.verified_files(models)
    revisions = {k:v[2] for k,v in {**illustration_models.MODELS,"depth":studio_models.MODELS["depth"],**eye_locator.EYE_MODELS}.items()}
    cache.mkdir()
    meta = {}
    for name,src in sources.items():
        print("Extracting", name,flush=True)
        meta[name] = base.predict(src,cache/name,weights,eyes)
    record = {
        **base.PROTOCOL, "source_commit":REVISION, "predictor_sha256":BASE_HASH, "extractor_sha256":digest(Path(__file__).resolve()),
        "weights_sha256":revisions, "generated_utc":datetime.now(timezone.utc).isoformat(),
        "runtime":{"python":sys.version.split()[0],"numpy":np.__version__,"cv2":cv2.__version__,
                   "Pillow":PIL.__version__,"onnxruntime":ort.__version__},
        "predictions":meta, "files":{str(p.relative_to(cache)):digest(p) for p in sorted(cache.rglob("*")) if p.is_file()},
    }
    base.save(cache/"manifest.json",record)
    print("Extractor manifest SHA-256:", digest(cache/"manifest.json"),flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("inputs",type=Path,nargs="+")
    args=parser.parse_args()
    extract(args.repo.resolve(strict=True),new_destination(args.out),source_names(args.inputs),configure(args.repo))

