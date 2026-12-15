"""Backend command adapters for whole-image analysis and evidence replay."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from . import inspection, scene_pass, scene_vision, virtual_layers
from .observe import digest, write


def profile(source, output, reader, port):
    if output.exists():
        raise FileExistsError("Choose a new observation file")
    data = scene_vision.observe(source, model=reader, port=port)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        record = Path(tmp) / "profile.json"
        write(record, data)
        if output.exists() or digest(source) != data["source_sha256"]:
            raise ValueError("Source or output changed")
        record.rename(output)
    return {
        "reviewer": data["reviewer"],
        "objects": len(data["profile"]["objects"]),
        "layers": len(data["profile"]["layers"]),
        "authorizes_edit": False,
    }


def run(args):
    if args.output.exists():
        raise FileExistsError("Choose a new whole-image result directory")
    if bool(args.inspection) != bool(args.previous):
        raise ValueError("Reuse both the original inspection and its layer map, or neither")
    if args.replay_feedback and (args.verifier or args.local_vision):
        raise ValueError("Replaying a saved answer never starts a second reader")
    if args.verifier and not args.profile:
        raise ValueError("A separate verifier requires a bound local profile")
    # The full, unlabelled source is always the first visual input.
    identity = scene_vision.observe(
        args.source, model=args.local_vision, port=args.vision_port, answer=args.profile
    )
    verify = (args.local_vision or args.verifier) if not args.single_look else None
    if verify and (identity.get("model") != verify or identity["reviewer"] != "local"):
        raise ValueError("Verification uses the original local model only")
    settings = scene_pass.Settings(
        identity, args.models, verify, args.vision_port, args.replay_feedback, args.edit_lock
    )

    def build(atlas, previous, output):
        return virtual_layers.build(
            args.source, atlas, output, previous=previous, budget=0, ora=args.ora, scene_settings=settings
        )

    if args.previous:
        return build(args.inspection, args.previous, args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix=".whole-") as temp:
        path = Path(temp) / "project"
        atlas, previous, final = path / "inspection", path / "prior", path / "layers"
        inspection.run(args.source, atlas, args.models)
        virtual_layers.build(args.source, atlas, previous, budget=0, refine=True, clothing_models=args.models)
        result = build(atlas, previous, final)
        if args.output.exists():
            raise FileExistsError("Result directory appeared")
        path.rename(args.output)
    return {
        "inspection": "inspection",
        "previous": "prior",
        "layer_map": "layers",
        "world": result["world"],
        "authorizes_edit": False,
    }
