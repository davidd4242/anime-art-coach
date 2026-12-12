"""Read native CLIP/PSD layer structure without rendering or changing the source files."""

from __future__ import annotations

import argparse
import json
import sqlite3
import struct
from pathlib import Path

FORMATS = {".clip", ".psd", ".psb"}


def clip_metadata(path):
    """Seek past large paint payloads and open the embedded metadata only in memory."""
    length = path.stat().st_size
    with path.open("rb") as stream:
        if stream.read(8) != b"CSFCHUNK":
            raise ValueError("Not a CLIP document")
        stream.seek(16)
        start = stream.read(8)
        if len(start) != 8:
            raise ValueError("Missing CLIP header")
        offset = struct.unpack(">Q", start)[0]
        while offset + 16 <= length:
            stream.seek(offset)
            kind, size = struct.unpack(">8sQ", stream.read(16))
            if not kind.startswith(b"CHNK") or offset + 16 + size > length:
                raise ValueError("Incomplete CLIP chunk")
            if kind == b"CHNKSQLi":
                if size > 128 * 1024 * 1024:
                    raise ValueError("Metadata larger than 128 MiB")
                return stream.read(size)
            offset += size + 16
    raise ValueError("No SQLite metadata in CLIP file")


def clip_rows(path):
    db = sqlite3.connect(":memory:")
    try:
        if not hasattr(db, "deserialize"):
            raise ValueError("CLIP metadata requires Python 3.11+ with SQLite deserialize support")
        db.deserialize(clip_metadata(path))
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        db.row_factory = sqlite3.Row
        root = db.execute("SELECT CanvasRootFolder FROM Canvas").fetchone()
        if not root:
            raise ValueError("Missing canvas")
        rows = {
            r["MainId"]: r
            for r in db.execute(
                "SELECT MainId, LayerName, LayerFolder, LayerVisibility, LayerOpacity, LayerComposite, "
                "LayerClip, LayerNextIndex, LayerFirstChildIndex FROM Layer"
            )
        }
    finally:
        db.close()
    seen = set()
    todo = [(root[0], [], True)]
    while todo:
        key, parents, visible = todo.pop()
        if not key:
            continue
        if key in seen or key not in rows:
            raise ValueError("Broken or cyclic layer tree")
        seen.add(key)
        row = rows[key]
        names = parents + [row["LayerName"] or ""]
        enabled = visible and bool(row["LayerVisibility"] & 1)
        if parents:
            yield {
                "id": key,
                "layers": names[1:],
                "group": bool(row["LayerFolder"]),
                "visible": enabled,
                "opacity": row["LayerOpacity"] / 256,
                "blend_id": row["LayerComposite"],
                "clipped": bool(row["LayerClip"]),
            }
        todo.append((row["LayerNextIndex"], parents, visible))
        todo.append((row["LayerFirstChildIndex"], names, enabled))


def psd_rows(path):
    try:
        from psd_tools import PSDImage
    except ImportError as err:
        raise ValueError("For PSD/PSB, install psd-tools==1.28.0 separately") from err
    doc = PSDImage.open(path)

    def walk(group, parents):
        for node in group:
            names = parents + [node.name]
            yield {
                "id": node.layer_id,
                "layers": names,
                "group": node.is_group(),
                "visible": node.is_visible(),
                "opacity": round(node.opacity / 255, 4),
                "blend": node.blend_mode.name,
                "clipped": bool(node.clipping),
            }
            if node.is_group():
                yield from walk(node, names)

    yield from walk(doc, [])


def index(paths):
    for path in paths:
        ext = path.suffix.lower()
        if ext not in FORMATS:
            raise ValueError("Specify individual .clip, .psd or .psb files")
        rows = list(clip_rows(path) if ext == ".clip" else psd_rows(path))
        yield {"file": path.name, "type": ext[1:], "layer_count": len(rows), "entries": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        docs = list(index(args.sources))
        with args.out.open("x", encoding="utf-8") as stream:
            json.dump({"schema": "drawing-layers-1", "documents": docs}, stream, ensure_ascii=False, indent=2)
        print(f"Indexed {len(docs)} files; output contains layer names, no image data")
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")
