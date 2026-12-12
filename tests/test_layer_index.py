"""Layer indexing never requires the artwork or an installed graphics editor."""

import sqlite3
import struct
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from layer_index import index


def clip_bytes(cycle=False):
    db = sqlite3.connect(":memory:")
    try:
        db.executescript("""
            CREATE TABLE Canvas(CanvasRootFolder INTEGER);
            INSERT INTO Canvas VALUES (1);
            CREATE TABLE Layer (MainId,LayerName,LayerFolder,LayerVisibility,LayerOpacity,LayerComposite,
                               LayerClip,LayerNextIndex,LayerFirstChildIndex);
            INSERT INTO Layer VALUES (1,'',1,1,256,0,0,0,2);
            INSERT INTO Layer VALUES (2,'发色',1,0,256,0,0,4,3);
            INSERT INTO Layer VALUES (3,'影',0,1,128,2,1,0,0);
            INSERT INTO Layer VALUES (4,'瞳孔',0,1,256,0,0,0,0);
        """)
        if cycle:
            db.execute("UPDATE Layer SET LayerNextIndex=2 WHERE MainId=4")
        data = db.serialize()
    finally:
        db.close()

    def chunk(kind, content):
        return struct.pack(">8sQ", kind, len(content)) + content

    return b"CSFCHUNK" + struct.pack(">QQ", 0, 24) + chunk(b"CHNKExta", b"ignored") + chunk(b"CHNKSQLi", data)


@unittest.skipUnless(hasattr(sqlite3.Connection, "serialize"), "Python SQLite serialization not available")
class LayerTests(unittest.TestCase):
    def test_tree_and_hidden_parent(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "example.clip"
            original = clip_bytes()
            path.write_bytes(original)
            record = next(index([path]))
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(record["file"], path.name)
            self.assertEqual(record["layer_count"], 3)
            _, shadow, eye = record["entries"]
            self.assertEqual(shadow["layers"], ["发色", "影"])
            self.assertEqual(shadow["opacity"], 0.5)
            self.assertFalse(shadow["visible"])
            self.assertTrue(shadow["clipped"])
            self.assertTrue(eye["visible"])

    def test_broken_or_cyclic_metadata(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "test.clip"
            for sample in [b"", clip_bytes(True), clip_bytes()[:-12]]:
                path.write_bytes(sample)
                self.assertRaises(ValueError, next, index([path]))


if __name__ == "__main__":
    unittest.main()
