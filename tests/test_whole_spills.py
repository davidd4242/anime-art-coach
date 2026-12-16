"""End-to-end colour repair behaviour independent of character or canvas positions."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import character
import svg_repair
from character_kit import (
    colour_cards,
    colour_jobs,
    colour_review,
    colour_ruling,
    spill_faces,
    spill_job,
)
from character_kit.pigment_scan import Frame
from character_kit.reciprocal_seam import detect


def cloth():
    base = np.empty((164, 208, 4), dtype="u1")
    base[:] = [180, 39, 42, 255]
    base[:, 105:] = [246, 228, 218, 255]
    base[:, 102:106, :3] = 0
    y, x = np.indices(base.shape[:2])
    w = 10 + np.rint(np.sin(y * 0.25) * 4).astype(int)
    first = (y >= 51) & (y < 82) & (x >= 102 - w) & (x < 102)
    second = (y >= 86) & (y < 124) & (x >= 106) & (x < 106 + w)
    ink = base.copy()
    ink[first] = base[2, 128]
    ink[second] = base[2, 90]
    return ink, base, first, second


def region(im, m, key, donor, receiver, state="ready"):
    ys, xs = np.where(m)
    x, y, r, b = map(int, (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    little = m[y:b, x:r]
    row = {
        "mask": little,
        "core": little.copy(),
        "kind": "bleed",
        "donor_xy": donor,
        "receiver_xy": receiver,
        "box": [x, y, r, b],
        "source": "reciprocal_seam",
    }
    return row, {"id": key, "state": state, "kind": "bleed", "reason": "agreement"}


class WholeSpills(unittest.TestCase):
    def test_two_directions_and_non_square_rotations(self):
        src, clean, m, n = cloth()
        for arr in (src, src[::-1], src[:, ::-1], src.transpose(1, 0, 2)):
            a = arr.copy()
            parts = list(detect(a, Frame.read(a)))
            self.assertEqual(len(parts), 2)
            self.assertLessEqual(max(z["mask"].sum() for z in parts), max(m.sum(), n.sum()))
            for row in parts:
                self.assertTrue(np.all(row["core"] <= row["mask"]))
        self.assertEqual(list(detect(clean, Frame.read(clean))), [])
        one = src.copy()
        one[n] = clean[n]
        self.assertEqual(list(detect(one, Frame.read(one))), [])
        # The same hue crossing a crease in both directions is valid cel shading.
        shade = src.copy()
        shade[(shade[..., 0] > 220), :3] = [117, 25, 28]
        self.assertEqual(list(detect(shade, Frame.read(shade))), [])

    def test_ownership_swaps_only_with_independent_ring_and_two_reference_colours(self):
        y, x = np.indices((72, 72))
        mask = (abs(x - 35) <= 2) & (abs(y - 32) < 12)
        src = np.full((72, 72, 4), [241, 200, 134, 255], "u1")
        src[:, 30:41, :3] = [48, 50, 117]
        src[mask, :3] = [139, 119, 124]
        f = Frame.read(src)
        first, second = (39, 25), (23, 25)
        # A keyline is not a valid colour reference, even when the
        # two requested samples are chromatically distinct.
        self.assertTrue(f.ink[25, 39])
        self.assertEqual(spill_faces.measure(f, mask, first, second)[-1]["reason"], "blocked_witness")
        src[:, :, :3] = [63, 84, 130]
        src[:, 30:41, :3] = [202, 159, 62]
        src[mask, :3] = [132, 122, 96]
        f = Frame.read(src)
        d, h, info = spill_faces.measure(f, mask, first, second)
        self.assertEqual(info["reason"], "reversed")
        self.assertLess(d[0], 30)
        self.assertGreater(h[0], 37)
        f.valid[25, 23] = False
        self.assertFalse(spill_faces.measure(f, mask, first, second)[-1]["strong"])

    def test_batch_locks_and_merged_svg(self):
        a, clean, m, n = cloth()
        first = region(a, m, "e1", [120, 69], [83, 69])
        second = region(a, n, "e2", [84, 97], [131, 97])
        locked = np.zeros_like(m)
        locked[58:63] = True
        out, allowed, meta, patches, doc = spill_job.compose(a, [first, second], locked=locked)
        self.assertEqual(meta["accepted"], ["e1", "e2"])
        self.assertEqual(len(patches), 2)
        changed = np.any(a != out, axis=2)
        self.assertFalse((changed & ~allowed).any())
        self.assertFalse((changed & locked).any())
        np.testing.assert_array_equal(out[~(m | n)], clean[~(m | n)])
        r = svg_repair.render(doc)
        np.testing.assert_array_equal(r[..., 3] > 0, changed)
        np.testing.assert_array_equal(np.rint(255 * r[changed, :3]).astype("u1"), out[changed, :3])
        other = spill_job.compose(a, [second, first], locked=locked)[0]
        np.testing.assert_array_equal(other, out)
        single = spill_job.compose(a, [first, second], candidates=["e1"])[0]
        np.testing.assert_array_equal(single[n], a[n])
        self.assertTrue(np.any(single[m] != a[m]))

    def test_ambiguous_or_unapproved_ids_cannot_write(self):
        a, _, m, n = cloth()
        first = region(a, m, "e1", [120, 69], [83, 69], "protect")
        second = region(a, n, "e2", [84, 97], [131, 97], "review")
        out, allowed, _meta, _, _ = spill_job.compose(a, [first, second])
        self.assertFalse(allowed.any())
        np.testing.assert_array_equal(a, out)
        for ids in ([], ["e1", "e1"], ["unknown"], ["e2"], ["e1"]):
            with self.assertRaises(ValueError):
                spill_job.compose(a, [first, second], candidates=ids)
        with self.assertRaises(ValueError):
            spill_job.compose(a, [first, first])

    def test_real_cli_revalidates_all_votes_once_and_rejects_tampering(self):
        a, _, _, _ = cloth()
        with TemporaryDirectory() as d:
            root = Path(d)
            src = root / "image.png"
            Image.fromarray(a).save(src)
            colour_cards.prepare(src, root / "cards")
            colour_ruling.judge(src, root / "cards", root / "review", offline=True)
            cmd = character.parser().parse_args(
                ["fix-spills", str(src), str(root / "out"), "--review", str(root / "review")]
            )
            before = colour_jobs.observe.digest(src)
            with patch.object(colour_review, "find", wraps=colour_review.find) as fn:
                outcome = character.run(cmd)
                self.assertEqual(fn.call_count, 1)
            self.assertEqual(outcome["applied"], 2)
            self.assertEqual(before, colour_jobs.observe.digest(src))
            proof = root / "review/judgement.json"
            data = json.loads(proof.read_text())
            data["entries"][0]["box"][0] += 1
            data.pop("record_sha256")
            data["record_sha256"] = colour_cards._digest(data)
            proof.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                spill_job.fix(src, root / "bad", review_dir=root / "review")
            self.assertFalse((root / "bad").exists())
