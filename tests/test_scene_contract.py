import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit.scene_contract import validate_projection

H, W = 6, 8


def _base():
    """Owner 1 (class 2) left, owner 2 (class 3) right, row 0 background; veto in 1, lock in 2."""
    owner = np.zeros((H, W), np.uint16)
    owner[1:, :4] = 1
    owner[1:, 4:] = 2
    klass = np.zeros((H, W), np.uint8)
    klass[owner == 1] = 2
    klass[owner == 2] = 3
    veto = np.zeros((H, W), bool)
    veto[2, 1] = True
    locked = np.zeros((H, W), bool)
    locked[4, 6] = True
    return {
        "original_owner": owner,
        "original_class": klass,
        "original_veto": veto,
        "new_owner": owner.copy(),
        "new_class": klass.copy(),
        "new_veto": veto | locked,
        "changed": np.zeros((H, W), np.uint16),
        "locked": locked,
        "decisions": [],
    }


def _recognize(kw, region, case, surface, klass, source):
    kw["new_owner"][region] = surface
    kw["new_class"][region] = klass
    kw["changed"][region] = case
    kw["new_veto"] = kw["new_veto"] | region
    ys, xs = np.nonzero(region)
    kw["decisions"].append(
        {
            "id": case,
            "source": source,
            "surface": surface,
            "material": klass,
            "pixels": int(region.sum()),
            "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
        }
    )


def _block(t, b, l, r):
    region = np.zeros((H, W), bool)
    region[t:b, l:r] = True
    return region


def _valid():
    """Re-judge a block of owner 1 over its veto pixel and all of owner 2 (retiring it, lock included)."""
    kw = _base()
    _recognize(kw, _block(2, 4, 1, 3), 1, 3, 5, 1)
    _recognize(kw, kw["original_owner"] == 2, 2, 4, 6, 2)
    return kw


class ValidateProjectionTest(unittest.TestCase):
    def test_recognition_inside_protection_is_allowed(self):
        kw = _valid()
        snapshot = {
            k: (v.copy() if isinstance(v, np.ndarray) else json.loads(json.dumps(v))) for k, v in kw.items()
        }
        report = validate_projection(**kw)
        self.assertEqual(report["changed_pixels"], 4 + 20)
        self.assertEqual(report["recognized_on_veto"], 1)
        self.assertEqual(report["recognized_on_locked"], 1)
        self.assertEqual(report["lost_veto_pixels"], 0)
        self.assertEqual(report["forbidden_changes"], 0)
        self.assertEqual(report["new_veto_pixels"], 24)
        self.assertEqual(report["surfaces"], 2)
        self.assertEqual(report["retired_owners"], [2])
        self.assertEqual(json.loads(json.dumps(report)), report)
        for k, v in kw.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(v, snapshot[k])
            else:
                self.assertEqual(v, snapshot[k])

    def test_extra_tightening_is_allowed(self):
        kw = _valid()
        kw["new_veto"] = kw["new_veto"].copy()
        kw["new_veto"][0, 0] = True
        self.assertEqual(validate_projection(**kw)["extra_veto_pixels"], 1)

    def test_no_change_is_valid(self):
        report = validate_projection(**_base())
        self.assertEqual((report["changed_pixels"], report["surfaces"], report["retired_owners"]), (0, 0, []))

    def test_protection_may_never_shrink(self):
        cases = {
            "lost veto": (2, 1),
            "lost lock": (4, 6),
            "unvetoed change": (3, 2),
        }
        for name, (y, x) in cases.items():
            with self.subTest(name):
                kw = _valid()
                kw["new_veto"] = kw["new_veto"].copy()
                kw["new_veto"][y, x] = False
                with self.assertRaises(ValueError):
                    validate_projection(**kw)

    def test_recognition_rules(self):
        def undeclared(kw):
            kw["new_owner"][5, 0] = 9

        def class_only(kw):
            kw["new_class"][5, 0] = 7

        def background(kw):
            _recognize(kw, _block(0, 1, 0, 2), 3, 5, 4, 1)

        def mixed_source(kw):
            _recognize(kw, _block(5, 6, 2, 6), 3, 5, 4, 1)

        def decreasing(kw):
            kw["decisions"][1]["surface"], kw["decisions"][0]["surface"] = 3, 4
            kw["new_owner"][kw["new_owner"] == 3] = 99
            kw["new_owner"][kw["new_owner"] == 4] = 3
            kw["new_owner"][kw["new_owner"] == 99] = 4

        def old_id(kw):
            kw["new_owner"][kw["new_owner"] == 3] = 2
            kw["decisions"][0]["surface"] = 2

        mutations = {
            "undeclared owner change": undeclared,
            "class change without case": class_only,
            "background": background,
            "two source owners": mixed_source,
            "surface order": decreasing,
            "surface not new": old_id,
            "missing record": lambda kw: kw["decisions"].pop(),
            "extra record": lambda kw: kw["decisions"].append(dict(kw["decisions"][0], id=9, surface=9)),
            "pixel count": lambda kw: kw["decisions"][0].update(pixels=5),
        }
        for name, mutate in mutations.items():
            with self.subTest(name):
                kw = _valid()
                mutate(kw)
                with self.assertRaises(ValueError):
                    validate_projection(**kw)

    def test_shapes_and_dtypes(self):
        bad = {
            "veto dtype": ("original_veto", lambda v: v.astype(np.uint8)),
            "locked shape": ("locked", lambda v: v[:, :-1]),
            "changed dtype": ("changed", lambda v: v.astype(np.int32)),
            "class dtype": ("new_class", lambda v: v.astype(np.int16)),
        }
        for name, (key, fix) in bad.items():
            with self.subTest(name):
                kw = _valid()
                kw[key] = fix(kw[key])
                with self.assertRaises(ValueError):
                    validate_projection(**kw)


if __name__ == "__main__":
    unittest.main()
