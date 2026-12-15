import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from character_kit import semantic_guard
from character_kit.semantic_guard import validate_update


def _base():
    h, w = 6, 8
    old_owner = np.zeros((h, w), np.uint16)
    old_owner[1:, :4] = 1
    old_owner[1:, 4:] = 2
    old_material = np.zeros((h, w), np.uint8)
    old_material[old_owner == 1] = 2
    old_material[old_owner == 2] = 3
    old_veto = np.zeros((h, w), bool)
    old_veto[5, 7] = True
    protected = np.zeros((h, w), bool)
    protected[1, 6] = True
    region = np.zeros((h, w), bool)
    region[2:4, 1:3] = True
    new_owner = old_owner.copy()
    new_owner[region] = 3
    new_material = old_material.copy()
    new_material[region] = 5
    cases = np.zeros((h, w), np.uint16)
    cases[region] = 1
    kw = {
        "old_owner": old_owner,
        "old_material": old_material,
        "old_veto": old_veto,
        "new_owner": new_owner,
        "new_material": new_material,
        "new_veto": old_veto | region,
        "cases": cases,
        "protected": protected,
    }
    kw["decisions"] = [{"id": 1, "source": 1, "surface": 3, "material": 5, "pixels": 4, "box": [1, 2, 3, 4]}]
    return kw


def _add_pixel(kw, y, x, source):
    """Add a second, self-consistent one-pixel decision at (y, x)."""
    kw["new_owner"][y, x] = 4
    kw["new_material"][y, x] = 6
    kw["cases"][y, x] = 2
    kw["new_veto"][y, x] = True
    kw["decisions"].append(
        {"id": 2, "source": source, "surface": 4, "material": 6, "pixels": 1, "box": [x, y, x + 1, y + 1]}
    )


class ValidateUpdateTest(unittest.TestCase):
    def test_valid_report_and_inputs_untouched(self):
        kw = _base()
        snap = {k: (v.copy() if isinstance(v, np.ndarray) else [dict(d) for d in v]) for k, v in kw.items()}
        report = validate_update(**kw)
        self.assertEqual(report["changed_pixels"], 4)
        self.assertEqual(report["lost_veto_pixels"], 0)
        self.assertEqual(report["forbidden_changes"], 0)
        for value in report.values():
            self.assertIn(type(value), (int, float, bool, str))
        for k, v in kw.items():
            if isinstance(v, np.ndarray):
                np.testing.assert_array_equal(v, snap[k])
            else:
                self.assertEqual(v, snap[k])

    def test_row_blocks_agree(self):
        full = validate_update(**_base())
        with mock.patch.object(semantic_guard, "_BLOCK", 1):
            self.assertEqual(validate_update(**_base()), full)
        kw = _base()
        _add_pixel(kw, 4, 5, source=2)
        with mock.patch.object(semantic_guard, "_BLOCK", 2):
            self.assertEqual(validate_update(**kw)["changed_pixels"], 5)

    def test_pixel_rules_rejected(self):
        cases = {
            "lost veto": lambda kw: kw["new_veto"].__setitem__((5, 7), False),
            "unvetoed change": lambda kw: kw["new_veto"].__setitem__((2, 1), False),
            "extra veto": lambda kw: kw["new_veto"].__setitem__((4, 4), True),
            "material only": lambda kw: kw["new_material"].__setitem__((4, 5), 7),
            "cases only": lambda kw: kw["cases"].__setitem__((4, 5), 1),
            "protected": lambda kw: _add_pixel(kw, 1, 6, source=2),
            "old veto": lambda kw: _add_pixel(kw, 5, 7, source=2),
            "background": lambda kw: _add_pixel(kw, 0, 0, source=1),
            "pixel moved to other surface": lambda kw: (
                _add_pixel(kw, 2, 3, source=1) or kw["new_owner"].__setitem__((2, 3), 3)
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name):
                kw = _base()
                mutate(kw)
                with self.assertRaises(ValueError):
                    validate_update(**kw)

    def test_decision_rules_rejected(self):
        good = _base()["decisions"][0]
        variants = {
            "missing": [],
            "duplicate": [good, dict(good)],
            "extra": [good, dict(good, id=2, surface=9)],
            "wrong source": [dict(good, source=2)],
            "fake source": [dict(good, source=7)],
            "surface not new": [dict(good, surface=2)],
            "material unknown": [dict(good, material=9)],
            "pixel count": [dict(good, pixels=5)],
            "outside box": [dict(good, box=[1, 2, 2, 4])],
            "bad box": [dict(good, box=[3, 2, 1, 4])],
            "bool id": [dict(good, id=True)],
            "missing key": [{k: v for k, v in good.items() if k != "box"}],
            "not list": (good,),
        }
        for name, decisions in variants.items():
            with self.subTest(name):
                kw = _base()
                kw["decisions"] = decisions
                with self.assertRaises(ValueError):
                    validate_update(**kw)

    def test_shape_and_dtype_rejected(self):
        for name, fix in {
            "dtype": lambda kw: kw.__setitem__("cases", kw["cases"].astype(np.int32)),
            "shape": lambda kw: kw.__setitem__("protected", kw["protected"][:, :7]),
            "ndim": lambda kw: kw.__setitem__("new_veto", kw["new_veto"][None]),
        }.items():
            with self.subTest(name):
                kw = _base()
                fix(kw)
                with self.assertRaises(ValueError):
                    validate_update(**kw)


if __name__ == "__main__":
    unittest.main()
