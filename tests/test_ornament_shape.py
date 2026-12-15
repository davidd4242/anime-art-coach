"""Synthetic unit tests for character_kit.ornament_shape."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import cv2
import numpy as np
from character_kit.ornament_shape import describe

_EXPECTED_KEYS = {"radial", "fold", "enclosed", "structure"}


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r : r + 1, -r : r + 1]
    return (xx * xx + yy * yy <= r * r).astype(np.uint8)


def _make_flat_cloth(
    size: int = 80,
    base_lab: tuple[float, float, float] = (62.0, 12.0, -18.0),
    gradient: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:size, 0:size]
    cx = cy = size / 2.0
    radius = 0.36 * size
    region = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius * radius

    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[..., 0] = base_lab[0] + gradient * ((xx - cx) / max(size, 1))
    lab[..., 1] = base_lab[1]
    lab[..., 2] = base_lab[2]
    ink = np.zeros((size, size), dtype=bool)
    return lab, ink, region


def _make_flower(
    size: int = 80,
    radius: float | None = None,
    pen: float = 1.5,
    *,
    angle_deg: float = 0.0,
    n_petals: int = 5,
    with_ink: bool = True,
    bg_lab: tuple[float, float, float] = (34.0, -14.0, -22.0),
    petal_lab: tuple[float, float, float] = (82.0, 22.0, 10.0),
    mid_lab: tuple[float, float, float] = (66.0, 32.0, 18.0),
    core_lab: tuple[float, float, float] = (54.0, 12.0, 42.0),
    ink_lab: tuple[float, float, float] = (18.0, 6.0, -4.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rad = float(radius) if radius is not None else 0.35 * size
    cx = cy = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    base_ang = math.radians(angle_deg)

    # Scalloped multi-petal silhouette.
    region = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (0.76 * rad) ** 2
    for k in range(n_petals):
        a = base_ang + 2.0 * math.pi * k / n_petals
        px = cx + 0.42 * rad * math.cos(a)
        py = cy + 0.42 * rad * math.sin(a)
        region |= ((xx - px) ** 2 + (yy - py) ** 2) <= (0.58 * rad) ** 2

    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[:] = bg_lab
    lab[region] = petal_lab

    # Overlapping inner concentric petal layer + core disk.
    inner_layer = np.zeros((size, size), dtype=bool)
    for k in range(n_petals):
        a = base_ang + (2.0 * math.pi * k + math.pi) / n_petals
        px = cx + 0.35 * rad * math.cos(a)
        py = cy + 0.35 * rad * math.sin(a)
        inner_layer |= ((xx - px) ** 2 + (yy - py) ** 2) <= (0.33 * rad) ** 2
    lab[region & inner_layer] = mid_lab

    core_r = max(2, round(0.25 * rad))
    core_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= core_r * core_r
    lab[region & core_mask] = core_lab

    thick = max(1, round(pen))
    if with_ink:
        ink_u8 = np.zeros((size, size), dtype=np.uint8)
        # Closed outer contour along region boundary.
        reg_u8 = region.astype(np.uint8)
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        outline = reg_u8 - cv2.erode(reg_u8, cross)
        if thick > 1:
            outline = cv2.dilate(outline, _disk_kernel(max(1, thick // 2)))
        ink_u8 |= outline

        # Inner concentric petal arcs, core ring, and radial petal veins.
        lobe_r = max(2, round(0.33 * rad))
        for k in range(n_petals):
            a_mid = base_ang + (2.0 * math.pi * k + math.pi) / n_petals
            lx = round(cx + 0.35 * rad * math.cos(a_mid))
            ly = round(cy + 0.35 * rad * math.sin(a_mid))
            cv2.circle(ink_u8, (lx, ly), lobe_r, 1, thickness=thick)

            a_vein = base_ang + 2.0 * math.pi * k / n_petals
            x0 = round(cx + 0.28 * rad * math.cos(a_vein))
            y0 = round(cy + 0.28 * rad * math.sin(a_vein))
            x1 = round(cx + 0.72 * rad * math.cos(a_vein))
            y1 = round(cy + 0.72 * rad * math.sin(a_vein))
            cv2.line(ink_u8, (x0, y0), (x1, y1), 1, thickness=thick)

        cv2.circle(ink_u8, (cx, cy), core_r, 1, thickness=thick)
        ink = (ink_u8 > 0) & (region | (outline > 0))
        lab[ink] = ink_lab
    else:
        ink = np.zeros((size, size), dtype=bool)
        vein_u8 = np.zeros((size, size), dtype=np.uint8)
        for k in range(n_petals):
            a_vein = base_ang + 2.0 * math.pi * k / n_petals
            x0 = round(cx + 0.28 * rad * math.cos(a_vein))
            y0 = round(cy + 0.28 * rad * math.sin(a_vein))
            x1 = round(cx + 0.72 * rad * math.cos(a_vein))
            y1 = round(cy + 0.72 * rad * math.sin(a_vein))
            cv2.line(vein_u8, (x0, y0), (x1, y1), 1, thickness=thick)
        lab[region & (vein_u8 > 0)] = (50.0, 26.0, 22.0)

    return lab, ink, region


def _make_brooch(
    size: int = 80,
    pen: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx = cy = size // 2
    rx = round(0.35 * size)
    ry = round(0.31 * size)

    reg_u8 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(reg_u8, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1, thickness=-1)
    region = reg_u8 > 0

    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[:] = (36.0, -8.0, -24.0)
    lab[region] = (78.0, 6.0, 44.0)

    gem_u8 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(gem_u8, (cx, cy), (round(0.55 * rx), round(0.55 * ry)), 0.0, 0.0, 360.0, 1, -1)
    lab[gem_u8 > 0] = (46.0, 40.0, 16.0)

    thick = max(1, round(pen))
    ink_u8 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(ink_u8, (cx, cy), (rx, ry), 0.0, 0.0, 360.0, 1, thickness=thick)
    cv2.ellipse(
        ink_u8,
        (cx, cy),
        (round(0.72 * rx), round(0.72 * ry)),
        0.0,
        0.0,
        360.0,
        1,
        thickness=thick,
    )
    cv2.ellipse(
        ink_u8,
        (cx, cy),
        (round(0.42 * rx), round(0.42 * ry)),
        0.0,
        0.0,
        360.0,
        1,
        thickness=thick,
    )
    ink = ink_u8 > 0
    lab[ink] = (20.0, 2.0, 10.0)
    return lab, ink, region


def _make_parallel_folds(
    size: int = 80,
    pen: float = 1.5,
    *,
    angle_deg: float = 20.0,
    n_folds: int = 4,
    wavy: bool = False,
    with_ink: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx = cy = size / 2.0
    rad = 0.36 * size
    yy, xx = np.mgrid[0:size, 0:size]
    # Use a circular cloth patch so outer silhouette alone cannot distinguish cloth from a flower.
    region = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad * rad

    base_lab = (68.0, -8.0, -14.0)
    shade_lab = (48.0, -10.0, -18.0)
    ink_lab = (24.0, -4.0, -8.0)
    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[:] = base_lab

    th = math.radians(angle_deg)
    tx, ty = math.cos(th), math.sin(th)
    nx, ny = -ty, tx

    ink_u8 = np.zeros((size, size), dtype=np.uint8)
    thick = max(1, round(pen))
    offsets = np.linspace(-0.62 * rad, 0.62 * rad, n_folds)
    ts = np.linspace(-1.05 * rad, 1.05 * rad, max(32, round(3 * rad)))

    # Shade troughs parallel to the fold lines inside the cloth patch.
    u_coord = (xx - cx) * nx + (yy - cy) * ny
    v_coord = (xx - cx) * tx + (yy - cy) * ty
    if wavy:
        u_eff = u_coord - (0.08 * rad) * np.sin(math.pi * v_coord / rad)
    else:
        u_eff = u_coord

    band_w = max(1.5, 0.10 * rad)
    shade_mask = np.zeros((size, size), dtype=bool)
    for off in offsets:
        shade_mask |= (u_eff >= off) & (u_eff <= off + band_w)
        wave = (0.08 * rad) * np.sin(math.pi * ts / rad) if wavy else np.zeros_like(ts)
        pts_x = np.rint(cx + ts * tx + (off + wave) * nx).astype(np.int32)
        pts_y = np.rint(cy + ts * ty + (off + wave) * ny).astype(np.int32)
        pts = np.stack((pts_x, pts_y), axis=1).reshape(-1, 1, 2)
        cv2.polylines(ink_u8, [pts], False, 1, thickness=thick)

    lab[region & shade_mask] = shade_lab
    if with_ink:
        ink = (ink_u8 > 0) & region
        lab[ink] = ink_lab
    else:
        ink = np.zeros((size, size), dtype=bool)
    return lab, ink, region


def _make_highlight_blob(
    size: int = 80,
    angle_deg: float = 25.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx = cy = size // 2
    reg_u8 = np.zeros((size, size), dtype=np.uint8)
    cv2.ellipse(
        reg_u8,
        (cx, cy),
        (round(0.28 * size), max(2, round(0.06 * size))),
        angle_deg,
        0.0,
        360.0,
        1,
        thickness=-1,
    )
    region = reg_u8 > 0
    lab = np.empty((size, size, 3), dtype=np.float32)
    lab[:] = (42.0, 16.0, -20.0)
    lab[region] = (92.0, 2.0, -2.0)
    ink = np.zeros((size, size), dtype=bool)
    return lab, ink, region


def _make_patch_with_single_highlight(
    size: int = 80,
    pen: float = 1.5,
    *,
    angle_deg: float = 25.0,
    curved: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab, ink, region = _make_flat_cloth(size=size, base_lab=(54.0, 14.0, -18.0))
    cx = cy = size // 2
    rad = 0.36 * size
    hl_u8 = np.zeros((size, size), dtype=np.uint8)
    thick = max(2, round(1.6 * pen))
    if curved:
        r_arc = round(0.55 * rad)
        cv2.ellipse(hl_u8, (cx, cy), (r_arc, r_arc), angle_deg, -35.0, 40.0, 1, thickness=thick)
    else:
        th = math.radians(angle_deg)
        dx = 0.55 * rad * math.cos(th)
        dy = 0.55 * rad * math.sin(th)
        cv2.line(
            hl_u8,
            (round(cx - dx), round(cy - dy)),
            (round(cx + dx), round(cy + dy)),
            1,
            thickness=thick,
        )
    lab[region & (hl_u8 > 0)] = (88.0, 4.0, -4.0)
    return lab, ink, region


def _make_grid_cloth(
    size: int = 80,
    pen: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab, _, region = _make_flat_cloth(size=size, base_lab=(66.0, 8.0, -10.0))
    cx = cy = size // 2
    rad = round(0.36 * size)
    thick = max(1, round(pen))
    ink_u8 = np.zeros((size, size), dtype=np.uint8)
    for off in np.linspace(-0.60 * rad, 0.60 * rad, 4):
        d = round(off)
        cv2.line(ink_u8, (cx - rad, cy + d), (cx + rad, cy + d), 1, thickness=thick)
        cv2.line(ink_u8, (cx + d, cy - rad), (cx + d, cy + rad), 1, thickness=thick)
    ink = (ink_u8 > 0) & region
    lab[ink] = (24.0, 2.0, -4.0)
    return lab, ink, region


class TestOrnamentShape(unittest.TestCase):
    def _assert_contract(self, out: dict[str, float]) -> None:
        self.assertEqual(set(out.keys()), _EXPECTED_KEYS)
        for key, value in out.items():
            self.assertIs(type(value), float, f"{key} must be Python float, got {type(value)}")
            self.assertTrue(math.isfinite(value), f"{key} must be finite, got {value}")
            self.assertGreaterEqual(value, 0.0, f"{key} < 0")
            self.assertLessEqual(value, 1.0, f"{key} > 1")

    def test_contract_empty_and_validation(self) -> None:
        lab = np.full((32, 32, 3), [60.0, 5.0, -5.0], dtype=np.float32)
        ink = np.zeros((32, 32), dtype=bool)
        empty = np.zeros((32, 32), dtype=bool)
        out = describe(lab, ink, empty, 1.5)
        self._assert_contract(out)
        self.assertEqual(out, {"radial": 0.0, "fold": 0.0, "enclosed": 0.0, "structure": 0.0})

        with self.assertRaises(ValueError):
            describe(lab, ink, empty, 0.0)
        with self.assertRaises(ValueError):
            describe(lab, ink, empty, -1.0)
        with self.assertRaises(ValueError):
            describe(lab, ink, empty, True)
        with self.assertRaises(ValueError):
            describe(lab[:, :, :2], ink, empty, 1.5)
        with self.assertRaises(ValueError):
            describe(lab, ink.astype(np.uint8), empty, 1.5)
        with self.assertRaises(ValueError):
            describe(lab, ink, np.zeros((30, 32), dtype=bool), 1.5)
        bad_lab = lab.copy()
        bad_lab[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            describe(bad_lab, ink, empty, 1.5)

    def test_flat_cloth_scores_low(self) -> None:
        for grad in (0.0, 12.0):
            lab, ink, region = _make_flat_cloth(size=72, gradient=grad)
            out = describe(lab, ink, region, 1.5)
            self._assert_contract(out)
            self.assertLess(out["radial"], 0.08)
            self.assertLess(out["fold"], 0.08)
            self.assertLess(out["structure"], 0.08)
            self.assertLess(out["enclosed"], 0.10)

    def test_flower_distinguished_from_single_highlight_and_parallel_folds(self) -> None:
        flower = describe(*_make_flower(size=80, pen=1.5), 1.5)
        folds_straight = describe(*_make_parallel_folds(size=80, pen=1.5, angle_deg=25.0), 1.5)
        folds_wavy = describe(*_make_parallel_folds(size=80, pen=1.5, angle_deg=-35.0, wavy=True), 1.5)
        hl_blob = describe(*_make_highlight_blob(size=80, angle_deg=20.0), 1.5)
        hl_streak = describe(*_make_patch_with_single_highlight(size=80, pen=1.5, curved=False), 1.5)
        hl_arc = describe(*_make_patch_with_single_highlight(size=80, pen=1.5, curved=True), 1.5)

        for out in (flower, folds_straight, folds_wavy, hl_blob, hl_streak, hl_arc):
            self._assert_contract(out)

        # Multi-petal concentric flower with inner texture: strong radial, enclosed, structure; low fold.
        self.assertGreater(flower["radial"], 0.45)
        self.assertGreater(flower["structure"], 0.55)
        self.assertGreater(flower["enclosed"], 0.80)
        self.assertLess(flower["fold"], 0.15)
        self.assertGreater(flower["radial"], flower["fold"] + 0.35)

        # Parallel folds (straight & wavy): high fold, never confused with a flower.
        for folds in (folds_straight, folds_wavy):
            self.assertGreater(folds["fold"], 0.55)
            self.assertLess(folds["radial"], 0.15)
            self.assertGreater(folds["fold"], folds["radial"] + 0.40)

        # Single highlight blob has no internal radial/fold/structure signal.
        self.assertLess(hl_blob["radial"], 0.05)
        self.assertLess(hl_blob["fold"], 0.05)
        self.assertLess(hl_blob["structure"], 0.05)

        # Single highlight streak (straight or curved arc) inside cloth is far from a flower and weaker than folds.
        for hl in (hl_streak, hl_arc):
            self.assertLess(hl["radial"], 0.12)
            self.assertGreater(flower["radial"], hl["radial"] + 0.35)
            self.assertGreater(flower["structure"], hl["structure"] + 0.25)
            self.assertGreater(folds_straight["fold"], hl["fold"] + 0.25)

    def test_brooch_lineless_flower_and_grid_rejection(self) -> None:
        brooch = describe(*_make_brooch(size=80, pen=1.5), 1.5)
        lineless_flower = describe(*_make_flower(size=80, pen=1.5, with_ink=False), 1.5)
        grid = describe(*_make_grid_cloth(size=80, pen=1.5), 1.5)

        for out in (brooch, lineless_flower, grid):
            self._assert_contract(out)

        self.assertGreater(brooch["radial"], 0.45)
        self.assertGreater(brooch["enclosed"], 0.80)
        self.assertLess(brooch["fold"], 0.20)

        self.assertGreater(lineless_flower["radial"], 0.35)
        self.assertGreater(lineless_flower["structure"], 0.45)
        self.assertGreater(lineless_flower["radial"], lineless_flower["fold"] + 0.25)

        # Cross-hatched plaid grid must not score like a concentric flower.
        self.assertLess(grid["radial"], 0.20)
        self.assertGreater(brooch["radial"], grid["radial"] + 0.30)

    def test_palette_polarity_and_rotation_invariance(self) -> None:
        lab, ink, region = _make_flower(size=76, pen=1.5, angle_deg=0.0)
        ref = describe(lab, ink, region, 1.5)

        # Polarity inversion and arbitrary hue rotation in (a*, b*) must preserve all geometric cues.
        inv_lab = lab.copy()
        inv_lab[..., 0] = 100.0 - inv_lab[..., 0]
        inv_lab[..., 1:] = -inv_lab[..., 1:]
        inv = describe(inv_lab, ink, region, 1.5)

        rot_lab = lab.copy()
        c, s = math.cos(1.1), math.sin(1.1)
        rot_lab[..., 1] = c * lab[..., 1] - s * lab[..., 2]
        rot_lab[..., 2] = s * lab[..., 1] + c * lab[..., 2]
        rot_col = describe(rot_lab, ink, region, 1.5)

        for key in _EXPECTED_KEYS:
            self.assertAlmostEqual(ref[key], inv[key], places=4)
            self.assertAlmostEqual(ref[key], rot_col[key], places=4)

        # Spatial rotation invariance for both flowers and parallel folds.
        for ang in (29.0, 73.0):
            rot_flower = describe(*_make_flower(size=76, pen=1.5, angle_deg=ang), 1.5)
            self.assertAlmostEqual(rot_flower["radial"], ref["radial"], delta=0.12)
            self.assertLess(rot_flower["fold"], 0.15)

        for ang in (0.0, 37.0, 90.0, 132.0):
            rot_folds = describe(*_make_parallel_folds(size=76, pen=1.5, angle_deg=ang), 1.5)
            self.assertGreater(rot_folds["fold"], 0.55)
            self.assertLess(rot_folds["radial"], 0.15)

    def test_crop_sizes_20_to_200(self) -> None:
        for size, pen in ((28, 1.0), (72, 1.5), (180, 2.5)):
            flower = describe(*_make_flower(size=size, pen=pen), pen)
            folds = describe(*_make_parallel_folds(size=size, pen=pen, angle_deg=30.0), pen)
            flat = describe(*_make_flat_cloth(size=size), pen)

            for out in (flower, folds, flat):
                self._assert_contract(out)

            self.assertGreater(flower["radial"], 0.40, f"small/large flower radial failed at {size}")
            self.assertGreater(flower["enclosed"], 0.75, f"flower enclosed failed at {size}")
            self.assertGreater(flower["structure"], 0.50, f"flower structure failed at {size}")
            self.assertGreater(flower["radial"], flower["fold"] + 0.30)

            self.assertGreater(folds["fold"], 0.50, f"folds score failed at {size}")
            self.assertLess(folds["radial"], 0.15, f"folds radial failed at {size}")
            self.assertGreater(folds["fold"], folds["radial"] + 0.35)

            self.assertLess(flat["radial"], 0.08)
            self.assertLess(flat["fold"], 0.08)
            self.assertLess(flat["structure"], 0.08)

    def test_enclosed_open_vs_closed_contour(self) -> None:
        size = 64
        cx = cy = size // 2
        rad = 20
        yy, xx = np.mgrid[0:size, 0:size]
        disk = ((xx - cx) ** 2 + (yy - cy) ** 2) <= rad * rad
        lab = np.full((size, size, 3), [64.0, 6.0, -10.0], dtype=np.float32)

        # Closed ink ring.
        ink_closed = np.zeros((size, size), dtype=np.uint8)
        cv2.circle(ink_closed, (cx, cy), rad, 1, thickness=2)
        closed = describe(lab, ink_closed > 0, disk, 1.5)

        # Half-open ink arc (only top half outlined, same cloth color outside).
        ink_half = (ink_closed > 0) & (yy <= cy)
        half_open = describe(lab, ink_half, disk, 1.5)

        # Crop-truncated wide vertical cloth band (ink only on left and right, exits top and bottom).
        band = (xx >= 8) & (xx <= 56)
        ink_band = np.zeros((size, size), dtype=bool)
        ink_band[:, 8:10] = True
        ink_band[:, 55:57] = True
        truncated = describe(lab, ink_band, band, 1.5)

        # Seamless cloth patch (no ink, no color difference).
        seamless = describe(lab, np.zeros((size, size), dtype=bool), disk, 1.5)

        self.assertGreater(closed["enclosed"], 0.85)
        self.assertGreater(closed["enclosed"], half_open["enclosed"] + 0.25)
        self.assertGreater(closed["enclosed"], truncated["enclosed"] + 0.25)
        self.assertLess(seamless["enclosed"], 0.10)


if __name__ == "__main__":
    unittest.main()
