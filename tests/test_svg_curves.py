"""SVG brush geometry, antialiasing and palette tests with generated inputs only."""

import sys
import unittest
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import cv2
import numpy as np
from PIL import Image
from resvg_py import svg_to_bytes
from skimage.measure import find_contours

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import colour_field
import svg_curves as curves
from svg_repair import Patch, Skip, document, render


def zoom(svg, factor):
    raw = svg_to_bytes(svg_string=svg, skip_system_fonts=True, zoom=float(factor))
    with Image.open(BytesIO(raw)) as im:
        return np.array(im.convert("RGBA"))


def shape(mask):
    return document(mask.shape, f'<path d="{curves.outline(mask)}" fill-rule="evenodd"/>')


def sample(segments, t):
    t = np.asarray(t)
    u = 1 - t
    coeff = np.stack([u**3, 3 * u * u * t, 3 * u * t * t, t**3], axis=1)
    return coeff @ segments


def check_join(case, segments, closed):
    a = segments if closed else segments[:-1]
    b = np.roll(segments, -1, axis=0) if closed else segments[1:]
    np.testing.assert_allclose(a[:, 3], b[:, 0], atol=1e-10)
    inward = a[:, 3] - a[:, 2]
    outward = b[:, 1] - b[:, 0]
    case.assertTrue(np.all((inward * outward).sum(1) > 0))
    np.testing.assert_allclose(inward[:, 0] * outward[:, 1], inward[:, 1] * outward[:, 0], atol=1.0e-9)


class Silhouettes(unittest.TestCase):
    def test_all_local_neighbourhoods_keep_pixel_centres(self):
        # All 512 binary 3x3 neighbourhoods on one padded canvas.
        atlas = np.zeros((32, 5, 16, 5), bool)
        codes = np.arange(512).reshape(32, 16)
        for i in range(9):
            atlas[:, 1 + i // 3, :, 1 + i % 3] = (codes >> i) & 1
        mask = atlas.reshape(160, 80)
        svg = shape(mask)
        self.assertFalse(curves.outline(np.zeros((2, 2), bool)))
        self.assertNotIn("<image", svg)
        self.assertNotIn("crispEdges", svg)
        self.assertIn("C", svg)
        self.assertTrue((render(svg)[..., 3][mask] > 0).all())
        for size in (5, 9):
            centres = zoom(svg, size)[size // 2 :: size, size // 2 :: size, 3]
            np.testing.assert_array_equal(centres >= 128, mask)

    def test_narrow_elbow_never_crosses_pixel_centre(self):
        m = np.array(
            [[int(v) for v in row] for row in ["001011", "001110", "011100", "001101", "110000"]], np.uint8
        )
        for i in range(4):
            m = np.rot90(m)
            for mask in (m, m[:, ::-1], 1 - m):
                np.testing.assert_array_equal(zoom(shape(mask * 255), 7)[3::7, 3::7, 3] >= 128, mask != 0)

    def test_closed_join_and_nested_holes(self):
        mask = np.zeros((64, 92), bool)
        mask[0:62, 2:90] = True
        mask[5:51, 12:78] = False
        mask[20:44, 21:56] = True
        mask[25, 25] = False
        for ring in find_contours(np.pad(mask, 1), 0.5, fully_connected="high"):
            c = curves.fit_loop(ring[:-1, ::-1] - 0.5)
            check_join(self, c, True)
        np.testing.assert_array_equal(zoom(shape(mask), 5)[2::5, 2::5, 3] >= 128, mask)
        self.assertEqual(curves.outline(mask).count("Z"), 4)

    def test_straight_run_has_no_scalloping(self):
        rect = np.zeros((18, 87), np.uint8)
        rect[3:15, 7:80] = 1
        ring = find_contours(rect, 0.5)[0][:-1, ::-1] + 0.5
        xy = sample(curves.fit_loop(ring), np.linspace(0, 1, 33)).reshape(-1, 2)
        edge = xy[(xy[:, 0] > 15) & (xy[:, 0] < 72) & (xy[:, 1] < 8), 1]
        self.assertGreater(len(edge), 0)
        np.testing.assert_allclose(edge, 3.0, atol=0.001)

    def test_orthogonal_fills_turn_only_at_the_corner(self):
        mask = np.zeros((40, 70), bool)
        mask[6:34, 9:65] = True
        k = 9
        expected = np.repeat(np.repeat(mask, k, 0), k, 1)
        alpha = zoom(shape(mask), k)[..., 3].astype(float) / 255
        # A radius of .5 px at each corner costs about .215 px² in total.
        self.assertLess(np.abs(alpha - expected).sum() / k**2, 0.35)
        self.assertTrue(np.all(alpha[7 * k : 33 * k, 9 * k : 65 * k] == 1))

    def test_subpixel_error_on_known_shapes(self):
        h, w = 89, 90
        scale = 9
        yy, xx = np.indices((h, w)) + 0.5
        py, px = (np.indices((h * scale, w * scale)) + 0.5) / scale
        for inside in (
            lambda x, y: (x - 44.2) ** 2 + (y - 41.3) ** 2 < 26**2,
            lambda x, y: np.abs(x - 45 - 15 * np.sin(y * 0.077)) < 1.5,
        ):
            mask = inside(xx, yy)
            old = np.repeat(np.repeat(mask, scale, 0), scale, axis=1)
            new = zoom(shape(mask), scale)[:, :, 3].astype(float) / 255.0
            ideal = inside(px, py)
            self.assertLess(np.abs(new - ideal).sum(), 0.75 * np.sum(old != ideal))

    def test_ribbon_shares_tangents_and_stays_ordered(self):
        y = np.cumsum(np.random.default_rng(12).uniform(0.75, 2.0, 200))
        left = 80 - 26 * np.cos(y * 0.063)
        width = 1.25 + 22 * (1 + np.cos(0.13 * y))
        a, b = curves.ribbon_edges(left, left + width, y)
        self.assertLess(len(a), len(y) - 1)
        check_join(self, a, False)
        check_join(self, b, False)
        t = np.linspace(0, 1, 80)
        sa, sb = sample(a, t), sample(b, t)
        np.testing.assert_allclose(sa[..., 1], sb[..., 1], atol=1e-9)
        self.assertGreaterEqual(float((sb[..., 0] - sa[..., 0]).min()), 1.24999)
        for side, ref in [(a, left), (b, left + width)]:
            j = np.searchsorted(side[:, 3, 1], y).clip(0, len(side) - 1)
            t = (y - side[j, 0, 1]) / (side[j, 3, 1] - side[j, 0, 1])
            # Evaluate corresponding parameters one per source row.
            u = 1 - t
            weights = np.stack([u**3, 3 * t * u * u, 3 * t * t * u, t**3], 1)
            np.testing.assert_allclose((weights * side[j, :, 0]).sum(1), ref, atol=0.126)
        path = curves.ribbon_path(a, b)
        self.assertEqual(path.count("C"), 2 * len(a) + 2)
        self.assertTrue(path.endswith("Z"))
        self.assertNotIn("L", path)
        self.assertRaises(ValueError, curves.ribbon_edges, left, left + width, y[::-1])
        self.assertRaises(ValueError, curves.ribbon_edges, left, left - 1, y)


class ColourFields(unittest.TestCase):
    def test_gradient_is_continuous_along_both_axes(self):
        for h, w in ((8, 17), (17, 8)):
            mask = np.ones((h, w), bool)
            y, x = np.indices(mask.shape)
            rgb = np.uint8(np.stack([x * 12, 20 + y * 13, 232 - x * 6 - y * 3], 2))
            svg = document(mask.shape, colour_field._field(mask, rgb, (0, 0)))
            large = zoom(svg, 7)
            yy, xx = (np.indices(large.shape[:2]) + 0.5) / 7 - 0.5
            desired = np.stack([xx * 12, 20 + yy * 13, 232 - xx * 6 - yy * 3], 2)
            valid = (xx >= 1) & (xx <= w - 2) & (yy >= 1) & (yy <= h - 2)
            np.testing.assert_allclose(large[valid, :3], desired[valid], atol=1.6)
            self.assertEqual(large[valid, 3].min(), 255)

    def test_adjacent_islands_do_not_share_colour(self):
        mask = np.zeros((38, 96), bool)
        mask[5:24, 4:37] = True
        mask[18:36, 39:91] = True
        rgb = np.full((*mask.shape, 3), [250, 135, 147], np.uint8)
        rgb[:, 38:] = [66, 139, 204]
        rgb[:, :, 1] += np.arange(len(mask), dtype=np.uint8)[:, None]
        svg = document(mask.shape, colour_field._field(mask, rgb, (0, 0)))
        tree = ElementTree.fromstring(svg)
        ids = [el.attrib["id"] for el in tree.iter() if "id" in el.attrib]
        self.assertEqual(len(ids), len(set(ids)))
        m = zoom(svg, 8)
        # Test the isolation property directly, including the rounded alpha
        # fringes. The other island must not affect a single channel.
        for region in (slice(None, 38), slice(38, None)):
            alone = np.zeros_like(mask)
            alone[:, region] = mask[:, region]
            reference = zoom(document(mask.shape, colour_field._field(alone, rgb, (0, 0))), 8)
            support = reference[..., 3] > 0
            self.assertGreater(support.sum(), 10000)
            np.testing.assert_array_equal(m[support], reference[support])

    def test_support_veto_and_residual(self):
        rgb = np.ones((38, 55, 3), np.float32)
        mask = np.zeros((29, 34), np.uint8)
        cv2.line(mask, (2, 3), (27, 25), 1, 5)
        mask = mask > 0
        yy, xx = np.indices(mask.shape)
        dst = np.uint8(np.stack([191 + xx, 8 + yy, 73 + xx], axis=2))
        field = colour_field.Field(2, "hair_line", (0, 0, 34, 29), "A1", dst, mask, {})
        ids = np.full(rgb.shape[:2], 2, np.uint16)
        target = ids > 0
        allowed = target.copy()
        allowed[16:18] = False
        ids[11:13] = 3
        empty = np.zeros_like(ids, np.float32)
        patch = Patch(rgb, target, allowed, ids, ids, empty, empty, empty, empty, 3)
        local = (5, 4, 39, 33)
        svg, paint, weight, info = colour_field.paint(patch, field, local)
        self.assertTrue(np.isfinite(weight).all())
        authorised = np.zeros_like(target)
        authorised[4:33, 5:39] = mask
        authorised &= allowed & (ids == 2)
        np.testing.assert_array_equal(weight > 0, authorised)
        np.testing.assert_array_equal(paint, render(svg)[..., :3])
        self.assertLessEqual(info["vector_colour_error"], 3)
        edited = rgb + (paint - rgb) * weight[..., None]
        np.testing.assert_array_equal(edited[~authorised], rgb[~authorised])
        self.assertLessEqual(np.max(np.abs(edited[authorised] - paint[authorised])) * 255, 2.001)
        allowed[:] = False
        self.assertRaises(Skip, colour_field.paint, patch, field, local)

    def test_premixed_stain_gets_only_an_underpaint_margin(self):
        mask = np.zeros((22, 28), np.uint8)
        cv2.ellipse(mask, (14, 10), (8, 4), 33, 0, 360, 1, -1)
        mask = mask > 0
        y, x = np.indices(mask.shape)
        dst = np.uint8(np.stack([190 + x, 101 + y * 2, 177 - y], axis=2))
        base = np.full(dst.shape, [0.05, 0.7, 0.44], np.float32)
        ids = np.ones_like(mask, np.int32)
        field = colour_field.Field(1, "foreign_pigment", (0, 0, 28, 22), "A1", dst, mask, {})
        zero = np.zeros_like(ids, np.float32)
        patch = Patch(base, mask, ids > 0, ids, ids, zero, zero, zero, zero, 3)
        svg, brush, weight, meta = colour_field.paint(patch, field, field.box)
        self.assertEqual(meta["bleed_px"], 1)
        np.testing.assert_array_equal(np.uint8(np.rint(brush[mask] * 255)), dst[mask])
        np.testing.assert_array_equal(weight, mask.astype(np.float32))
        self.assertTrue(np.any((render(svg)[..., 3] > 0) & ~mask))
        patch.allowed[:, 14] = False
        _, _, guarded, meta = colour_field.paint(patch, field, field.box)
        self.assertEqual(meta["bleed_px"], 0)
        self.assertFalse(guarded[:, 14].any())
        patch.allowed[:] = True
        mask[10, 14] = False
        _, _, guarded, meta = colour_field.paint(patch, field, field.box)
        self.assertEqual(meta["bleed_px"], 0)
        self.assertFalse(guarded[10, 14])

    def test_ribbon_outer_edge_is_clipped_once(self):
        from hair_gradient import Ramp

        y = np.arange(6.0, 79.0)
        left = 17.2 + np.sin(y / 21.0) * 9
        rows = np.column_stack([left, left + 25.45, y])

        def stroke(count):
            colours = np.full((len(y), count, 3), [0.9, 0.37, 0.41])
            band = Ramp(1, (0, 0, 68, 86), "A1", None, rows, colours, {})
            return band.svg((86, 68), (0, 0))

        sparse = stroke(4)
        dense = stroke(49)
        self.assertEqual(dense.count("<clipPath "), 1)
        self.assertFalse("L" in dense.split(' d="')[1].split('"')[0])
        for factor in (1, 5):
            a = zoom(sparse, factor)[8 * factor : -10 * factor, :, 3]
            b = zoom(dense, factor)[8 * factor : -10 * factor, :, 3]
            np.testing.assert_array_equal(a, b)
            self.assertGreater(np.count_nonzero((b > 0) & (b < 255)), 20)
