"""One source coordinate system for annotations, targeting, crops and writeback."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from studio_models import LABELS


def slices(box):
    x0, y0, x1, y1 = box
    return np.s_[y0:y1, x0:x1]


def expand(box, size, padding):
    if not 0.20 < padding <= 2:
        raise ValueError("Each side requires >20% padding, up to 200%")
    l, t, r, b = box
    dx, dy = math.ceil((r - l) * padding), math.ceil((b - t) * padding)
    return max(0, l - dx), max(0, t - dy), min(size[0], r + dx), min(size[1], b + dy)


@dataclass(frozen=True)
class Grid:
    width: int
    height: int

    def __post_init__(self):
        if self.width < 16 or self.height < 24:
            raise ValueError("Grid needs at least 16 x 24 source pixels")

    def box(self, address):
        match = re.fullmatch(r"([A-D])([1-6])(?:\.([a-d])([1-4]))?", address)
        if match is None:
            try:
                l, t, r, b = map(int, address.split(","))
            except ValueError:
                raise ValueError(f"Expected B4.c2 or LEFT,TOP,RIGHT,BOTTOM: {address}") from None
            if not 0 <= l < r <= self.width or not 0 <= t < b <= self.height:
                raise ValueError(f"Box outside source: {address}")
            return l, t, r, b
        col, row, subcol, subrow = match.groups()
        x, y = ord(col) - 65, int(row) - 1
        if subcol is None:
            return (
                x * self.width // 4,
                y * self.height // 6,
                (x + 1) * self.width // 4,
                (y + 1) * self.height // 6,
            )
        x, y = 4 * x + ord(subcol) - 97, 4 * y + int(subrow) - 1
        return (
            x * self.width // 16,
            y * self.height // 24,
            (x + 1) * self.width // 16,
            (y + 1) * self.height // 24,
        )

    def locate(self, x, y):
        if not (0 <= x < self.width and 0 <= y < self.height):
            raise ValueError("Anchor outside source")
        # Inverse of floor-divided boundaries, also for nonmultiples of 16/24.
        i, j = ((x + 1) * 16 - 1) // self.width, ((y + 1) * 24 - 1) // self.height
        return f"{chr(65 + i // 4)}{1 + j // 4}.{chr(97 + i % 4)}{1 + j % 4}"

    def cells(self):
        for j in range(6):
            for i in range(4):
                name = f"{chr(65 + i)}{j + 1}"
                yield name, self.box(name)

    def draw(self, plate):
        result = plate.copy()
        draw = ImageDraw.Draw(result, "RGBA")
        font = ImageFont.load_default(size=max(10, min(self.width // 58, 24)))
        for n, length, vertical in [(16, self.width, True), (24, self.height, False)]:
            for i in range(1, n):
                p = i * length // n
                xy = (p, 0, p, self.height) if vertical else (0, p, self.width, p)
                color = (24, 80, 103, 125) if i % 4 == 0 else (49, 100, 126, 48)
                draw.line(xy, color, width=2 if i % 4 == 0 else 1)
        for name, (x, y, _, _) in self.cells():
            badge(draw, x + 5, y + 5, name, font)
        return result


def badge(draw, x, y, text, font):
    l, t, r, b = draw.textbbox((x + 5, y + 4), text, font=font, anchor="lt")
    draw.rounded_rectangle((l - 5, t - 4, r + 5, b + 4), radius=4, fill=(11, 43, 60, 228))
    draw.text((x + 5, y + 4), text, font=font, fill="white", anchor="lt")


PART_NAMES = LABELS + (
    "boot",
    "sleeve",
    "ornament",
    "eye",
    "bodice",
    "braid",
    "frill",
    "ribbon",
    "lace",
    "tassel",
    "apron",
    "collar",
    "bangs",
    "neck",
)


def apply_guide(path, digest, labels, visible):
    """Review contours belong to one source file only. Later polygons cover earlier ones."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, dict) or record.get("source_sha256") != digest:
        raise ValueError("Part guide belongs to a different source")
    if not isinstance(record.get("polygons"), list) or not record["polygons"]:
        raise ValueError("Part guide needs polygons")
    reviewed = np.zeros_like(visible)
    locked = np.zeros_like(visible)
    for item in record["polygons"]:
        if not isinstance(item, dict) or item.get("part") not in PART_NAMES:
            raise ValueError("Unknown part in guide")
        pts = np.asarray(item.get("points"))
        if (
            pts.ndim != 2
            or pts.shape[1] != 2
            or len(pts) < 3
            or pts.dtype.kind not in "iu"
            or pts.min() < 0
            or np.any(pts >= labels.shape[::-1])
        ):
            raise ValueError("Polygon needs at least three integer points inside the source")
        x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
        sl = np.s_[y : y + h, x : x + w]
        region = np.zeros((h, w), np.uint8)
        cv2.fillPoly(region, [np.int32(pts - [x, y])], 1)
        selected = (region != 0) & visible[sl]
        labels[sl][selected] = PART_NAMES.index(item["part"])
        reviewed[sl] |= selected
        if item.get("protect"):
            locked[sl] |= selected
    return reviewed, locked


def atlas(plate, labels, confidence, visible, depth, grid, reviewed=None):
    """Connected islands get separate IDs. Use interior anchors, never box centres."""
    ids = np.zeros(labels.shape, np.uint16)
    records = []
    # Keep a low-confidence island unassigned rather than projecting a body part
    # across the silhouette. A close pair of limbs retains separate ATR labels.
    if reviewed is None:
        reviewed = np.zeros_like(visible)
    known = visible & ((confidence >= 0.55) | reviewed)
    for code, name in enumerate(PART_NAMES):
        if not code or not (labels == code).any():
            continue
        count, cc, stats, _ = cv2.connectedComponentsWithStats(np.uint8(known & (labels == code)))
        for k in range(1, count):
            x, y, w, h, area = map(int, stats[k])
            if area < max(12, labels.size // 12000):
                continue
            box = (x, y, x + w, y + h)
            sl = slices(box)
            island = cc[sl] == k
            number = len(records) + 1
            ids[sl][island] = number
            dist = cv2.distanceTransform(np.pad(np.uint8(island), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            dy, dx = np.unravel_index(dist.argmax(), dist.shape)
            ax, ay = x + int(dx), y + int(dy)
            automatic = island & ~reviewed[sl]
            score = round(float(confidence[sl][automatic].mean()), 3) if automatic.any() else None
            records.append(
                {
                    "id": number,
                    "part": name,
                    "box": box,
                    "pixels": area,
                    "anchor": [ax, ay],
                    "grid": grid.locate(ax, ay),
                    "score": score,
                    "reviewed_pixels": area - int(automatic.sum()),
                    "depth": round(float(np.median(depth[sl][island])), 4),
                }
            )
    palette = np.array(
        [
            [0, 0, 0],
            [122, 90, 184],
            [55, 153, 191],
            [74, 83, 135],
            [42, 154, 128],
            [190, 91, 157],
            [95, 110, 196],
            [63, 131, 204],
            [164, 147, 113],
            [73, 83, 167],
            [88, 69, 155],
            [246, 173, 85],
            [204, 129, 84],
            [206, 98, 101],
            [218, 92, 137],
            [203, 134, 70],
            [60, 101, 128],
            [138, 99, 118],
            [86, 99, 200],
            [161, 81, 185],
            [225, 156, 46],
            [25, 126, 80],
            [156, 62, 144],
            [21, 135, 155],
            [164, 134, 198],
            [143, 91, 160],
            [228, 141, 77],
            [215, 102, 66],
            [76, 159, 152],
            [102, 149, 136],
            [53, 146, 184],
            [255, 174, 125],
        ],
        np.uint8,
    )
    overlay = np.array(plate)
    assigned = ids != 0
    overlay[assigned] = 0.57 * overlay[assigned] + 0.43 * palette[labels[assigned]]
    picture = Image.fromarray(overlay)
    draw = ImageDraw.Draw(picture, "RGBA")
    font = ImageFont.load_default(size=max(10, min(grid.width // 70, 22)))
    occupied = []
    for rec in sorted(records, key=lambda r: -r["pixels"]):
        if rec["pixels"] < max(40, labels.size // 800):
            continue
        ax, ay = rec["anchor"]
        title = f"{rec['id']} {rec['part']}"
        w, h = int(font.getlength(title)) + 12, font.size + 10
        x = max(0, min(ax - w // 2, grid.width - w))
        y = max(0, min(ay - h // 2, grid.height - h))
        if not any(x < r and l < x + w and y < b and t < y + h for l, t, r, b in occupied):
            badge(draw, x, y, title, font)
            occupied.append((x, y, x + w, y + h))
    return ids, records, picture
