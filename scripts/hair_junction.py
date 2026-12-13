"""Restore a pale foreground lock interrupted at the termination of another lock."""

from __future__ import annotations

import itertools

import numpy as np
from colour_field import ease, patches
from flow_spline import smooth


def _runs(line):
    return np.flatnonzero(np.diff(np.pad(np.int8(line), 1))).reshape(-1, 2)


def _junctions(mask, alpha, scale, limit):
    # Locate the closing end of a genuine transparent cleft, then follow
    # the two outer edges until the passing strand has emerged again.
    for y in range(max(int(limit), 2), len(mask) - 2):
        runs = _runs(mask[y])
        for (left, a), (b, r) in itertools.pairwise(runs):
            width = int(r - b)
            if (
                b - a > max(4, 0.003 * scale)
                or not max(5, 0.003 * scale) <= width < 0.024 * scale
                or a - left < scale * 0.012
            ):
                continue
            if not mask[y + 1, a - 1 : b + 1].all() or not (alpha[y, a:b] < 245).any():
                continue
            if alpha[y - 1, a:b].min() > 160 and alpha[y - 2, a:b].min() > 160:
                continue
            k = max(7, width)
            inner = []
            outer = []
            rows = []
            for row in range(max(0, y - 2 * k), min(len(mask), y + 5 * k)):
                spans = _runs(mask[row])
                near = spans[(spans[:, 1] > a - 3 * k) & (spans[:, 1] < r + 3 * k)]
                if not len(near):
                    continue
                if row <= y:
                    if len(near) < 2:
                        continue
                    j = np.argmin(abs(near[:, 1] - a))
                    if j >= len(near) - 1:
                        continue
                    inner.append(int(near[j, 1]))
                    outer.append(int(near[j + 1, 1]))
                else:
                    if not outer:
                        break
                    j = np.argmin(abs(near[:, 1] - outer[-1]))
                    if abs(near[j, 1] - outer[-1]) > max(4, width / 4):
                        break
                    outer.append(int(near[j, 1]))
                    inner.append(np.nan)
                rows.append(row)
            t = np.asarray(rows, dtype=int)
            before = t <= y
            if before.sum() < 0.75 * k or (~before).sum() < 1.8 * k:
                continue
            inner = np.asarray(inner)
            outer = np.asarray(outer)
            slope, base = np.polyfit(t[before] - y, inner[before], 1)
            behind = np.polyfit(t[before] - y, outer[before], 1)[0]
            j = int(np.argmin(outer[~before]) + before.sum())
            if j > len(t) - 1 - 0.6 * k:
                continue
            tip = t[j]
            if tip - y <= k * 0.52:
                continue
            after = t > tip
            front = np.polyfit(t[after] - y, outer[after], 1)[0]
            predicted = base + slope * (tip - y)
            if slope < 0.03 or front < 0.01 or behind > 0.3 or abs(predicted - outer[j]) > 1.1 * k:
                continue
            keep = before | (t >= tip + 1)
            fit = smooth(t[keep], np.where(before, inner, outer)[keep], 2, regularize=0.01)
            yield int(y), int(tip), k, t, fit


def _interruption(lab, ids, y, tip, k, rows, fit):
    # Compare the same transverse coordinate of the foreground lock.
    offset = np.arange(1, round(1.8 * k) + 1) - 0.5
    x = np.clip(np.rint(fit(rows)[:, None] - offset - 0.5).astype(int), 0, ids.shape[1] - 1)
    band = (offset >= 0.2 * k) & (offset <= 0.68 * k)
    z = lab[rows[:, None], x]
    profile = np.median(z[:, band, 0], axis=1)
    radius = max(1, round(k * 0.22))
    drop = np.zeros(len(rows))
    for j in range(radius, len(rows) - radius):
        if -k < rows[j] - tip < 1.65 * k:
            drop[j] = np.median(profile[j : j + radius]) - np.median(profile[j - radius : j])
    peak = int(np.argmax(drop))
    step = int(rows[peak])
    after = (rows > step + 0.42 * k) & (rows < step + 1.55 * k)
    if drop[peak] < 5.5 or after.sum() < 0.43 * k or np.median(profile[rows < y]) < 78:
        return None
    data = z[after][:, band]
    light = np.median(data, axis=(0, 1))
    if light[0] < 92 or np.linalg.norm(light[1:]) > 11:
        return None
    owners = ids[rows[:, None], x]
    samples = owners[after][:, band]
    part = int(np.bincount(samples.ravel()).argmax())
    if not part or np.mean(samples == part) < 0.83 or np.mean(owners[rows < y][:, band] == part) < 0.77:
        return None
    return part, step, light, np.median(z[after], axis=0), float(drop[peak])


def detect(fields, rgb, lab, ids, names, ink, alpha, allowed, grid, limit):
    hair = (alpha >= 245) & np.isin(ids, [i for i, j in names.items() if j == "hair"])
    for sign in (1, -1):
        for y, tip, k, rows, fit in _junctions(hair[:, ::sign], alpha[:, ::sign], min(ids.shape), limit):
            rec = _interruption(lab[:, ::sign], ids[:, ::sign], y, tip, k, rows, fit)
            if rec is None:
                continue
            part, step, light, bank, jump = rec
            if names.get(part) != "hair":
                continue
            start = max(0, y - 4 * k)
            bottom = int(rows[-1]) + 1
            base = fit(rows)
            a = max(0, round(base.min() - 4 * k))
            b = min(ids.shape[1], round(base.max()) + 3)
            if sign < 0:
                a, b = ids.shape[1] - b, ids.shape[1] - a
            sl = np.s_[start:bottom, a:b]
            source = lab[sl]
            l, p, q = source.transpose(2, 0, 1)
            x = np.arange(a, b) + 0.5
            if sign < 0:
                x = ids.shape[1] - x
            t = np.arange(start, bottom)[:, None]
            # Bound the upstream extrapolation of the sighted edge.
            edge = fit(np.maximum(t, rows[0])) + np.minimum(t - rows[0], 0) * np.clip(
                fit(rows[0], 1), -0.95, 0.95
            )
            d = edge - x
            first = max(y - 3.45 * k, 1)
            index = np.rint(d - 0.5).astype(int).clip(0, len(bank) - 1)
            goal = bank[index] * 0.14 + light * 0.86
            amount = ease((t - first) / (1.15 * k)) * ease((step + 2.70 * k - t) / k)
            amount = amount * ease((d - 0.68) / max(1, 0.1 * k)) * ease((1.54 * k - d) / max(2, 0.38 * k))
            amount *= ease((l - 64) / 9) * ease((34.0 - p) / 8) * ease((16.0 - abs(q + 3)) / 2.5)
            amount *= hair[sl] & allowed[sl] & (ids[sl] == part) & (ink[sl] < 0.15)
            amount[amount < 0.025] = 0
            axis = np.linspace(rows[0], rows[-1], 11)
            xi = fit(axis)
            if sign < 0:
                xi = ids.shape[1] - xi
            record = {
                "purpose": "interrupted pale foreground lock",
                "flow_axis": np.column_stack([xi, axis]).round(3).tolist(),
                "light_jump": round(jump, 3),
                "cleft_y": y,
                "rejoin_y": step,
                "reference_lab": light.astype(float).round(3).tolist(),
            }
            patches(
                fields,
                "cross_residue",
                part,
                "hair",
                grid,
                (a, start),
                rgb[sl],
                np.float32(goal),
                np.float32(amount),
                record,
            )
            allowed[sl] &= ~(amount > 0)
