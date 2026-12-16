"""R24-D 单图缺陷实例匹配：色斑 spot、串色 bleed、阴影污染 shadow。

match(truth, predictions) 做稳定的一对一匹配：
1. 仅同类别可配对；bleed 还要求 donor、receiver 两面与方向都一致。
2. 交集/真值面积 >= 80%（bleed 为 90%），且交集/预测面积 >= 80%。
3. 先最大化合法配对数，再最大化 IoU 总和；重复预测只能占一个真值。
4. 内部按 id 排序后求解，打乱输入顺序得到完全相同的结果。
5. 真值 bleed 可选 donor_mask（供色面，须与其 mask 不相交）；碰到它的预测不能配对。
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

KINDS = ("spot", "bleed", "shadow")
# 阈值用整数分数表示，边界比较走整数运算，避免浮点误差
COVERAGE_MIN = {"spot": (8, 10), "bleed": (9, 10), "shadow": (8, 10)}
PURITY_MIN = (8, 10)


class DefectInputError(ValueError):
    """输入结构或取值不合法。"""


def _nonempty_str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise DefectInputError(f"{where} 必须是非空字符串，得到 {value!r}")
    return value


def _bool_mask(mask: Any, where: str, shape: list) -> int:
    """校验二维非空 numpy bool 蒙版并统一尺寸，返回面积。"""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.bool_:
        raise DefectInputError(f"{where} 必须是 numpy bool 数组")
    if mask.ndim != 2:
        raise DefectInputError(f"{where} 必须是二维，得到 {mask.ndim} 维")
    area = int(np.count_nonzero(mask))
    if area == 0:
        raise DefectInputError(f"{where} 不能为空")
    if not shape:
        shape.append(mask.shape)
    elif mask.shape != shape[0]:
        raise DefectInputError(f"{where} 尺寸 {mask.shape} 与先前蒙版尺寸 {shape[0]} 不一致")
    return area


def _validate(items: Any, name: str, shape: list) -> list[dict]:
    """校验并整理一份实例列表；shape 在 truth 与 predictions 之间共享。"""
    if not isinstance(items, list):
        raise DefectInputError(f"{name} 必须是 list，得到 {type(items).__name__}")
    seen: set[str] = set()
    records = []
    for index, item in enumerate(items):
        where = f"{name}[{index}]"
        if not isinstance(item, dict):
            raise DefectInputError(f"{where} 必须是 dict，得到 {type(item).__name__}")
        for key in ("id", "kind", "mask"):
            if key not in item:
                raise DefectInputError(f"{where} 缺少字段 {key!r}")
        ident = _nonempty_str(item["id"], f"{where}.id")
        if ident in seen:
            raise DefectInputError(f"{name} 中 id {ident!r} 重复")
        seen.add(ident)
        kind = item["kind"]
        if not isinstance(kind, str) or kind not in KINDS:
            raise DefectInputError(f"{where}.kind 必须是 {KINDS} 之一，得到 {kind!r}")
        mask = item["mask"]
        area = _bool_mask(mask, f"{where}.mask", shape)
        faces = donor_mask = None
        if kind == "bleed":
            for key in ("donor", "receiver"):
                if key not in item:
                    raise DefectInputError(f"{where} 为 bleed，缺少字段 {key!r}")
            donor = _nonempty_str(item["donor"], f"{where}.donor")
            receiver = _nonempty_str(item["receiver"], f"{where}.receiver")
            if donor == receiver:
                raise DefectInputError(f"{where} 的 donor 与 receiver 不能相同")
            faces = (donor, receiver)
            if name == "truth" and "donor_mask" in item:
                donor_mask = item["donor_mask"]
                _bool_mask(donor_mask, f"{where}.donor_mask", shape)
                if np.any(donor_mask & mask):
                    raise DefectInputError(f"{where}.donor_mask 不能与其 mask 相交")
        records.append(
            {"id": ident, "kind": kind, "mask": mask, "area": area, "faces": faces, "donor_mask": donor_mask}
        )
    return sorted(records, key=lambda record: record["id"])


def _pair(truth: dict, pred: dict) -> dict | None:
    """合法时返回配对指标，否则返回 None。"""
    if truth["kind"] != pred["kind"] or truth["faces"] != pred["faces"]:
        return None
    if truth["donor_mask"] is not None and np.any(truth["donor_mask"] & pred["mask"]):
        return None  # 预测混入了供色面，哪怕只碰到一个像素也不配对
    inter = int(np.count_nonzero(truth["mask"] & pred["mask"]))
    num, den = COVERAGE_MIN[truth["kind"]]
    if inter * den < num * truth["area"]:
        return None
    if inter * PURITY_MIN[1] < PURITY_MIN[0] * pred["area"]:
        return None
    union = truth["area"] + pred["area"] - inter
    return {
        "truth": truth["id"],
        "prediction": pred["id"],
        "coverage": inter / truth["area"],
        "purity": inter / pred["area"],
        "iou": inter / union,
    }


def match(truth: list[dict], predictions: list[dict]) -> dict:
    """返回 {"matches": [...], "missed": [真值id], "extra": [预测id]}，均为 JSON 原生类型。"""
    shape: list = []
    gts = _validate(truth, "truth", shape)
    preds = _validate(predictions, "predictions", shape)
    legal: dict[tuple[int, int], dict] = {}
    for i, gt in enumerate(gts):
        for j, pred in enumerate(preds):
            pair = _pair(gt, pred)
            if pair is not None:
                legal[(i, j)] = pair
    matches: list[dict] = []
    if legal:
        # 每对合法配对的权重 = big + IoU；IoU 总和 <= 配对数 < big，
        # 因此最大化总权重等价于先最大化配对数、再最大化 IoU 总和。
        big = float(min(len(gts), len(preds)) + 1)
        weight = np.zeros((len(gts), len(preds)), dtype=float)
        for (i, j), pair in legal.items():
            weight[i, j] = big + pair["iou"]
        rows, cols = linear_sum_assignment(weight, maximize=True)
        for i, j in zip(rows.tolist(), cols.tolist()):
            if (i, j) in legal:
                matches.append(legal[(i, j)])
    matched_truth = {m["truth"] for m in matches}
    matched_pred = {m["prediction"] for m in matches}
    return {
        "matches": sorted(matches, key=lambda m: m["truth"]),
        "missed": [gt["id"] for gt in gts if gt["id"] not in matched_truth],
        "extra": [pred["id"] for pred in preds if pred["id"] not in matched_pred],
    }
