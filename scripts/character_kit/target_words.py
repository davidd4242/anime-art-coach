"""A deliberately bounded Chinese request parser. Ambiguity is part of the result."""

from __future__ import annotations

import re
import unicodedata

CHARACTERS = str.maketrans(
    {
        "髮": "发",
        "頭": "头",
        "絲": "丝",
        "瀏": "刘",
        "帶": "带",
        "臉": "脸",
        "畫": "画",
        "側": "侧",
        "邊": "边",
        "顏": "颜",
        "陰": "阴",
        "飾": "饰",
        "膚": "肤",
        "標": "标",
        "線": "线",
        "區": "区",
        "襪": "袜",
        "臂": "臂",
        "褲": "裤",
        "藍": "蓝",
        "紅": "红",
        "綠": "绿",
        "黃": "黄",
        "裏": "里",
        "細": "细",
        "刪": "删",
        "換": "换",
        "動": "动",
        "護": "护",
        "變": "变",
        "僅": "仅",
        "條": "条",
        "縮": "缩",
        "視": "视",
        "圖": "图",
        "請": "请",
        "領": "领",
        "調": "调",
        "淺": "浅",
        "別": "别",
        "點": "点",
        "減": "减",
        "弱": "弱",
        "摺": "折",
        "讓": "让",
        "錯": "错",
        "貓": "猫",
        "環": "环",
        "絨": "绒",
        "綁": "绑",
        "間": "间",
    }
)
DETAILS = {
    "hanging_detail": ("trim", r"毛球|绒球"),
    "pleated_panel": ("cloth", r"(?:头饰|头上|发箍)(?:上|的|上的)?(?:荷叶边|褶边|褶布)|褶边头饰"),
    "exposed_skin": ("leg", r"(?:凉鞋|小腿|腿上|脚踝)(?:上|的|上的)?绑带(?:之)?间的?皮肤"),
}
TARGETS = {
    "pupil": r"瞳孔|瞳心",
    "iris": r"虹膜|瞳色|眼珠",
    "brow": r"眉毛|眉尾|眉头|眉峰|眉弓",
    "eye": r"眼睛|[左右]眼|眼白|眼角|眼眸|眼部|睫毛|双眼|眼里",
    "mouth": r"嘴|唇|口型",
    "nose": r"鼻",
    "face": r"脸|面颊|面部|腮红",
    "trim": r"发饰|头饰|装饰|饰物|饰品|饰带|蝴蝶结|系带|发夹|胸针|纽扣|扣子|金扣|饰扣|宝石|吊坠|项链|铃铛|毛球|绒球|发箍",
    "hair": r"头发|发丝|发束|刘海|辫|发尾|发梢|长发|鬓发|染发|[红蓝白黑金粉紫橙灰绿棕银]色?发",
    "arm": r"手臂|胳膊|手腕|上臂|小臂|手背|手指|手掌|肩膀|[左右]手|手肘",
    "leg": r"腿|膝|脚踝",
    "shoe": r"鞋|靴|袜",
    "cloth": r"衣|裙|袖|领口|布料|面料|披风|服装|褶皱|荷叶边|褶边|腰封",
    "extra": r"尾巴|挂件|吉祥物|宠物|飘浮物|附属物",
    "skin": r"皮肤|肤色|皮肉",
}
ROLES = {
    "highlight": r"高光|反光|亮斑|光斑|亮点|亮纹",
    "shadow": r"阴影|暗面|投影|暗部|暗影|明暗交界",
    "line": r"线稿|描线|勾线|描边|轮廓|内线|睫毛|细线|黑线|边界线",
    "base": r"底色|固有色|平涂|受光面",
    "motif": r"图案|纹理|花纹|印花|纹样",
}
STREAK = r"(?:白|浅色|亮色|浅白|发白|白色)[的色\s]*(?:孤立的?|单独的?)?(?:细|亮|短|长)?(?:线|条纹|划痕|道子|杠)|白色笔划|孤立亮纹|亮线"
PROTECT = r"保留|保护|保持|不要|(?<![识分特])别(?=动|碰|改|删|处理|修|去|擦|影响|清)|不能|避开|不改|不动|勿动"
VERBS = {
    "remove": r"擦掉|去掉|移除|清理|去除|消除|删|抹掉|清除",
    "repair": r"修复|修正|修一下|修补|处理|重画|调整|改色|改成|换成",
    "weaken": r"淡化|减淡|减弱|减轻|变浅|弱化",
    "strengthen": r"加深|强化|加重|增强",
    "locate": r"标出|找|定位|选中|标注|看看|检查|指出|看一下|查看|圈出|选出|识别",
}


def normalized(text):
    if not isinstance(text, str) or len(text) > 1200:
        raise ValueError("Use one short request for one target")
    return unicodedata.normalize("NFKC", text).translate(CHARACTERS).strip()


def _terms(text, lexicon):
    return [k for k, expr in lexicon.items() if re.search(expr, text)]


def parse(text):
    """Keep the original words, the executable constraints, and explicit stop reasons."""
    clean = normalized(text)
    segments = re.split(r"[,，。!！;；\n]+", clean)
    requests = []
    keep = []
    for clause in segments:
        stop = re.search(PROTECT, clause)
        if stop:
            keep.append(clause[stop.start() :])
            clause = clause[: stop.start()]
        if clause.strip():
            requests.append(clause.strip())
    body = " ".join(requests)
    preserved = " ".join(keep)
    actions = _terms(body, VERBS)
    targets = _terms(body, TARGETS)
    detail = [name for name, (_, expr) in DETAILS.items() if re.search(expr, body)]
    if len(detail) == 1:
        kind, expr = DETAILS[detail[0]]
        rest = re.sub(expr, "", body)
        targets = list(dict.fromkeys([kind, *_terms(rest, TARGETS)]))
    roles = _terms(body, ROLES)
    exceptions = set(_terms(preserved, ROLES) + _terms(preserved, TARGETS))
    if "刘海" in preserved:
        exceptions.add("fringe")
        if not re.search(TARGETS["hair"], preserved.replace("刘海", "")):
            exceptions.discard("hair")
    if re.search(STREAK, preserved):
        exceptions.add("streak")
    streak = bool(re.search(STREAK, body)) and ("hair" in targets or not targets)
    if streak:
        targets = ["hair"]
        roles = ["streak"]
    if "eye" in targets and "眼白" in body:
        targets[targets.index("eye")] = "sclera"
    if "eye" in targets and "眼角" in body:
        targets[targets.index("eye")] = "corner"
    if any(t in targets for t in ("iris", "pupil")) and "eye" in targets:
        targets.remove("eye")
    if "shoe" in targets and "leg" in targets and re.search(r"腿上|腿部的|小腿处", body):
        targets.remove("leg")
    if (
        "trim" in targets
        and len(targets) > 1
        and re.search(r"(?:上|处|旁|的)(?:的)?(?:金扣|纽扣|发饰|饰物|蝴蝶结|装饰|铃铛)", body)
    ):
        targets = ["trim"]
    if "skin" in targets and len(targets) > 1:
        targets.remove("skin")
    if "face" in targets and any(t in targets for t in ("iris", "pupil", "eye", "mouth", "nose", "brow")):
        targets.remove("face")
    if "motif" in roles and "cloth" not in targets and not targets:
        targets = ["cloth"]
    sides = [k for k, c in [("left", "左"), ("right", "右")] if c in body]
    frame = (
        "image"
        if re.search("画面|图中|屏幕|图片|图的|图上|视角", body)
        else ("character" if re.search("角色|人物|本人|自身|她的|他的", body) else "unspecified")
    )
    side = sides[0] if len(sides) == 1 else None
    problems = []
    if len(detail) > 1:
        problems.append("multiple_subfeatures")
    if re.search(r"如果|除非|是否|假如|要是|的话|才(?:能|可)|一旦|看情况", clean):
        problems.append("conditional_request")
    if keep and not body:
        problems.append("preserve_only")
    if any(
        not (_terms(phrase, ROLES) or _terms(phrase, TARGETS) or re.search(STREAK, phrase)) for phrase in keep
    ):
        problems.append("unresolved_preservation")
    if len(targets) > 1 or len(roles) > 1 or len(sides) > 1 or len(set(actions) - {"locate"}) > 1:
        problems.append("multiple_targets_or_actions")
    if set(targets + roles) & exceptions:
        problems.append("protected_target")
    if "刘海" in body and "fringe" in exceptions:
        problems.append("protected_target")
    if re.search("上次|之前|那一个|另一处|一样的|再来|和刚才|上一张|第二个|第一个|前一张", body):
        problems.append("unresolved_reference")
    if re.search("左|右", body) and frame == "unspecified":
        problems.append("unspecified_left_right")
    if re.search(
        "不要|不能|(?<![识分特])别|不确定|不该|禁止|不可|不许|不准|不需|不得|除外|不去|先停|不用|暂不|先不|不删|取消",
        body,
    ):
        problems.append("negative_request")
    if re.search("只看|只查|只定位|只标|仅看|先看|先查|只预览|先标|只识别|只检查", clean):
        actions = ["locate"]
    if re.search("前景|后景|前一束|后一束|前面那|后面那|靠前的|靠后的|最前|最后一|第一根|第二根", body):
        problems.append("unverified_depth_reference")
    if re.search("除了|以外|之外|除去|排除|除却", body):
        problems.append("unresolved_exclusion")
    if re.search(
        r"(?:再|然后|顺便|同时|并且|并|接着)(?:把|将)?.{0,8}(?:修复|清理|去除|去掉|调整|擦掉|改成|加深|删)",
        body,
    ):
        problems.append("multiple_operations")
    spot = bool(re.search("色斑|脏色|污渍|瑕疵|异色|杂色|异常色", body)) and not streak
    if spot and not targets:
        problems.append("missing_spot_material")
    if "眼角" in body and "眼白" in body:
        problems.append("multiple_subfeatures")
    area = None
    for k, expr in [
        ("fringe", "刘海"),
        ("tips", "发尾|发梢"),
        ("thigh", "大腿"),
        ("calf", "小腿"),
        ("knee", "膝"),
        ("sleeve", "袖"),
        ("skirt", "裙"),
        ("hand", "手腕|手背|手指|手掌|[左右]手"),
        ("shoulder", "肩膀"),
    ]:
        if re.search(expr, body):
            area = k
            break
    red = bool(re.search(r"红色?(?:染|头|长)?发|染红|发(?:梢|尾|束|丝)的?红色", body))
    hair_colours = re.findall(
        r"([蓝白黑金粉紫橙灰绿棕银])色?(?:染|头|长)?发|([蓝白黑金粉紫橙灰绿棕银])色?刘海", body
    )
    colour = next((f or s for f, s in hair_colours), None)
    if (red and colour) or len(set(hair_colours)) > 1 or (colour and streak):
        problems.append("ambiguous_colour_assignment")
    address = re.search(r"(?<![A-Za-z0-9])([A-D])([1-6])(?:\.([a-d])([1-4]))?(?![A-Za-z0-9.])", body)
    if (re.search(r"[A-Za-z]\d+\.", body) and not address) or len(re.findall(r"[A-D][1-6]", body)) > 1:
        problems.append("invalid_grid")
    return {
        "text": text,
        **({"detail": detail[0]} if len(detail) == 1 else {}),
        "target_phrase": body,
        "keep_phrases": keep,
        "protect": sorted(exceptions),
        "action": actions[0] if actions else "locate",
        "target": targets[0] if len(targets) == 1 else None,
        "role": roles[0] if len(roles) == 1 else None,
        "side": side,
        "orientation": frame,
        "area": area,
        "red_hair": red,
        "hair_colour": colour,
        "colour_spot": spot,
        "grid": address[0] if address else None,
        "unresolved": problems,
    }
