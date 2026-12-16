"""Offline entry points for character-safe illustration processing."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser():
    app = argparse.ArgumentParser(description="Anime Art Coach · 离线角色工具。生成前以原稿为唯一几何输入。")
    sub = app.add_subparsers(dest="command", required=True)

    def action(name, help_text, *, models=False):
        p = sub.add_parser(name, help=help_text, description=help_text)
        if models:
            p.add_argument("--models", type=Path, default=ROOT / "models/studio")
        return p

    def arguments(p, *names):
        for name in names:
            p.add_argument(name, type=Path)

    def fold_options(p):
        p.add_argument(
            "--support-accel",
            type=float,
            nargs=2,
            metavar=("AX", "AY"),
            help="指定支点参考系的假设加速度，单位 g，向右和向下为正。0 0 表示静止",
        )
        p.add_argument("--compare-loads", action="store_true", help="另比较支点向左和向右各 0.5 g 的情况")

    def cel_options(p):
        p.add_argument("--lock-hue", action="store_true", help="确认有共同偏色时仍保持输入发色和肤色的色相")
        p.add_argument(
            "--cel-mode",
            choices=["connected", "adaptive", "pixel"],
            default="connected",
            help="连通色面限色、复核边界并在细节版修复蒙版外接缝，或逐像素选色",
        )
        p.add_argument("--layers", type=Path, help="同一成图的可见图层目录，用于细节版")

    p = action("scan-colour", "只读检查色斑、串色和阴影污染，输出定位图及原尺寸蒙版")
    arguments(p, "source", "output")
    p = action("fix-spills", "整图核对串色方向，在副本合并所有可信串色修复")
    arguments(p, "source", "output")
    p.add_argument("--review", type=Path, help="重查判读记录，未指定时直接离线分析原图")
    p.add_argument("--candidate", action="append", help="仅处理列出的可信串色 ID，可重复指定")
    p.add_argument("--edit-lock", type=Path, help="原尺寸灰度 PNG，非零像素禁止修改")
    p = action("colour-cards", "为 Codex 或本机视觉模型制作不带预测类别的原图和局部观察卡")
    arguments(p, "source", "output")
    p.add_argument("--all", dest="all_cards", action="store_true", help="全部候选都交给视觉模型")
    p = action("judge-colour", "独立判读材质、光影和污染成因，输出复核结论，不直接改色")
    arguments(p, "source", "cards", "output")
    reader = p.add_mutually_exclusive_group(required=True)
    reader.add_argument("--answers", type=Path, help="与这批图卡绑定的 Codex 观察 JSON")
    reader.add_argument("--local-vision", help="已安装的本地视觉模型名称及标签，仅回环地址")
    reader.add_argument("--offline", action="store_true", help="不请求视觉模型，保留待复核项")
    p.add_argument("--vision-port", type=int, default=11434)
    p = action("localize-colour", "根据整图观察的局部范围、异色内点和完好取色点生成只读提案")
    arguments(p, "source", "output")
    p.add_argument("--kind", required=True, choices=("spot", "bleed", "shadow"))
    p.add_argument("--box", required=True, type=int, nargs=4, metavar=("L", "T", "R", "B"))
    p.add_argument("--point", required=True, type=int, nargs=2, metavar=("X", "Y"))
    p.add_argument("--receiver", required=True, type=int, nargs=2, metavar=("X", "Y"))
    p.add_argument("--donor", type=int, nargs=2, metavar=("X", "Y"))
    p = action("fix-colour", "依照已确定的单一问题，修复副本并保留原图、改动范围和局部 SVG")
    arguments(p, "source", "output")
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--candidate", help="在原图上重新核验 scan-colour 给出的候选 ID")
    target.add_argument("--mask", type=Path, help="原尺寸黑白 PNG，白色为允许修改的范围")
    target.add_argument("--proposal", type=Path, help="本次要修复的 localize-colour 提案目录")
    p.add_argument("--kind", choices=("spot", "bleed", "shadow"), help="指定蒙版时必填")
    p.add_argument("--donor", type=int, nargs=2, metavar=("X", "Y"), help="串色的供色侧内点")
    p.add_argument("--receiver", type=int, nargs=2, metavar=("X", "Y"), help="受染侧干净内点")
    p.add_argument("--edit-lock", type=Path, help="原尺寸灰度 PNG，非零像素禁止修改")
    p.add_argument("--review", type=Path, help="选定 judge-colour 中一个 ready 的 ID，并比较修复方案")
    p.add_argument("--compare", action="store_true", help="在已给定位置比较同面补色、保明度或反混色")
    p = action("inspect", "只读原稿，输出原尺寸部位、骨架、发束、层序、受力与明暗证据", models=True)
    arguments(p, "source", "output")
    p.add_argument("--mechanics", action="store_true", help="加做衣料平面应力和惯性假设分析")
    fold_options(p)
    p.add_argument("--layers", action="store_true", help="另存按明暗角色分开的可见像素，不补画遮挡")
    p = action("fold-directions", "复用读图记录，估计重力、惯性、牵拉和挤压下的衣褶方向")
    arguments(p, "source", "inspection", "output")
    fold_options(p)
    p = action("verify-folds", "验证衣料网格归属、方向和受力平衡记录")
    arguments(p, "source", "inspection", "output")
    p = action("verify-inspection", "核对自动读图结果、坐标和原稿摘要")
    arguments(p, "source", "output")
    p = action("inspect-point", "查询已核验读图中的部位、发束、色号与复核理由")
    arguments(p, "source", "inspection")
    p.add_argument("--point", nargs=2, action="append", required=True, type=int, metavar=("X", "Y"))
    p = action("paint-stability", "可选半尺寸复读，只标出与原图分色不同的位置", models=True)
    arguments(p, "source", "inspection", "output")
    p.add_argument("--point", nargs=2, action="append", default=[], type=int, metavar=("X", "Y"))
    p = action("review-reading", "独立复核部位与笔触，区分保护、待复核和疑似异常", models=True)
    arguments(p, "source", "inspection", "output")
    p.add_argument("--point", nargs=2, action="append", default=[], type=int, metavar=("X", "Y"))
    p.add_argument("--half-inspection", type=Path, help="复用以相同权重读取的线性预乘半尺寸记录")
    p = action("review-lights", "独立查找有色表面突兀亮纹，不扩大任何修改权限")
    arguments(p, "source", "inspection", "audit", "output")
    p = action("read-layers", "用同一份读图记录构建局部遮挡、可见图层和曲线假设")
    arguments(p, "source", "inspection", "output")
    p.add_argument("--audit", type=Path, help="同一原稿的 review-reading 目录")
    p.add_argument("--ora", action="store_true", help="导出可见部件与默认关闭的参考层")
    p.add_argument("--cards", type=int, choices=range(7), default=3, help="疑难交界的复核裁片上限")
    p.add_argument(
        "--clothing-models", type=Path, help="可选，本机已校验的 parts.onnx 所在目录，仅辅助判断归属"
    )
    p.add_argument("--local-vision", help="可选，明确安装在本机的 Ollama 视觉模型及标签")
    p.add_argument("--vision-port", type=int, default=11434, help="仅连接 127.0.0.1")
    p.add_argument("--review-boundaries", action="store_true", help="一次读图后继续做局部归属与交界复核")
    p = action("review-boundaries", "从已经核对的第二版图层复核交界，沿用原始保护和识别结果")
    arguments(p, "source", "inspection", "layer_map", "output")
    p.add_argument("--ora", action="store_true", help="按复核结果导出可见色层")
    p = action("semantic-cards", "从第三版分层生成无答案局部图卡，供 Codex 或离线视觉模型读取")
    arguments(p, "source", "inspection", "layer_map", "output")
    p.add_argument("--budget", type=int, choices=range(1, 9), default=4, help="最多查看几个局部")
    p.add_argument("--surface", type=int, help="从指定可见部件内寻找被合并的颜色区域，单列诊断")
    p.add_argument("--magnify", action="store_true", help="显示两点附近的原尺寸放大窗")
    p.add_argument(
        "--priority",
        choices=("balanced", "conflicts", "diverse"),
        default="balanced",
        help="均衡提问、优先处理冲突或增加局部差异性",
    )
    p.add_argument(
        "--focus",
        nargs=4,
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="单独诊断已有争议位置，与自动成绩分开",
    )
    p = action("semantic-vote", "可选，只在本机运行已安装的 Ollama 视觉模型")
    arguments(p, "cards", "output")
    p.add_argument("--local-vision", required=True, help="本机完整模型名称和标签")
    p.add_argument("--vision-port", type=int, default=11434)
    p = action("review-semantics", "按视觉答案在原图网格重新分割，继承旧保护")
    arguments(p, "source", "inspection", "layer_map", "cards", "answers", "output")
    p.add_argument("--ora", action="store_true", help="导出不改动原始可见像素的图层")
    p = action("scene-guide", "为当前会话生成整幅原图及可校验的观察模板")
    arguments(p, "source", "output")
    p = action("scene-profile", "使用本机视觉模型读取整图，不提供旧分区或题目")
    arguments(p, "source", "output")
    p.add_argument("--local-vision", required=True)
    p.add_argument("--vision-port", type=int, default=11434)
    p = action("read-scene", "整图识别、纠错与独立的编辑保护，可复用已有读图", models=True)
    arguments(p, "source", "output")
    p.add_argument("--inspection", type=Path)
    p.add_argument("--previous", type=Path, help="同一原稿的第三版或第四版图层")
    reader = p.add_mutually_exclusive_group(required=True)
    reader.add_argument("--profile", type=Path, help="冻结的整图视觉答案")
    reader.add_argument("--local-vision", help="使用已安装的本机视觉模型")
    p.add_argument("--vision-port", type=int, default=11434)
    follow = p.add_mutually_exclusive_group()
    follow.add_argument("--single-look", action="store_true", help="只做整图视觉读取，后续用局部算法自主复核")
    follow.add_argument("--verifier", help="复用冻结的本机观察时，显式允许同一模型再看一张合并复核图")
    follow.add_argument(
        "--replay-feedback", type=Path, help="重放上次 recognition.json 的复核意见，无模型调用"
    )
    p.add_argument("--edit-lock", type=Path, help="原尺寸灰度图，非零处只读，不参与推理")
    p.add_argument("--ora", action="store_true")
    p = action("review-occlusion", "在原图上复核第五版交界、可见碎片与遮挡方向，不调用外部服务", models=True)
    arguments(p, "source", "inspection", "layer_map", "output")
    p.add_argument("--edit-lock", type=Path, help="另加原尺寸只读区域，不影响识别")
    p.add_argument("--ora", action="store_true", help="另存可见原像素的 ORA 分层")
    p = action("advise-occlusion", "实验功能。在第六版未定交界上对照同画证据，单独输出建议")
    arguments(p, "source", "inspection", "layer_map", "output")
    reader = p.add_mutually_exclusive_group()
    reader.add_argument("--local-vision", help="可选。只用已安装的本机模型读取一张合并复核图")
    reader.add_argument("--replay", type=Path, help="重放与本版绑定的 vision.json，不请求视觉模型")
    p.add_argument("--vision-port", type=int, default=11434)
    p.add_argument("--limit", type=int, choices=range(9), default=6, help="复核图的接缝数上限")
    p.add_argument(
        "--pair",
        nargs=4,
        action="append",
        type=int,
        default=[],
        metavar=("X", "Y", "U", "V"),
        help="完成全部推理后比较两点的原判与建议，不影响候选选择",
    )
    p = action("verify-layers", "核验局部关系、曲线遮挡和实际 ORA 图层，可同时查看原生点")
    arguments(p, "source", "inspection", "layer_map")
    p.add_argument("--previous", type=Path, help="复核前的直接上版图层，核对既有保护和新改判")
    p.add_argument("--junctions", action="store_true", help="从真实描线测量三叉交界，单列证据和弃权原因")
    p.add_argument(
        "--risks",
        type=int,
        default=0,
        metavar="N",
        help="查看前 N 处交界风险，最多 20 处，每个部件优先展示一处",
    )
    p.add_argument("--point", nargs=2, action="append", default=[], type=int, metavar=("X", "Y"))
    p.add_argument(
        "--pair",
        nargs=4,
        action="append",
        default=[],
        type=int,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="两处原稿坐标，查询同束、同部件或局部遮挡",
    )
    for name, title in [
        ("locate", "用文字、截图和圈图定位原稿，生成只读候选"),
        ("confirm-location", "按指定编号复算一个已核对的精确选区，不修改原图"),
    ]:
        p = action(name, title)
        arguments(p, "source", "inspection")
        if name == "confirm-location":
            arguments(p, "location")
            p.add_argument("--candidate", required=True, help="确认的候选编号，例如 C01")
            p.add_argument("--confirm-light-mark", action="store_true", help="已单独确认这一条孤立亮纹")
        else:
            p.add_argument("--text", default="", help="指定一个目标及保留项，方向以画面或角色为准")
            p.add_argument("--point", nargs=2, type=int, metavar=("X", "Y"), help="原图像素")
            p.add_argument("--grid", help="原图网格，例如 B2.a4")
            p.add_argument("--marked", action="store_true", help="截图带有一个手绘彩色圈")
            p.add_argument("--window", nargs=4, type=int, help="截图内的内容窗口，左上右下")
            p.add_argument("--circle", nargs=3, type=float, metavar=("X", "Y", "R"))
            p.add_argument("--ellipse", nargs=4, type=float, metavar=("X", "Y", "RX", "RY"))
            p.add_argument("--viewport", nargs=4, type=int, help="已知视口在原稿的范围，左上右下")
            p.add_argument("--screen-size", nargs=2, type=int, metavar=("W", "H"))
            p.add_argument("--limit", type=int, default=6, help="最多显示的候选数，1 到 16")
            subset = p.add_mutually_exclusive_group()
            subset.add_argument("--surface", type=int, help="指定当前图层图的可见部件编号")
            subset.add_argument(
                "--bank", nargs=2, metavar=("CONTACT", "SIDE"), help="指定交界编号与 front 或 back"
            )
        arguments(p, "output")
        p.add_argument("--shot", type=Path, help="局部截图或带圈截图")
        p.add_argument("--audit", type=Path, help="相同图和读图记录的 review-reading 结果")
        p.add_argument("--layer-map", type=Path, help="read-layers 输出目录，只允许收窄当前选区")
        p.add_argument("--protect", type=Path, help="上一轮保护记录或原尺寸黑白保护区")
    p = action("recheck", "核对单次回贴后重新读图，拒绝旧蒙版、越界和透明度变化", models=True)
    arguments(p, "before", "inspection", "selection", "repair", "output")
    p.add_argument("--protect", type=Path, help="已确认的上一轮复核目录，或原尺寸黑白保护区")
    p = action("cycle-streak", "仅处理已确认的红发孤立白线，输出局部候选和下一轮读图记录", models=True)
    arguments(p, "source", "inspection", "selection", "output")
    p.add_argument("--protect", type=Path, help="与 mask 步骤相同的保护记录")
    p = action("repair", "用原稿运行第十一轮异色修复与 SVG 回贴")
    arguments(p, "character", "output")
    p.add_argument("--study-only", action="store_true")
    p.add_argument("--ora", action="store_true")
    for cmd, label in [
        ("protect", "生成前提取角色保护区、细节、原生色号与明暗边缘"),
        ("transfer", "从两张原稿提取画法并一次采样比例指导图"),
    ]:
        p = action(cmd, label, models=True)
        arguments(p, "character", "output")
        p.add_argument("--vision", type=Path, help="与原稿哈希绑定的视觉细节观察")
        p.add_argument("--scene", type=Path, help="可见图层及遮挡关系观察")
        if cmd == "transfer":
            p.add_argument("--style", type=Path, required=True)
            p.add_argument("--strength", type=float, default=1.0)
            p.add_argument("--profile", choices=["reference", "gentle"], default="reference")
    p = action("color-key", "从彩色原稿固定跨批次的色号、分区色彩统计和生图提示词")
    arguments(p, "source", "output")
    p.add_argument("--study", type=Path, help="同一原图的 read-style 结果")
    p.add_argument("--guide", type=Path, help="加入同一个角色的比例和画法参考")
    p.add_argument("--samples", type=Path, help="记录原生坐标和取色名称的 JSON")
    p.add_argument("--space", choices=["auto", "srgb", "linear"], default="auto")
    p.add_argument("--require-profile", action="store_true")
    p = action("color-prompt", "为单项修改或局部重绘复用同一张色卡与原始参考")
    arguments(p, "key", "output")
    p.add_argument("--change", required=True, help="本轮唯一要修改的事项")
    p.add_argument("--patch", type=Path, help="mask 生成的裁片目录")
    p = action("calibrate", "线性光与 Lab 校色，支持共用色盘的图像目录和独立赛璐珞限色版", models=True)
    arguments(p, "source", "output")
    core = p.add_mutually_exclusive_group()
    core.add_argument("--key", type=Path, help="冻结的 color-key 目录")
    core.add_argument("--reference", type=Path, help="用同一张标准彩图对齐色彩统计")
    p.add_argument("--study", type=Path, help="输入的 read-style 或 check 目录，批量可用按文件主名分组的目录")
    p.add_argument("--ref-study", type=Path, help="标准彩图的 read-style 结果")
    p.add_argument("--detect", action="store_true", help="没有分区记录时使用本地插画模型重新定位")
    p.add_argument("--guard", type=Path, help="可选同图保护记录，严格限色版依然量化保护区")
    cel_options(p)
    p.add_argument(
        "--keep-layer", action="append", default=[], help="细节版保留指定可见图层的校色结果，可重复"
    )
    p.add_argument("--space", choices=["auto", "srgb", "linear"], default="auto")
    p.add_argument("--require-profile", action="store_true")
    p.add_argument("--mode", choices=["auto", "reinhard", "histogram", "median", "none"], default="auto")
    p.add_argument("--strength", type=float, default=0.8)
    p.add_argument("--boost", type=float, default=0.16)
    p.add_argument("--colors", nargs="+", type=int, default=[], help="另外生成限色版，例如 16 32 64")
    p.add_argument("--filter", choices=["none", "bilateral", "guided", "both"], default="bilateral")
    p.add_argument("--radius", type=int, default=3)
    p.add_argument("--sigma", type=float, default=5.5)
    p.add_argument("--nearest", type=float, default=1.0, help="可选色块最近邻缩放再复原，0.90 至 1")
    p.add_argument("--reuse", type=Path, help="复用已生成的 palettes.json")
    p.add_argument("--strict-only", action="store_true", help="省略另存的细节保护版")
    p = action("polish-cel", "从细节版另存线稿与透明外轮廓优化，不修改原版或严格限色版")
    arguments(p, "calibration", "output")
    p.add_argument("--count", type=int, default=64, help="要处理的细节版对应的基础色盘大小")
    p = action("read-style", "在彩色原图上测量分区明暗、饱和度、线条、边缘和局部高彩", models=True)
    arguments(p, "source", "output")
    p = action("restyle", "保留角色和服饰色系，迁移参考明暗、对比度和饱和度，输出画法指导图")
    arguments(p, "package", "character", "style", "output")
    p.add_argument("--detail", type=float, default=0.55, help="单独导出的结构线图细节量，0 至 1")
    p.add_argument("--tone-strength", type=float, default=0.98, help="明暗与饱和度的参考权重，0 至 1")
    p.add_argument(
        "--reserve", action="append", default=[], metavar="ID", help="单独保留原稿指定图层的取色，可重复"
    )
    p = action("refit", "按已有观察重新读原始角色和原始参考图，一次采样调整几何")
    arguments(p, "package", "character", "style", "output")
    p.add_argument("--vision", type=Path)
    p.add_argument("--strength", type=float, default=1.0)
    p = action("replay", "从角色原稿回放原生坐标映射，检查所有像素")
    arguments(p, "character", "fit")
    p = action("colors", "查询原稿某个色号的全部原始位置和透明度")
    arguments(p, "package")
    p.add_argument("hex")
    arguments(p, "output")
    p = action("verify", "复核生成前素材包的完整性")
    arguments(p, "package")
    p = action("check", "对生成图重新定位、检查细节并导出保护蒙版", models=True)
    arguments(p, "package", "generated", "output")
    p.add_argument("--brief", type=Path, help="关联 restyle 输出目录，重测各个材质的明暗和饱和度")
    p.add_argument("--color-key", type=Path, help="核对后自动按已固定的角色色卡执行校色")
    p.add_argument("--colors", nargs="+", type=int, help="与 --color-key 一起使用，输出严格限色版及细节版")
    cel_options(p)
    p = action("review", "接收视觉复核模块的定位和关系判断，建立校正后的保护区")
    arguments(p, "generated", "audit", "verdict", "output")
    p = action("layers", "按视觉模型给出的层序分离可见像素和不可见范围假设")
    arguments(p, "source", "observations", "output")
    p = action("transport", "把原始层序标注转到一次采样的指导图")
    arguments(p, "source", "observations", "fit", "output")
    p = action("mask", "按视觉模型指出的问题创建独立局部重绘蒙版和裁片")
    arguments(p, "generated", "verdict", "output")
    p.add_argument("--layers", type=Path, help="在层序文件指定的可见表面内限制局部蒙版")
    p.add_argument(
        "--inspection", type=Path, help="用本版原图的自动读图记录限制到指定 part_ids 和可选 lock_ids"
    )
    p.add_argument("--protect", type=Path, help="排除已接受的上一轮复核目录或原尺寸黑白保护区")
    p = action("apply", "仅在获准蒙版内回贴局部生成结果")
    arguments(p, "generated", "request", "repaint", "output")
    p.add_argument("--registration", type=Path)
    p.add_argument(
        "--native-patch", action="store_true", help="精确回贴已对齐的原尺寸不透明裁片，需绑定读图记录"
    )
    p = action("restore", "按视觉蒙版从角色原稿直接取回细节，生成图坐标不变")
    arguments(p, "character", "generated", "verdict", "output")
    p = action("balance", "按同类亮面和成组笔触校正画风迁移的明度、饱和度，避开保护区")
    arguments(p, "generated", "brief", "audit", "output")
    p.add_argument("--guard", type=Path, help="同一核对结果的 review 目录")
    p.add_argument("--studio", type=Path, help="同图第十一轮 pass-1 目录")
    p.add_argument("--study", type=Path, help="同一原始风格图的 read-style 复测目录")
    p.add_argument("--strength", type=float, default=1.0)
    p = action("ink", "沿内描线拟合三次贝塞尔，约束两侧覆盖变化，保留五官和图案")
    arguments(p, "source", "output")
    p.add_argument("--guard", type=Path)
    p.add_argument("--amount", type=float, default=0.85)
    p = action("smooth", "根据透明轮廓对比贝塞尔与傅里叶方法，保护图案和细线")
    arguments(p, "source", "output")
    p.add_argument("--guard", type=Path, help="同图的 check 或 review 输出目录")
    p.add_argument("--method", choices=["bezier", "fourier", "compare"], default="compare")
    p.add_argument("--amount", type=float, default=0.9)
    p.add_argument("--keep-fringe", action="store_true")
    return app


def run(a):
    cmd = a.command
    if cmd == "fix-spills":
        from character_kit import spill_job

        return spill_job.fix(
            a.source, a.output, review_dir=a.review, candidates=a.candidate, edit_lock=a.edit_lock
        )
    if cmd == "colour-cards":
        from character_kit import colour_cards

        return colour_cards.prepare(a.source, a.output, all_cards=a.all_cards)
    if cmd == "judge-colour":
        from character_kit import colour_ruling

        return colour_ruling.judge(
            a.source,
            a.cards,
            a.output,
            answers=a.answers,
            offline=a.offline,
            model=a.local_vision,
            port=a.vision_port,
        )
    if cmd == "localize-colour":
        from character_kit import colour_localize

        return colour_localize.prepare(
            a.source, a.output, kind=a.kind, box=a.box, point=a.point, receiver=a.receiver, donor=a.donor
        )
    if cmd in ("scan-colour", "fix-colour"):
        from character_kit import colour_jobs

        if cmd == "scan-colour":
            return colour_jobs.scan(a.source, a.output)
        return colour_jobs.fix(
            a.source,
            a.output,
            candidate=a.candidate,
            mask=a.mask,
            kind=a.kind,
            donor=a.donor,
            receiver=a.receiver,
            edit_lock=a.edit_lock,
            review_dir=a.review,
            compare=a.compare,
            proposal=a.proposal,
        )
    if cmd == "advise-occlusion":
        from character_kit import contact_advice

        return contact_advice.run(
            a.source,
            a.inspection,
            a.layer_map,
            a.output,
            model=a.local_vision,
            port=a.vision_port,
            replay=a.replay,
            limit=a.limit,
            pairs=a.pair,
        )
    if cmd in ("scene-guide", "scene-profile", "read-scene"):
        from character_kit import scene_vision, scene_workflow

        if cmd == "scene-guide":
            return scene_vision.prepare(a.source, a.output)
        if cmd == "scene-profile":
            return scene_workflow.profile(a.source, a.output, a.local_vision, a.vision_port)
        return scene_workflow.run(a)
    if cmd in ("semantic-cards", "semantic-vote", "review-semantics"):
        from character_kit import semantic_cards, virtual_layers
        from character_kit.observe import write

        if cmd == "semantic-cards":
            return semantic_cards.prepare(
                a.source,
                a.inspection,
                a.layer_map,
                a.output,
                budget=a.budget,
                focus=a.focus,
                surface=a.surface,
                magnify=a.magnify,
                priority=a.priority,
            )
        if cmd == "semantic-vote":
            if a.output.exists():
                raise FileExistsError("Choose a new ballot file")
            ballot = semantic_cards.local_answers(a.cards, a.local_vision, a.vision_port)
            if a.output.exists():
                raise FileExistsError("Ballot destination appeared")
            a.output.parent.mkdir(parents=True, exist_ok=True)
            write(a.output, ballot)
            return {"reviewer": "local", "answered": len(ballot["answers"]), "authorizes_edit": False}
        return virtual_layers.build(
            a.source,
            a.inspection,
            a.output,
            previous=a.layer_map,
            semantic_deck=a.cards,
            ballot=a.answers,
            ora=a.ora,
            budget=0,
        )
    if cmd in ("read-layers", "verify-layers", "review-boundaries", "review-occlusion"):
        from character_kit import scene_pass, virtual_layers

        if cmd == "review-occlusion":
            return virtual_layers.build(
                a.source,
                a.inspection,
                a.output,
                previous=a.layer_map,
                budget=0,
                ora=a.ora,
                scene_settings=scene_pass.OcclusionSettings(a.models, a.edit_lock),
            )
        if cmd == "verify-layers":
            return virtual_layers.verify(
                a.source,
                a.inspection,
                a.layer_map,
                a.point,
                a.pair,
                previous=a.previous,
                risks=a.risks,
                junctions=a.junctions,
            )
        if cmd == "review-boundaries":
            return virtual_layers.build(
                a.source, a.inspection, a.output, previous=a.layer_map, budget=0, ora=a.ora
            )
        return virtual_layers.build(
            a.source,
            a.inspection,
            a.output,
            audit=a.audit,
            ora=a.ora,
            budget=a.cards,
            model=a.local_vision,
            port=a.vision_port,
            clothing_models=a.clothing_models,
            refine=a.review_boundaries,
        )
    if cmd == "review-lights":
        from character_kit import light_review

        return light_review.run(a.source, a.inspection, a.audit, a.output)
    if cmd in ("locate", "confirm-location"):
        from character_kit import locate

        if cmd == "locate":
            options = locate.options(
                a.text,
                point=a.point,
                grid=a.grid,
                circle=a.circle,
                ellipse=a.ellipse,
                viewport=a.viewport,
                screen_size=a.screen_size,
                marked=a.marked,
                window=a.window,
                limit=a.limit,
                surface=a.surface,
                bank=a.bank,
            )
            picker = locate.Locator(
                a.source, a.inspection, audit=a.audit, protect=a.protect, layer_map=a.layer_map
            )
            return picker.run(a.output, options, a.shot)
        return locate.confirm(
            a.source,
            a.inspection,
            a.location,
            a.output,
            candidate=a.candidate,
            shot=a.shot,
            audit=a.audit,
            protect=a.protect,
            confirm_light=a.confirm_light_mark,
            layer_map=a.layer_map,
        )
    if cmd == "review-reading":
        from character_kit import reading_review

        return reading_review.run(
            a.source,
            a.inspection,
            a.output,
            a.models,
            points=a.point,
            cached=a.half_inspection,
        )
    if cmd == "paint-stability":
        from character_kit.paint_stability import audit

        return audit(a.source, a.inspection, a.output, a.models, points=a.point)
    if cmd in ("fold-directions", "verify-folds"):
        from character_kit import fold_evidence, inspection

        if cmd == "verify-folds":
            inspection.verify(a.source, a.inspection)
            return fold_evidence.verify(a.source, a.inspection, a.output)
        return fold_evidence.run(
            a.source, a.inspection, a.output, acceleration=a.support_accel, compare=a.compare_loads
        )
    if cmd == "cycle-streak":
        from character_kit.streak import cycle

        return cycle(a.source, a.inspection, a.selection, a.output, a.models, protect=a.protect)
    if cmd == "recheck":
        from character_kit.recheck import recheck

        return recheck(a.before, a.inspection, a.selection, a.repair, a.output, a.models, protect=a.protect)
    if cmd in ("inspect", "verify-inspection", "inspect-point"):
        from character_kit import inspection

        if cmd == "inspect":
            options = None
            if a.mechanics or a.support_accel is not None or a.compare_loads:
                options = {"acceleration_g": a.support_accel, "compare": a.compare_loads}
            return inspection.run(a.source, a.output, a.models, layers=a.layers, mechanics=options)
        if cmd == "inspect-point":
            return inspection.points(a.source, a.inspection, a.point)
        return inspection.verify(a.source, a.output)
    if cmd == "repair":
        args = [
            sys.executable,
            str(ROOT / "adapters/codex/run.py"),
            str(a.character),
            str(a.output),
            "--studio",
            "--colour-only",
        ]
        if a.ora:
            args.append("--ora")
        if a.study_only:
            args.append("--study-only")
        subprocess.run(args, check=True)
        return {"result": str(a.output / "pass-1/result.png")}
    from character_kit import package

    if cmd in ("protect", "transfer"):
        req = package.prepare(
            a.character,
            a.output,
            a.models,
            style=getattr(a, "style", None),
            observations=a.vision,
            strength=getattr(a, "strength", 1.0),
            profile=getattr(a, "profile", "reference"),
            scene=a.scene,
        )
        return {"next": str(a.output / "generation.json"), "references": req["references"], "mode": cmd}
    if cmd == "verify":
        info = package.verify(a.package)
        return {"source": info["source_sha256"], "cutouts": info["cutouts"], "colors": info["colors"]}
    if cmd == "color-prompt":
        from character_kit.colour_key import prompt

        return prompt(a.key, a.output, a.change, a.patch)
    if cmd == "calibrate":
        from character_kit.finish_colour import run as calibrate

        return calibrate(
            a.source,
            a.output,
            key=a.key,
            reference=a.reference,
            study=a.study,
            ref_study=a.ref_study,
            models=a.models if a.detect else None,
            guard=a.guard,
            layers=a.layers,
            keep_layers=a.keep_layer,
            space=a.space,
            require_profile=a.require_profile,
            mode=a.mode,
            lock_hue=a.lock_hue,
            strength=a.strength,
            boost=a.boost,
            colors=a.colors,
            cel_mode=a.cel_mode,
            method=a.filter,
            radius=a.radius,
            sigma=a.sigma,
            nearest=a.nearest,
            reuse=a.reuse,
            details=not a.strict_only,
        )
    if cmd == "polish-cel":
        from character_kit.finish_colour import polish

        return polish(a.calibration, a.output, a.count)
    if cmd == "color-key":
        from character_kit.colour_key import make

        return make(
            a.source,
            a.output,
            study=a.study,
            guide=a.guide,
            samples=a.samples,
            space=a.space,
            require_profile=a.require_profile,
        )
    if cmd == "read-style":
        from character_kit.paint_reading import analyze

        return analyze(a.source, a.output, a.models)
    if cmd == "restyle":
        from character_kit.restyle import make

        rec = make(a.package, a.character, a.style, a.output, a.detail, a.tone_strength, a.reserve)
        return {
            k: rec[k]
            for k in ("references", "profile", "protect_colour", "protect_shadow_style", "colour_families")
        }
    if cmd == "refit":
        from character_kit.native import export

        return export(a.package, a.character, a.style, a.output, a.vision, a.strength)
    if cmd == "replay":
        from character_kit.native import replay

        count = replay(a.character, a.fit)
        if count:
            raise ValueError(f"{count} pixels did not replay")
        return {"mismatched_pixels": 0}
    if cmd == "colors":
        from character_kit.pigments import locate_colour

        package.verify(a.package)
        return {"count": locate_colour(a.package / "character/color_positions.npz", a.hex, a.output)}
    if cmd == "check":
        from character_kit.audit import compare

        if (a.layers or a.cel_mode != "connected") and not a.colors:
            raise ValueError("Layer or cel settings in check need --colors")
        if (a.colors or a.lock_hue) and not a.color_key:
            raise ValueError("--colors and --lock-hue in check require a fixed --color-key")
        if a.color_key:
            from character_kit.colour_key import verify as verify_colours

            if verify_colours(a.color_key)["source_sha256"] != package.verify(a.package)["source_sha256"]:
                raise ValueError("Wrong character palette")
        result = compare(a.package, a.generated, a.output, a.models, a.brief, appearance=bool(a.color_key))
        if a.color_key:
            from character_kit.finish_colour import run as calibrate

            result["colour_outputs"] = calibrate(
                a.generated,
                a.output / "colour",
                key=a.color_key,
                study=a.output / "appearance",
                colors=a.colors or (),
                lock_hue=a.lock_hue,
                cel_mode=a.cel_mode,
                layers=a.layers,
                method="both",
            )
        return result
    if cmd == "review":
        from character_kit.audit import confirm

        return confirm(a.generated, a.audit, a.verdict, a.output)
    if cmd == "layers":
        from character_kit.occlusion import separate

        return separate(a.source, a.observations, a.output)
    if cmd == "transport":
        from character_kit.occlusion import transport

        if a.output.exists():
            raise FileExistsError(a.output)
        return {"layers": transport(a.source, a.observations, a.fit, a.output)}
    if cmd == "mask":
        from character_kit.repair import make_request

        return make_request(
            a.generated, a.verdict, a.output, layers=a.layers, inspection=a.inspection, protect=a.protect
        )
    if cmd == "apply":
        from character_kit.repair import apply

        return apply(a.generated, a.request, a.repaint, a.output, a.registration, native_patch=a.native_patch)
    if cmd == "restore":
        from character_kit.repair import restore_original

        return restore_original(a.character, a.generated, a.verdict, a.output)
    if cmd == "balance":
        from character_kit.retouch import balance

        return balance(a.generated, a.brief, a.audit, a.output, a.guard, a.studio, a.strength, a.study)
    if cmd == "ink":
        from character_kit.ink import clean

        return clean(a.source, a.output, a.guard, a.amount)
    if cmd == "smooth":
        from character_kit.antialias import antialias

        return antialias(
            a.source, a.output, guard=a.guard, method=a.method, amount=a.amount, clean=not a.keep_fringe
        )
    raise ValueError("Unknown task")


if __name__ == "__main__":
    try:
        print(json.dumps(run(parser().parse_args()), ensure_ascii=False, indent=2, allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        raise SystemExit(str(err)) from err
