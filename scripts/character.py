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
    p = action("review", "接收视觉复核模块的定位和关系判断，建立校正后的保护区")
    arguments(p, "generated", "audit", "verdict", "output")
    p = action("layers", "按视觉模型给出的层序分离可见像素和不可见范围假设")
    arguments(p, "source", "observations", "output")
    p = action("transport", "把原始层序标注转到一次采样的指导图")
    arguments(p, "source", "observations", "fit", "output")
    p = action("mask", "按视觉模型指出的问题创建独立局部重绘蒙版和裁片")
    arguments(p, "generated", "verdict", "output")
    p.add_argument("--layers", type=Path, help="在层序文件指定的可见表面内限制局部蒙版")
    p = action("apply", "仅在获准蒙版内回贴局部生成结果")
    arguments(p, "generated", "request", "repaint", "output")
    p.add_argument("--registration", type=Path)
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

        return compare(a.package, a.generated, a.output, a.models, a.brief)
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

        return make_request(a.generated, a.verdict, a.output, layers=a.layers)
    if cmd == "apply":
        from character_kit.repair import apply

        return apply(a.generated, a.request, a.repaint, a.output, a.registration)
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
