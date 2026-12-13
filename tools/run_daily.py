"""Run the released kernel or opt in to one local, layer-first SVG repair."""

import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import redraw


def render(source, output, passes, *, studio_options=None):
    source = source.resolve(strict=True)
    if not source.is_file():
        raise ValueError("Input must be an image file.")
    if studio_options is not None and passes != 1:
        raise ValueError("Studio uses the original once. Remove --passes 2.")
    if studio_options is not None:
        import studio

        if output.exists():
            raise FileExistsError(f"Use a new output directory: {output}")
        return studio.run(source, output / "pass-1", **studio_options)
    output.mkdir(parents=True, exist_ok=False)
    for number in range(1, passes + 1):
        folder = output / f"pass-{number}"
        redraw.run(source, folder)
        source = folder / "result.png"
    return source


def run_args(args):
    options = {
        "padding": args.padding,
        "fixes": args.fix,
        "references": args.reference,
        "protect": args.protect,
        "study_only": args.study_only,
        "strength": args.strength,
        "models": args.models,
        "part_guide": args.part_guide,
        "eye_boxes": args.eye_box,
        "auto_eyes": args.auto_eyes,
        "form_analysis": args.form_study,
        "form_guide": args.form_guide,
        "auto_form": args.auto_form,
        "auto_paint": args.auto_paint,
        "colour_only": args.colour_only,
        "pale_insets": args.pale_insets,
        "shadow_style": args.shadow_style,
    }
    options = {k: v for k, v in options.items() if v is not None}
    if (options or args.ora) and not args.studio:
        raise ValueError("Local repair arguments require --studio.")
    output = render(args.input, args.output, args.passes, studio_options=options if args.studio else None)
    if args.ora:
        from export_ora import export

        export(args.input, output.parent, output.with_suffix(".ora"))
    return output


def arguments(parser):
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new directory")
    parser.add_argument("--passes", type=int, choices=(1, 2), default=1)
    group = parser.add_argument_group("Local SVG repair (optional)")
    group.add_argument(
        "--studio", action="store_true", help="extract five maps and repair only local targets"
    )
    group.add_argument(
        "--form-study",
        action="store_true",
        default=None,
        help="analyse pose, folds, hair and shadow colours (requires pose model)",
    )
    plan = group.add_mutually_exclusive_group()
    plan.add_argument(
        "--form-guide", type=Path, help="trace approved shading paths from a source-bound JSON file"
    )
    plan.add_argument(
        "--auto-form", action="store_true", default=None, help="try conservative automatic form strokes"
    )
    plan.add_argument(
        "--colour-only",
        action="store_true",
        default=None,
        help="analyse the original and repair foreign pigments only, without new lighting or global tint",
    )
    group.add_argument(
        "--pale-insets",
        action="store_true",
        default=None,
        help="test pale colour in short occluded hair insets (requires --colour-only)",
    )
    plan.add_argument(
        "--auto-paint",
        action="store_true",
        default=None,
        help="use only source pixels to infer parts and arms, local colour, shadows and highlights",
    )
    group.add_argument(
        "--shadow-style", choices=("hybrid", "cel", "wash"), help="shape of the form wash, hybrid by default"
    )
    group.add_argument("--ora", action="store_true", help="also export result.ora for Krita")
    group.add_argument("--study-only", action="store_true", default=None, help="analyse without painting")
    group.add_argument(
        "--fix",
        nargs=2,
        action="append",
        metavar=("ACTION", "REGION"),
        help="glare, shade or ink and B4.d2 or x0,y0,x1,y1. Replaces automatic selection.",
    )
    group.add_argument("--reference", type=Path, action="append", help="reference study.json (repeatable)")
    group.add_argument("--models", type=Path, help="directory prepared by scripts/studio_models.py")
    group.add_argument("--protect", type=Path, help="source-sized matte, nonblack is protected")
    group.add_argument(
        "--auto-eyes",
        action="store_true",
        default=None,
        help="locate and protect eyes from facial landmarks (requires eye model pack)",
    )
    group.add_argument(
        "--eye-box",
        action="append",
        metavar="REGION",
        help="study and protect one eye (repeatable), accepts same coordinates as --fix",
    )
    group.add_argument("--part-guide", type=Path, help="source-bound reviewed part polygons (JSON)")
    group.add_argument("--strength", type=float, help="0..1 local opacity")
    group.add_argument("--padding", type=float, help="margin per side, 0.20 < ratio <= 2 (default 0.25)")
