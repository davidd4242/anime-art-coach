# Pose, folds, locks and local colour

[简体中文](FORM.md) · English

This optional extension is for a single, mostly upright, full-body illustration. First set up [Studio](STUDIO.en.md). The first command below downloads the [OpenMMLab](https://github.com/open-mmlab/mmpose) [RTMPose-L body7](https://github.com/Tau-J/rtmlib) archive, checks its digest, and installs only the verified ONNX file. The two existing Studio models are still required. Runtime processing is local on CPU.

```sh
python scripts/form_pose.py
python adapters/codex/run.py examples/momo.png runs/study --studio --form-study --study-only
python adapters/codex/run.py examples/momo.png runs/automatic --studio --auto-form --ora
python tests/verify_studio.py --run examples/momo.png runs/automatic/pass-1
```

Use a new output directory for every invocation. A nondefault model directory must be given to the installers and to the renderer via `--models`. Eye protection is available separately. Daily and ordinary Studio runs have no pose-weight dependency.

* The body step uses three crop scales and their mirrors. Estimates for 12 joints use anatomical left and right. Only projected points contribute pose-based supports. Occlusion, low response and high disagreement cause abstention. A pose is a 2D estimate, not a measured cloth simulation.
* Look in `pass-1/form/`. The pose, folds and locks images have JSON counterparts. Inspect radial alignment with a seam, transverse compression at a bend, the fall of hanging cloth, and overlapping edges. Question marks denote uncertain side-hair tracks. Their regions may veto a cloth stroke and cannot authorize hair paint. Numbered lock tracks describe visible segments only. Multiple tracks can belong to a single strand group.
* A reviewed `sleeve` in a part guide can suggest a support without a hand-drawn path. The estimator inspects 20 cross sections along the long axis, excluding the end caps. Strips with dense ink covering over 22% of the section are treated as possible interruptions, for instance a bracelet inside a coarse outline. The lower section must widen consistently and the connecting line must stay within the sleeve. Nearby projected shoulders suggest tension, otherwise check for drape. Artist pins take priority. Purple axes in folds.png and `origin: silhouette` entries in folds.json represent cloth only. The `widths_px` pair reports near and far median widths. Automatic cloth paint still needs aligned edges, compatible colour, continuous depth and unprotected pixels.
* Swatches summarize adjacent same-part Lab samples on a continuous depth plane. Separate chromatic and neutral samples help keep a red panel from tinting a white frill. Surface turns reject large changes in chroma. Tapered SVG gradients follow the original edge. The final mask includes protection, opacity and depth. The wash_id PNG codes are 1 for turning shadow, 2 for contact shade and 3 for reflected light. The brushes PNG shows the fitted paths.
* `--form-study` adds diagnostics to a normal Studio run. Pair it with `--study-only` to avoid any painting. `--auto-form` applies conservative suggestions. To review them first, use the generated proposal.json as an editable starting point and pass it via `--form-guide`. Choose either the guide or automatic mode. Keep the SHA-256 binding and original pixel coordinates. Do not combine form strokes with `--fix`.
* A guide contains `pins` and `strokes`. A pin has at, towards, reach and role (support, bend, hang, overlap or root). Each stroke has an id, pin, part, 2 to 64 ordered points, width in pixels, side of 1 or -1 relative to the rotated tangent (-dy,dx), an amount in [0,1] and a mode (turn, contact or bounce). Match the names in parts.json and inspect review reasons in report.json. A source-sized protection mask or corrected part guide may be added.
* With identical inputs run three times in separate directories using `--ora` and `--shadow-style hybrid`, `cel` or `wash`. Then use `python tools/compare_forms.py runs/hybrid/pass-1 runs/cel/pass-1 runs/wash/pass-1 -o comparison.ora`. In Krita, open one style group at a time. Keep the bottom sample within it visible. Disable all styles to see the underlying repairs. The direct PNG retains invisible RGB. The path and the saved opacity mask together reproduce the change.
* For drawing context see [Palmie on seams](https://tips.clip-studio.com/en-us/articles/1676), [miyuli on drapery](https://www.clipstudio.net/how-to-draw/archives/157926) and [En Morikura on hair](https://tips.clip-studio.com/en-us/articles/813).
