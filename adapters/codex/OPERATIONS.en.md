# Codex operating guide

For [round 25](../../docs/VISUAL-COLOUR.md#english), prepare blind colour cards and record independent judgements before inspecting any clean answer keys. Use only authorized images. A ballot cannot grant editing permission. Confirm one target and inspect the rasterized SVG, locked pixels and change map.

Review the original illustration for missed regions. Supply the native box and witnesses to `localize-colour`, inspect `outline.png`, then explicitly select a proposal with `fix-colour --proposal`. Use the original for each repair. Report automatic candidates, visual localization and explicitly supplied masks separately.

Use [scan-colour and fix-colour](../../docs/COLOUR-REPAIRS.md#english) for spots, spills or shadow contamination. Keep source art intact and select one confirmed area. Use fresh 2D anime generations for acceptance. Authorized human artwork may inform local training, analysis and style references. Keep controlled scores separate from prompted visual examples.

For cross-style occlusion, run [review-occlusion](../../docs/NATIVE-OCCLUSION.md#english) on a bound version 5 scene. Keep ownership errors, reversed results and abstentions distinct. Do not score group membership or indirect paths as direct contacts.

For whole-image reassessment, follow the [scene workflow](../../docs/WHOLE-SCENE.md#english). Bind the original scene observation before reviewing segmentations. Respect local-only permissions, keep evaluation questions outside inference and use the same verified scene for localization and confirmation.

For a merged object or unresolved seam, follow [semantic review](../../docs/SEMANTIC-REVIEW.md#english). When authorized, inspect the cropped cards here, fill the bound response file and apply it. No separate API key or hand annotation is needed. Keep local-only artwork on the offline route. Do not read answer keys to supply visual decisions.

[简体中文](OPERATIONS.md) · English

For local overlap or an editable OpenRaster file, reuse the verified original inventory as described in [visible surfaces](../../docs/VISIBLE-LAYERS.md#visible-surfaces-and-local-occlusion). Keep inferred paths separate. Use only trusted local visual review for private inputs and keep the same layer map through confirmation.

Start a localization task with the [review and localization commands](../../docs/LOCATE.md#review-and-localize). Check that the proposed candidate corresponds to the person's request. Surface ambiguity, occlusion and protected details. A preview never authorizes editing. Follow the [evaluation protocol](../../docs/READING-CHECKS.md#evaluation) for false alarms and missed errors.

See [native paint evidence](../../docs/PAINT-INSPECTION.md#native-paint-evidence) for tone and stroke analysis. Inspect `paint_reason` before drawing any conclusion. Never authorize an edit solely from a predicted highlight or isolated light mark.

For narrow pale strokes on coloured surfaces, also run `review-lights`. Inspect continuation, neighbouring strokes and the fit of the surrounding colour. Keep the optical evidence separate from the artistic interpretation and permission to edit.

For folds, inspect the [primary visual lines](../../docs/FOLDS.md#projected-fabric-directions) first. Mechanical suggestions are secondary and cannot replace or redirect a visible line.

Open the extracted project root in Codex and ask the assistant to read this guide and the [usage guide](../../docs/USAGE.en.md). The Python renderer works locally without an image-generation service.

For inspection or a requested local repair, follow [the inspection guide](../../docs/INSPECTION.en.md) first. Stop after verification for a read-only task. Confirm the target and mask before any repair. Use `recheck` after writeback. The isolated red-hair `cycle-streak` command includes this check. Start another edit with the accepted result and its fresh inventory. Supply the previous review via `--protect` at selection and verification. Retry from the pre-edit image if needed.

Use [the colour workflow](../../docs/CALIBRATION.en.md) for Codex illustration runs. Keep one original-derived key. Supply the same reference images and final colour card, preserve the actual prompt, then run `check --color-key` or `calibrate --key` on each new result. The deformed guide communicates approximate proportions. Redraw local anatomy naturally. For flat painting, include the cel instructions and exclusions. Use `--reuse` for a shared batch palette. Verify both outputs separately and keep optional edge work separate from the alpha-preserving original.

For character illustration, run `protect` before generation to capture the palette, lighting, face and costume. Use `transfer` and `restyle` only for an explicit style request. Recompute geometry from the character original. Keep the hair and eye colour families, costume and object order unless the user asks for a redesign. Inspect the original colour reference, material regions and actual guides before generation. Re-detect the output with `check` and review candidate marks before painting. Global averages alone cannot establish a match. See [Character tools](../../docs/CHARACTER.en.md).

Measure the original and the generated image separately. Inspect `calibration.common_selected` and `hue_correction_materials`. Use `--lock-hue` to enforce the observed hue of skin and hair. For artificial palette seams, export a separate `--cel-mode adaptive` run with the same palette. It can recover transitions just outside a layer mask. Use the default `connected` mode when adding a layer must leave the surrounding output unchanged. Both `calibrate` and a keyed `check` accept visible layers for the same generated image with `--colors`.

1. Identify the original input and any supplied final image. Feed the original to the renderer.
2. Install `requirements.txt` with the interpreter you will use. Try `python adapters/codex/run.py examples/momo.png runs/codex-first`. Choose a new output folder.
3. Open `pass-1/result.png` and show both full figures at the same height. Inspect facial contours, hair locks, material edges, light-colored icons, and overlap shadows.
4. To check cumulative losses, run `python adapters/codex/run.py examples/momo.png runs/codex-repeat --passes 2`. Look at both reports, protection masks, and matching source-coordinate crops. Measure coordinates from the top left.
5. Link to the results. Separate improvements, ties, and regressions. If an ornament breaks, name it, record the crop, identify the first failing pass, and save the settings. Use a new directory for experiments.
6. When asked for the local collar treatment on Case 1, run `python scripts/momo_collar.py runs/codex-first/pass-1`. The variation is exported alongside the daily result.

**Example request**

> Process examples/starfish.png into runs/star-check with the daily settings. Run two passes and retain ornament protection. Show the whole figure first, then compare the stars on the garter, the leg highlights, and the knee shadow at matching coordinates. Report what survived and what needs a human decision.

For a batch, give each input a separate output directory and reserve whole works for evaluation. [How rules evolve](../../docs/METHOD.en.md)
