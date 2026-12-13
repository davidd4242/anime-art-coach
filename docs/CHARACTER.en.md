# Character detail protection and rendering studies

[简体中文](CHARACTER.md) · English

Use `scripts/character.py` with Python 3.11, the [studio dependencies](STUDIO.en.md) and the [illustration models](AUTOPAINT.en.md). Model preparation requires a network connection. The commands work locally afterwards. A separate image generator can use the exported references. Choose a fresh folder at each step.

## Character-only work

```sh
python scripts/character.py protect subject.png run/keep
python scripts/character.py colors run/keep '#FFFFFF' run/white.csv
python scripts/character.py check run/keep drawn.png run/keep-check
```

The native index records RGB, positions and alpha for every visible original pixel. Query a code present in `character/colors.csv.gz`. See the eye cuts, body comparisons, atlas and representative swatches in the character folder. Character-only work checks both colour changes and changes to the shadow treatment. An alert calls for review.

## Explicit style transfer

```sh
python scripts/character.py read-style reference.png run/study
python scripts/character.py transfer subject.png run/base --style reference.png
python scripts/character.py verify run/base
python scripts/character.py restyle run/base subject.png reference.png run/guide
```

The character supplies hair and eye colour families, costume, patterns, accessories, pose and occlusions. The reference supplies proportions and rendering technique. The transfer mode allows new shades and saturation values. The original character is sampled once through a composed inverse map. Use `refit run/base subject.png reference.png run/fit` for a geometry experiment and `replay subject.png run/fit` to check the result. Rebuild the transfer package from the original to change the guide.

Inspect `run/guide/generation.json` and submit the files in its reference order to the generator with the brief and the confirmed character details. Start with the colour figure. The following colour images demonstrate the drawing technique. The separate line guide is for inspection. Set `--tone-strength 0` to omit the initial tonal adjustments.

## Reading the evidence

- Surface and role ID images use analysis coordinates. The reading file includes the lookup tables. Samples come from the original pixel centres. Left and right are screen directions. Projected knees, ankles and connected washes help separate trailing fabric from footwear.
- The 10th, 50th and 90th percentiles describe L*, C* and HSV saturation in percent. A small cluster of chromatic glints can change saturation much more than lightness. A lone clip or white streak cannot establish a repeated accent. Light planes, shallow folds, occluded surfaces and shadows on separate legs are measured independently.
- The stroke tables report quartiles of native line widths at half depth and shadow widths at 10–90% of the transition. Fitted widths near the sampling limit do not set pen targets. Normalized widths refer to a 1936-pixel long side. Nearby profiles are correlated. The tables describe visible evidence and cannot recover the painter's actual layers.

## Check a generated illustration

For a fixed character key, post-generation calibration and flat colour editions, follow [the colour guide](CALIBRATION.en.md). Use a deformed figure for visual proportions. Let the generator redraw cheeks, jaw, thighs and feet with natural contours.

```sh
python scripts/character.py check run/base drawn.png run/check --brief run/guide
python scripts/character.py repair drawn.png run/candidates
python tests/verify_studio.py --run drawn.png run/candidates/pass-1
python scripts/character.py balance drawn.png run/guide run/check run/colour --studio run/candidates/pass-1
python scripts/character.py ink run/colour/result.png run/pen --guard run/colour
python scripts/character.py smooth run/pen/result.png run/edge --guard run/pen --method compare
python scripts/character.py check run/base run/edge/result.png run/final --brief run/guide
```

Inspect the matches and colour-family alerts. In rendering-only mode, `balance` can calibrate existing lit skin and a corroborated fringe accent. Patches colliding with a protected mark and brightness-only knee proposals are withheld. Use `--study` for new measurements of the same original. `ink` fits sparse cubic Béziers to interior strokes and corrects narrow coverage errors where the measured roughness falls without appreciable contrast loss. `smooth` compares Bézier and Fourier silhouettes on an isolated RGBA subject and keeps the half-alpha topology. These two metrics use different units.

## Optional visual observations

Use `--vision` and `--scene` on the preparation commands for image-specific accessory evidence and occlusion order. The JSON input binds `source_sha256` and `size` to the original. Each region has an id, owner, description, relation and polygons. A scene adds front/back relations and optional four-point curves for hidden spans. Split a crossing into separately ordered sections. The `layers` command exports an OpenRaster file with hidden hypotheses disabled. The CLI accepts visual-model observations as files. It does not bundle a multimodal assistant.

Attach confirmed boxes to the generated image with `review` and pass its output to `balance --guard`. Use `mask --layers` to limit a local request to a visible owner. The crop includes 25% context per available side. `apply` composites only within the approved mask. `restore` can sample the character original for an individual feature. See the [full format guide](CHARACTER.md), `tests/test_character_kit.py` and `tests/test_paint_reading.py`.
