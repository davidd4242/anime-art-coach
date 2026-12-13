# Colour calibration and cel shading in Codex

[简体中文](CALIBRATION.md) · English

Install the Studio dependencies with Python 3.11. For semantic surface measurements, follow the [character setup](CHARACTER.en.md). The postprocessor accepts decoded images. No model training, API key or online service is needed for local correction.

## Existing image or directory

```sh
python -m pip install -r requirements-studio.txt
python scripts/character.py calibrate drawn.png runs/flat --reference subject.png --colors 16 32 64 --filter both
python tests/verify_colour.py drawn.png runs/flat
python scripts/character.py polish-cel runs/flat runs/edges --count 64
```

The first command after installation reads a colour reference and writes calibrated, smoothed, strict and detail variants. Without `--colors` only the calibrated version is rendered. Use `--detect` for the local illustration models or supply `--study` and `--ref-study`. Otherwise statistics are global. A directory uses one K-means palette per requested size. Use `--reuse runs/flat/palettes.json` for future batches against the same reference.

## Fixed references

```sh
python scripts/character.py transfer subject.png runs/base --style style.png
python scripts/character.py restyle runs/base subject.png style.png runs/guide
python scripts/character.py color-key subject.png runs/key --study runs/guide/character-study --guide runs/guide
python scripts/character.py color-prompt runs/key runs/revision --change "Only change the expression."
python scripts/character.py check runs/base drawn.png runs/check --brief runs/guide --color-key runs/key --colors 16 32 64
python tests/verify_colour.py drawn.png runs/check/colour
```

For ordinary drawing, use `protect` in place of transfer, omit the guide and make a key from the original subject. Give the generator the ordered references, ending with the fixed colour card. Use the positive and negative instructions in the prompt for cel shading. Make one change per revision. A local `--patch` from the mask command supplies a verified crop and mask. Keep the original AI output. Codex runs the check on the returned file. No implicit monitoring is installed.

## Output contracts

- Untagged images default to sRGB with a report entry. For strict jobs, use `--require-profile` or declare a known untagged transfer using `--space`. Embedded ICC profiles are converted with LittleCMS. Nonmatching 16-bit ICC profiles require the native entry points linked to Pillow. No silent conversion to 8 bits is allowed.
- The module decodes sRGB before blending. It works with linear RGB and D65 Lab, leaves L* fixed during chroma adjustment and reduces out-of-gamut chroma along a constant hue. Native integer encoding has rounding error. Skin and hair use a fixed hue ray. The automatic selector checks coherent scene-wide drift before evaluating per-surface candidates.
- Bilateral and guided filtering respect masks, colour edges and material ownership. Optional nearest-neighbour resampling of internal palette labels accepts a scale between 0.9 and 1. It does not rescale the character.
- Strict variants limit visible straight RGB colours and keep alpha unchanged. Detail versions can use additional colours to preserve antialiasing, eyes and translucent areas. Use `--layers` with verified visible ownership and optional repeated `--keep-layer` identifiers. `polish-cel` is separate, for 8-bit RGBA detail artwork. It can change edge alpha while retaining half-alpha occupancy.
- `calibrate_tensor` accepts NumPy HWC, CHW, NHWC or NCHW input with an explicit channel axis and transfer function. Supply uint8, uint16 or finite unit-range RGB(A). Floating sRGB output has the same shape. See [the full guide](CALIBRATION.md) and `tests/test_colour_pipeline.py` for contracts and test cases.
