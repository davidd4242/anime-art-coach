# Automatic illustration study and paint

[简体中文](AUTOPAINT.md) · English

For [local pigment repair](COLOUR.en.md) without extra lighting, use `--studio --colour-only`. Both automatic modes share the new pigment checks. The guide explains colour IDs 6 through 11 and measured reflection paths.

Use one original PNG or JPEG of a mostly upright character. Follow the Python 3.11 setup in [Studio](STUDIO.en.md). Eye weights can be prepared separately if they are already available. The illustration installer downloads about 666 MB and verifies both SHA-256 digests. Inference runs locally on CPU.

```sh
python -m pip install -r requirements-studio.txt
python scripts/studio_models.py
uv run --script tools/prepare_eye_models.py
python scripts/illustration_models.py
python adapters/codex/run.py examples/momo.png runs/study --studio --auto-paint --study-only
python adapters/codex/run.py examples/momo.png runs/render --studio --auto-paint --ora
python tests/verify_studio.py --run examples/momo.png runs/render/pass-1
```

Use a fresh output directory. Both the Codex and DSH entry points support this mode. Automatic runs load [Anime RTMPose-X v1](https://huggingface.co/Stax124/anime-pose-detection), the [ONNX conversion](https://huggingface.co/VioletXF/manga-character-parts-coreml) of [AnimeSeg v3](https://huggingface.co/suzukimain/AnimeSeg), and the depth and eye models from Studio. Source archives omit model files. The legacy pose model is optional. Existing daily, Studio, and [guided form](FORM.en.md) modes remain independent.

## Read the output

* Start at `pass-1/original_layers/`. Inspect the estimated lines, flats, shadows, highlights and relative depth. The grid uses the original resolution and 25% context on each side of a local patch. Every changed pixel belongs to one patch. For exact replay use the SVG together with its saved opacity.
* `parts.json`, `semantic.png`, `votes.png` and `surfaces.json` show the eight segmentation views' combined support, part assignments and clothing regions. Counts are uncalibrated. Unreliable upper-body chains trigger additional crops. Dashed segments in `form/pose.png` are hypotheses. The program cannot recover invisible fingers or measure actual cloth forces.
* Review `form/folds.json` for support directions. The `form/locks.json` tracks include sampled widths. Check `form/order.json` for relative depth and direction at contacts. Occluded, crossing, ink-separated or uncertain boundaries prevent cross-surface blending. A long, predominantly vertical ribbon needs continuous, aligned sections and reliable colour donors before a stepped pale-to-colour transition is replaced with a tapered SVG gradient.
* Read `colours.json` for Lab measurements at matching source-selected light levels, candidate corrections, donor pixels and decisions. Skin correction uses a single face as a colour reference and limits changes to abnormally pale lit body areas. A coherent outfit pattern or dyed lock can still be ambiguous. Inspect uncertain results layer by layer.
* `colour_id.png` uses 1 for pigment spill, 2 for local spots, 3 for skin tint, 4 for small longitudinal steps and 5 for continuous hair gradients. `form/wash_id.png` uses 1 for turning shadows, 2 for contact shadows, 3 for reflected light and 4 for highlights. Zero denotes no change by the corresponding stage.
* With `--ora`, the output includes editable raster patch groups under the visible final stack. Raw curves remain in `patches/`. Use the direct PNG for hidden RGB under zero alpha.

`--auto-paint` enables eye detection and rejects hand-drawn guides, reference files, extra eye boxes, explicit masks and forced fixes. No reviewed mask or previous render is consulted. The generated proposal refers to the automatic atlas and its track IDs. Use `--study-only` for analysis without painting. Existing installers and model usage conditions are linked above.
