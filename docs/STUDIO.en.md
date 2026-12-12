# Layer-first local SVG repair

[简体中文](STUDIO.md) · English

Run `--studio` on the original PNG or JPEG when you want to preserve most of the existing painting. It makes one analysis and repair pass. If nothing qualifies, the output pixels match the input. Omitting the flag keeps the daily renderer and its original dependencies.

## Setup

Use the source tree and Python 3.11. The v1.0.1 downloads predate Studio. The installer and the model downloader need network access. Inference and SVG rendering run locally on CPU. No artwork is uploaded.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-studio.txt
python scripts/studio_models.py
python adapters/codex/run.py examples/starfish.png runs/local-star --studio
python tests/verify_studio.py --run examples/starfish.png runs/local-star/pass-1
```

On Windows create the environment with `py -3.11 -m venv .venv` and use `.venv\Scripts\python.exe` for the remaining commands. The DSH entry point accepts the same flags and adds its normal evidence at the top level. Use a new output directory each time.

The downloader checks pinned revisions and SHA-256 digests for approximately 209 MB of weights. To use a separate directory, pass it to `scripts/studio_models.py` and then to `--models`. Check the upstream terms for [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), its [ONNX conversion](https://huggingface.co/onnx-community/depth-anything-v2-small), the [SegFormer clothing model](https://huggingface.co/mattmdjaga/segformer_b2_clothes#license) and its [ONNX conversion](https://huggingface.co/Xenova/segformer_b2_clothes). [resvg-py](https://pypi.org/project/resvg-py/) rasterizes local vector corrections.

## Study reference work

[isuZu’s lighting process](https://tips.clip-studio.com/en-us/articles/941) clips shadows to local base colors and checks the full composition. [Laovaan’s hair demonstration](https://www.clipstudio.net/how-to-draw/archives/171638) combines broad gradients with crisp directional shapes. These inform the separation of broad shading, narrow marks and stroke direction. Original layers and brush order can only be estimated from a composite.

```sh
python adapters/codex/run.py examples/momo.png runs/ref --studio --study-only
python adapters/codex/run.py examples/starfish.png runs/target --studio \
  --reference runs/ref/pass-1/study.json --fix glare B4.d2
```

Substitute reference art you have permission to use. The two example files demonstrate the mechanics. The study records material-specific shadow and highlight coverage, RGB shadow drop, small-scale contrast and line widths normalized to 1,000 pixels on the short side. Supply multiple `--reference` files to give each distinct source digest one vote. The target's own digest is excluded. Tone corrections retain 25% of the native contrast statistic and 75% of the median matching reference statistic, clipped to 0.4–4 display levels. Outline width can shift by at most 20%. Colors come from the original crop. No weights are trained.

## Inspect pass-1

1. `original_layers/` contains straight RGBA ink, flats, multiply shadows, neutral screen highlights, 16-bit fill IDs and material names. Combine flats and shadows first, then screen highlights, then ink. Exported 8-bit layers can introduce rounding errors. `layer_depth.png` stores relative inverse depth in 16 bits. Brighter values suggest nearer surfaces within this picture.
2. `parts.png`, `parts_id.png` and `parts.json` describe connected parts, interior anchors, confidence and reviewed pixel counts. Zero means background or unresolved. Models may mislabel long hair, costumes or multiple figures. `grid.png` and `targets.png` use original pixels, top-left origin and exclusive right and bottom bounds. The four columns A–D and six rows 1–6 each contain a 4-by-4 subgrid, a–d and 1–4.
3. Each `patches/NNN/` contains matched before and after crops, location and target. Successful proposals include `repair.svg` and `opacity.png`. Opacity already includes vector coverage and protection. `review` means the patch was skipped for the reason in the report.
4. `result.png` retains original dimensions, alpha and invisible RGB. Check the updated paint layers, `protected.png`, `change_mask.png` and `report.json`. The report includes source problem boxes, expanded crops, crop-local boxes, actual margins and affected pixels. Overlapping corrections write each changed pixel at most once.

## Control the target

Automatic selection considers paired narrow glints on even skin and long, unstable outer strokes against a quiet interior on transparent images. The contour brush samples across the edge and fits cubic curves with gradient strokes. Depth and part consistency guard against crossing surfaces.

```sh
python adapters/codex/run.py examples/starfish.png runs/by-box --studio \
  --fix glare 471,825,489,896 --padding 0.25 --strength 0.8
```

- Repeated `--fix ACTION REGION` flags replace automatic selection. Pass a cell like `B4.d2` or `left,top,right,bottom`. Use `glare` for small bright marks, `shade` for dark spots, or `ink` for a single gap with compatible facing endpoints. Ambiguous gaps are left alone.
- Padding is applied independently to each side, rounded up and clipped at the canvas. The ratio must exceed 0.20 and may be at most 2. Context remains read-only. Strength ranges from 0 to 1. Nonblack pixels of a source-sized grayscale `--protect` image are locked.
- Use `--part-guide guide.json` to correct labels. Copy the exact source SHA-256 from the report. Integer polygon vertices use original pixels. Later labels replace earlier ones, while protection accumulates. See `PART_NAMES` in `scripts/studio_grid.py` for the vocabulary. Automatic labels remain available in `parts_auto.png` and `parts_auto.json`.

```json
{
  "source_sha256": "replace with the complete source digest",
  "polygons": [
    {"part":"ornament","points":[[595,1011],[654,1011],[654,1048],[595,1048]],"protect":true}
  ]
}
```

Run `python tests/verify_studio.py` for primitive tests. Add `--run SOURCE PASS_DIRECTORY` for a trusted local run to replay each SVG and verify masks, anchors, layers and exact pixels. The legacy ornament suite remains available as `python tests/verify_ornaments.py`.
