# Read an illustration and review one edit at a time

[简体中文](INSPECTION.md) · English · [Projected fabric directions](FOLDS.md#projected-fabric-directions)

For a short Chinese request, screenshot or marked region, use the [localization guide](LOCATE.md#review-and-localize). Only the confirmed request and its allowed mask enter the supervised repair cycle.

See [native paint evidence](PAINT-INSPECTION.md#native-paint-evidence) for `paint_evidence.png` and the explicit, single-stroke `confirm_light_mark` exception.

Start with the current image. Read it, locate one requested change, review the selection, then measure the edited result again. Keep each pass in a new directory. The next pass uses a matching image and inventory only after visual acceptance.

## Read and query

Follow [local setup](CHARACTER.en.md) for the Studio dependencies and model weights. Pass `--models` if they are already installed elsewhere. No image generation service is needed.

```sh
python scripts/character.py inspect examples/momo.png runs/read-0 --layers
python scripts/character.py verify-inspection examples/momo.png runs/read-0
python scripts/character.py inspect-point examples/momo.png runs/read-0 --point 345 250 --point 530 190
```

Coordinates are native pixels after EXIF orientation, measured from the upper left. Right and bottom bounds are exclusive. The working grid has a maximum long edge of 1936 pixels. Images with a long edge from 240 to 639 pixels use an additional 1200-pixel view. Material disagreements require review. Tiny eye windows may get a provisional eyelid reading only when native and enlarged geometry agree and the source shows sufficient contrast. Check `native_eyes` and `cross_scale_lid` in `landmarks.json`. Assisted iris centres are position hints only. The windows require review and do not supply new pupil detail, glints or colour values. The colour samples, masks and coordinates refer to the original grid.

| Evidence | How to use it |
| --- | --- |
| `views/grid.png`, `views/numbered.png` | Locate the main regions. The drawing avoids label collisions. `part_id.png` and `parts.csv` contain the full index. |
| `material.png`, `parts.json`, `swatches.csv` | Look up visible parts and sampled colours. Arm includes upper-body skin and hands. Shoe includes legwear. Extra covers detached or uncertain appendages. |
| `landmarks.json`, `feature_id.png` | Check facial features and joints. Joint names are anatomical. Eyes use image left and right. Dashed bones indicate occlusion or inference. |
| `structure.json`, `lock_id.png`, `motif_id.png` | Check strand axes, local order, attachments, repeated print candidates and folds. Brown endpoints mark possible continuity across an occluder. The pieces keep separate IDs. Tension is a hypothesis. |
| `inverse_depth.png`, `boundaries.png` | Inspect relative depth within one image and boundaries. Larger values indicate nearer surfaces. |
| `paint.png`, `brush.json`, `layers/` | View paint roles and edge profiles. Optional layers preserve the visible source samples and precision. No hidden detail is reconstructed. |
| `review.png`, `views/review.png` | Decode overlapping review flags with `inspection.json`. Unflagged estimates can still be wrong. |

Numeric planes are indices. See `views/` for visual overlays. Zero denotes no assigned record. A white background connected to a page border is estimated and may include white clothing. A highlight label does not establish artistic intent.

## Select one confirmed stroke

First establish that the user wants a particular stroke removed. Inspect the whole lock and preserve intentional highlights, bangs and outlines. Never automatically remove every light pixel.

```sh
python scripts/character.py inspect source.png read-0
python scripts/character.py inspect-point source.png read-0 --point 318 570
```

This template illustrates the format for an opaque red hair region. Replace all values with measurements from the actual image. Use the hashes, size and part ID returned by the point query. The polygon bounds the maximum edit area. The seed selects one 4-connected component by distance from that fixed Lab sample. For hair the component can only extend into an immediately adjacent, continuous, unguarded track. Optional `lock_ids` narrow the selection. Use `exclude` polygons to protect specific details.

```json
{
  "source_sha256": "<source hash>",
  "inspection_sha256": "<inspection hash>",
  "size": [900, 1500],
  "instruction": "Remove only this white streak",
  "regions": [{
    "id": "one-streak",
    "part_ids": [7],
    "polygons": [[[302,550],[334,550],[334,592],[302,592]]],
    "colour_seed": {"xy": [318,570], "delta_e76": 6}
  }]
}
```

```sh
python scripts/character.py mask source.png target-1.json select-1 --inspection read-0
```

Check `select-1/marked.png`, `allowed.png` and `request.json`. Each available side includes 25% context. Only the allowed pixels can change. The inspection limits the polygons to assigned parts and excludes flagged areas.

## Repair, recheck and repeat

After approval, run the isolated white-streak specialist on opaque red hair. It fits local linear RGB gradients within the visible track. If its support is insufficient, a locally continuous fragment with matching pigment may supply samples. Broad shapes, uncertain overlaps, non-white targets and unreliable fits stop the pass.

```sh
python scripts/character.py cycle-streak source.png read-0 select-1 round-1
```

Compare `round-1/review/before.png`, `after.png` and `round-1/repair/result.png`. Open `round-1/fit.json` and `round-1/review/review.json`. The review checks actual changes, alpha, bit depth, protected pixels and hashes. It measures the entire result and records any classification shifts separately. The decision remains `needs_visual_review`. A mask can be wrong even if every change is inside it.

If accepted, query the new inventory and prepare a new target. Never reuse prior numeric IDs. Supply the previous review directory at both steps to carry its cumulative protections, or supply an explicit native binary mask with white for protected pixels.

```sh
python scripts/character.py inspect-point round-1/repair/result.png round-1/review/inspection --point 522 618
python scripts/character.py mask round-1/repair/result.png target-2.json select-2 --inspection round-1/review/inspection --protect round-1/review
python scripts/character.py cycle-streak round-1/repair/result.png round-1/review/inspection select-2 round-2 --protect round-1/review
```

To retry, return to the last accepted input and its matching inventory. Failed candidates never replace the original.

## Other repair paths and scoring

Run `apply source.png select-1 returned-crop.png custom-1` and `recheck source.png read-0 select-1 custom-1 review-1` through the same CLI for a custom colour patch. An already aligned opaque native crop can use `apply --native-patch` with an inspected target. Guarded edits require 8-bit normalized sRGB. Reading and verification also support 16-bit PNG. Geometry changes need separate review.

The optional external locator may use `read-0/context` to reject targets outside trusted hair. It must return a bound, confirmed `localization.json`, `allowed.png`, `writeback.json` and `result.png` for `recheck`. The standalone local cycle requires no external locator.

```sh
python tests/score_inspection.py examples/momo.png runs/read-0 tests/inspection_samples/momo-checks.json runs/momo-score.json
python tests/benchmark_inspection.py examples/momo.png runs/read-0 tests/inspection_samples/momo-checks.json runs/momo-sizes.json --sizes half 400
```

Probes are loaded after inference. The results measure selected points, not pixel accuracy. Facial points and joints use one-to-one matching within 1.2% and 4% of height. The closest hair and fold segments must be within 1.4% and 1.6% of height respectively, with a 30° angular tolerance. Order and attachment require the correct local pair. Base and shadow labels use 3×3 majority. Thin highlights and lines also allow nearby evidence within 0.3% of height. Reduced copies test consistency within each work.
