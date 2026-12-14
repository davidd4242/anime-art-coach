# Local pigment repair

[简体中文](COLOUR.md) · English

Use `--studio --colour-only` on a single, unedited illustration. This mode studies the figure, folds and hair, then applies local pigment repairs. It leaves global complexion changes, extra lights, contour redrawing and ordinary glare brushes off. Both sharp and soft edges are valid.

### Round 14 evidence

Shorter probes can complete an existing response. A failed fit on a non-interlaced lock can be retried on a narrower lane with the same independent validation ring. See `narrow_donors` in `paint/dye_samples.json`. When a rectangular margin contains transparent corners, a confirmed mark can pass the same 95% ownership threshold on its contour. A solid inner rim is required. Occluders, frame clipping and unverified points disable this fallback. See `contour_support` in `paint/preflight.json`.

Before writing an isolated line repair, inspect `paint/inlay_guard.png` for the overlapping parts of repeated dots and short coloured inlays. `paint/dye_guard.png` remains the separate mask for uncertain dye sampling.

Prepare the five models as described in [automatic painting](AUTOPAINT.en.md). Each command needs a new destination. A run with no supported defects can return an identical image.

```sh
python adapters/codex/run.py examples/momo.png runs/inspect-colour --studio --colour-only --study-only
python adapters/codex/run.py examples/momo.png runs/clean --studio --colour-only --ora
python tests/verify_studio.py --run examples/momo.png runs/clean/pass-1
```

Automatic eye protection is enabled. Manual guides, boxes, references, explicit masks, forced repairs and lighting options are excluded. `--strength` scales the output opacity. The default `--padding 0.25` adds 25% of the box width on each horizontal side and 25% of its height above and below. Padding rounds up and stops at the canvas.

## Independent paint layers

Both automatic modes also export `pass-1/paint/`. The older hair classification is a compact preview. Read `base_id.png` with `palette.json` for 16-bit material IDs and `shadow.png`, `highlight.png`, `warm_edge.png` for independent 8-bit responses. A pale base can carry a highlight in the same location. A response is neither probability nor measured artist opacity. The summary and `evidence.svg` show responses of at least 128.

On flat artwork, one material label may span multiple pieces. The reader samples across each island boundary looking for ink or a line darker than both adjacent swatches. A separated fill appears as `outlined_fill` with its own pigment and the same parent part. A sharp value step alone can still be a cast shadow. On large patches of uniform skin a screen coefficient near the base colour needs support from darker skin on both sides.

`eye_skin.png` marks skin connected to the same cheek inside an automatic eye window. The underpainting can continue across the rectangular boundary when local colour and contours agree. Iris estimates and unresolved windows stay excluded. Only the surrounding cheek supplies colour samples. The entire eye window stays protected against corrections.

`preflight.json` lists compact foreign pigments, including those stopped by boundaries. A plane fitted to an unbroken ring of neighbouring pigment can provide a temporary input for pose and hair tracking. The input does not replace the original source, ink, depth, or write permissions. Repeated motifs, encircling decorations, insufficient support or uncertain ownership prevent an automatic repair. A conservative eye window still vetoes edits even if it includes hair.

`decisions.json` explains proposed strokes. `decision.png` uses 1 for repair, 2 for keep and 3 for review. Protected strokes cannot be overwritten. The coloured diagnostic and the SVG show red, green and orange respectively. Check `change_mask.png` in the parent directory for actual changes. Colour ID 12 is a compact off-palette stain on a smooth material.

In Krita hide the final group and show the separate paint group. The bottom-to-top stack is `base.png`, `multiply.png` (multiply), `light_paint.png`, `edge_paint.png`, and `ink.png` (normal). Apply source alpha to the whole group once. In colour-only mode `original_marks.png` restores pre-repair pixels above the ink. Hide this layer to inspect the cleaned plate. In full-paint mode the study stack represents the source. Small quantization differences are expected when recomposing the estimated 8-bit layers. Keep the older screen-based stack separate.

## Version 11 checks

The automatic checkpoint is `studio-svg-11`. An initial global scan can help parsing. After resolving the lock axes and order, weak dye proposals are measured again on the source. The local fit uses opposite ends of the same track and an independent test band. Ink, lightness or depth steps, non-continuous contacts, pale bases and grouped highlights limit the donors. An interlaced track may yield evidence while remaining protected.

* In `paint/dye_zone_id.png`, every nonzero 16-bit value is a connected sampling zone. Track and zone identifiers are local to one run.
* `paint/dye_guard.png` reserves the antialias fringe of deferred marks against other brushes. It extends one pixel within a zone and a further pixel on a divider of the same track. Sampling never crosses that divider. An expanded candidate needs another fit on the original wash, recorded as `refit`.
* In `paint/dye_samples.json`, check the tangent, lightness band, neighbouring contacts and the two disjoint coordinate sets `fit_xy` and `test_xy`. Use `sample_id` to find `lock_wash` in `paint/preflight.json`. The separate global verdict `requires_lock_sampling` grants no permission to paint.
* `outer_error` uses the 70th percentile in the local lock fit. Ordinary two-ring proposals use the 75th percentile. `tests/verify_studio.py` checks donor and patch ownership. Confirm actual writes under `foreign_pigment`, including the final SVG opacity.

## Version 10 checks

The previous checkpoint was `studio-svg-10`. Use the original full-resolution illustration with `--studio --colour-only --ora`. There is no dependency on reference collections, layered source files or masks from a previous run.

* The analysis copy ignores RGB only where alpha is zero. The source retains straight colour under partial coverage and the master retains all hidden values. The layer pass continues to extend visible edge colours. Fork samples must remain on contiguous visible hair on both sides. To check independence, change only fully transparent RGB and compare the visible output, the masks and the form data. Expect distinct input hashes.
* After the saturated pass, the detector fits a local base gradient on an inner ring and checks its predictions in eight sectors of a separate outer ring. Uncertain initial estimates cannot affect the parsing plate. Material ownership, motifs, highlights and warm rims can still veto a correction. Edge hardness alone cannot justify a repair.
* At reduced resolution, undersampled dabs require an existing band. Next to a pale lock, the dye must also continue on both ends along the hair. At a cuff the search for clothing can extend through a short opaque strip of undecided labels. This grants no extra write access. Joined faint stains require their own donors for each lock. Matching narrow tints are left for review. Resizing can still lose fine detail.

For isolated marks, inspect `paint/preflight.json`. Use `grid` and `box` to locate the mark. Its `id` corresponds to `preflight_id` on subsequent decisions and patches. A rejected proposal has no patch. Read `reason` for initial screening, `decision_reason` for the verdict, `patch_status` for rendering and `changed_pixels` for the actual write count. `review_only` refers to the initial restriction. Study-only and zero-strength runs write no colour changes.

* `detector` distinguishes `saturated` from `two_rings`. The latter records the mean and minimum supported fractions across the eight sectors as `outer_coverage` and `weakest_sector`. `outer_error` is the 75th percentile Lab residual and `contrast_to_noise` compares the chromatic shift with local variability.
* `decision` can be `rejected`, `review`, `keep` or `repair`. Only the last permits an attempted write. For `parallel_lock_tints` in `paint/decisions.json`, `evidence.tint_peer` locates a companion mark in source coordinates. Check `change_mask.png` for actual changes.

## Reading pigment and light in version 9

Use the same `--studio --colour-only --ora` command on one untouched source. No layered reference, collection or previous selection is loaded.

- `parsing.dye_family` reports the supported hue, channel order, neutral exposure reference and sample count. With weak hue support, the isolated streak detector abstains. Brightness calibration changes detection only. Tints on the base layer follow the two observed Lab pigments. Warm residue on pale locks and occluded red insets still have specialised detectors.
- A temporary estimate of the material behind small recurring marks helps the parser and lock tracker. Colour readings come from the untouched source. `paint/stroke_flags.png` uses bits 1, 2 and 4 for repeated dots, parallel accents and highlights within shade. All three block writeback. Check `paint/decisions.json` for proposal-level reasons. Early protection can prevent a proposal altogether.
- Use `paint/summary.json` to inspect simultaneous shade and highlight evidence. The `all_light_and_shade` count uses a threshold of 128 in each map. It includes both existing and newly detected marks. The optional OpenRaster inspection layers do not alter the default composition.
- At low resolution, two-pixel marks need support from a longer stroke. A short transverse ink contact remains protected locally, with continued flow requiring matched directions and depths. Examine `local_ink_guard` in `form/order.json`.
- For sufficiently sampled cubic paths, `curve_choices` stores the 95th percentile residual on three interleaved sets of withheld coordinates for even and bend-weighted layouts. Closed strokes may switch to the other layout for coverage. Gradient rails can weight endpoints and use fewer spans under the original tolerance. Paths without a comparison can have an empty list.
- Run `python tests/verify_studio.py --run INPUT OUT/pass-1` to replay the SVGs and check protection, channels and layers. Compare independent sizes with nearest-neighbour reprojected masks. Intersection over union measures positional agreement on a nonempty union. It does not measure artistic quality.

## Whole-lock and shadow fits

The long-hair pass checks hair on both sides of a disputed accessory label, samples pigmentation along the strand, and treats lightness and hue separately on pale hair. At a crossing, the foreground edge must continue across a closing transparent gap, show a substantial value discontinuity and emerge on a pale surface. Review `hair_recovered.png` for part reassignment and `change_mask.png` for actual edits.

Colour IDs 13 to 16 respectively identify a narrow dye interruption, a pale-hair stain, a short inset ending at cloth and a foreground crossing. The default retains a graded tint in the ambiguous inset. Add `--pale-insets` to `--studio --colour-only` to try a pale interpretation in a separate output directory.

The `flow_axis` in a patch record uses source coordinates. The `flow_fitted` flag indicates a whole-stroke fit. The painter fits a small set of cubic segments with shared tangents, checked against the measured hair or shadow direction. It compares complexity, coverage and overshoot and rejects folded loops. Fragments on the same continuous shadow can share a curve beneath the matte. Always replay the source-sized RGB paint with its separate final opacity and retain the source alpha. A standalone SVG may extend under protected pixels.

### Local cubic repair paths

The previous `studio-svg-7` local fitter remains available as the fallback. Closed correction contours use cubic Bézier segments with shared tangents. The fitter subdivides bends while bounding the displacement of every source interval relative to its two banks of pixel centres. Long perpendicular edges meet over half a pixel. Independent islands have separate colour gradients and holes use even-odd filling.

Hair gradients share a shape-preserving fit for position and positive width. The outer silhouette clips all overlapping strips once. For premixed isolated stains, the carrier paint can extend one pixel under the final matte. See `bleed_px` and the per-brush `vector` counts in `report.json`. The diagnostic SVGs keep the exact pixel support of the observations.

## Review

* `hair_continuation.png` identifies forelocks rejoined after a headpiece prediction cut through two continuous colours. The raw class and vote maps remain available. The part map uses the refined labels.
* `form/hair_material.png` overlays blue for pale hair pigment, gold for grouped glints and green for isolated line candidates. The ID map uses 1 for pale pigment, 2 for grouped glints, 3 for the dominant dye, 4 for streak candidates and 0 elsewhere. The complete pale component and persistent paired contours are examined before narrowing to red fields. Diffuse colour misclassified as reflection is returned to the base and multiply layers without changing the composite.
* `form/observed_glints.svg` traces grouped short reflections already present in dyed hair. Each path uses the median source colour and its footprint follows the measured support. These paths are diagnostic. A line on a dyed tip needs a supporting lock and matching tangent. Colour propagates only through connected regions. At a pale fork, each side supplies its own reference. True overlap edges are retained.
* Skin uses observed Lab colours of lit and shadowed areas on the same limb. A pale gap in a knee shadow needs darker samples on both sides. Poses with crossed limbs, unusual dyes and deliberately linear highlights can remain ambiguous.
* Read `change_mask.png` for actual edits. `colour_id.png` uses 1 for spill, 2 for spots, 3 and 4 for full-paint complexion and small transitions, 5 for continuous dye gradients, 6 and 7 for shadow fringes and gaps, 8 and 9 for pale hair and split tips, 10 for residual pigment under a hem and 11 for isolated lines on red hair. Colour-only runs have zero new lighting pixels. Check `colours.json` and `report.json` for per-area evidence.
* Replay each `patches/` entry using its source crop, `repair.svg` and `opacity.png`. Render the SVG at crop size and blend its RGB with the source RGB using `opacity.png` divided by 255. This weight already accounts for vector coverage and protection. Keep the original alpha. Krita can toggle groups in `result.ora`. Prefer the direct PNG when preserving invisible RGB at zero alpha.
