# Step 3 Temporal Centerline Tracking

Step 3 adds temporal selection on top of frame-wise centerline candidates. It
does not train a model or perform anomaly detection.

## Purpose

Frame-wise candidate selection can switch between adjacent tracks when masks are
fragmented, branches appear, lighting changes, or candidate scores fluctuate.
The Step 3 tracker preserves the currently followed track identity by comparing
current candidates with the previously selected smoothed centerline and a
velocity-based prediction.

## Energy Function

For each candidate, the tracker computes:

```text
E =
lambda_D  * distance
+ lambda_A  * angle
+ lambda_K  * curvature
+ lambda_B  * bottom_center
+ bottom_reach_penalty
+ lambda_Z  * zigzag
- lambda_S  * candidate_score
+ lambda_SW * switching_penalty
+ source_penalty
```

The selected candidate is the one with minimum energy, with hysteresis to avoid
unnecessary switching.

## Cost Terms

- Distance: mean point distance from the predicted centerline, normalized by
  image width.
- Angle: direction mismatch between candidate and predicted line.
- Curvature: difference between second-order point differences.
- Bottom-center prior: weak navigation prior favoring bottom-center tracks.
- Bottom-reach penalty: discourages candidates that do not reach the lower
  navigation area of the image.
- Zigzag penalty: penalizes curves with high polyline-to-straight-line ratio.
- Candidate score reward: rewards stronger frame-wise candidates.
- Switching penalty: discourages sudden jumps or source changes from the
  previously tracked line.
- Source penalty: favors navigation midlines over raw component lines:
  `row_anchor_primary_midline=0.0`, `row_anchor_alt_midline=0.05`,
  `rail_pair_midline=0.10`, and `component_line=0.40`.

## Smoothing and Missing Frames

The selected raw candidate is smoothed with EMA:

```text
C_s^t = alpha * C_s^{t-1} + (1 - alpha) * C_*^t
```

If candidates disappear, the tracker uses the velocity prediction for a limited
number of frames. After too many missing frames it enters `lost`. When
candidates reappear, it reinitializes.

## Sequence-Aware Reset Policy

Roboflow dataset splits are usually independent images, not true temporal
video sequences. Sorting filenames and running a tracker across the whole split
is useful for debugging overlays, but it can create false temporal carryover
between unrelated railway scenes.

The preview scripts now default to scene-change reset behavior unless
`--true-sequence` is passed. They reset state when filename grouping changes or
when adjacent image histograms look like a new scene. The overlay and CSV log
include `reset`, `sequence_id`, and `tracking_mode`.

Use `--reset-each-image` when inspecting static datasets one image at a time.
Use `--true-sequence` only for real videos or carefully curated clips where the
sorted frame order is known to be temporal.

## Commands

Run from the project root:

```bash
python scripts/preview_tracking_from_coco.py
python scripts/preview_tracking_from_semantic.py
```

Static dataset debugging:

```bash
python scripts/preview_tracking_from_coco.py --reset-each-image
python scripts/preview_tracking_from_semantic.py --reset-each-image
```

True sequence debugging:

```bash
python scripts/preview_tracking_from_coco.py --true-sequence
python scripts/preview_tracking_from_semantic.py --true-sequence
```

## Outputs

Tracking outputs are saved under:

```text
outputs/images/tracking_preview/
outputs/videos/
outputs/logs/
```

COCO outputs:

```text
outputs/images/tracking_preview/coco/erdc_rail_line_coco/{split}/
outputs/images/tracking_preview/coco/track_and_human_coco/{split}/
outputs/videos/tracking_preview_{dataset_name}_{split}.mp4
outputs/logs/tracking_{dataset_name}_{split}.csv
```

Semantic outputs:

```text
outputs/images/tracking_preview/semantic/railway_seg_v2_masks/{split}/
outputs/videos/tracking_preview_railway_seg_v2_masks_{split}.mp4
outputs/logs/tracking_railway_seg_v2_masks_{split}.csv
```

## Known Limitations

- Sorted dataset images are not true tracking evidence.
- True tracking should be tested later on videos or curated frame clips.
- There is no ground-truth tracking metric yet.
- Step 4 will add quantitative evaluation.
