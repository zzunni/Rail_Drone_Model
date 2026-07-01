# Step 6.8: Railway Geometry-Constrained Centerline Refinement

Step 6.8 adds a geometry refinement layer between predicted rail masks and the
final selected LATRack centerline. It is aimed at cases where the predicted mask
is acceptable but the extracted centerline is physically implausible.

## Why This Step Is Needed

The predicted-mask pipeline can fail in ways that are not model-training
failures:

- The selected centerline makes a sharp L-shaped turn.
- The centerline zig-zags or becomes S-shaped over a short vertical span.
- The centerline leaves the predicted rail corridor.
- Multiple tracks are visible and the centerline is computed between two
  separate corridors.
- Global mask boundaries are used across the union of all tracks, producing a
  midline in empty space.

Earlier steps already added candidate filtering, a bottom-center navigation
prior, row-anchor rail-pair extraction, temporal tracking, and sequence-aware
reset. Step 6.8 adds explicit railway geometry checks on top of those pieces.

## New Geometry Constraints

The new module `src/latrack/geometry_constraints.py` provides:

- component-aware corridor selection
- row-segment-aware centerline extraction
- lateral jump measurement
- curvature and jerk scoring
- direction-change counting
- mask support ratio
- corridor-band overlap utilities
- physical plausibility scoring
- candidate smoothing and rejection

The most important correction is component-aware selection. In multi-track
scenes, the centerline should be extracted from one selected ego-track corridor
or rail-pair candidate, not from the global union of all rail mask components.

## Why Global Mask Centerlines Are Dangerous

When two separated track corridors are present, global left/right mask bounds
can describe the outside edge of the left track and the outside edge of the
right track. Their midpoint may lie in ballast, platform area, or another empty
region. Component-aware selection first chooses a plausible ego component using
bottom reach, bottom-center proximity, target straddling, and area. Centerline
extraction then operates inside that selected component only.

## Preview Geometry Refinement

```bash
python scripts/preview_geometry_refinement.py \
  --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt \
  --source data/raw/track_and_human_coco/valid \
  --mode track_human \
  --out outputs/images/geometry_refinement_preview \
  --device 0 \
  --max-images 100
```

Each output image shows raw predicted-mask centerlines on the left and
component-aware geometry-refined centerlines on the right.

## Run End-To-End With Refinement

Geometry refinement and component-aware selection are enabled by default in the
predicted-mask runner. They can also be passed explicitly:

```bash
python scripts/run_end_to_end_predicted_masks.py \
  --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt \
  --source data/raw/track_and_human_coco/valid \
  --mode track_human \
  --out outputs/images/end_to_end_predicted/railseg_yolo_v1_geom_refined \
  --device 0 \
  --reset-each-image \
  --geometry-refine \
  --component-aware \
  --save-before-after
```

Side-by-side comparisons are saved under:

- `outputs/images/geometry_refinement_compare/`

## Evaluate Before And After

```bash
python scripts/evaluate_predicted_mask_pipeline.py \
  --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt \
  --dataset track_and_human_coco \
  --split valid \
  --max-frames 100 \
  --mode track_human \
  --device 0 \
  --compare-geometry-refine
```

The summary CSV includes:

- `mean_physical_score`
- `reject_rate`
- `mean_mask_support`
- `mean_zigzag_ratio`
- `mean_max_lateral_jump`
- `mean_curvature`

## Limitations

Geometry constraints can reject valid sharp curves if thresholds are too strict.
The bottom-center ego prior can fail when the camera is strongly off-center.
Component-aware selection is a practical correction, not a replacement for
supervised ego-track learning. Step 7B ego-track fine-tuning is still needed.
