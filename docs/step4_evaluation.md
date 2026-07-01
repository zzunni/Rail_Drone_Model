# Step 4 Evaluation and Ablation Framework

Step 4 adds quantitative evaluation for LATRack centerline selection and
temporal identity preservation. It does not train a model or implement anomaly
detection.

## Why Evaluation Is Needed

The main project claim is that temporal track identity-preserving tracking
reduces unstable centerline switching and jitter compared with frame-wise
candidate selection. Visual previews are useful, but research presentation
needs CSV metrics, method comparisons, and clear limitations.

## Static vs Sequence Evaluation

Roboflow and ERDC splits often contain sorted independent images rather than
true video frames. Static evaluation can support candidate quality metrics such
as bottom-center error, selected rate, smoothness, and mask-to-centerline
behavior.

Temporal metrics such as jitter and switch rate should be treated as proxy
metrics unless the input is a true sequence or a curated ordered clip. Use
`--reset-each-image` for independent-image inspection, `--reset-on-scene-change`
for safer pseudo-sequence debugging, and `--true-sequence` only when frame order
is known to be temporal.

## Compared Methods

- `center_nearest`: selects the candidate whose bottom point is closest to the
  image target x position.
- `score_best`: selects the candidate with highest candidate score.
- `navigation_ranked`: selects the first candidate returned by the navigation
  ranking pipeline.
- `temporal_tracker`: uses the Step 3 tracker with prediction, energy,
  hysteresis, and smoothing.

## Metrics

Frame-level CSVs include selected status, source, score, bottom-center error,
jitter, direction change, mean curvature, zigzag ratio, switch proxy, missing
flag, runtime, and optional GT error.

Summary CSVs report valid candidate rate, selected rate, missing rate, mean
bottom-center error, mean jitter, mean direction change, mean curvature, mean
zigzag ratio, switch proxy rate, runtime, FPS, and mean GT error.

Without manual GT, `gt_error` is blank. A lightweight template can be generated
with:

```bash
python scripts/create_gt_template.py --dataset erdc_rail_line_coco --split valid --max-frames 100
```

## COCO Evaluation

Run from the project root:

```bash
python scripts/evaluate_centerline_methods_coco.py --dataset erdc_rail_line_coco --split valid --method all --reset-on-scene-change --max-frames 100
python scripts/evaluate_centerline_methods_coco.py --dataset track_and_human_coco --split valid --method all --reset-on-scene-change --max-frames 100
```

## Semantic Evaluation

```bash
python scripts/evaluate_centerline_methods_semantic.py --split valid --method all --reset-on-scene-change --max-frames 100
```

## Summarize

```bash
python scripts/summarize_eval_results.py
```

## Outputs

Frame-level and summary CSVs are saved under:

```text
outputs/logs/
```

Plots are saved under:

```text
outputs/images/eval_plots/
```

Combined summary:

```text
outputs/logs/eval_summary_all.csv
```

## Limitations

- Without ground truth, switch rate is only a proxy.
- Sorted static images are not true temporal sequences.
- Manual GT centerline annotation is needed for stronger paper results.
- True video-based evaluation should be added later.
