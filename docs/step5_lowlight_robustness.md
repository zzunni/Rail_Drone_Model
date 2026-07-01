# Step 5 Low-Light Robustness Benchmark

Step 5 adds a deterministic low-light stress-test framework for the current
LATRack centerline extraction and temporal tracking pipeline. It does not train
a detector and does not implement anomaly detection.

## Purpose

The project targets railway drone navigation in low-light, shadow, tunnel,
fog-like, and night-like scenes. This benchmark tests how stable the current
geometry and tracking pipeline remains when the original image is degraded
while the segmentation mask is reused.

Because the transform does not geometrically distort the image, original masks
remain valid for this stage.

## Why Deterministic Simulation

This step uses lightweight deterministic transforms instead of generative image
models so that experiments are reproducible, geometry-preserving, and easy to
ablate. Later detector-level work can add real low-light predictions and
training-time augmentation.

## Transform Components

The low-light simulator includes:

- gamma and exposure reduction
- radial vignette
- Gaussian plus shot/read-like noise
- blur
- haze/fog contrast reduction
- optional glare/flare
- color temperature shift
- optional CLAHE preprocessing

Severity levels:

- `1`: mild low-light
- `2`: moderate low-light
- `3`: severe low-light, noise, haze, and stronger vignette

## Metrics

The frame-level CSVs report selected rate information, bottom-center error,
zigzag ratio, switch proxy, runtime, luminance, and paired original-vs-lowlight
consistency:

- `paired_centerline_delta`: mean aligned distance between original and
  low-light selected centerlines, normalized by image width.
- `paired_bottom_delta`: normalized bottom x-coordinate difference.

Summaries report selected rate, missing rate, mean luminance, bottom-center
error, zigzag ratio, switch proxy rate, paired deltas, runtime, and FPS.

## Preview

```bash
python scripts/preview_lowlight_transforms.py --max-images 20
```

Outputs:

```text
outputs/images/lowlight_preview/
```

## COCO Evaluation

```bash
python scripts/evaluate_lowlight_robustness_coco.py --dataset erdc_rail_line_coco --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
python scripts/evaluate_lowlight_robustness_coco.py --dataset track_and_human_coco --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
```

## Semantic Evaluation

```bash
python scripts/evaluate_lowlight_robustness_semantic.py --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
```

## Summarize

```bash
python scripts/summarize_lowlight_results.py
```

Outputs:

```text
outputs/logs/lowlight_summary_all.csv
outputs/images/lowlight_eval_plots/
```

## Limitations

- Current masks are reused from original annotations.
- This tests geometry/tracking robustness and visualization consistency, not
  detector-level low-light segmentation robustness.
- Detector-level robustness requires trained segmentation predictions later.
- Real night, tunnel, and drone video sequences should be added for stronger
  final claims.
