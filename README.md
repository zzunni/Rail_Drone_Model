# LATRack: Low-light Aware Track-following

Research prototype for railway drone perception under low-light conditions.
The main target is track identity-preserving centerline tracking for railway
drone navigation.

## Step 1: Dataset Inspection and Mask Preview

Run from the project root:

```bash
python scripts/inspect_datasets.py
python scripts/preview_coco_masks.py
python scripts/preview_semantic_masks.py
```

Preview images are saved under:

- `outputs/images/coco_preview/`
- `outputs/images/semantic_preview/`

## Step 2/2.5/2.6: Navigation-Aware Centerline Candidate Preview

Step 2.5 ranks centerline candidates using a bottom-center primary-track prior,
so multi-track scenes prefer the track the camera is most likely aligned with.
Step 2.6 adds row-anchor adjacent rail-pair extraction for ERDC rail-line masks.

Run from the project root:

```bash
python scripts/preview_centerlines_from_coco.py
python scripts/preview_centerlines_from_semantic.py
```

Centerline preview images are saved under:

- `outputs/images/centerline_preview/coco/`
- `outputs/images/centerline_preview/semantic/`

## Step 3: Temporal Centerline Tracking Preview

Sorted Roboflow dataset images are debugging pseudo-sequences, not reliable
temporal clips. By default the tracking preview scripts reset on likely scene
changes. Use `--reset-each-image` for independent static-image inspection and
`--true-sequence` only for real videos or curated ordered frame clips.

Run from the project root:

```bash
python scripts/preview_tracking_from_coco.py
python scripts/preview_tracking_from_semantic.py
```

Useful reset modes:

```bash
python scripts/preview_tracking_from_coco.py --reset-each-image
python scripts/preview_tracking_from_semantic.py --reset-on-scene-change
python scripts/preview_tracking_from_coco.py --true-sequence
```

Tracking previews, videos, and logs are saved under:

- `outputs/images/tracking_preview/`
- `outputs/videos/`
- `outputs/logs/`

## Step 4: Evaluation and Ablation Framework

Step 4 compares frame-wise baselines against the temporal tracker with CSV
metrics. Static Roboflow images should be interpreted as candidate-quality or
pseudo-sequence evaluation unless the frames are known to be a true sequence.

Run from the project root:

```bash
python scripts/evaluate_centerline_methods_coco.py --dataset erdc_rail_line_coco --split valid --method all --reset-on-scene-change --max-frames 100
python scripts/evaluate_centerline_methods_coco.py --dataset track_and_human_coco --split valid --method all --reset-on-scene-change --max-frames 100
python scripts/evaluate_centerline_methods_semantic.py --split valid --method all --reset-on-scene-change --max-frames 100
python scripts/summarize_eval_results.py
```

Evaluation CSVs and plots are saved under:

- `outputs/logs/`
- `outputs/images/eval_plots/`

## Step 5: Low-Light Robustness Stress Test

Step 5 applies deterministic low-light degradations while reusing existing
segmentation masks. This evaluates geometry/tracking consistency before any
detector-level low-light model training.

Run from the project root:

```bash
python scripts/preview_lowlight_transforms.py --max-images 20
python scripts/evaluate_lowlight_robustness_coco.py --dataset erdc_rail_line_coco --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
python scripts/evaluate_lowlight_robustness_coco.py --dataset track_and_human_coco --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
python scripts/evaluate_lowlight_robustness_semantic.py --split valid --method all --max-frames 100 --severity 1 2 3 --use-clahe
python scripts/summarize_lowlight_results.py
```

Low-light previews, CSVs, and plots are saved under:

- `outputs/images/lowlight_preview/`
- `outputs/logs/`
- `outputs/images/lowlight_eval_plots/`

## Step 6: Predicted Rail Mask Pipeline

Step 6 adds a deployment-style path from YOLO rail segmentation predictions to
LATRack centerline tracking. It keeps the GT-mask pipeline intact.

Prepare a one-class YOLO rail segmentation dataset:

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_v1 --include-track-human --include-railway-seg
```

Optional low-light augmented dataset:

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_lowlight_v1 --include-track-human --include-railway-seg --include-lowlight --lowlight-severities 1 2 3
```

Train manually when ready:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 50 --imgsz 640 --batch 8 --device 0 --name railseg_yolo_v1
```

Run predicted mask previews and end-to-end tracking:

```bash
python scripts/predict_railseg_images.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --source data/raw/track_and_human_coco/valid --out outputs/images/predicted_masks/track_and_human_valid --device 0
python scripts/run_end_to_end_predicted_masks.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --source data/raw/track_and_human_coco/valid --mode track_human --out outputs/images/end_to_end_predicted/track_human_valid --device 0
python scripts/evaluate_predicted_mask_pipeline.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --dataset track_and_human_coco --split valid --max-frames 100 --mode track_human --device 0
```

### Multi-GPU Training on 2x RTX A6000

Check the GPU environment:

```bash
python scripts/check_gpu_env.py
```

Short multi-GPU smoke test:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 3 --imgsz 640 --batch 16 --device 0,1 --name railseg_yolo_multigpu_smoke
```

Smoke-test prediction and end-to-end preview:

```bash
python scripts/predict_railseg_images.py --weights runs/seg/railseg_yolo_multigpu_smoke/weights/best.pt --source data/raw/track_and_human_coco/valid --out outputs/images/predicted_masks/multigpu_smoke --device 0
python scripts/run_end_to_end_predicted_masks.py --weights runs/seg/railseg_yolo_multigpu_smoke/weights/best.pt --source data/raw/track_and_human_coco/valid --mode track_human --out outputs/images/end_to_end_predicted/multigpu_smoke --device 0 --reset-each-image
```

## Step 6.8: Geometry-Constrained Centerline Refinement

Step 6.8 reduces physically implausible predicted-mask centerlines by selecting
one plausible ego-track component first, then smoothing and scoring centerlines
with railway geometry priors.

Preview raw versus refined centerlines:

```bash
python scripts/preview_geometry_refinement.py --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt --source data/raw/track_and_human_coco/valid --mode track_human --out outputs/images/geometry_refinement_preview --device 0 --max-images 100
```

Run end-to-end with geometry refinement:

```bash
python scripts/run_end_to_end_predicted_masks.py --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt --source data/raw/track_and_human_coco/valid --mode track_human --out outputs/images/end_to_end_predicted/railseg_yolo_v1_geom_refined --device 0 --reset-each-image --geometry-refine --component-aware --save-before-after
```

Compare raw and refined predicted-mask evaluation:

```bash
python scripts/evaluate_predicted_mask_pipeline.py --weights runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt --dataset track_and_human_coco --split valid --max-frames 100 --mode track_human --device 0 --compare-geometry-refine
```

Geometry previews are saved under:

- `outputs/images/geometry_refinement_preview/`
- `outputs/images/geometry_refinement_compare/`

Full two-GPU training:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 50 --imgsz 640 --batch 32 --device 0,1 --name railseg_yolo_v1_multigpu
```

Conservative two-GPU training:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 50 --imgsz 640 --batch 16 --device 0,1 --name railseg_yolo_v1_multigpu_b16
```

Optional low-light augmented training:

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_lowlight_v1 --include-track-human --include-railway-seg --include-lowlight --lowlight-severities 1 2 3
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_lowlight_v1/data.yaml --model yolov8n-seg.pt --epochs 50 --imgsz 640 --batch 32 --device 0,1 --name railseg_yolo_lowlight_v1_multigpu
```

Troubleshooting: if CUDA is unavailable, check the NVIDIA driver, `nvidia-smi`,
and the CUDA-compatible PyTorch install. If multi-GPU DDP fails on Windows, try
a normal terminal and single GPU `--device 0` first. If CUDA OOM occurs, reduce
`--batch`, reduce `--imgsz`, use `yolov8n-seg.pt`, or lower `--workers`.

## Step 7A: Hard-Case Mining and Ego-Track Labels

Step 7A collects predicted-mask and tracking failure cases for manual review
and future ego-track supervision.

Mine hard cases from end-to-end outputs:

```bash
python scripts/mine_hard_cases_from_outputs.py --outputs outputs/images/end_to_end_predicted/railseg_yolo_v1_single_gpu --source data/raw/track_and_human_coco/valid --out data/hard_cases --copy-originals --copy-overlays --limit 100
```

Create an ego-track label template:

```bash
python scripts/create_ego_label_template.py --manifest data/hard_cases/manifests/hard_cases_manifest.csv --out data/hard_cases/labels/ego_track_labels_template.json
```

Validate and preview labels:

```bash
python scripts/validate_ego_labels.py --labels data/hard_cases/labels/ego_track_labels_template.json
python scripts/preview_ego_labels.py --labels data/hard_cases/labels/ego_track_labels_template.json --out outputs/images/ego_label_preview --include-empty
```

Hard-case data is stored under:

- `data/hard_cases/images/`
- `data/hard_cases/overlays/`
- `data/hard_cases/masks/`
- `data/hard_cases/manifests/`
- `data/hard_cases/labels/`

## Step 7A-Curated: Label Studio Original-Overlay Pairs

Build a clean hard-case dataset from manually reviewed prediction overlays,
pair each overlay with its original image, and create a Label Studio import:

```powershell
python scripts/build_labelstudio_pairs_from_curated_hardcases.py `
  --curated-root "C:\Users\USER\Desktop\hard_case" `
  --out data/labelstudio/curated_hardcases `
  --hardcase-out data/hard_cases `
  --backup-existing-hardcases `
  --copy-media `
  --use-local-files-url
```

Start Label Studio with local media enabled:

```powershell
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="C:\Users\USER\Desktop\Rail_Drone_Model\data\labelstudio\curated_hardcases\media"
label-studio
```

Use `configs/labelstudio_hardcase_review.xml` as the labeling config and import
`data/labelstudio/curated_hardcases/hardcase_tasks.json`. See
`docs/step7a_curated_labelstudio_pairs.md` for the complete workflow.

After exporting reviewed annotations from Label Studio, ingest them into the
project ego-track label format:

```powershell
python scripts/ingest_labelstudio_hardcases.py `
  --export data/labelstudio/exports/hardcase_review_export.json `
  --mapping data/labelstudio/curated_hardcases/hardcase_mapping.csv `
  --out data/hard_cases `
  --only-hard-cases
```

The ingested labels are saved to
`data/hard_cases/labels/ego_track_labels_labelstudio.json`, with an audit
manifest at `data/hard_cases/manifests/labelstudio_hard_cases_manifest.csv`.

## Step 7B: YOLO Ego-Track Segmentation Dataset

Convert reviewed ego-track corridor labels into a one-class YOLO segmentation
dataset:

```powershell
python scripts/prepare_yolo_ego_track_dataset.py `
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json `
  --output data/processed/yolo_ego_track_v1 `
  --default-width-px 80
```

Use `--overwrite` to rebuild the processed YOLO ego-track dataset. The script
does not train a model; it only writes `images/`, `labels/`, and `data.yaml`.

Train the ego-track segmentation model:

```powershell
python scripts/train_yolo_ego_track.py `
  --data data/processed/yolo_ego_track_v1/data.yaml `
  --model yolov8n-seg.pt `
  --epochs 50 `
  --imgsz 640 `
  --batch 16 `
  --device 0 `
  --name ego_track_yolo_v1
```

Predict ego-track masks:

```powershell
python scripts/predict_ego_track_images.py `
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt `
  --source data/hard_cases/images `
  --out outputs/images/ego_track_predictions `
  --device 0
```

Run the ego-track end-to-end centerline pipeline:

```powershell
python scripts/run_end_to_end_ego_track.py `
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt `
  --source data/hard_cases/images `
  --out outputs/images/end_to_end_ego_track/hard_cases `
  --device 0 `
  --reset-each-image `
  --geometry-refine `
  --component-aware
```

Evaluate against manual ego-track labels:

```powershell
python scripts/evaluate_ego_track_pipeline.py `
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt `
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json `
  --out outputs/logs/eval_ego_track_pipeline.csv `
  --device 0
```

See `docs/step7b_ego_track_training.md` for the full training workflow.

## Step 9: Low-Light Robustness Extension

Preview synthetic low-light transforms:

```powershell
python scripts/preview_lowlight_transforms.py `
  --source data/hard_cases/images `
  --out outputs/images/step9_lowlight/preview_transforms `
  --max-images 30 `
  --mode mixed
```

Evaluate the current ego-track model under low light:

```powershell
python scripts/evaluate_lowlight_ego_track_pipeline.py `
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt `
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json `
  --out outputs/logs/eval_lowlight_ego_track_v1.csv `
  --device 0 `
  --severities 0 1 2 3 4 `
  --conf 0.25
```

Create a low-light augmented ego-track YOLO dataset:

```powershell
python scripts/prepare_yolo_ego_track_lowlight_dataset.py `
  --base data/processed/yolo_ego_track_v1 `
  --output data/processed/yolo_ego_track_lowlight_v1 `
  --severities 1 2 3 `
  --include-original `
  --overwrite
```

Train and compare the low-light model:

```powershell
python scripts/train_yolo_ego_track_lowlight.py `
  --data data/processed/yolo_ego_track_lowlight_v1/data.yaml `
  --model yolov8n-seg.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch 8 `
  --device 0 `
  --name ego_track_yolo_lowlight_v1

python scripts/run_lowlight_comparison.py `
  --model-a runs/seg/ego_track_yolo_v1/weights/best.pt `
  --model-b runs/seg/ego_track_yolo_lowlight_v1/weights/best.pt `
  --source data/hard_cases/images `
  --out outputs/images/step9_lowlight/model_comparison `
  --device 0 `
  --severities 0 2 3 `
  --conf 0.25 `
  --max-images 50
```

See `docs/step9_lowlight_robustness.md` for details and limitations.

## Adaptive LATRack Runtime

Run the illumination-aware runtime that switches between the baseline ego-track
model and the low-light ego-track model:

```powershell
python scripts/run_latrack_runtime.py `
  --baseline-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source data/hard_cases/images `
  --out outputs/images/adaptive_latrack_runtime/hard_cases `
  --device 0 `
  --conf 0.25 `
  --reset-each-image `
  --instant-routing
```

Optional vegetation risk scoring can be enabled with
`--veg-weights runs/seg/veg_yolo_v1/weights/best.pt`. See
`docs/adaptive_latrack_runtime.md`.
