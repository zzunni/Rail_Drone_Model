# Step 7B: Ego-Track YOLO Training

Step 7B trains an ego-track segmentation model from manually reviewed hard-case
labels. This model predicts the currently followed track corridor directly,
rather than predicting every visible rail or rail-like structure.

## Why Ego-Track Segmentation

Rail segmentation answers: which pixels look like rails or tracks?

Ego-track segmentation answers: which corridor belongs to the track identity
the drone should continue following?

This distinction matters in branch tracks, parallel rail lines, station scenes,
switches, and low-light frames where generic rail masks can produce several
plausible centerlines.

## Required Dataset

Prepare the YOLO ego-track dataset first:

```bash
python scripts/prepare_yolo_ego_track_dataset.py \
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json \
  --output data/processed/yolo_ego_track_v1 \
  --default-width-px 80
```

The training data file should exist at:

```text
data/processed/yolo_ego_track_v1/data.yaml
```

## Train

```bash
python scripts/train_yolo_ego_track.py \
  --data data/processed/yolo_ego_track_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --name ego_track_yolo_v1
```

Expected weights:

```text
runs/seg/ego_track_yolo_v1/weights/best.pt
runs/seg/ego_track_yolo_v1/weights/last.pt
```

## Smoke Test Training

```bash
python scripts/train_yolo_ego_track.py \
  --data data/processed/yolo_ego_track_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 3 \
  --imgsz 640 \
  --batch 8 \
  --device 0 \
  --name ego_track_yolo_smoke
```

## Predict

```bash
python scripts/predict_ego_track_images.py \
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt \
  --source data/hard_cases/images \
  --out outputs/images/ego_track_predictions \
  --device 0
```

Outputs:

```text
outputs/images/ego_track_predictions/overlays/
outputs/images/ego_track_predictions/masks/
```

## Run End-To-End

```bash
python scripts/run_end_to_end_ego_track.py \
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt \
  --source data/hard_cases/images \
  --out outputs/images/end_to_end_ego_track/hard_cases \
  --device 0 \
  --reset-each-image \
  --geometry-refine \
  --component-aware
```

For a video:

```bash
python scripts/run_end_to_end_ego_track.py \
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt \
  --source data/videos/sample.mp4 \
  --out outputs/videos/end_to_end_ego_track_sample.mp4 \
  --device 0 \
  --true-sequence \
  --geometry-refine \
  --component-aware
```

## Evaluate

```bash
python scripts/evaluate_ego_track_pipeline.py \
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt \
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json \
  --out outputs/logs/eval_ego_track_pipeline.csv \
  --device 0
```

Frame-level and summary CSVs are written under `outputs/logs/`.

## Limitations

- A very small number of ego labels can overfit quickly.
- Label quality directly controls what the model learns as the ego corridor.
- Ego-track definition depends on camera viewpoint and navigation intent.
- The ego-track model does not replace geometry refinement or tracking.
- More `another_line`, station, switch, and `low_light` labels should be added
  before treating metrics as stable.
