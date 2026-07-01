# Step 9: Low-Light Robustness Extension

Step 9 stress-tests LATRack under synthetic low-light conditions and prepares a
low-light augmented ego-track training dataset.

## Why Low-Light Robustness Matters

Railway drone navigation can fail when rail boundaries become low contrast,
headlights or glare create false edges, shadows fragment masks, and multiple
adjacent tracks remain visible but ambiguous. The ego-track model should keep
predicting the followed track corridor even when image quality degrades.

## Synthetic Low-Light Transforms

The transform stack uses practical approximations:

- exposure reduction
- gamma darkening
- contrast reduction
- signal-dependent noise
- color temperature shift
- slight blur
- glare or headlight-like blobs
- tunnel or shadow-like vignette

This stress test is useful before retraining because it shows which degradation
levels break the current model and geometry pipeline.

## Preview Transforms

```bash
python scripts/preview_lowlight_transforms.py \
  --source data/hard_cases/images \
  --out outputs/images/step9_lowlight/preview_transforms \
  --max-images 30 \
  --mode mixed
```

## Evaluate Current Ego-Track Model

```bash
python scripts/evaluate_lowlight_ego_track_pipeline.py \
  --weights runs/seg/ego_track_yolo_v1/weights/best.pt \
  --labels data/hard_cases/labels/ego_track_labels_labelstudio.json \
  --out outputs/logs/eval_lowlight_ego_track_v1.csv \
  --device 0 \
  --severities 0 1 2 3 4 \
  --conf 0.25
```

Outputs:

```text
outputs/logs/eval_lowlight_ego_track_v1.csv
outputs/logs/eval_lowlight_ego_track_v1_summary.csv
outputs/images/step9_lowlight/eval_ego_track/
```

## Create Low-Light Augmented Dataset

```bash
python scripts/prepare_yolo_ego_track_lowlight_dataset.py \
  --base data/processed/yolo_ego_track_v1 \
  --output data/processed/yolo_ego_track_lowlight_v1 \
  --severities 1 2 3 \
  --include-original \
  --overwrite
```

Only the train split is augmented by default. Validation and test images remain
original unless `--augment-val-test` is used.

## Train Low-Light Ego-Track Model

```bash
python scripts/train_yolo_ego_track_lowlight.py \
  --data data/processed/yolo_ego_track_lowlight_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 100 \
  --imgsz 640 \
  --batch 8 \
  --device 0 \
  --name ego_track_yolo_lowlight_v1
```

Expected weights:

```text
runs/seg/ego_track_yolo_lowlight_v1/weights/best.pt
```

## Compare Original vs Low-Light Model

```bash
python scripts/run_lowlight_comparison.py \
  --model-a runs/seg/ego_track_yolo_v1/weights/best.pt \
  --model-b runs/seg/ego_track_yolo_lowlight_v1/weights/best.pt \
  --source data/hard_cases/images \
  --out outputs/images/step9_lowlight/model_comparison \
  --device 0 \
  --severities 0 2 3 \
  --conf 0.25 \
  --max-images 50
```

## Limitations

- Synthetic low-light is not identical to real night scenes.
- Camera exposure and sensor noise are approximate.
- Real night, tunnel, and drone video data is still needed.
- Too much augmentation can hurt daytime performance.
- Geometry refinement remains important; the model does not replace tracking.
