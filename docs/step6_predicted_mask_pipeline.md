# Step 6 Predicted Rail Mask End-to-End Pipeline

Step 6 adds the first predicted-mask path for LATRack:

```text
image or video -> YOLO rail segmentation -> predicted rail mask
-> centerline candidates -> temporal tracker -> selected navigation centerline
```

This does not replace the ground-truth mask pipeline. GT masks remain useful for
validating centerline geometry and tracker behavior. Predicted masks are needed
for deployment-like demonstrations where the system cannot depend on annotation
masks.

## Dataset Conversion

The YOLO dataset uses one unified class:

```text
0: rail
```

Track and Human COCO annotations are filtered to rail-like category names
containing `rail`, `track`, or `line`, while `person` and `human` categories are
excluded. Railway-Seg V2 semantic masks are converted from binary masks to
polygons. ERDC rail-line COCO can be included as optional auxiliary line data.

Output structure:

```text
data/processed/yolo_railseg_v1/
images/{train,val,test}/
labels/{train,val,test}/
data.yaml
```

## Prepare Dataset

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_v1 --include-track-human --include-railway-seg
```

Low-light augmented train set:

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_lowlight_v1 --include-track-human --include-railway-seg --include-lowlight --lowlight-severities 1 2 3
```

Optional ERDC auxiliary labels:

```bash
python scripts/prepare_yolo_railseg_dataset.py --output data/processed/yolo_railseg_v1 --include-track-human --include-railway-seg --include-erdc
```

## Train YOLO Segmentation

Training is manual and should be run only when you are ready:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 50 --imgsz 640 --batch 8 --device 0 --name railseg_yolo_v1
```

Smoke-test training:

```bash
python scripts/train_yolo_railseg.py --data data/processed/yolo_railseg_v1/data.yaml --model yolov8n-seg.pt --epochs 3 --imgsz 640 --batch 4 --device 0 --name railseg_yolo_smoke_test
```

## Multi-GPU Training on 2x RTX A6000

First, check the GPU environment:

```bash
python scripts/check_gpu_env.py
```

Run a short multi-GPU smoke test:

```bash
python scripts/train_yolo_railseg.py \
  --data data/processed/yolo_railseg_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 3 \
  --imgsz 640 \
  --batch 16 \
  --device 0,1 \
  --name railseg_yolo_multigpu_smoke
```

Preview predicted masks from the smoke-test weights:

```bash
python scripts/predict_railseg_images.py \
  --weights runs/seg/railseg_yolo_multigpu_smoke/weights/best.pt \
  --source data/raw/track_and_human_coco/valid \
  --out outputs/images/predicted_masks/multigpu_smoke \
  --device 0
```

Run end-to-end predicted-mask LATRack:

```bash
python scripts/run_end_to_end_predicted_masks.py \
  --weights runs/seg/railseg_yolo_multigpu_smoke/weights/best.pt \
  --source data/raw/track_and_human_coco/valid \
  --mode track_human \
  --out outputs/images/end_to_end_predicted/multigpu_smoke \
  --device 0 \
  --reset-each-image
```

Full 2-GPU training:

```bash
python scripts/train_yolo_railseg.py \
  --data data/processed/yolo_railseg_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 32 \
  --device 0,1 \
  --name railseg_yolo_v1_multigpu
```

More conservative full training:

```bash
python scripts/train_yolo_railseg.py \
  --data data/processed/yolo_railseg_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 16 \
  --device 0,1 \
  --name railseg_yolo_v1_multigpu_b16
```

Optional low-light augmented dataset:

```bash
python scripts/prepare_yolo_railseg_dataset.py \
  --output data/processed/yolo_railseg_lowlight_v1 \
  --include-track-human \
  --include-railway-seg \
  --include-lowlight \
  --lowlight-severities 1 2 3
```

Low-light augmented multi-GPU training:

```bash
python scripts/train_yolo_railseg.py \
  --data data/processed/yolo_railseg_lowlight_v1/data.yaml \
  --model yolov8n-seg.pt \
  --epochs 50 \
  --imgsz 640 \
  --batch 32 \
  --device 0,1 \
  --name railseg_yolo_lowlight_v1_multigpu
```

## Preview Predicted Masks

```bash
python scripts/predict_railseg_images.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --source data/raw/track_and_human_coco/valid --out outputs/images/predicted_masks/track_and_human_valid --device 0
```

## End-to-End Predicted-Mask LATRack

Image folder:

```bash
python scripts/run_end_to_end_predicted_masks.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --source data/raw/track_and_human_coco/valid --mode track_human --out outputs/images/end_to_end_predicted/track_human_valid --device 0
```

Video:

```bash
python scripts/run_end_to_end_predicted_masks.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --source data/videos/sample.mp4 --mode track_human --out outputs/videos/end_to_end_predicted_sample.mp4 --device 0 --true-sequence
```

## Evaluate Predicted vs GT Pipeline

```bash
python scripts/evaluate_predicted_mask_pipeline.py --weights runs/seg/railseg_yolo_v1/weights/best.pt --dataset track_and_human_coco --split valid --max-frames 100 --mode track_human --device 0
```

Outputs:

```text
outputs/images/predicted_masks/
outputs/images/end_to_end_predicted/
outputs/videos/
outputs/logs/
```

## Limitations

- Model quality depends strongly on dataset label quality.
- ERDC thin rail-line annotations are useful for geometry but may be imperfect
  for wide rail/corridor segmentation training.
- Low-light predicted-mask robustness still requires low-light training and
  real night or tunnel data.
- This is a lightweight research prototype, not a final production perception
  stack.

## Troubleshooting

- If `torch.cuda.is_available()` is `False`, check the NVIDIA driver, run
  `nvidia-smi`, and confirm that the installed PyTorch build supports CUDA.
- If multi-GPU DDP fails on Windows, try a normal terminal instead of the
  embedded terminal, keep the script `if __name__ == "__main__"` guard, and try
  single GPU first with `--device 0`.
- If CUDA OOM occurs, reduce `--batch`, reduce `--imgsz`, use
  `yolov8n-seg.pt`, or lower `--workers`.
- If training is slow, try `--cache ram` when system RAM is sufficient, increase
  `--workers`, and check disk speed.
- If validation fails, inspect generated YOLO label files, rerun dataset
  preparation, and check `data.yaml`.
