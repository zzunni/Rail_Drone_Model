# Adaptive LATRack Runtime

The adaptive runtime routes each frame by illumination state before running the
ego-track centerline pipeline.

## Routing Logic

The router measures:

- mean luminance
- dark-pixel ratio
- contrast score

By default it switches into low-light mode after several low-light votes and
returns to normal mode after several normal votes. This hysteresis is intended
for video. For image-folder inspection, use `--instant-routing`.

## Runtime Command

```bash
python scripts/run_latrack_runtime.py \
  --baseline-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/videos/test.mp4 \
  --out outputs/videos/latrack_run.mp4 \
  --device 0 \
  --conf 0.25
```

For an image folder:

```bash
python scripts/run_latrack_runtime.py \
  --baseline-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/hard_cases/images \
  --out outputs/images/adaptive_latrack_runtime/hard_cases \
  --device 0 \
  --conf 0.25 \
  --reset-each-image \
  --instant-routing
```

## Low-Light Fallback

When the low-light model produces no usable mask, the runtime retries with:

1. CLAHE-enhanced input
2. CLAHE plus gamma brightening

The selected mask is scored by area, vertical coverage, and bottom reach.

## Vegetation Guard

If a vegetation segmentation model is available, pass:

```bash
--veg-weights runs/seg/veg_yolo_v1/weights/best.pt
```

The runtime computes vegetation overlap inside the selected ego corridor and
logs `veg_risk` plus `veg_level`.
