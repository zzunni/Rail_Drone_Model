# LATRack: Low-light Adaptive Track Tracking for Railway Drone Inspection

이 문서는 GitHub README에 옮겨 적을 수 있는 프로젝트 소개 초안이다. 현재 요청은 문서 작성만이므로 `README.md`는 수정하지 않았다.

## Overview

LATRack is a research prototype for railway drone perception under low-light, tunnel-like, and multi-track environments. The main goal is not generic rail detection, but ego-track identity-preserving centerline tracking: selecting and maintaining the rail corridor that the drone is currently following.

The system combines ego-track segmentation, illumination-aware model routing, runtime quality scoring, temporal filtering, rail geometry constraints, and fail-closed visualization.

## Key Ideas

- Ego-track corridor segmentation instead of generic rail-line detection
- Low-light aware routing between normal and low-light ego-track models
- Runtime mask and centerline quality scoring
- Row-anchor based centerline extraction
- Temporal prediction and smoothing
- Connected-component candidate selection
- Rail geometry prior and dynamic corridor safety experiments
- Fail-closed visualization: no active path is drawn when the system is uncertain

## Stable Runtime

The current stable baseline is v1.0. It uses:

- normal ego-track model: `runs/seg/ego_track_yolo_v1/weights/last.pt`
- low-light ego-track model: `runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt`

Do not use `runs/seg/ego_track_yolo_v1/weights/best.pt` as the default normal ego-track model unless a new validation result explicitly supports it.

Stable v1.0 does not include track identity memory, target lock, or predictive hold as default runtime features.

## Experimental Safety Candidate

The latest experimental v1.1 safety candidate investigates:

- dynamic corridor gate
- trusted anchor
- cumulative drift guard
- drift lockout
- runtime safety gate
- planned safety-aware reacquisition gate

These modules reduce unsafe active path display, but may lower accepted path rate. They should be evaluated as safety candidates, not simple accuracy improvements.

## Repository Structure

```text
configs/
data/
docs/
notebooks/
outputs/
runs/
scripts/
src/latrack/
tests/
```

Important paths:

```text
data/processed/yolo_railseg_v1
data/processed/yolo_ego_track_v1
data/processed/yolo_ego_track_lowlight_v1
data/hard_cases/images
outputs/logs
outputs/videos
runs/seg
```

## Data Summary

Verified local dataset counts:

| dataset | count |
|---|---:|
| rail segmentation dataset | 890 images |
| curated ego-track hard cases | 41 images |
| low-light ego-track training set | 137 images |
| hard-case image pool | 42 images |

Dataset redistribution rights are 확인 필요. If this repository is published, raw datasets and model weights may need to be excluded or released separately.

## Run Stable Runtime

Example for a video or LRF file:

```powershell
python scripts/run_latrack_runtime.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source data/videos/lrf_raw/test.LRF `
  --out outputs/videos/latrack_stable_test.mp4 `
  --log-csv outputs/logs/latrack_stable_test.csv `
  --mode adaptive `
  --use-hysteresis true `
  --fallback true
```

## Run Safety Candidate

Example pattern:

```powershell
python scripts/run_latrack_runtime_dynamic_corridor.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source data/videos/lrf_raw/test.LRF `
  --out outputs/videos/latrack_safety_test.mp4 `
  --log-csv outputs/logs/latrack_safety_test.csv `
  --mode adaptive `
  --fallback true
```

Exact dynamic corridor option names should be verified against the current script before adding this command to the public README.

## Outputs

Runtime outputs include:

- video or image previews with active path visualization
- CSV logs with router, quality, candidate, and status fields
- summary JSON files with aggregate metrics

The yellow solid line is reserved for the final accepted active driving path. Debug overlays are hidden by default.

## Limitations

- Multi-track identity switches can still occur in difficult scenes.
- Tunnel and low-light scenes require more hard negative data.
- Side-view and one-sided mask cases need stronger rail-pair geometry.
- Current evaluation is mostly runtime-log based; frame-level GT evaluation is still needed.
- Dynamic safety modules improve safety behavior but need broader validation.

## Roadmap

1. Build HardCase-v2 with failure tags and ego corridor labels.
2. Fine-tune normal and low-light ego-track models.
3. Add rail-pair-aware centerline extraction.
4. Implement safety-aware reacquisition gate.
5. Improve tunnel/low-light routing.
6. Add occlusion-aware cleanup for poles and structures.
7. Define quantitative GT-based evaluation protocol.
