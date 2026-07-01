# Step 3 Adaptive LATRack Runtime

이 문서는 Step 3 adaptive runtime 사용법을 설명한다. 이 단계는 학습, unified model, vegetation 기능을 구현하지 않는다. 목적은 기존 normal ego-track 모델과 low-light ego-track 모델을 조도 라우터와 런타임 품질 점수로 선택하여 이미지 폴더 또는 비디오를 처리하는 것이다.

## 기본 모델 경로

Normal ego-track 모델 기본값:

```text
runs/seg/ego_track_yolo_v1/weights/last.pt
```

Low-light ego-track 모델 기본값:

```text
runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt
```

주의: normal 모델 기본값으로 `ego_track_yolo_v1/weights/best.pt`를 사용하지 않는다. 이전 실험에서 불안정했으므로 `last.pt`를 기본으로 사용한다.

## 처리 흐름

각 프레임에서 다음 순서로 처리한다.

1. `IlluminationRouter`로 조도 통계를 계산한다.
2. `adaptive`, `normal_only`, `lowlight_only` 모드에 따라 사용할 모델을 결정한다.
3. YOLO segmentation을 실행하고 confidence가 가장 높은 mask를 선택한다.
4. `runtime_quality.compute_prediction_quality()`로 mask와 centerline 품질을 계산한다.
5. 품질이 약하면 fallback 후보를 평가한다.
6. 가장 높은 `total_quality_score` 후보를 선택한다.
7. 선택 mask에서 centerline을 추출한다.
8. 이전 centerline이 있으면 EMA smoothing을 적용한다.
9. 시각화 이미지 또는 비디오와 CSV 로그를 저장한다.

## Fallback 후보

fallback이 켜져 있으면 다음 후보를 비교한다.

- primary model + raw image
- primary model + CLAHE image
- primary model + gamma-brightened image (`gamma=0.65`)
- 그래도 불안정하면 other model + raw image emergency fallback

`gamma < 1`은 0~1 정규화 공간에서 이미지를 밝게 만든다.

## 하드케이스 이미지 폴더 실행

```bash
python scripts/run_latrack_runtime.py \
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/hard_cases/images \
  --out outputs/images/latrack_runtime/hard_cases \
  --log-csv outputs/logs/latrack_runtime_hard_cases.csv \
  --device 0 \
  --conf 0.25 \
  --mode adaptive \
  --instant-routing \
  --reset-each-image
```

`--baseline-weights`는 `--normal-weights`의 하위 호환 alias로 사용할 수 있다.

## 주간 비디오 실행

```bash
python scripts/run_latrack_runtime.py \
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/videos/daytime_sample.mp4 \
  --out outputs/videos/latrack_runtime_daytime.mp4 \
  --log-csv outputs/logs/latrack_runtime_daytime.csv \
  --device 0 \
  --conf 0.25 \
  --mode adaptive \
  --use-hysteresis true
```

비디오는 기본적으로 hysteresis를 사용하여 조도 모드가 프레임마다 흔들리지 않도록 한다.

드론 원본 영상 확장자인 `.LRF`/`.lrf`도 지원한다. 런타임은 확장자만 보지 않고 `cv2.VideoCapture`로 실제 첫 프레임을 읽을 수 있는지 확인한 뒤 비디오 입력으로 처리한다.

## normal_only와 adaptive 비교

Normal 모델만 사용하는 baseline:

```bash
python scripts/run_latrack_runtime.py \
  --source data/hard_cases/images \
  --out outputs/images/latrack_runtime/normal_only \
  --log-csv outputs/logs/latrack_runtime_normal_only.csv \
  --mode normal_only \
  --reset-each-image
```

Adaptive routing:

```bash
python scripts/run_latrack_runtime.py \
  --source data/hard_cases/images \
  --out outputs/images/latrack_runtime/adaptive \
  --log-csv outputs/logs/latrack_runtime_adaptive.csv \
  --mode adaptive \
  --instant-routing \
  --reset-each-image
```

두 CSV와 summary JSON을 비교하면 fallback 사용률, lost 비율, 평균 FPS, 평균 품질 점수, 저조도 점수 변화를 확인할 수 있다.

## 출력

이미지 폴더 입력:

```text
--out 디렉터리에 프레임별 jpg 저장
```

비디오 입력:

```text
--out mp4 저장
```

CSV:

```text
--log-csv
```

Summary JSON:

```text
<log_csv_stem>_summary.json
```

summary에는 다음 항목이 포함된다.

- `num_frames`
- `router_mode_counts`
- `selected_model_counts`
- `selected_variant_counts`
- `fallback_rate`
- `lost_rate`
- `hold_previous_rate`
- `mean_fps`
- `mean_quality_score`
- `mean_lowlight_score`
- `mode_switch_count`
