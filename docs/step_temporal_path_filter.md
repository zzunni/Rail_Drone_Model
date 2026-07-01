# Physics-Constrained Temporal Path Filter

이 단계는 LATRack 런타임에서 물리적으로 불가능한 중심선 점프, 잘못된 선로 전환, 지그재그 중심선을 억제하기 위한 temporal path filtering을 추가한다.

## 문제: 물리적으로 불가능한 중심선 변화

드론이 철도 선로를 따라 이동할 때, 연속 프레임의 ego-track 중심선은 갑자기 다른 선로로 튀거나 화면 하단에서 큰 폭으로 이동하면 안 된다. 하지만 저조도, 그림자, 복수 선로, 플랫폼, 분할 마스크 파편화가 있으면 다음 문제가 발생할 수 있다.

- 프레임 하나에서 다른 선로가 선택됨
- 중심선 하단 위치가 갑자기 크게 이동함
- 중심선이 좌우로 심하게 꺾이는 지그재그 형태가 됨
- 마스크가 약해져도 잘못된 중심선을 그대로 업데이트함

Temporal path filter는 이전 filtered centerline과 velocity prediction을 이용해 현재 raw centerline이 물리적으로 그럴듯한지 검사한다.

## Innovation Gating

이전 filtered centerline과 velocity로 다음 중심선을 예측한다.

```text
predicted = previous_filtered + velocity
```

현재 raw centerline과 predicted centerline의 평균 x 차이를 이미지 폭으로 정규화한 값이 `innovation_norm`이다.

```text
innovation_norm = mean(abs(raw_x - predicted_x)) / image_width
```

기본 임계값:

```text
max_mean_innovation_norm = 0.10
```

이 값을 넘으면 중심선이 너무 멀리 튄 것으로 보고 reject한다.

## Bottom Jump Gating

철도 추종에서 화면 하단 중심점은 드론이 실제로 따라가는 선로의 가장 중요한 anchor다.

```text
bottom_jump_norm = abs(raw_bottom_x - predicted_bottom_x) / image_width
```

기본 임계값:

```text
max_bottom_jump_norm = 0.14
```

이 값을 넘으면 잘못된 인접 선로로 switch된 후보일 가능성이 높다.

## Zigzag / Curvature Rejection

중심선을 고정된 y anchor로 resampling한 뒤, x 좌표의 2차 차분을 계산한다.

```text
second_dx = x[k-1] - 2*x[k] + x[k+1]
```

- `zigzag_score`: 정규화된 2차 차분의 최대값
- `curvature_score`: 정규화된 2차 차분의 평균값

기본 임계값:

```text
max_zigzag_score = 0.030
max_curvature_score = 0.050
```

이 값들이 크면 중심선이 물리적인 선로 형태보다 시각적 잡음이나 마스크 파편에 의해 흔들렸다고 판단한다.

## Quality-Adaptive Update

후보를 accept하면 prediction과 raw centerline을 고정 비율로 섞지 않고, 품질과 innovation에 따라 update gain을 조절한다.

```text
update_gain = clip(
  quality_score * exp(-innovation_norm / innovation_tau),
  min_update_gain,
  max_update_gain
)

filtered = (1 - update_gain) * predicted + update_gain * raw
```

품질이 높고 innovation이 작으면 raw centerline을 더 반영한다. 품질이 낮거나 prediction과 많이 다르면 천천히 업데이트한다.

## Reject 상태

Reject가 발생하면 velocity를 감쇠시키고 prediction을 유지한다.

- `suspect`: 초기 reject 상태
- `hold_previous`: reject가 여러 프레임 지속되어 이전 경로를 유지
- `lost`: 너무 오래 reject되어 추적 상실

기본값:

```text
suspect_to_hold_frames = 3
hold_to_lost_frames = 10
velocity_decay = 0.80
```

## Runtime 옵션

```bash
--temporal-filter none
--temporal-filter ema
--temporal-filter physics
```

- `none`: raw centerline을 그대로 사용
- `ema`: 기존 EMA smoothing 사용
- `physics`: 물리 제약 temporal path filter 사용

## LRF 비교 예시

EMA 기준 실행:

```bash
python scripts/run_latrack_runtime.py \
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/videos/lrf_raw/test.LRF \
  --out outputs/videos/lrf_runtime_ema.mp4 \
  --log-csv outputs/logs/lrf_runtime_ema.csv \
  --device 0 \
  --conf 0.25 \
  --mode adaptive \
  --use-hysteresis true \
  --fallback true \
  --temporal-filter ema \
  --max-frames 300
```

Physics filter 실행:

```bash
python scripts/run_latrack_runtime.py \
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt \
  --source data/videos/lrf_raw/test.LRF \
  --out outputs/videos/lrf_runtime_physics.mp4 \
  --log-csv outputs/logs/lrf_runtime_physics.csv \
  --device 0 \
  --conf 0.25 \
  --mode adaptive \
  --use-hysteresis true \
  --fallback true \
  --temporal-filter physics \
  --max-frames 300
```

CSV에서 다음 항목을 비교한다.

- `path_accepted`
- `innovation_norm`
- `bottom_jump_norm`
- `temporal_zigzag_score`
- `temporal_curvature_score`
- `temporal_energy`
- `reject_reasons`

Summary JSON에서는 accepted/rejected 비율, suspect/hold/lost 비율, 평균 innovation, 평균 bottom jump, 평균 temporal energy를 확인한다.
