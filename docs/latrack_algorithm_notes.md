# LATRack 알고리즘 노트

## 1. 목적

이 문서는 LATRack의 현재 알고리즘 구조를 연구 노트 형식으로 정리한다. 핵심 목표는 rail segmentation 자체가 아니라, 드론이 현재 따라가야 하는 ego-track identity를 보존하면서 active driving path를 안정적으로 표시하는 것이다.

현재 stable v1.0은 track identity memory, target lock, predictive hold를 기본 안정 버전에 포함하지 않는다. 해당 기능들은 실험적 확장으로 분리해서 해석한다.

## 2. Illumination Routing

입력 BGR 프레임을 YCrCb로 변환하고 Y 채널에서 밝기 통계를 계산한다.

```text
mean_y = mean(Y)
std_y = std(Y)
dark_ratio = count(Y < 50) / count(Y)
bright_ratio = count(Y > 200) / count(Y)
contrast_score = clip(std_y / 64.0, 0, 1)
```

저조도 점수는 다음과 같이 정의된다.

```text
lowlight_score =
    0.4 * (1 - mean_y / 255)
  + 0.4 * dark_ratio
  + 0.2 * (1 - contrast_score)
```

raw label은 `extreme_low_light`, `low_light`, `dim`, `normal`로 분류된다. 영상에서는 hysteresis를 사용해 짧은 밝기 변화 때문에 normal/lowlight model이 과도하게 전환되지 않도록 한다.

## 3. Runtime Mask Quality

YOLO segmentation 결과에서 가장 높은 confidence의 mask를 선택한 뒤, 다음 품질 지표를 계산한다.

```text
area_ratio = mask_area / image_area
num_components = connected_components(mask)
largest_component_ratio = largest_component_area / mask_area
vertical_extent_ratio = (max_y - min_y) / image_h
bottom_support_ratio = bottom_20_percent_mask_area / bottom_20_percent_area
center_bottom_distance_norm = abs(bottom_median_x - image_center_x) / image_w
```

주요 failure reason은 다음과 같다.

- `no_prediction`: mask 없음
- `tiny_mask`: 지나치게 작은 mask
- `huge_mask`: 지나치게 큰 mask
- `fragmented_mask`: component가 과도하게 많음
- `low_vertical_extent`: 수직 방향 길이가 부족함
- `no_bottom_support`: 화면 하단에서 ego-track 지지가 부족함

mask quality score는 confidence, 적정 면적, 수직 extent, bottom support, largest component ratio를 결합한 0~1 점수이다.

## 4. Row-Anchor Centerline Representation

mask에서 일정한 row band를 아래에서 위로 샘플링하고, 각 band의 foreground pixel median x를 anchor로 사용한다.

```text
C_t = {p_1, p_2, ..., p_K}
p_k = (x_k, y_k)
```

이 표현은 polygon의 전체 외곽선보다 temporal filtering과 geometry gating에 적합하다. 각 프레임의 path는 동일한 row anchor 개수를 갖도록 보간될 수 있다.

## 5. Centerline Quality

centerline 품질은 다음 기준으로 평가한다.

```text
dx_k = x_k - x_{k-1}
ddx_k = dx_k - dx_{k-1}
length_ratio = path_vertical_extent / image_h
mean_abs_dx_norm = mean(abs(dx_k)) / image_w
max_abs_dx_norm = max(abs(dx_k)) / image_w
zigzag_score = f(mean(abs(ddx_k)))
curvature_score = f(second_order_difference)
```

이전 centerline이 있으면 temporal jump도 계산한다.

```text
temporal_jump_score = mean(||C_t - C_{t-1}||) / image_w
```

centerline point 수가 부족하거나, zigzag가 크거나, temporal jump가 큰 경우 active path 후보에서 제외될 수 있다.

## 6. Temporal Prediction

기본 temporal model은 이전 centerline과 속도 추정으로 다음 위치를 예측한다.

```text
V_{t-1} = C_{t-1} - C_{t-2}
\hat{C}_t = C_{t-1} + V_{t-1}
```

candidate path `C_i^t`에 대해 prediction과의 차이를 innovation으로 본다.

```text
innovation_i = mean_k ||p_{i,k}^t - \hat{p}_k^t||
```

bottom anchor는 드론 주행 방향에서 가장 중요한 안정 지점이므로 별도로 본다.

```text
bottom_jump_i = |x_{i,bottom}^t - \hat{x}_{bottom}^t| / image_w
```

innovation과 bottom jump가 크면 wrong reacquisition 또는 side rail switch 가능성이 높다.

## 7. Candidate Selection

connected component 기반 후보 추출을 사용하면 하나의 mask 안에서 여러 rail-like component를 분리할 수 있다. 각 component에서 centerline candidate를 만들고 다음 기준으로 평가한다.

- mask confidence
- component area
- vertical extent
- bottom support
- predicted centerline과의 거리
- bottom anchor consistency
- curvature 및 zigzag 안정성
- rail geometry prior 통과 여부

최종 active path는 하나만 선택되어야 한다. 여러 후보가 존재하더라도 solid yellow line은 하나 이하만 표시한다.

## 8. Rail Geometry Prior

rail geometry prior는 path가 철도 corridor로 보기 어려운 경우를 reject하기 위한 경량 규칙이다.

주요 기준은 다음과 같다.

- 화면 하단에서 ego-track corridor가 충분히 지지되는가
- centerline이 급격히 좌우로 흔들리지 않는가
- curvature가 프레임 간 과도하게 바뀌지 않는가
- path가 이미지 중심 및 이전 path와 물리적으로 가능한 범위 안에 있는가
- vertical rail-like 구조물 또는 벽/플랫폼 edge로 보이는 후보가 아닌가

정량 threshold 값은 코드와 실험 설정에 의존하므로 문서화된 값 외에는 확인 필요.

## 9. EMA Smoothing

선택된 centerline은 frame-to-frame jitter를 줄이기 위해 EMA로 smoothing된다.

```text
C_smooth^t = alpha * C_smooth^{t-1} + (1 - alpha) * C_*^t
```

현재 기본 alpha는 0.65 계열로 사용된다. 단, fail-closed 상태에서는 smoothing된 이전 path를 active driving path처럼 그리지 않아야 한다.

## 10. Polynomial Fitting

후보 path는 필요 시 polynomial curve로 정규화될 수 있다. 목적은 noisy row-anchor를 부드러운 rail-following path로 표현하는 것이다.

주의할 점은 polynomial fitting이 잘못된 후보를 올바른 후보로 만들지는 못한다는 것이다. fitting은 candidate acceptance 이후의 시각적 안정화 또는 geometry 측정 보조로 사용하는 것이 안전하다.

## 11. Dynamic Corridor 실험 계열

v1.1 safety candidate에서는 dynamic corridor, trusted anchor, cumulative drift guard, drift lockout, runtime safety gate가 실험되었다.

개념적 흐름은 다음과 같다.

```text
trusted_anchor <- stable accepted path
dynamic_corridor <- local rail geometry around trusted_anchor
candidate <- current prediction or detection

if candidate outside dynamic_corridor:
    reject or mark uncertain
if cumulative drift grows:
    freeze anchor or enter lockout
if recent instability is high:
    block active path until safe reacquisition
```

## 12. Identity Overlap

identity preservation을 평가하기 위해 이전 trusted path 또는 corridor와 현재 후보의 overlap을 본다.

```text
identity_overlap = overlap(candidate_corridor, trusted_corridor)
bottom_identity_overlap = overlap(bottom_region(candidate), bottom_region(trusted))
```

bottom identity overlap이 낮으면 side rail switch 가능성이 있다.

## 13. Trusted Anchor

trusted anchor는 충분히 안정적으로 accepted된 path만 기준점으로 업데이트한다. 불안정한 프레임에서는 anchor를 즉시 갱신하지 않는다.

이 방식은 gradual drift를 줄이는 데 도움이 되지만, 장시간 장면 변화가 발생하면 anchor가 낡을 수 있다. 따라서 safe reacquisition gate와 함께 사용해야 한다.

## 14. Cumulative Drift Guard

단일 프레임 jump가 작더라도 여러 프레임에 걸쳐 조금씩 옆 선로로 이동하는 drift가 발생할 수 있다. cumulative drift guard는 이러한 누적 lateral shift를 감지하기 위한 장치이다.

```text
cumulative_drift_t = cumulative_drift_{t-1} + lateral_delta_t
```

drift가 threshold를 넘으면 anchor update를 제한하거나 lockout 상태로 전환한다. 정확한 threshold는 실험 설정별로 확인 필요.

## 15. Runtime Safety Gate

runtime safety gate는 detection, quality, temporal filter, dynamic corridor 상태를 종합하여 active path 표시 여부를 결정한다.

active path를 그리려면 다음 조건이 모두 참이어야 한다.

- path filter status가 `tracking` 또는 `initialized`
- path가 accepted 상태
- prediction이 reliable
- 유효 candidate가 1개 이상
- 선택 candidate가 geometry gate를 통과

이 조건을 만족하지 않으면 active path는 숨긴다.

## 16. Fail-Closed Visualization

노란 solid line은 최종 active driving path만 의미한다. `suspect`, `hold_previous`, `lost`, `no_track`, `searching`, `relocalizing` 상태에서는 path를 그리지 않는다.

이 정책은 recall을 일부 낮출 수 있지만, 잘못된 path를 사용자에게 확신 있는 경로처럼 보여주는 위험을 줄인다. LATRack의 안전 해석에서 가장 중요한 시각화 원칙이다.
