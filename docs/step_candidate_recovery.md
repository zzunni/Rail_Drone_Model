# Candidate Recovery 및 진단 패치

이 단계는 LATRack 런타임에서 `TRACK LOST` 또는 `HOLD PREVIOUS`가 과도하게 발생하는 문제를 줄이기 위한 후보 복구 및 진단 패치이다. 모델 학습, 모델 통합, temporal filter 수학은 변경하지 않는다.

## 왜 LOST 프레임이 많아졌는가

fail-closed 시각화 정책 이후에는 확실하지 않은 경로를 그리지 않는다. 이 정책은 안전하지만, 후보 선택기가 너무 엄격하면 모델이 마스크를 예측했음에도 모든 component가 거부되어 LOST 프레임이 많아진다.

대표적인 거부 이유는 다음과 같다.

- `zigzag_component`
- `low_vertical_extent`
- `no_bottom_support`
- `centerline_missing`
- `centerline_jump`
- `outside_bottom_search_window`

즉, 모델이 아무것도 못 본 것이 아니라, raw component에서 centerline을 안정적으로 만들지 못해 선택 단계에서 사라지는 경우가 많다.

## Raw detection과 selected candidate 분리

CSV에는 raw detection 상태와 최종 selected candidate 상태를 분리해서 기록한다.

- `raw_detection_available`: 모델이 detection/mask를 냈는지
- `raw_num_masks`: YOLO가 반환한 mask 개수
- `raw_num_components`: raw best mask에서 분리된 component 개수
- `selected_candidate_available`: geometry gate를 통과한 candidate가 있는지
- `selected_mask_available`: 최종 선택된 mask가 있는지
- `selected_centerline_available`: 최종 선택된 centerline이 있는지

기존 `has_mask`는 하위 호환성을 위해 유지하며, 이제 selected valid mask 기준의 값으로 해석한다.

## Polyfit centerline 복구

row-wise median centerline은 마스크가 끊기거나 노이즈가 있으면 좌우로 튀기 쉽다. 이 패치는 component mask에서 raw row-anchor point를 추출한 뒤 outlier를 제거하고, 기본 2차 polynomial curve를 fitting한다.

그 후 fitted centerline 기준으로 zigzag를 평가한다. raw row point가 조금 흔들리더라도 fitting 결과가 부드럽고 residual이 낮으면 hard reject하지 않고 penalty로 처리한다.

## Hard reject와 penalty 분리

항상 hard reject해야 하는 경우는 유지한다.

- 너무 작은 mask
- 너무 큰 mask
- centerline이 없는 mask
- fitting residual이 너무 큰 mask

하지만 tracking 중에는 다음 항목을 바로 hard reject하지 않고 점수 penalty로 처리한다.

- 약한 bottom support
- 짧은 vertical extent
- raw row centerline zigzag
- 일부 temporal jump

이렇게 하면 이전 경로가 있는 상태에서 잠깐 마스크가 약해져도 후보가 완전히 사라지지 않는다.

## Lost 상태의 search window

정상 tracking 상태에서는 이전 centerline 주변의 dynamic search window를 유지한다. 하지만 `suspect` 또는 `hold_previous` 상태에서는 search window를 1.5배 넓히고, `lost` 또는 `no_track` 상태에서는 strict window를 비활성화해 relocalization을 허용한다.

lost 상태에서 geometry-valid 후보가 2프레임 연속 확인되면 temporal filter를 재초기화할 수 있다. 단, fail-closed 시각화 정책은 유지되므로 최종 조건을 만족하지 않으면 노란 active path는 표시되지 않는다.

## Fallback 정책

기본 fallback 정책은 `conservative`이다.

- normal 프레임에서 raw 후보가 valid 또는 near-valid이면 CLAHE/gamma를 실행하지 않는다.
- raw detection이 전혀 없으면 fallback은 기본 1회만 시도한다.
- low-light 프레임에서는 CLAHE를 우선 시도한다.
- normal 모드에서는 CLAHE와 gamma를 둘 다 연속 실행하지 않는다.
- fallback 결과도 geometry gate를 통과해야 선택된다.

관련 옵션:

```powershell
--fallback-policy none|conservative|full
--max-fallback-attempts 1
```
