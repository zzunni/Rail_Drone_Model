# Step 2 런타임 품질 점수

이 문서는 LATRack Step 2의 런타임 품질 점수 모듈을 설명한다. 이 단계는 모델 전환, adaptive runtime, vegetation 코드, 학습을 구현하지 않는다. 목적은 이미 예측된 마스크와 그 마스크에서 추출한 중심선이 런타임에서 신뢰할 수 있는지 점수화하는 것이다.

## 왜 품질 점수가 필요한가

저조도, 터널, 복수 선로, 플랫폼, 그림자 환경에서는 segmentation 결과가 다음과 같이 불안정해질 수 있다.

- 마스크가 아예 없음
- 마스크가 너무 작음
- 마스크가 지나치게 큼
- 여러 조각으로 파편화됨
- 하단부 지지가 없음
- 중심선이 짧거나 지그재그 형태가 됨
- 이전 프레임 중심선과 크게 점프함

이런 경우 단순히 YOLO confidence만 보는 것으로는 부족하다. 따라서 마스크의 기하 구조와 중심선 안정성을 함께 평가한다.

## MaskQuality

`MaskQuality`는 예측 마스크 자체의 품질을 평가한다.

주요 항목:

- `has_mask`: 마스크 존재 여부
- `area_ratio`: 전체 이미지 대비 마스크 면적 비율
- `num_components`: 연결 성분 개수
- `largest_component_ratio`: 전체 마스크 면적 중 가장 큰 성분의 비율
- `vertical_extent_ratio`: 마스크가 세로 방향으로 얼마나 길게 이어지는지
- `bottom_support_ratio`: 이미지 하단 20% 영역에서 마스크가 얼마나 지지되는지
- `center_bottom_distance_norm`: 하단 마스크 중심이 이미지 중앙에서 얼마나 벗어났는지
- `confidence`: 모델 confidence
- `score`: 0~1 품질 점수
- `failure_reasons`: 실패 원인 목록

마스크 실패 규칙:

- `no_prediction`: 마스크 없음
- `tiny_mask`: `area_ratio < 0.002`
- `huge_mask`: `area_ratio > 0.35`
- `fragmented_mask`: `num_components > 6`
- `low_vertical_extent`: `vertical_extent_ratio < 0.25`
- `no_bottom_support`: `bottom_support_ratio < 0.005`

## CenterlineQuality

`CenterlineQuality`는 마스크에서 추출한 중심선의 품질을 평가한다.

주요 항목:

- `has_centerline`: 중심선 존재 여부
- `num_points`: 중심선 점 개수
- `length_ratio`: 이미지 높이 대비 중심선 길이
- `mean_abs_dx_norm`: 인접 중심선 점 사이 평균 x 변화량
- `max_abs_dx_norm`: 인접 중심선 점 사이 최대 x 변화량
- `zigzag_score`: 직선 대비 polyline 길이 증가량
- `curvature_score`: 2차 차분 기반 곡률 점수
- `temporal_jump_score`: 이전 중심선 대비 평균 위치 점프
- `score`: 0~1 품질 점수
- `failure_reasons`: 실패 원인 목록

중심선 실패 규칙:

- `centerline_missing`: 중심선 점이 8개 미만
- `centerline_zigzag`: 지그재그 또는 큰 횡방향 변화
- `centerline_jump`: 이전 중심선 대비 큰 점프
- `too_short`: 중심선 길이가 너무 짧음

## 전체 품질 점수

`compute_prediction_quality()`는 마스크 품질과 중심선 품질을 함께 계산한다.

전체 점수는 다음 형태로 결합된다.

```text
total_quality_score = 0.55 * mask_quality.score
                    + 0.45 * centerline_quality.score
```

신뢰 가능한 예측으로 판단하려면 다음 조건을 모두 만족해야 한다.

- 마스크가 존재함
- 중심선이 존재함
- `mask_quality.score >= 0.35`
- `centerline_quality.score >= 0.35`
- `0.002 <= area_ratio <= 0.35`

## Fallback 선택에 사용하는 이유

저조도 런타임에서는 원본 이미지 예측, CLAHE 보정 이미지 예측, 감마 보정 이미지 예측 등 여러 후보가 생길 수 있다.

이때 단순히 confidence가 가장 높은 결과를 선택하면 다음 문제가 생길 수 있다.

- confidence는 높지만 마스크가 너무 작음
- 마스크가 파편화됨
- 중심선이 이미지 하단까지 이어지지 않음
- 중심선이 지그재그 형태임

따라서 fallback 후보를 선택할 때는 `total_quality_score`, `is_reliable`, `failure_reasons`를 함께 비교해야 한다. 즉 Step 2 품질 점수는 adaptive runtime의 모델 전환 자체가 아니라, 나중에 fallback 후보를 정렬하고 버릴 수 있게 만드는 기준이다.

## 테스트 스크립트

YOLO 모델을 이용해 실제 예측 마스크를 만든 뒤 품질 점수를 CSV로 저장한다.

```bash
python scripts/test_runtime_quality.py \
  --weights runs/seg/ego_track_yolo_v1/weights/last.pt \
  --source data/hard_cases/images \
  --out outputs/logs/runtime_quality_test.csv \
  --preview-dir outputs/images/runtime_quality_preview \
  --device 0 \
  --conf 0.25 \
  --max-images 20
```

CSV 컬럼:

```text
image_path, has_mask, conf, area_ratio, num_components,
largest_component_ratio, vertical_extent_ratio, bottom_support_ratio,
center_bottom_distance_norm, has_centerline, num_points,
zigzag_score, curvature_score, total_quality_score,
is_reliable, failure_reasons
```
