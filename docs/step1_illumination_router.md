# Step 1 조도 라우터

이 문서는 LATRack의 Step 1 조도 라우터를 설명한다. 이 단계는 추론 런타임이나 모델 로딩을 구현하지 않고, 입력 프레임의 밝기 상태를 측정하여 `normal` 또는 `low_light` 모드로 분류하는 기능만 다룬다.

## 조도 통계

입력 이미지는 BGR 형식으로 들어오며, 라우터는 OpenCV `YCrCb` 색공간으로 변환한 뒤 Y 채널을 사용한다.

- `mean_y`: Y 채널 평균 밝기
- `std_y`: Y 채널 표준편차
- `dark_ratio`: `Y < 50` 픽셀 비율
- `bright_ratio`: `Y > 200` 픽셀 비율
- `contrast_score`: `std_y / 64.0` 값을 0~1로 제한한 대비 점수
- `lowlight_score`: 평균 밝기, 암부 비율, 대비 부족을 결합한 저조도 점수

저조도 점수는 다음과 같다.

```text
lowlight_score =
    0.4 * (1 - mean_y / 255)
  + 0.4 * dark_ratio
  + 0.2 * (1 - contrast_score)
```

## Raw Label 임계값

프레임 단위 조도 라벨은 다음 규칙으로 결정된다.

- `extreme_low_light`: `mean_y < 35` 또는 `dark_ratio >= 0.75`
- `low_light`: `mean_y < 55` 또는 `dark_ratio >= 0.60`
- `dim`: `mean_y < 85` 또는 `dark_ratio >= 0.45`
- `normal`: 위 조건에 해당하지 않는 경우

`dim`은 어둡지만 즉시 저조도 모델로 전환할 만큼 강한 상태는 아닌 중간 단계로 사용한다.

## 라우팅 모드

라우터의 내부 모드는 두 가지다.

- `normal`
- `low_light`

선택 모델 이름도 두 가지다.

- `normal`
- `lowlight`

히스테리시스를 사용하지 않으면 다음 규칙을 바로 적용한다.

- `normal`, `dim` -> `normal`
- `low_light`, `extreme_low_light` -> `low_light`

## 히스테리시스

히스테리시스는 한두 프레임의 밝기 흔들림 때문에 모드가 자주 바뀌는 문제를 줄이기 위한 장치다.

기본값은 다음과 같다.

- `normal`에서 `low_light`로 전환: 저조도 프레임이 3프레임 연속 감지된 뒤
- `low_light`에서 `normal`로 복귀: 정상 또는 dim 프레임이 5프레임 연속 감지된 뒤

중요하게, `dim`만으로는 즉시 `low_light` 전환을 유발하지 않는다. `dim`은 히스테리시스 상태에서 정상 복귀 쪽 카운트로 처리된다.

## CLAHE와 감마 보정

`apply_clahe_bgr(image_bgr)`는 LAB 색공간의 L 채널에 CLAHE를 적용하여 국부 대비를 높인다.

`gamma_brighten_bgr(image_bgr, gamma=0.65)`는 감마 보정으로 이미지를 밝힌다.

주의할 점은 이미지를 0~1 범위로 정규화한 뒤 감마를 적용할 때, `gamma < 1`이면 밝아지고 `gamma > 1`이면 어두워진다는 것이다. 따라서 밝기 보정용 기본값은 `0.65`처럼 1보다 작은 값을 사용한다.

## 테스트 스크립트

이미지 폴더 또는 비디오에 대해 라우터 결과를 CSV로 저장할 수 있다.

```bash
python scripts/test_illumination_router.py \
  --source data/hard_cases/images \
  --out outputs/logs/illumination_router_test.csv \
  --preview-dir outputs/images/illumination_router_preview \
  --stride 1 \
  --max-frames 20 \
  --use-hysteresis true
```

CSV 컬럼은 다음과 같다.

```text
frame_id, source_path, mean_y, std_y, dark_ratio, bright_ratio,
contrast_score, lowlight_score, raw_label, mode, selected_model
```
