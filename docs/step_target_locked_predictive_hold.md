# Target-Locked Predictive Hold

이 단계는 짧은 detection dropout 동안 LATRack이 바로 `NO VALID TRACK`으로 떨어지지 않도록 하는 online predictive hold 기능이다. 미래 프레임은 사용하지 않으며, offline smoothing도 아니다.

## 왜 필요한가

철도 ego-track은 물리적으로 연속적이다. 직전 프레임까지 안정적으로 추종하던 선로가 다음 몇 프레임에서 갑자기 사라지거나 전혀 다른 곳으로 순간 이동하지 않는다. 저조도, 블러, 회전, 마스크 누락 때문에 detection이 잠깐 끊길 때는, 최근 accepted path를 짧게 전파하는 것이 완전히 경로를 지우는 것보다 안정적인 경우가 있다.

## 측정 경로와 전파 경로의 차이

- `measured`: 현재 프레임의 segmentation/candidate/identity/rail prior/temporal filter를 통과한 실제 측정 기반 active path
- `propagated`: 현재 프레임 측정은 실패했지만, 최근 target-locked path를 짧게 예측해 표시한 path
- `none`: 측정도 전파도 안전하지 않아 fail-closed 상태

노란 실선은 여전히 measured active driving path만 의미한다. propagated path는 실선 active path가 아니라 얇은 dashed 스타일로 표시된다.

## 동작 조건

Predictive hold는 다음 조건을 만족할 때만 켜진다.

- `--predictive-hold short`
- ego-track identity memory가 최근 locked 상태였음
- 마지막 accepted path가 존재함
- 마지막 accepted frame이 너무 오래되지 않았음
- `predictive_hold_count < max_predictive_hold_frames`
- hold confidence가 `min_predictive_hold_confidence` 이상
- rail prior 또는 이전 filtered centerline/velocity로 path를 만들 수 있음
- 예측 path가 이미지 범위를 과도하게 벗어나지 않음

조건을 만족하지 못하면 기존 fail-closed 정책대로 active path를 숨긴다.

## 전파 방식

우선순위는 다음과 같다.

1. rail geometry predictor의 현재 예측 path
2. 마지막 accepted filtered centerline + decayed velocity
3. velocity가 없으면 마지막 accepted filtered centerline

전파 path는 identity memory, rail predictor, 장기 target memory를 업데이트하지 않는다. 즉, propagated path는 새 measurement가 아니며 다른 track으로 재초기화하는 근거로 쓰지 않는다.

## 시간 제한

Propagation은 짧은 horizon 안에서만 허용된다.

```powershell
--max-predictive-hold-frames 15
--predictive-hold-decay 0.90
--min-predictive-hold-confidence 0.35
```

dropout이 길어지면 confidence가 decay되고 timeout 후 fail-closed로 돌아간다. 이는 잘못된 track으로 drift하는 것을 막기 위한 안전장치다.

## 주요 옵션

```powershell
--predictive-hold none|short
--max-predictive-hold-frames 15
--predictive-hold-decay 0.90
--min-predictive-hold-confidence 0.35
--predictive-hold-use-rail-prior
--debug-draw-predictive-hold
```

## DJI LRF 테스트 명령

```powershell
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/DJI_20260423143306_0057_D.LRF --out outputs/videos/dji_0057_predictive_hold.mp4 --log-csv outputs/logs/dji_0057_predictive_hold.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --rail-prior predictive --track-identity-memory memory --predictive-hold short --max-predictive-hold-frames 15
```
