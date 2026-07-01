# Rail-Aware Predictive Path Filter

이 단계는 LATRack 런타임에 온라인 rail geometry prior를 추가한다. 이 방법은 미래 프레임을 사용하지 않는다. 오직 과거에 accepted된 ego-track centerline만 사용해 현재 프레임에서 기대되는 rail curve를 예측한다.

## 핵심 아이디어

철도 선로는 프레임 사이에서 연속적으로 움직이고, 곡률은 급격히 바뀌지 않는다는 구조적 가정을 사용한다. 따라서 갑자기 인접 선로로 점프하거나, 하단 ego-track 위치가 크게 바뀌거나, 곡률이 비정상적으로 튀는 candidate는 물리적으로 의심스럽다.

`src/latrack/rail_geometry_predictor.py`는 accepted된 과거 centerline을 normalized polynomial curve로 fitting하고, coefficient velocity를 EMA로 추정한다. 다음 프레임에서는 `last_coeffs + velocity`로 expected rail geometry를 예측한다.

## 미래 프레임을 쓰지 않음

이 predictor는 offline smoothing, Viterbi, RTS smoother 같은 future-frame 기법이 아니다. 현재 프레임 후보를 평가할 때 사용할 수 있는 정보는 이전 프레임까지 accepted된 경로뿐이다.

## Candidate prior로만 사용

예측된 rail geometry는 최종 출력이 아니다. 현재 프레임의 mask/candidate 품질을 대체하지 않고, 후보 선택 prior로만 사용한다.

- rail prior가 없거나 confidence가 낮으면 기존 후보 선택처럼 동작한다.
- rail prior가 충분히 confident하고 candidate가 예측 geometry와 크게 다르면 reject reason을 추가한다.
- prediction과 measurement가 강하게 충돌하면 예측 경로를 화면에 강제로 그리지 않고 fail-closed로 active path를 숨긴다.

## Fail-closed 유지

노란 실선은 여전히 최종 accepted active driving path만 의미한다. rail prior는 기본적으로 화면에 그리지 않는다. 디버깅이 필요할 때만 `--debug-draw-rail-prior`로 얇은 non-yellow 선을 표시한다.

## 주요 옵션

```powershell
--rail-prior none|predictive
--rail-prior-history 5
--rail-prior-degree 2
--rail-prior-weight 1.5
--max-prediction-distance 0.18
--max-bottom-prediction-distance 0.22
--prediction-confidence-decay 0.85
--debug-draw-rail-prior
```

## Smoke test 예시

```powershell
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/test.LRF --out outputs/videos/lrf_runtime_rail_prior_smoke.mp4 --log-csv outputs/logs/lrf_runtime_rail_prior_smoke.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --rail-prior predictive --max-frames 300
```

## Full LRF batch 예시

```powershell
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/test.LRF --out outputs/videos/lrf_runtime_rail_prior_full.mp4 --log-csv outputs/logs/lrf_runtime_rail_prior_full.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --rail-prior predictive --rail-prior-history 5 --rail-prior-weight 1.5
```
