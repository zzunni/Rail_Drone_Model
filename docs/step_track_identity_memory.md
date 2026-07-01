# Ego-Track Identity Memory

이 단계는 LATRack에 ego-track identity memory를 추가한다. 목표는 다중 선로 장면에서 현재 따라가던 ego-track의 정체성을 유지하는 것이다. 이 방법은 미래 프레임을 사용하지 않고, accepted된 과거 centerline만 내부 memory로 누적한다.

## 왜 identity preservation이 필요한가

다중 선로 장면에서는 여러 rail candidate가 모두 기하학적으로 그럴듯할 수 있다. rail geometry prior는 급격한 곡률 변화나 큰 점프를 줄여주지만, 인접 선로가 비슷한 방향과 곡률을 가지면 여전히 candidate가 바뀔 수 있다.

따라서 단순히 “가장 좋은 rail shape”를 고르는 것만으로는 충분하지 않다. LATRack은 “지금까지 따라오던 같은 track”을 계속 고르는 제약이 필요하다.

## Memory corridor

`TrackIdentityMemory`는 최종 active path로 accepted된 centerline만 memory에 반영한다. accepted path가 들어오면 고정 y anchor로 resampling하고, EMA 방식으로 memory centerline을 갱신한다.

후보 candidate는 memory centerline 주변 corridor와 비교된다.

- 전체 memory overlap
- 하단/lower-middle memory overlap
- 하단 x 위치 jump

하단은 drone navigation에서 ego-track identity에 특히 중요하므로 별도로 강하게 검사한다.

## 즉시 선로 전환 금지

candidate가 locked memory corridor에서 멀리 떨어져 있으면 identity reject reason이 붙는다.

- `memory_overlap_too_low`
- `bottom_memory_overlap_too_low`
- `bottom_identity_jump_too_large`

이런 candidate는 confidence가 높거나 rail prior가 좋아도 즉시 active path가 되지 않는다. 충분히 lost 상태가 지속되고, 비슷한 switch candidate가 여러 프레임 연속 확인될 때만 relocalization/switch를 허용한다.

## 초기화 방식

memory가 아직 없을 때는 다음 방식으로 첫 ego-track 후보를 선호한다.

- `bottom_center`: 이미지 하단 중심에 가까운 후보를 선호
- `first_valid`: 첫 valid 후보를 그대로 사용
- `manual_x`: 사용자가 지정한 x 위치에 가까운 후보를 선호

옵션:

```powershell
--track-init-mode bottom_center
--track-init-x 640
```

## Fail-closed 유지

identity memory는 최종 출력 path가 아니다. memory와 현재 measurement가 강하게 충돌하면 memory path를 화면에 강제로 그리지 않는다. 대신 active path를 숨기고 `NO VALID TRACK`, `TRACK LOST`, 또는 `HOLD PREVIOUS / UNCERTAIN` 상태를 표시한다.

노란 실선은 여전히 최종 accepted active driving path 하나만 의미한다.

## 주요 옵션

```powershell
--track-identity-memory memory
--identity-memory-decay 0.90
--identity-memory-weight 2.0
--identity-switch-penalty 3.0
--min-memory-overlap 0.35
--min-bottom-memory-overlap 0.30
--switch-confirm-frames 4
--lost-before-switch-frames 6
--debug-draw-identity-memory
```

## Smoke test 예시

```powershell
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/test.LRF --out outputs/videos/lrf_runtime_identity_smoke.mp4 --log-csv outputs/logs/lrf_runtime_identity_smoke.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --rail-prior predictive --track-identity-memory memory --max-frames 300
```

## Full LRF batch 예시

```powershell
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/test.LRF --out outputs/videos/lrf_runtime_identity_full.mp4 --log-csv outputs/logs/lrf_runtime_identity_full.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --rail-prior predictive --track-identity-memory memory --track-init-mode bottom_center
```
