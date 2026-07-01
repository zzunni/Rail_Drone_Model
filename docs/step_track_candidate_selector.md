# Step: Track Candidate Selector

이 패치는 YOLO가 예측한 전체 마스크를 그대로 ego-track으로 쓰지 않고, 연결 성분 단위로 후보를 나눈 뒤 실제 선로 추종에 적합한 후보만 선택하도록 만든다.

## 왜 필요한가

저조도, 벽면, 천장, 측면 구조물, CLAHE/gamma 증강 결과에서 생긴 false positive가 하나의 큰 마스크에 섞이면 전체 마스크 기반 centerline은 불가능한 경로를 만들 수 있다. 특히 disconnected component가 섞이면 centerline이 좌우로 튀고, temporal filter가 잘못 초기화될 수 있다.

## 동작 방식

`src/latrack/track_candidate_selector.py`는 마스크를 connected component로 분리하고 각 component에 대해 다음 조건을 검사한다.

- component 면적이 너무 작거나 큰지
- 하단 20% 영역에서 충분한 지지 픽셀이 있는지
- 세로 방향 extent가 충분한지
- centerline이 추출되는지
- zigzag가 과도하지 않은지
- 이전 centerline이 있으면 동적 search window 안에 있는지

이전 centerline이 없을 때는 초기화가 더 엄격하다. 하단 중심이 이미지 중앙에서 너무 멀면 ego-track 후보로 초기화하지 않는다.

## Temporal window

이전 centerline이 있으면 후보의 상단/하단 x 위치를 이전 경로와 비교한다. 허용 범위는 하단이 더 좁고 상단이 더 넓다. lost 상태가 길어질수록 search window를 조금씩 넓혀 재탐색 여지를 남긴다.

## Lost 표시

`scripts/run_latrack_runtime.py`는 유효한 후보가 없거나 temporal filter가 `lost`이면 최종 노란 active path를 그리지 않는다. 필요하면 예측/보류 경로만 희미한 dashed ghost로 표시하고, 화면에는 `NO VALID TRACK / LOST` 또는 `HOLD PREVIOUS`를 표시한다.

## 확인 명령

```powershell
python -m py_compile src/latrack/track_candidate_selector.py scripts/run_latrack_runtime.py
python scripts/run_latrack_runtime.py --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt --source data/videos/lrf_raw/test.LRF --out outputs/videos/lrf_runtime_smoke.mp4 --log-csv outputs/logs/lrf_runtime_smoke.csv --device 0 --conf 0.25 --mode adaptive --use-hysteresis true --fallback true --max-frames 300
```
