# Step: Target-Locked Ego-Track Identity

이 단계는 LATRack 런타임에서 처음 안정적으로 선택된 ego-track을 장기 목표 트랙으로 잠그는 패치이다.

## 목적

기존 런타임은 저조도, 분기 선로, 병렬 선로, 부분 검출 실패 상황에서 잠시 경로를 잃은 뒤 옆 선로를 새 ego-track처럼 다시 초기화할 위험이 있었다. Target-Locked Identity는 첫 번째로 승인된 주행 경로를 장기 target memory로 보존하고, 이후 재탐색 또는 relocalization 단계에서 후보가 이 target memory와 충분히 겹칠 때만 다시 활성 경로로 허용한다.

## 기본 정책

- `--target-lock true`가 기본값이다.
- `--allow-auto-switch`를 명시하지 않으면 자동 선로 전환은 허용하지 않는다.
- 장기 target memory는 일반 identity memory보다 느리게 갱신된다.
- 후보가 target memory와 충분히 겹치지 않거나, 하단부 위치가 크게 튀면 거부된다.
- `--debug-draw-target-memory`를 켠 경우에만 target memory를 디버그 선으로 표시한다.

## 주요 기준

- `--target-memory-decay 0.98`: 장기 target memory 갱신 감쇠율
- `--min-target-overlap 0.40`: 전체 centerline 기준 최소 target overlap
- `--min-bottom-target-overlap 0.35`: 하단부 기준 최소 target overlap
- `--max-target-bottom-jump 0.22`: 이미지 폭으로 정규화한 하단부 최대 점프

이 기준을 통과하지 못한 후보는 기본적으로 active driving path가 될 수 없다. 잘못된 옆 선로를 그리는 것보다 경로를 그리지 않는 것이 안전하다.

## 로그 확인

CSV에는 다음 target-lock 진단값이 기록된다.

- `target_lock_enabled`
- `allow_auto_switch`
- `target_memory_available`
- `target_memory_overlap`
- `target_bottom_memory_overlap`
- `target_bottom_jump_norm`
- `target_penalty`
- `target_reject_reasons`
- `target_locked_frame_id`
- `target_relocalization_allowed`
- `auto_switch_allowed`
- `auto_switch_used`

summary JSON에는 target memory 사용률, 평균 overlap, target reject rate, auto switch count, relocalization rate가 저장된다.

## 실행 예시

```powershell
python scripts/run_latrack_runtime.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source data/videos/lrf_raw/DJI_20260423143306_0057_D.LRF `
  --out outputs/videos/target_locked_identity_DJI_20260423143306_0057_D.mp4 `
  --log-csv outputs/logs/target_locked_identity_DJI_20260423143306_0057_D.csv `
  --device 0 `
  --conf 0.25 `
  --mode adaptive `
  --use-hysteresis true `
  --fallback true `
  --target-lock true `
  --max-frames 300
```

자동 선로 전환을 실험할 때만 아래 옵션을 추가한다.

```powershell
--allow-auto-switch
```

기본 연구 설정에서는 이 옵션을 사용하지 않는다.
