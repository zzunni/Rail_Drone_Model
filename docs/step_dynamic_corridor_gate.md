# Step: Dynamic Corridor Trusted Anchor + Drift Lockout

이 문서는 실험용 LATRack-v1.1 후보인 Motion-Aware Dynamic Rail Corridor Gate의 trusted anchor, cumulative drift guard, drift lockout 패치를 설명한다. 안정 버전 LATRack-v1.0 런타임은 수정하지 않는다.

## e00~e07 튜닝 결과 해석

초기 dynamic corridor 실험에서는 단순 threshold 조정만으로 남은 문제를 해결하지 못했다. 평균 corridor overlap과 bottom overlap은 거의 0.996~0.999 수준이었고, switch suspected rate도 매우 낮았다. 즉 abrupt jump는 일부 잡았지만, 여러 프레임에 걸쳐 조금씩 옆 선로로 이동하는 gradual lateral drift는 잡기 어려웠다.

이유는 corridor 기준이 매 프레임 accepted path를 따라 갱신되었기 때문이다. 잘못된 후보가 조금씩 선택되면 corridor도 함께 움직이고, 결국 gate가 잘못된 adjacent track을 정상 경로처럼 따라가게 된다.

## 표시 경로와 신뢰 앵커 분리

이번 패치는 두 개념을 분리한다.

- displayed final path: 현재 프레임에서 최종 표시되는 active driving path
- trusted corridor anchor: corridor를 만들기 위한 신뢰 기준 경로

표시 경로는 현재 측정값을 따라갈 수 있지만, trusted anchor는 후보가 충분히 안전할 때만 갱신된다. 후보가 corridor 경계에 가깝거나 한 방향으로 누적 이동하면 anchor를 freeze하여 잘못된 drift가 기준점으로 오염되지 않게 한다.

## Trusted Anchor Update

측정 경로가 accepted되더라도 trusted anchor는 다음 조건을 만족할 때만 갱신된다.

- corridor overlap이 `--corridor-trusted-min-overlap` 이상
- bottom overlap이 `--corridor-trusted-min-bottom-overlap` 이상
- 평균 violation이 `--corridor-trusted-max-mean-violation` 이하
- 하단 violation이 `--corridor-trusted-max-bottom-violation` 이하
- 하단 jump가 `--corridor-trusted-max-bottom-jump` 이하
- cumulative drift suspected/confirmed가 아님

조건을 만족하지 못하면 displayed path는 처리될 수 있지만 trusted anchor는 갱신되지 않는다. `--corridor-freeze-anchor-on-drift true`이면 drift 의심 시 anchor를 freeze한다.

## 누적 Lateral Drift 감지

각 후보의 predicted corridor 기준 offset을 기록한다.

- `dynamic_bottom_offset_norm`
- `dynamic_mean_offset_norm`

최근 `--corridor-drift-window` 프레임에서 첫 offset과 현재 offset 차이를 계산한다.

- `dynamic_cumulative_bottom_drift_norm`
- `dynamic_cumulative_mean_drift_norm`

한 방향 이동 비율이 `--corridor-min-drift-direction-consistency` 이상이고, 누적 drift가 설정 임계값을 넘으면 drift suspected가 된다. 이 상태가 `--corridor-drift-confirm-frames` 동안 지속되면 drift confirmed가 된다.

drift confirmed이고 `--corridor-reject-confirmed-drift true`이면 런타임은 fail-closed로 동작한다. 즉 active yellow path를 그리지 않고 `DYNAMIC CORRIDOR / DRIFT UNCERTAIN` 상태를 표시한다.

## Drift Lockout이 필요한 이유

drift detection만으로는 충분하지 않았다. 실제 영상에서는 drift가 확인된 프레임은 reject되지만, 몇 프레임 뒤 같은 adjacent-track 후보가 다시 accepted되어 `HOLD PREVIOUS / UNCERTAIN`, `DYNAMIC CORRIDOR / DRIFT UNCERTAIN`, `ACTIVE TRACK` 사이를 flicker할 수 있다. 이 flicker가 반복되면 결국 잘못된 옆 선로 후보가 다시 주행 경로로 들어온다.

Drift Lockout은 cumulative drift가 confirmed된 뒤 일정 시간 동안 lockout 상태에 들어간다.

- trusted anchor를 freeze한다.
- drift 방향과 같은 후보를 계속 reject한다.
- lockout 중에는 trusted anchor를 갱신하지 않는다.
- 충분히 안전한 후보가 연속으로 관측될 때만 lockout을 해제한다.

lockout 중 안전 후보는 다음 조건을 만족해야 한다.

- `abs(dynamic_bottom_offset_norm)`이 `--corridor-safe-reacquire-max-bottom-offset` 이하
- `abs(dynamic_mean_offset_norm)`이 `--corridor-safe-reacquire-max-mean-offset` 이하
- corridor overlap이 `--corridor-safe-reacquire-min-overlap` 이상
- bottom overlap이 `--corridor-safe-reacquire-min-bottom-overlap` 이상
- drift suspected/confirmed가 아님

이 안전 후보가 `--corridor-safe-reacquire-confirm-frames` 동안 연속으로 유지되면 safe reacquire로 보고 lockout을 해제한다. 그 전까지는 `DYNAMIC CORRIDOR / SAFE REACQUIRE WAIT` 또는 `DYNAMIC CORRIDOR / DRIFT LOCKOUT` 상태로 fail-closed한다.

## Runtime Safety Gate

trusted update가 `False`라는 것은 anchor를 갱신하지 말라는 뜻일 뿐, 그 자체로 최종 주행 경로 표시를 막지는 못했다. 그래서 큰 offset 후보가 trusted anchor를 오염시키지는 않더라도, 여전히 화면에는 `ACTIVE TRACK`으로 그려질 수 있었다.

이번 safety gate는 scoring과 별도로 최종 active path 출력 직전에 hard gate로 동작한다.

- trusted update가 disallowed이고 offset이 크면 `trusted_update_disallowed_large_offset`으로 reject한다.
- trusted anchor 기준 절대 offset이 크면 `large_absolute_offset_from_trusted_anchor`로 reject한다.
- confirmed switch는 기본적으로 새 active track으로 받아들이지 않고 `confirmed_switch_rejected`로 reject한다.
- confirmed switch나 drift 뒤에는 active block을 걸어 같은 adjacent-track 후보가 반복 수락되는 것을 막는다.
- 최근 unstable 이후 corridor가 unavailable이면 `corridor_unavailable_after_recent_instability`로 fail-closed한다.

즉 confirmed switch는 기본값에서 "새 선로로 전환 승인"이 아니라 "위험한 전환 후보 확인"으로 해석한다. 나중에 의도적으로 선로 전환을 허용하려면 별도 CLI 옵션을 명시적으로 바꾸어야 한다.

## Stale Anchor Soft Mode

드론 영상에서는 이미지 좌표가 계속 바뀌므로 오래된 anchor를 hard reject 기준으로 쓰면 이전 target-lock 실패가 반복될 수 있다. 그래서 lockout 시간이 지나거나 anchor가 `--corridor-max-trusted-anchor-age`보다 오래되었고 `--corridor-stale-anchor-soft-mode true`이면 dynamic corridor는 unavailable/soft 상태가 된다. 이 경우 hard reject하지 않고 안정 rail-prior 파이프라인의 재탐색을 막지 않는다.

## 안정 런타임과 분리

수정 대상은 실험 파일뿐이다.

- `src/latrack/dynamic_corridor_gate.py`
- `scripts/run_latrack_runtime_dynamic_corridor.py`

`scripts/run_latrack_runtime.py`와 안정 모듈은 수정하지 않는다. 이 기능은 안정 v1.0이 아니라 실험용 LATRack-v1.1 후보이다.

## 단일 LRF 영상 테스트

```powershell
python scripts/run_latrack_runtime_dynamic_corridor.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source data/videos/lrf_raw/DJI_20260326102148_0005_D.LRF `
  --out outputs/videos/dynamic_corridor_trusted_DJI_20260326102148_0005_D.mp4 `
  --log-csv outputs/logs/dynamic_corridor_trusted_DJI_20260326102148_0005_D.csv `
  --device 0 `
  --conf 0.25 `
  --mode adaptive `
  --use-hysteresis true `
  --fallback true `
  --track-identity-memory none `
  --target-lock false `
  --predictive-hold none `
  --dynamic-corridor local `
  --corridor-trusted-update true `
  --corridor-drift-guard true `
  --corridor-drift-lockout true `
  --corridor-safe-reacquire-confirm-frames 5 `
  --corridor-safety-gate true `
  --max-frames 300
```

디버그 확인이 필요할 때만 다음 옵션을 추가한다.

```powershell
--debug-draw-dynamic-corridor
```

디버그 표시에서는 trusted anchor, predicted centerline, corridor boundary, current candidate를 모두 non-yellow로 그린다. solid yellow line은 여전히 최종 승인된 active driving path만 의미한다.

## 로그 확인

CSV에는 기존 dynamic corridor 값과 함께 다음 값이 추가된다.

- `dynamic_trusted_anchor_available`
- `dynamic_trusted_anchor_age`
- `dynamic_anchor_frozen`
- `dynamic_trusted_update_allowed`
- `dynamic_bottom_offset_norm`
- `dynamic_mean_offset_norm`
- `dynamic_cumulative_bottom_drift_norm`
- `dynamic_cumulative_mean_drift_norm`
- `dynamic_drift_direction_consistency`
- `dynamic_drift_suspected`
- `dynamic_drift_confirmed`
- `dynamic_drift_lockout_active`
- `dynamic_drift_lockout_direction`
- `dynamic_safe_reacquire_candidate`
- `dynamic_safe_reacquire_count`
- `dynamic_lockout_reject`
- `dynamic_lockout_reject_reasons`
- `dynamic_consecutive_safe_update_count`
- `dynamic_safety_gate_reject`
- `dynamic_safety_gate_reject_reasons`
- `dynamic_recently_unstable`
- `dynamic_active_blocked`
- `dynamic_active_block_until_frame`
- `dynamic_last_unstable_frame_id`

summary JSON에는 trusted anchor availability, anchor frozen rate, trusted update rate, drift suspected rate, drift confirmed count, lockout reject rate, safety gate reject rate, active block rate, safe reacquire candidate rate, 평균 cumulative drift와 direction consistency가 저장된다.
