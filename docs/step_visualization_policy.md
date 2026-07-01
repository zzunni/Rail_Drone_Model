# 시각화 안전 정책

이 문서는 LATRack 런타임의 fail-closed 시각화 정책을 설명한다. 이 단계는 모델 추론, 후보 점수, temporal filter 수학을 바꾸지 않고, 화면에 무엇을 그릴지에 대한 안전 규칙만 정의한다.

## Fail-closed 원칙

선로 추종 시스템에서는 틀린 경로를 자신 있게 보여주는 것이 경로를 보여주지 않는 것보다 위험하다. 따라서 런타임이 ego-track을 충분히 확신하지 못하면 주행 경로를 그리지 않고 상태 메시지만 표시한다.

## 노란색 선의 의미

실선 노란색 path는 최종 승인된 active driving path만 의미한다. 한 프레임에 표시될 수 있는 노란색 실선 path는 최대 하나이다.

노란색 실선은 다음 조건을 모두 만족할 때만 표시된다.

- temporal filter 상태가 `tracking` 또는 `initialized`
- temporal filter가 현재 path를 accepted로 판단
- prediction quality가 reliable
- 유효한 track candidate가 1개 이상 존재
- 선택된 candidate가 geometry gate를 통과

`suspect`, `hold_previous`, `lost`, `no_track`, `searching`, `relocalizing` 상태에서는 active path를 표시하지 않는다.

## 마스크 표시 정책

active path가 없는 프레임에서는 선택된 green mask overlay도 기본적으로 표시하지 않는다. 불확실한 mask를 active track처럼 보이게 만들 수 있기 때문이다.

디버깅이 필요할 때만 명시적 플래그로 raw centerline, predicted path, candidates, mask를 표시한다.

```powershell
--debug-draw-raw
--debug-draw-predicted
--debug-draw-candidates
--debug-draw-masks
```

디버그 시각화는 노란색 실선을 사용하지 않는다. 디버그 mask와 candidate는 active driving path와 구분되는 색으로 표시된다.

## 상태 메시지

active path가 표시되지 않을 때는 작은 상태 메시지를 표시한다.

- `NO VALID TRACK`
- `TRACK LOST`
- `SEARCHING TRACK`
- `HOLD PREVIOUS / UNCERTAIN`

이 메시지는 시스템이 현재 경로를 주행 명령으로 사용할 만큼 확신하지 못한다는 뜻이다.
