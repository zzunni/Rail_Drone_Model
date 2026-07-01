# LATRack 실패 사례 분석

## 1. 목적

이 문서는 LATRack에서 관찰된 대표 실패 유형을 정리한다. 각 항목은 시각적 증상, 가능한 원인, 영향을 받는 모듈, 현재 완화책, 권장 후속 수정, 추가 라벨링 필요 여부를 기준으로 분석한다.

정확한 frame-level GT와 실패 clip annotation이 없는 항목은 `확인 필요`로 표시한다.

## 2. 실패 유형 요약

| 실패 유형 | 위험도 | 핵심 문제 | 현재 완화책 |
|---|---|---|---|
| multi-track adjacent rail switch | 높음 | 옆 선로로 active path 이동 | temporal filter, dynamic corridor, fail-closed |
| gradual lateral drift | 높음 | 여러 프레임에 걸쳐 조금씩 track identity 이탈 | trusted anchor, cumulative drift guard |
| wrong reacquisition after lost | 높음 | lost 이후 잘못된 후보를 ego-track으로 재획득 | lockout, safety gate, fail-closed |
| side-view / off-center view | 중간~높음 | 화면 중심 prior가 약해지고 한쪽 rail만 선택 | hard-case ego label, geometry gate |
| one-sided mask | 중간~높음 | corridor 대신 rail edge 또는 구조물 한쪽만 mask | mask quality, bottom support, rail-pair 필요 |
| tunnel low-light | 높음 | low contrast, flare, noise로 segmentation 불안정 | illumination router, lowlight model |
| pole / structure occlusion | 중간 | vertical 구조물이 rail mask와 결합 | component filtering, morphology 필요 |
| platform / wall edge confusion | 중간~높음 | 플랫폼/벽 경계를 rail-like path로 오인 | hard negative와 geometry prior 필요 |

## 3. Multi-Track Adjacent Rail Switch

| 항목 | 내용 |
|---|---|
| 시각적 증상 | active path가 현재 ego-track에서 옆 평행 선로로 갑자기 이동한다. |
| 가능한 원인 | segmentation model이 여러 선로를 동시에 mask로 예측하거나, candidate selector가 confidence가 높은 옆 선로 component를 선택한다. |
| 영향 모듈 | YOLO ego-track model, component candidate selector, temporal path filter, geometry constraints |
| 현재 완화책 | prediction distance, bottom jump, rail prior, fail-closed visualization, dynamic corridor gate |
| 권장 수정 | rail-pair-aware centerline extractor와 safety-aware reacquisition gate를 결합한다. |
| 추가 라벨링 | 필요. multi-track hard-case에서 true ego corridor와 adjacent non-ego rail을 구분한 라벨이 필요하다. |

## 4. Gradual Lateral Drift

| 항목 | 내용 |
|---|---|
| 시각적 증상 | path가 한 프레임에서 크게 튀지는 않지만, 몇 초 동안 조금씩 옆 선로 또는 벽 경계 쪽으로 이동한다. |
| 가능한 원인 | frame-level jump threshold는 통과하지만 누적 lateral error가 커진다. |
| 영향 모듈 | temporal filter, dynamic corridor, trusted anchor update |
| 현재 완화책 | cumulative drift guard, trusted anchor freeze, drift lockout |
| 권장 수정 | anchor update 조건을 더 보수화하고, safe reacquisition 조건에 bottom identity overlap을 추가한다. |
| 추가 라벨링 | 필요. drift 발생 구간의 시작/종료 frame과 true ego corridor annotation이 필요하다. |

## 5. Wrong Reacquisition After Lost

| 항목 | 내용 |
|---|---|
| 시각적 증상 | `lost` 또는 `hold_previous` 이후 다시 path가 나타나지만, 실제 ego-track이 아니라 옆 선로나 구조물 위에 그려진다. |
| 가능한 원인 | previous path가 오래되어 prediction이 부정확하거나, reacquisition 후보 검증이 confidence 중심으로만 이루어진다. |
| 영향 모듈 | candidate selector, temporal filter, runtime safety gate |
| 현재 완화책 | lockout reject, safety gate reject, fail-closed display |
| 권장 수정 | safety-aware reacquisition gate를 별도 상태로 추가하고, 일정 조건을 만족하기 전까지 active path 표시를 막는다. |
| 추가 라벨링 | 필요. lost 이후 정상 재획득/오재획득 사례를 구분한 clip-level label이 필요하다. |

## 6. Side-View / Off-Center View

| 항목 | 내용 |
|---|---|
| 시각적 증상 | 드론이 선로 중심이 아닌 측면에서 촬영할 때 path가 화면 중심으로 과도하게 끌리거나, 반대로 가까운 rail edge에 붙는다. |
| 가능한 원인 | center prior와 bottom support가 실제 side-view geometry를 충분히 설명하지 못한다. |
| 영향 모듈 | mask quality, centerline extraction, geometry constraints |
| 현재 완화책 | hard-case ego corridor labeling, bottom support, temporal smoothing |
| 권장 수정 | view-angle tolerant geometry prior와 rail-pair width consistency를 추가한다. |
| 추가 라벨링 | 필요. side-view hard-case를 별도 tag로 분리해 학습/평가한다. |

## 7. One-Sided Mask

| 항목 | 내용 |
|---|---|
| 시각적 증상 | ego corridor 전체가 아니라 한쪽 rail, sleeper edge, platform edge만 mask로 잡힌다. |
| 가능한 원인 | segmentation training data가 corridor 개념보다 rail line boundary에 치우쳤거나, low-light에서 한쪽 rail만 보인다. |
| 영향 모듈 | segmentation model, centerline extraction |
| 현재 완화책 | area ratio, vertical extent, bottom support, zigzag/curvature quality |
| 권장 수정 | rail-pair centerline extractor를 추가하고, one-sided mask rejection rule을 만든다. |
| 추가 라벨링 | 필요. corridor polygon과 rail-pair annotation 또는 one-sided failure tag가 필요하다. |

## 8. Tunnel Low-Light

| 항목 | 내용 |
|---|---|
| 시각적 증상 | tunnel 내부에서 mask가 끊기거나 벽/케이블/조명 flare에 반응한다. |
| 가능한 원인 | 저조도, motion blur, high ISO noise, flare, tunnel wall texture가 학습 분포와 다르다. |
| 영향 모듈 | illumination router, lowlight model, runtime quality |
| 현재 완화책 | lowlight model routing, CLAHE/gamma fallback, fail-closed |
| 권장 수정 | tunnel-specific low-light augmentation과 tunnel hard negative 학습을 추가한다. |
| 추가 라벨링 | 필요. tunnel frame의 ego corridor 및 false positive structure label이 필요하다. |

## 9. Pole / Structure Occlusion

| 항목 | 내용 |
|---|---|
| 시각적 증상 | 전신주, 신호기, 기둥, 케이블 구조물이 rail mask와 연결되어 path가 휘거나 끊긴다. |
| 가능한 원인 | vertical occluder가 mask component에 합쳐지고, connected component 기반 후보가 이를 하나의 rail-like object로 본다. |
| 영향 모듈 | mask post-processing, component candidate selector |
| 현재 완화책 | fragmented mask detection, component filtering |
| 권장 수정 | vertical structure cleanup 또는 occlusion-aware morphology를 추가한다. |
| 추가 라벨링 | 선택적 필요. occluder class label이 있으면 도움이 된다. |

## 10. Platform / Wall Edge Confusion

| 항목 | 내용 |
|---|---|
| 시각적 증상 | 플랫폼 경계, 터널 벽, 콘크리트 edge를 rail-like path로 오인한다. |
| 가능한 원인 | 길고 직선적인 구조가 rail centerline과 비슷한 image cue를 만든다. |
| 영향 모듈 | segmentation model, rail geometry prior, candidate selector |
| 현재 완화책 | fail-closed visualization, dynamic safety gate |
| 권장 수정 | hard negative 학습과 rail-pair geometry check를 도입한다. |
| 추가 라벨링 | 필요. wall/platform false positive region을 hard negative로 수집해야 한다. |

## 11. 분석 결론

현재 가장 중요한 실패 축은 단일 프레임 검출 오류보다 temporal identity 오류이다. 따라서 다음 개선은 model fine-tuning만으로 끝나지 않고, HardCase-v2 라벨링, rail-pair geometry, safe reacquisition, fail-closed evaluation을 함께 포함해야 한다.
