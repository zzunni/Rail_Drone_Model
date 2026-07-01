# LATRack 향후 개발 계획

## 1. 우선순위 개요

향후 개발은 단순히 accepted frame 수를 늘리는 방향보다, wrong active path를 줄이고 ego-track identity를 보존하는 방향으로 진행해야 한다. 우선순위는 다음과 같다.

1. HardCase-v2
2. Model fine-tuning
3. Rail-pair centerline extractor
4. Safety-aware reacquisition gate
5. Tunnel low-light routing
6. Occlusion-aware cleanup
7. Quantitative evaluation protocol

## 2. HardCase-v2

| 항목 | 내용 |
|---|---|
| 목표 | 현재 실패 유형을 체계적으로 수집하고 ego-track corridor GT를 확장한다. |
| 필요성 | multi-track switch, gradual drift, tunnel confusion, side-view failure는 현재 데이터만으로 충분히 설명되지 않는다. |
| 구현 작업 | 실패 clip 추출, frame sampling, Label Studio task 생성, ego corridor polygon labeling, failure tag schema 정리 |
| 성공 기준 | 최소 수백 장 규모의 hard-case ego corridor label 구축, failure tag별 샘플 수 확보 |
| 위험 | 라벨 기준이 흔들리면 모델이 ego-track과 generic rail을 다시 혼동할 수 있다. |

권장 failure tags:

- `multi_track_switch`
- `gradual_drift`
- `wrong_reacquisition`
- `side_view`
- `one_sided_mask`
- `tunnel_lowlight`
- `occlusion_pole`
- `platform_wall_edge`

## 3. Model Fine-Tuning

| 항목 | 내용 |
|---|---|
| 목표 | normal ego-track model과 low-light ego-track model을 hard-case 중심으로 보강한다. |
| 필요성 | 후처리만으로는 잘못된 mask 자체를 복구하기 어렵다. |
| 구현 작업 | HardCase-v2를 YOLO segmentation format으로 변환, normal/low-light split 구성, hard negative 추가, validation set 고정 |
| 성공 기준 | difficult video에서 no valid rate를 크게 늘리지 않으면서 wrong path 사례 감소 |
| 위험 | 작은 hard-case dataset에 과적합하면 일반 daytime scene 성능이 떨어질 수 있다. |

주의: stable default normal model은 `runs/seg/ego_track_yolo_v1/weights/last.pt` 기준으로 유지한다. 새로운 모델을 default로 바꾸려면 전체 LRF batch 비교가 필요하다.

## 4. Rail-Pair Centerline Extractor

| 항목 | 내용 |
|---|---|
| 목표 | corridor centerline이 한쪽 rail 또는 platform edge로 끌리는 문제를 줄인다. |
| 필요성 | row-anchor median만으로는 one-sided mask와 rail-pair corridor를 구분하기 어렵다. |
| 구현 작업 | mask width profile, left/right boundary extraction, rail-pair symmetry, bottom corridor width consistency 계산 |
| 성공 기준 | one-sided mask와 wall/platform edge false positive reject 증가 |
| 위험 | 실제 side-view에서는 좌우 대칭성이 약해질 수 있으므로 view-angle tolerant rule이 필요하다. |

핵심 아이디어:

```text
left_x(y), right_x(y) <- mask boundary
center_x(y) = (left_x(y) + right_x(y)) / 2
width(y) = right_x(y) - left_x(y)
```

width가 지나치게 작거나 한쪽 boundary만 존재하면 active path 후보로 사용하지 않는다.

## 5. Safety-Aware Reacquisition Gate

| 항목 | 내용 |
|---|---|
| 목표 | lost 이후 잘못된 track으로 복귀하는 문제를 줄인다. |
| 필요성 | wrong reacquisition은 단순 순간 오류보다 위험하다. 사용자는 다시 나타난 path를 신뢰할 가능성이 높다. |
| 구현 작업 | `lost`, `searching`, `relocalizing`, `tracking` 상태를 명확히 분리하고, 재획득 후보에 별도 safety gate 적용 |
| 성공 기준 | lost 이후 active path 복귀 frame에서 identity overlap과 bottom overlap이 안정적으로 유지 |
| 위험 | gate가 너무 보수적이면 active path 복귀가 늦어지고 no valid rate가 증가한다. |

권장 조건:

- 일정 frame 이상 안정적으로 같은 후보가 관측됨
- trusted anchor 또는 dynamic corridor와 충분한 overlap
- bottom jump가 작음
- mask quality와 centerline quality가 모두 threshold 이상
- rail-pair check 통과

## 6. Tunnel Low-Light Routing

| 항목 | 내용 |
|---|---|
| 목표 | tunnel, 야간, 그림자 장면에서 normal/low-light model 선택을 더 안정화한다. |
| 필요성 | mean brightness만으로는 tunnel wall, flare, 부분 조명 장면을 충분히 구분하기 어렵다. |
| 구현 작업 | illumination score에 texture, contrast distribution, local darkness, temporal uncertainty 추가 |
| 성공 기준 | tunnel 구간에서 fallback 과사용 감소, low-light model 선택 안정성 증가 |
| 위험 | routing feature가 복잡해지면 model switching이 불안정해질 수 있다. |

현재 lowlight score:

```text
lowlight_score =
    0.4 * (1 - mean_y / 255)
  + 0.4 * dark_ratio
  + 0.2 * (1 - contrast_score)
```

추가 후보:

- local dark patch ratio
- flare/highlight ratio
- tunnel likelihood
- model uncertainty trend

## 7. Occlusion-Aware Cleanup

| 항목 | 내용 |
|---|---|
| 목표 | pole, signal, cable, wall structure가 rail mask와 합쳐지는 문제를 줄인다. |
| 필요성 | vertical occluder는 connected component와 centerline extraction을 동시에 오염시킨다. |
| 구현 작업 | vertical structure detection, morphology split, narrow component removal, temporal occlusion handling |
| 성공 기준 | occlusion 구간에서 path zigzag와 sudden curvature 증가 감소 |
| 위험 | 실제 rail-like vertical perspective cue를 잘못 제거할 수 있다. |

후처리 예시:

```text
detect tall-narrow structures
remove or split vertical occluder regions
recompute connected components
extract centerline from cleaned rail corridor
```

정확한 rule은 영상 기반 검증이 필요하다.

## 8. Quantitative Evaluation Protocol

| 항목 | 내용 |
|---|---|
| 목표 | runtime 로그 기반 평가를 GT 기반 연구 평가로 확장한다. |
| 필요성 | accepted rate만으로는 wrong active path 여부를 판단할 수 없다. |
| 구현 작업 | frame-level GT corridor, active path correctness label, failure tag별 metric 정의 |
| 성공 기준 | stable v1.0과 safety candidate를 같은 기준으로 비교 가능 |
| 위험 | GT 구축 비용이 크고, ego-track 정의가 장면별로 모호할 수 있다. |

권장 metric:

- active path availability
- wrong active path rate
- no valid track rate
- hold previous rate
- lost rate
- ego corridor IoU
- centerline mean distance
- bottom anchor error
- identity switch count
- reacquisition correctness

## 9. 개발 순서 제안

1. HardCase-v2 label schema 확정
2. 실패 clip에서 frame sampling
3. GT corridor 및 failure tag 라벨링
4. baseline stable v1.0 재평가
5. rail-pair extractor prototype
6. model fine-tuning
7. safety-aware reacquisition gate
8. full LRF batch 비교
9. 논문용 ablation table 구성

## 10. 결론

LATRack의 다음 단계는 더 많은 기능을 빠르게 붙이는 것이 아니라, ego-track identity를 기준으로 데이터, 모델, 후처리, 평가를 정렬하는 것이다. 특히 HardCase-v2와 safety-aware reacquisition gate는 wrong active path를 줄이는 데 직접적으로 연결되는 우선 작업이다.
