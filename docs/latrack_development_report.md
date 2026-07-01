# LATRack 개발 보고서

## 1. 프로젝트 개요

LATRack: Low-light Adaptive Track Tracking for railway drone inspection은 철도 점검 드론 영상에서 ego-track corridor와 centerline을 안정적으로 추정하기 위한 perception-level 연구 프로토타입이다. 이 프로젝트의 목표는 단순히 "레일이 보이는 영역"을 segmentation하는 것이 아니라, 드론이 현재 따라가야 하는 주행 기준 선로를 다중 후보 중에서 안정적으로 선택하고, 그 중심 경로를 시간적으로 일관되게 유지하는 것이다.

철도 환경은 구조적으로 강한 기하학을 갖지만, 실제 드론 영상에서는 다음과 같은 조건 때문에 단순 rail segmentation만으로는 충분하지 않다.

- 여러 개의 평행 선로가 동시에 보이는 multi-track 장면
- 터널, 야간, 그림자, 노출 저하로 인한 low-light 장면
- 드론이 선로 중심이 아니라 측면에서 촬영하는 off-center / side-view 장면
- 플랫폼, 콘크리트 경계, 벽면, 케이블, 자갈, 전신주, 구조물이 rail mask와 혼동되는 장면
- 일시적 검출 실패 이후 wrong reacquisition이 발생하는 장면
- 불완전한 mask에서 centerline이 한쪽 rail 또는 비선로 구조물 쪽으로 휘는 장면

따라서 LATRack의 핵심 문제 정의는 다음과 같다.

> 입력 영상에서 rail/ego-track 후보 mask를 얻고, 후보 centerline을 추출한 뒤, 현재 따라가야 할 ego-track corridor를 fail-closed 정책 아래 안정적으로 표시한다.

여기서 fail-closed 정책은 중요하다. 시스템이 확신하지 못할 때는 잘못된 active path를 그리는 것보다 active path를 숨기는 것이 더 안전하다는 원칙이다. 본 프로젝트는 자율 비행 제어 또는 실제 드론 제어를 구현한 것이 아니라, perception-level track corridor 및 centerline tracking 연구 프로토타입이다.

## 2. 데이터 및 모델 구성

기본 rail segmentation 모델은 890장의 rail segmentation 데이터를 기반으로 구축되었고, 기존 파이프라인이 실패하는 hard-case 41개를 선별하여 ego-track corridor 라벨을 추가 구축하였다. 이후 저조도 augmentation을 통해 137장의 low-light ego-track 학습 세트를 구성하였다.

저장소에서 확인된 데이터 구성은 다음과 같다.

| 데이터셋 | 경로 | 확인된 구성 |
|---|---|---:|
| railseg baseline | `data/processed/yolo_railseg_v1` | train 400, val 254, test 236 images, 총 890 images |
| ego-track hard-case | `data/processed/yolo_ego_track_v1` | train 32, val 4, test 5 images, 총 41 images |
| low-light ego-track | `data/processed/yolo_ego_track_lowlight_v1` | train 128, val 4, test 5 images, 총 137 images |
| hard-case source images | `data/hard_cases/images` | 42 images 확인 |
| Label Studio ego labels | `data/hard_cases/labels/ego_track_labels_labelstudio.json` | 존재 여부 확인 필요 |
| LRF raw videos | `data/videos/lrf_raw` | 개별 영상 수 확인 필요 |

중요한 모델 경로는 다음과 같다.

| 모델 | 경로 | 사용 목적 |
|---|---|---|
| Normal ego-track model | `runs/seg/ego_track_yolo_v1/weights/last.pt` | 일반 조도 ego-track segmentation |
| Low-light ego-track model | `runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt` | 저조도/터널 대응 fine-tuned 모델 |
| Original railseg baseline | `runs/seg/railseg_yolo_v1_single_gpu/weights/best.pt` | 초기 rail segmentation baseline |

중요한 점은 시스템이 41장의 hard-case만으로 전체 모델을 학습한 것이 아니라는 것이다. 890장의 rail segmentation baseline이 먼저 구축되었고, 이후 기존 파이프라인 실패 사례를 hard-case ego-track adaptation set으로 정리하였다. 41개 ego-track 라벨은 전체 모델 기반을 대체하는 데이터가 아니라, "현재 따라가야 하는 선로 corridor"라는 더 엄격한 task를 정의하기 위한 curated adaptation/evaluation set으로 이해해야 한다.

## 3. 개발 단계별 상세 이력

### Step 1. Basic YOLO rail segmentation and mask extraction

* 인지한 문제: railway scene에서 rail 영역을 먼저 안정적으로 mask로 얻어야 centerline, corridor, obstacle-relative reasoning이 가능하다.
* 해결 아이디어: Roboflow 기반 rail segmentation 데이터를 YOLO segmentation 형식으로 준비하고 baseline segmentation 모델을 구축한다.
* 사용한 알고리즘 / 수학적 방법: instance/semantic mask를 YOLO segmentation polygon 형식으로 변환하고, inference 결과의 최고 confidence mask를 선택한다.
* 구현 파일: `scripts/inspect_datasets.py`, `scripts/preview_coco_masks.py`, `src/latrack/coco_utils.py`, `src/latrack/semantic_mask_utils.py`, 관련 학습/평가 스크립트는 확인 필요.
* 실험 방법: COCO/semantic mask preview, YOLO segmentation inference, predicted mask 기반 centerline 평가.
* 결과: `data/processed/yolo_railseg_v1`에 890장 규모 데이터 구성 확인.
* 한계 및 다음 단계: rail 전체 segmentation은 ego-track 선택 문제를 직접 해결하지 못한다.

### Step 2. Centerline extraction from segmentation mask

* 인지한 문제: mask는 드론 navigation에 직접 쓰기 어렵고, centerline path 표현이 필요하다.
* 해결 아이디어: mask를 row-wise anchor로 샘플링하여 각 y-band의 median x를 centerline point로 사용한다.
* 사용한 알고리즘 / 수학적 방법: row anchor sampling, connected pixel median, binary mask cleanup.
* 구현 파일: `src/latrack/centerline.py`, `scripts/preview_centerlines_from_coco.py`, `docs/step2_centerline_extraction.md`.
* 실험 방법: COCO/semantic mask에서 centerline preview 생성 및 정성 평가.
* 결과: mask-to-centerline 기본 파이프라인 구축.
* 한계 및 다음 단계: multi-track mask가 하나로 합쳐질 경우 median centerline이 잘못된 중간 영역 또는 옆 선로로 이동할 수 있다.

### Step 3. Runtime quality evaluation

* 인지한 문제: 모든 segmentation 결과를 동일하게 신뢰하면 tiny mask, huge mask, fragmented mask, bottom support 없는 mask가 active path로 표시될 수 있다.
* 해결 아이디어: mask quality와 centerline quality를 독립적으로 평가하여 신뢰도를 산출한다.
* 사용한 알고리즘 / 수학적 방법: area ratio, connected components, largest component ratio, vertical extent, bottom support, center-bottom distance, zigzag/curvature score.
* 구현 파일: `src/latrack/runtime_quality.py`, `scripts/test_runtime_quality.py`, `docs/step2_runtime_quality.md`.
* 실험 방법: YOLO prediction mask에 대해 quality CSV와 preview 생성.
* 결과: 신뢰도 기반 filtering 및 fallback 판단 기준 확보.
* 한계 및 다음 단계: quality score만으로는 "올바른 ego-track인지"를 보장하지 못한다.

### Step 4. Illumination router and low-light preprocessing

* 인지한 문제: 저조도/터널에서는 normal model의 segmentation 안정성이 떨어질 수 있다.
* 해결 아이디어: 입력 frame의 Y-channel 통계를 기반으로 normal/lowlight routing을 수행한다.
* 사용한 알고리즘 / 수학적 방법: YCrCb 변환, mean Y, std Y, dark ratio, bright ratio, contrast score, lowlight score, hysteresis.
* 구현 파일: `src/latrack/illumination_router.py`, `scripts/test_illumination_router.py`, `docs/step1_illumination_router.md`.
* 실험 방법: 이미지/비디오 source에서 illumination stats CSV 생성.
* 결과: adaptive runtime에서 normal/lowlight 모델 선택 기반 마련.
* 한계 및 다음 단계: 저조도 판단이 항상 scene semantics와 일치하지는 않는다. 터널 벽면/케이블 혼동은 별도 처리 필요.

### Step 5. Adaptive normal/lowlight runtime

* 인지한 문제: 단일 모델로 normal daylight와 tunnel/low-light를 모두 안정적으로 처리하기 어렵다.
* 해결 아이디어: illumination router가 normal ego-track model과 low-light ego-track model을 선택하고, 필요 시 conservative fallback을 수행한다.
* 사용한 알고리즘 / 수학적 방법: frame-wise routing, hysteresis, CLAHE/gamma preprocessing, fallback candidate comparison.
* 구현 파일: `scripts/run_latrack_runtime.py`, `docs/step3_adaptive_runtime.md`, `docs/adaptive_latrack_runtime.md`.
* 실험 방법: LRF 영상 및 hard-case image folder runtime 실행.
* 결과: stable runtime의 기반이 됨.
* 한계 및 다음 단계: routing은 조도 문제를 줄이지만 multi-track identity 문제는 직접 해결하지 않는다.

### Step 6. Temporal path filter

* 인지한 문제: frame 단위 centerline 선택은 갑작스러운 jump, zigzag, 측면 rail switch에 취약하다.
* 해결 아이디어: 이전 filtered centerline과 velocity를 사용하여 현재 expected path를 예측하고 innovation을 제한한다.
* 사용한 알고리즘 / 수학적 방법: physics-constrained prediction, innovation norm, bottom jump, zigzag/curvature reject, hold_previous/lost state.
* 구현 파일: `src/latrack/temporal_path_filter.py`, `docs/step_temporal_path_filter.md`.
* 실험 방법: LRF smoke/full runs에서 accepted/hold/lost rate 확인.
* 결과: abrupt jump 억제 및 fail-closed 상태 도입.
* 한계 및 다음 단계: gradual drift는 각 frame의 변화량이 작아 temporal gate만으로 잡기 어렵다.

### Step 7. Fail-closed visualization policy

* 인지한 문제: 불확실한 경로가 화면에 노란 active path로 그려지면 실제 성능보다 안전해 보이는 오해를 만든다.
* 해결 아이디어: 최종 active driving path는 하나의 solid yellow line으로 제한하고, uncertain/lost/searching 상태에서는 active path를 그리지 않는다.
* 사용한 알고리즘 / 수학적 방법: display policy gate, `final_path_drawn`, `active_path_valid`, `num_active_paths_drawn`.
* 구현 파일: `scripts/run_latrack_runtime.py`, `docs/step_visualization_policy.md`.
* 실험 방법: runtime output video 시각 검토 및 CSV `display_status` 확인.
* 결과: uncertain state에서 no active path 표시 가능.
* 한계 및 다음 단계: fail-closed는 잘못된 표시를 줄이지만, reacquisition 자체를 개선하지는 않는다.

### Step 8. Candidate component selector

* 인지한 문제: YOLO mask 안에는 여러 connected components가 있을 수 있고, 가장 큰 mask가 항상 ego-track은 아니다.
* 해결 아이디어: mask를 connected components로 분해하고 각 component별 centerline/quality/geometry score를 계산한다.
* 사용한 알고리즘 / 수학적 방법: connected-component split, component area filtering, bottom support, vertical extent, centerline quality, temporal window score.
* 구현 파일: `src/latrack/track_candidate_selector.py`, `docs/step_track_candidate_selector.md`.
* 실험 방법: component별 candidate score/reject reason 로그 분석.
* 결과: 다중 mask 후보 처리와 near-valid 후보 진단 가능.
* 한계 및 다음 단계: 유효 component가 adjacent rail일 경우 여전히 wrong candidate가 될 수 있다.

### Step 9. Candidate recovery and polynomial centerline fitting

* 인지한 문제: 부분 mask 또는 noisy mask에서 raw median centerline이 zigzag하거나 끊긴다.
* 해결 아이디어: row anchor points에서 outlier를 제거하고 polynomial fitting으로 smooth centerline을 복원한다.
* 사용한 알고리즘 / 수학적 방법: MAD 기반 outlier removal, polynomial fitting, fit residual score.
* 구현 파일: `src/latrack/track_candidate_selector.py`, `docs/step_candidate_recovery.md`.
* 실험 방법: candidate recovery full LRF runs.
* 결과: partial mask에서도 centerline 복원 성능 향상.
* 한계 및 다음 단계: 잘못된 component를 smooth하게 복원하면 오히려 안정적인 wrong path가 될 수 있다.

### Step 10. Conservative fallback optimization

* 인지한 문제: fallback을 너무 자주 쓰면 model switching/preprocessing이 오히려 불안정성을 만든다.
* 해결 아이디어: conservative fallback policy를 도입하여 low-light 또는 no-detection/near-invalid 상황에서만 제한적으로 fallback한다.
* 사용한 알고리즘 / 수학적 방법: fallback-policy none/conservative/full, max fallback attempts, CLAHE/gamma/emergency model attempt.
* 구현 파일: `scripts/run_latrack_runtime.py`.
* 실험 방법: full LRF runtime에서 fps, valid path rate, reject reason 비교.
* 결과: stable v1.0 구성의 일부로 채택.
* 한계 및 다음 단계: fallback은 detector robustness 개선이지 track identity 보장은 아니다.

### Step 11. Rail Geometry Predictor / Predictive Rail Prior

* 인지한 문제: 단순 temporal filter는 영상 내 rail geometry 구조를 충분히 활용하지 못한다.
* 해결 아이디어: 최근 accepted centerline history로 rail prior를 예측하고 candidate가 prior와 크게 다르면 reject/penalty를 적용한다.
* 사용한 알고리즘 / 수학적 방법: polynomial rail prior, prediction confidence decay, candidate-prior distance, bottom prediction distance, angle/curvature difference.
* 구현 파일: `src/latrack/rail_geometry_predictor.py`, `docs/step_rail_geometry_predictor.md`.
* 실험 방법: `outputs/logs/lrf_full_rail_prior` 계열 실험.
* 결과: stable v1.0의 핵심 안정화 요소로 채택.
* 한계 및 다음 단계: rail prior도 accepted path가 오염되면 잘못된 geometry를 따라갈 수 있다.

### Step 12. Track Identity Memory

* 인지한 문제: track selection은 단기 geometry뿐 아니라 "이전에 따라가던 ego-track" identity를 유지해야 한다.
* 해결 아이디어: accepted centerline memory와 candidate overlap을 비교하여 identity switch를 억제한다.
* 사용한 알고리즘 / 수학적 방법: memory overlap, bottom overlap, bottom identity jump, switch confirmation.
* 구현 파일: `src/latrack/track_identity_memory.py`, `docs/step_track_identity_memory.md`.
* 실험 방법: single identity memory runs.
* 결과: 일부 abrupt switch 억제 가능.
* 한계 및 다음 단계: image-coordinate memory는 드론 이동에 따라 stale해질 수 있다.

### Step 13. Target-Locked Identity experiment

* 인지한 문제: identity memory만으로 lost/relocalizing 이후 adjacent track 재초기화를 막기 어렵다.
* 해결 아이디어: 최초 accepted ego-track을 long-term target으로 lock하고 이후 후보가 target과 충분히 맞을 때만 허용한다.
* 사용한 알고리즘 / 수학적 방법: long-term target centerline, target overlap, bottom target overlap, bottom jump gate.
* 구현 파일: `src/latrack/track_identity_memory.py`, `src/latrack/track_candidate_selector.py`, `scripts/run_latrack_runtime.py`, `docs/step_target_locked_identity.md`.
* 실험 방법: LRF single runs.
* 결과: target switch 억제 의도는 타당했으나, 드론 영상에서는 image-coordinate target이 stale해질 수 있음.
* 한계 및 다음 단계: 장기 target lock은 off-center camera motion에서 올바른 후보까지 reject할 수 있어 stable v1.0에서는 제외.

### Step 14. Target-Locked Predictive Hold experiment

* 인지한 문제: 검출이 끊긴 구간에서 바로 lost 처리하면 영상이 불안정해 보인다.
* 해결 아이디어: target lock이 안정적일 때 짧은 기간 예측 path를 hold한다.
* 사용한 알고리즘 / 수학적 방법: last accepted centerline velocity propagation, hold confidence decay, rail prior propagation.
* 구현 파일: `docs/step_target_locked_predictive_hold.md`, 관련 runtime patch 여부 확인 필요.
* 실험 방법: single predictive hold runs.
* 결과: temporary loss 완화 가능성이 있으나, 잘못된 hold는 active path 오해를 만들 수 있음.
* 한계 및 다음 단계: stable v1.0에서는 predictive hold 제외.

### Step 15. Stable v1.0 decision

* 인지한 문제: target lock, predictive hold 등 aggressive identity 기능은 일부 장면에서 오히려 위험한 확신을 만들 수 있다.
* 해결 아이디어: 보수적이고 검증된 요소만 stable로 정의한다.
* 사용한 알고리즘 / 수학적 방법: illumination routing, conservative fallback, component selector, runtime quality, temporal physics filter, rail prior, fail-closed visualization.
* 구현 파일: `scripts/run_latrack_runtime.py`.
* 실험 방법: `outputs/logs/lrf_full_stable_v1` batch evaluation.
* 결과: 6개 주요 LRF 영상 기준 weighted accepted_rate 0.7708, no_valid_track_rate 0.2300, mean_fps 12.6091 확인.
* 한계 및 다음 단계: multi-track gradual drift와 wrong reacquisition은 여전히 남음.

### Step 16. Dynamic Corridor Gate v1

* 인지한 문제: temporal filter와 rail prior만으로 gradual adjacent-track drift를 완전히 억제하기 어렵다.
* 해결 아이디어: 최근 accepted centerline의 motion으로 dynamic corridor를 만들고, corridor 밖 후보를 switch로 의심한다.
* 사용한 알고리즘 / 수학적 방법: velocity EMA, predicted centerline, row-wise corridor width, corridor overlap, bottom overlap, pending switch confirmation.
* 구현 파일: `src/latrack/dynamic_corridor_gate.py`, `scripts/run_latrack_runtime_dynamic_corridor.py`, `docs/step_dynamic_corridor_gate.md`.
* 실험 방법: `outputs/logs/single_dynamic_corridor_v1`.
* 결과: single test에서 accepted_rate 0.8543, dynamic_switch_suspected_rate 0.0028, dynamic_corridor_reject_rate 0.0023.
* 한계 및 다음 단계: corridor가 accepted path를 따라 업데이트되어 gradual drift를 따라갈 수 있음.

### Step 17. Dynamic Corridor threshold tuning e00~e07

* 인지한 문제: dynamic corridor v1이 abrupt switch는 감지하지만 gradual drift에는 약하다.
* 해결 아이디어: velocity cap, velocity smoothing, corridor width, overlap threshold, bottom guard, confirmation length, rail prior strictness를 조정한다.
* 사용한 알고리즘 / 수학적 방법: threshold sweep.
* 구현 파일: `scripts/run_latrack_runtime_dynamic_corridor.py` 설정값 변경 실험.
* 실험 방법: `outputs/logs/single_dynamic_corridor_tuning_e00_base` ~ `e07`.
* 결과: e00~e07에서 accepted_rate는 약 0.8520~0.8555, dynamic_switch_suspected_rate는 약 0.0020~0.0046 범위로 큰 변화가 없었다.
* 한계 및 다음 단계: 단순 threshold tuning으로는 누적 drift를 잡기 어렵다는 결론.

### Step 18. Trusted Anchor + Cumulative Drift Guard

* 인지한 문제: accepted path를 corridor 기준으로 계속 갱신하면 잘못된 path가 trusted reference를 오염시킨다.
* 해결 아이디어: displayed path와 trusted corridor anchor를 분리하고, trusted anchor는 안전 후보에서만 갱신한다.
* 사용한 알고리즘 / 수학적 방법: trusted update condition, bottom/mean offset, cumulative drift window, direction consistency, anchor freeze.
* 구현 파일: `src/latrack/dynamic_corridor_gate.py`, `scripts/run_latrack_runtime_dynamic_corridor.py`, `docs/step_dynamic_corridor_gate.md`.
* 실험 방법: `outputs/logs/single_dynamic_corridor_drift_guard_v1`.
* 결과: single test에서 dynamic_drift_suspected_rate 0.0069, dynamic_drift_confirmed_count 21, anchor_frozen_rate 0.0211 확인.
* 한계 및 다음 단계: drift frame은 reject되지만 persistent lockout이 없으면 flicker 후 재수락 가능.

### Step 19. Drift Lockout + Safe Reacquire

* 인지한 문제: drift confirmed 이후에도 같은 adjacent-track 후보가 몇 프레임 뒤 다시 accepted될 수 있다.
* 해결 아이디어: drift confirmed 이후 lockout state에 들어가고, safe candidate가 연속 확인될 때만 release한다.
* 사용한 알고리즘 / 수학적 방법: drift lockout, safe reacquire confirmation, same-direction rejection, active block.
* 구현 파일: `src/latrack/dynamic_corridor_gate.py`, `scripts/run_latrack_runtime_dynamic_corridor.py`, `docs/step_dynamic_corridor_gate.md`.
* 실험 방법: `outputs/logs/single_dynamic_corridor_lockout_v1`.
* 결과: single test에서 dynamic_drift_lockout_rate 0.0053, dynamic_lockout_reject_rate 0.0043.
* 한계 및 다음 단계: lockout state만으로도 final active path gate가 충분하지 않은 구간이 확인됨.

### Step 20. Runtime Safety Gate

* 인지한 문제: `trusted_update_allowed=False`가 anchor update는 막지만 final path 출력 자체를 막지는 못했다.
* 해결 아이디어: dynamic corridor score를 final active path acceptance 앞의 hard safety gate로 사용한다.
* 사용한 알고리즘 / 수학적 방법: large absolute offset reject, trusted-disallowed large offset reject, confirmed switch reject, active block, recently unstable unavailable guard.
* 구현 파일: `src/latrack/dynamic_corridor_gate.py`, `scripts/run_latrack_runtime_dynamic_corridor.py`, `docs/step_dynamic_corridor_gate.md`.
* 실험 방법: `outputs/logs/single_dynamic_corridor_safety_gate_v1`, `outputs/logs/lrf_full_safety_gate_v1`.
* 결과: single test accepted_rate 0.8327, dynamic_safety_gate_reject_rate 0.0320. Full batch weighted accepted_rate 0.7213, dynamic_safety_gate_reject_rate 0.0788.
* 한계 및 다음 단계: safety gate는 unsafe active path를 줄이는 대신 active path 표시율을 낮춘다. 진짜 개선을 위해서는 데이터/모델/재획득 gate가 필요하다.

### Step 21. Full LRF batch evaluation

* 인지한 문제: 단일 영상 기준 개선이 전체 LRF 영상에 일반화되는지 확인해야 한다.
* 해결 아이디어: stable v1.0과 safety gate v1을 동일 LRF batch에서 비교한다.
* 사용한 알고리즘 / 수학적 방법: summary JSON 및 CSV display_status aggregation.
* 구현 파일: 실험 output logs.
* 실험 방법: `outputs/logs/lrf_full_stable_v1`, `outputs/logs/lrf_full_safety_gate_v1`.
* 결과: stable v1.0 full batch weighted accepted_rate 0.7708, safety gate v1 weighted accepted_rate 0.7213. Safety gate는 active path를 더 보수적으로 표시한다.
* 한계 및 다음 단계: quantitative correctness label이 없는 LRF full video에서는 "표시율"이 "정확도"를 의미하지 않는다. frame-level ego-track correctness annotation 필요.

### Step 22. Remaining failure cases and transition to hard-case dataset v2

* 인지한 문제: 남은 오류는 algorithm-only threshold 조정으로 해결하기 어렵다.
* 해결 아이디어: failure pattern을 hard-case v2로 수집하고, ego-track model fine-tuning 및 rail-pair-aware extraction을 병행한다.
* 사용한 알고리즘 / 수학적 방법: hard-case mining, manual labeling, one-sided mask rejection, platform/wall-edge rejection, safety-aware reacquisition gate.
* 구현 파일: 향후 구현 필요.
* 실험 방법: 실패 frame/clip 단위 annotation 및 ablation evaluation protocol 구축.
* 결과: 확인 필요.
* 한계 및 다음 단계: HardCase-v2 dataset 구축이 우선순위 1.

## 4. 수학적/알고리즘적 핵심 정리

### 4.1 Low-light score

입력 BGR frame을 YCrCb로 변환하고 luminance channel \(Y\)를 사용한다.

$$
\text{contrast} = \text{clip}\left(\frac{\sigma_Y}{64}, 0, 1\right)
$$

$$
\text{lowlight\_score} =
0.4\left(1 - \frac{\mu_Y}{255}\right)
+ 0.4 \cdot \text{dark\_ratio}
+ 0.2(1 - \text{contrast})
$$

여기서 \(\text{dark\_ratio}\)는 \(Y < 50\) pixel 비율이다.

### 4.2 Mask quality

Mask quality는 다음 지표를 결합한다.

- area ratio: \(A_m / (HW)\)
- connected components count
- largest component ratio
- vertical extent ratio
- bottom support ratio
- center-bottom distance

이 지표는 no mask, tiny mask, huge mask, fragmented mask, low vertical extent, no bottom support를 감지한다.

### 4.3 Row-anchor centerline representation

Centerline은 고정 개수 \(K\)개의 row anchor point로 표현한다.

$$
C_t = \{p_{t,1}, p_{t,2}, ..., p_{t,K}\}, \quad p_{t,k} = (x_{t,k}, y_{t,k})
$$

각 row band에서 mask pixel의 median \(x\)를 사용하며, 후보 비교를 위해 같은 \(y\)-anchor로 interpolation한다.

### 4.4 Temporal path filter

이전 filtered path와 velocity로 현재 path를 예측한다.

$$
\hat{C}_t = C_{t-1} + V_{t-1}
$$

$$
V_t = C_t - C_{t-1}
$$

Mean innovation은 다음과 같이 정의할 수 있다.

$$
D_\text{innovation} =
\frac{1}{KW}\sum_{k=1}^{K}|x_{t,k} - \hat{x}_{t,k}|
$$

Bottom jump는 하단 anchor에서의 normalized displacement이다.

$$
D_\text{bottom} = \frac{|x_{t,K} - \hat{x}_{t,K}|}{W}
$$

Filter는 innovation, bottom jump, zigzag, curvature가 threshold를 넘으면 update하지 않고 suspect/hold/lost 상태로 이동한다.

### 4.5 Zigzag and curvature score

Zigzag는 인접 anchor 간 \(x\) 변화량의 불안정성을 본다.

$$
\Delta x_k = x_{k+1} - x_k
$$

Curvature는 second difference로 근사한다.

$$
\kappa_k \approx |x_{k-1} - 2x_k + x_{k+1}|
$$

### 4.6 EMA update

일반 smoothing은 다음과 같이 쓸 수 있다.

$$
C^\text{smooth}_t = \alpha C^\text{smooth}_{t-1} + (1-\alpha)C_t
$$

Temporal filter에서는 quality와 innovation에 따라 update gain을 제한한다.

### 4.7 Polynomial centerline fitting

Raw anchor point에서 outlier를 제거한 뒤 \(x=f(y)\) 형태로 polynomial fitting을 수행한다.

$$
x = a_0 + a_1 y + a_2 y^2
$$

Residual이 큰 후보는 high fit residual로 reject 또는 penalty를 받는다.

### 4.8 Connected-component candidate selection

Mask를 connected components로 분리하고 각 component를 별도 candidate로 평가한다.

$$
S_i = w_g S^\text{geometry}_i + w_c S^\text{centerline}_i + w_t S^\text{temporal}_i + w_p S^\text{confidence}_i
$$

Reject reason이 없는 후보 중 total score가 가장 높은 candidate가 선택된다.

### 4.9 Rail geometry prior

최근 accepted centerline history를 기반으로 rail prior를 예측하고 candidate와 prior 간 거리, angle, curvature 차이를 계산한다.

$$
D_\text{prior} =
\frac{1}{KW}\sum_{k=1}^{K}|x^{candidate}_{k} - x^{prior}_{k}|
$$

Prior confidence는 시간에 따라 decay하며, prior가 available할 때만 gating에 사용한다.

### 4.10 Identity/memory overlap

Identity memory overlap은 candidate와 memory centerline의 row-wise distance를 corridor width로 정규화하여 계산한다.

$$
O = \frac{1}{K}\sum_{k=1}^{K}\exp\left(-\frac{1}{2}\left(\frac{|x^c_k-x^m_k|}{w_k}\right)^2\right)
$$

장기 target lock은 실험되었으나 drone image-coordinate drift 때문에 stable version에서는 제외되었다.

### 4.11 Trusted anchor and cumulative drift

Dynamic corridor v1.1에서는 displayed path와 trusted anchor를 분리한다.

$$
\hat{C}_t = C^\text{anchor}_t + V^\text{EMA}_t
$$

Candidate offset은 trusted anchor 또는 predicted corridor 기준으로 계산한다.

$$
o^\text{bottom}_t = \frac{x^\text{candidate}_{bottom} - x^\text{anchor}_{bottom}}{W}
$$

최근 window에서 누적 drift를 계산한다.

$$
\Delta o^\text{bottom} = o^\text{bottom}_t - o^\text{bottom}_{t-n}
$$

Drift direction consistency는 최근 offset sign 중 dominant sign 비율이다.

### 4.12 Safety gate rejection logic

Safety gate는 scoring이 아니라 final active path 직전의 hard gate이다. 다음 조건 중 하나가 만족되면 active path를 fail-closed한다.

- trusted update disallowed + large offset
- large absolute offset from trusted anchor
- confirmed switch
- confirmed cumulative drift
- active block after switch/drift
- corridor unavailable after recent instability

### 4.13 Fail-closed policy

시스템이 uncertain, searching, hold_previous, lost, safety gate reject 상태일 때는 active yellow path를 그리지 않는다. 노란 선은 최종 승인된 active driving path 하나만 의미한다.

## 5. 실험 결과 요약

### 5.1 Full LRF stable v1.0 batch

`outputs/logs/lrf_full_stable_v1`의 6개 주요 LRF 영상 summary를 frame 수로 가중 평균하였다. `test_*` 파일은 중복 가능성이 있어 제외하였다.

| 항목 | 값 |
|---|---:|
| 총 frame 수 | 13,180 |
| accepted_rate | 0.7708 |
| no_valid_track_rate | 0.2300 |
| hold_previous_rate | 0.2093 |
| lost_rate | 0.0170 |
| mean_fps | 12.6091 |
| mean_quality_score | 0.7243 |

### 5.2 Full LRF safety gate v1 batch

`outputs/logs/lrf_full_safety_gate_v1`의 6개 주요 LRF 영상 summary를 frame 수로 가중 평균하였다.

| 항목 | 값 |
|---|---:|
| 총 frame 수 | 13,180 |
| accepted_rate | 0.7213 |
| no_valid_track_rate | 0.2788 |
| hold_previous_rate | 0.1769 |
| lost_rate | 0.0196 |
| mean_fps | 12.6800 |
| mean_quality_score | 0.7410 |
| dynamic_corridor_available_rate | 0.7517 |
| dynamic_safety_gate_reject_rate | 0.0788 |
| dynamic_active_blocked_rate | 0.0414 |

해석: safety gate는 stable v1.0 대비 active path 표시율을 낮추고, unsafe 후보를 fail-closed로 돌리는 경향을 보인다. 단, 이 수치는 표시율/상태율이며 실제 ego-track correctness label이 아니므로 정확도라고 해석하면 안 된다.

### 5.3 Single dynamic corridor experiment sequence

대상 로그는 `DJI_20260326102148_0005_D` single-video 기준이다.

| 실험 | accepted_rate | no_valid_track_rate | dynamic reject/safety 지표 | 해석 |
|---|---:|---:|---:|---|
| dynamic corridor v1 | 0.8543 | 0.1462 | dynamic_corridor_reject_rate 0.0023 | abrupt switch 일부 감지 |
| drift guard v1 | 0.8479 | 0.1523 | drift_suspected_rate 0.0069, drift_confirmed_count 21 | cumulative drift 감지 시작 |
| lockout v1 | 0.8517 | 0.1485 | drift_lockout_rate 0.0053, lockout_reject_rate 0.0043 | persistent lockout 도입 |
| safety gate v1 | 0.8327 | 0.1678 | safety_gate_reject_rate 0.0320, active_blocked_rate 0.0218 | final output hard gate 강화 |

### 5.4 e00~e07 threshold tuning

| 실험 | accepted_rate | switch_suspected_rate | corridor_reject_rate | mean overlap |
|---|---:|---:|---:|---:|
| e00 base | 0.8543 | 0.0028 | 0.0023 | 0.9985 |
| e01 velocity cap | 0.8543 | 0.0028 | 0.0023 | 0.9985 |
| e02 velocity smooth | 0.8543 | 0.0028 | 0.0023 | 0.9985 |
| e03 narrow width | 0.8528 | 0.0046 | 0.0041 | 0.9967 |
| e04 overlap strict | 0.8543 | 0.0028 | 0.0023 | 0.9985 |
| e05 bottom guard | 0.8545 | 0.0038 | 0.0033 | 0.9988 |
| e06 confirm longer | 0.8520 | 0.0020 | 0.0020 | 0.9991 |
| e07 rail prior strict | 0.8555 | 0.0028 | 0.0023 | 0.9985 |

결론: e00~e07은 큰 구조적 변화를 만들지 못했다. Gradual drift 문제는 단순 threshold tuning이 아니라 trusted anchor, lockout, safety gate 같은 상태 기반 gate가 필요했다.

## 6. 주요 실패 사례 분석

### 6.1 Adjacent-track drift in multi-track outdoor scenes

* 증상: active path가 옆 선로로 조금씩 이동한다.
* 원인 추정: multi-track mask 후보 간 geometry가 비슷하고, temporal 변화량이 작아 drift로 감지하기 어렵다.
* 현재 완화: rail prior, dynamic corridor, trusted anchor, safety gate.
* 남은 한계: correctness label 없이 정량적 drift 검증이 어렵다.
* 제안: hard-case v2에서 adjacent-track drift 구간을 frame-level로 라벨링.

### 6.2 Wrong reacquisition after HOLD/LOST

* 증상: hold/lost 이후 다른 track candidate가 active path로 재수락된다.
* 원인 추정: 재획득 시 이전 ego-track 기준이 불명확하거나 stale하다.
* 현재 완화: fail-closed, dynamic safety gate, recently unstable unavailable guard.
* 남은 한계: 안전한 reacquire 조건이 아직 충분히 semantic하지 않다.
* 제안: safety-aware reacquisition gate 구현.

### 6.3 Side-view / off-center drone viewpoint causing one-sided mask

* 증상: 한쪽 rail 또는 platform edge만 mask로 잡혀 centerline이 치우친다.
* 원인 추정: 모델이 ego-track corridor 전체가 아니라 visible rail edge 중심으로 예측.
* 현재 완화: bottom support, vertical extent, centerline quality.
* 남은 한계: one-sided mask를 rail-pair 부재로 명시적으로 reject하지 못함.
* 제안: rail-pair-aware centerline extraction.

### 6.4 Platform / concrete edge confusion

* 증상: platform boundary나 concrete edge가 rail corridor처럼 선택된다.
* 원인 추정: 선형 구조물과 rail geometry가 비슷하다.
* 현재 완화: rail prior, candidate quality, fail-closed.
* 남은 한계: semantic class 구분 부족.
* 제안: platform/wall-edge hard negative 추가.

### 6.5 Pole / structure / occlusion merging into mask

* 증상: pole, 시설물, 구조물이 mask와 merge되어 centerline이 왜곡된다.
* 원인 추정: segmentation mask 후처리에서 occlusion-aware cleanup 부족.
* 현재 완화: connected component filtering, polynomial fitting residual.
* 남은 한계: vertical occluder가 rail mask 내부에 붙으면 component split만으로 부족.
* 제안: occlusion-aware morphology / line consistency cleanup.

### 6.6 Tunnel / low-light with normal model routing

* 증상: tunnel/low-light에서 normal model이 선택되거나 low-light model도 wall/cable을 혼동한다.
* 원인 추정: illumination score와 scene semantics의 불일치, tunnel hard-case 부족.
* 현재 완화: illumination router, low-light model, fallback.
* 남은 한계: tunnel-specific confusion unresolved.
* 제안: tunnel low-light hard-case dataset 및 routing feature 확장.

### 6.7 Wall / ballast / cable confusion in tunnel

* 증상: wall edge, cable, ballast line이 track-like path로 보인다.
* 원인 추정: 저조도에서 texture와 rail contrast가 약해짐.
* 현재 완화: runtime quality, rail prior.
* 남은 한계: model-level semantic robustness 부족.
* 제안: low-light/tunnel negative samples 추가.

### 6.8 Centerline distortion when mask is incomplete

* 증상: partial mask에서 centerline이 한쪽으로 휘거나 끊긴다.
* 원인 추정: row median anchor가 mask completeness에 민감하다.
* 현재 완화: polynomial fitting, outlier removal.
* 남은 한계: rail-pair geometry가 없으면 복원 방향을 알기 어렵다.
* 제안: pair-aware fitting 및 confidence-weighted anchor sampling.

## 7. 현재 안정 버전 정의

LATRack-v1.0-stable은 다음 구성으로 정의한다.

- Illumination Router
- Conservative Fallback
- Ego-track YOLO normal/lowlight models
- Component-wise Candidate Selector
- Candidate Recovery
- Runtime Quality Evaluation
- Physics-Constrained Temporal Path Filter
- Rail Geometry Predictor / Rail Prior
- Fail-Closed Visualization

명시적으로 제외된 실험 기능은 다음과 같다.

- track identity memory
- target lock
- predictive hold

제외 이유는 해당 기능들이 일부 조건에서 stale memory 또는 misleading active path를 만들 가능성이 있었기 때문이다.

## 8. 최신 실험 버전 정의

LATRack-v1.1-safety candidate는 다음으로 정의한다.

- LATRack-v1.0-stable 기반
- Dynamic Corridor Gate
- Trusted Anchor
- Cumulative Drift Guard
- Drift Lockout
- Runtime Safety Gate
- planned Safety-Aware Reacquisition Gate

이 버전은 stable이 아니라 safety candidate이다. Active path 표시를 더 보수적으로 만드는 대신, 검출/표시율이 낮아질 수 있다.

## 9. 향후 개발 전략

1. HardCase-v2 dataset construction  
   multi-track drift, wrong reacquisition, side-view, tunnel, platform/wall, pole occlusion을 clip/frame 단위로 수집한다.

2. Ego-track model fine-tuning  
   hard-case corridor label을 사용해 normal ego-track model을 보강한다.

3. Low-light/tunnel hard-case model  
   tunnel-specific hard negative와 low-light augmentation을 추가한다.

4. Rail-pair-aware centerline extraction  
   한쪽 rail edge가 아니라 좌우 rail pair 또는 corridor width consistency를 확인한다.

5. One-sided mask rejection  
   mask width, rail-pair symmetry, bottom corridor support를 결합해 one-sided prediction을 reject한다.

6. Platform/wall-edge rejection  
   platform edge, wall/cable line을 hard negative로 학습 및 후처리한다.

7. Pole/occlusion-aware cleanup  
   vertical occluder와 rail mask merge를 분리하는 morphology/geometry cleanup을 설계한다.

8. Safety-aware reacquisition gate  
   lost 이후 재획득 후보가 trusted anchor, rail pair, corridor geometry, model confidence를 동시에 만족할 때만 active path를 복귀시킨다.

9. Tunnel low-light routing improvement  
   illumination score 외에 tunnel likelihood, texture/contrast distribution, model uncertainty를 routing에 포함한다.

## 10. 결론

LATRack은 단순 rail segmentation에서 출발하여 ego-track corridor 중심의 perception pipeline으로 발전했다. 현재 stable v1.0은 illumination routing, normal/low-light ego-track models, component-wise candidate selection, runtime quality, temporal path filtering, rail geometry prior, fail-closed visualization을 포함한다. 이는 LRF full batch에서 동작 가능한 안정 기준선으로 볼 수 있다.

그러나 multi-track gradual drift, wrong reacquisition, side-view one-sided mask, tunnel wall/cable confusion은 여전히 남아 있다. Dynamic Corridor Gate, Trusted Anchor, Drift Lockout, Runtime Safety Gate는 이러한 문제를 algorithm-side에서 줄이려는 실험적 시도이며, 특히 unsafe active path 표시를 줄이는 데 초점을 둔다.

남은 문제는 알고리즘만으로 해결하기 어렵다. HardCase-v2 dataset 구축, ego-track model fine-tuning, rail-pair-aware centerline extraction, safety-aware reacquisition gate가 다음 단계로 권장된다. 가장 중요한 원칙은 유지되어야 한다. 시스템이 불확실할 때는 active path를 그리지 않아야 한다.
