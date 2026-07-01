# Step 0 현재 LATRack 상태 감사

이 문서는 LATRack 프로젝트의 현재 파일, 데이터셋, 모델 산출물 상태를 확인하기 위한 Step 0 감사 보고서 템플릿이다.

## 목적

Step 0의 목적은 새로운 런타임, 라우터, 학습 스크립트, 추론 스크립트를 추가하기 전에 현재 프로젝트 상태를 먼저 확인하는 것이다.

감사 스크립트:

```bash
python scripts/audit_latrack_state.py
```

감사 결과 JSON:

```text
outputs/logs/latrack_state_audit.json
```

## 확인 대상

- RailSeg 모델 가중치
- Ego-track 모델 가중치
- Low-light ego-track 모델 가중치
- YOLO railseg 데이터셋
- YOLO ego-track 데이터셋
- YOLO low-light ego-track 데이터셋
- hard-case 이미지 및 Label Studio ego-track 라벨
- 핵심 소스 모듈
- 핵심 평가 및 실행 스크립트

## 모델 사용 기준

Normal ego-track 모델 기본값은 다음 가중치를 사용한다.

```text
runs/seg/ego_track_yolo_v1/weights/last.pt
```

Low-light ego-track 모델 기본값은 다음 가중치를 사용한다.

```text
runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt
```

## 경고

다음 가중치는 기본 ego-track 모델로 사용하지 않는다.

```text
runs/seg/ego_track_yolo_v1/weights/best.pt
```

이 파일은 이전 실험에서 신뢰성이 낮은 것으로 확인되었으므로, 기본 실행 경로에서는 `last.pt`를 우선 사용한다.

## 다음 단계

Step 0 감사 결과로 현재 모델, 데이터셋, 라벨, 스크립트 상태가 확인된 뒤에만 다음 단계로 진행한다.

다음 단계는 조도 인식 기반 adaptive runtime 구현이다.

즉, illumination-aware adaptive runtime은 현재 상태 감사가 완료되고 필요한 모델 및 데이터 경로가 확인된 이후에만 구현한다.
