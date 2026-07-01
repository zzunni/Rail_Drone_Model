# LATRack 실험 요약

## 1. 범위

이 문서는 현재 저장소의 로그와 문서에서 확인 가능한 LATRack 실험 결과를 요약한다. 확인 가능한 수치는 `outputs/logs/` 아래 summary JSON 및 CSV에서 집계된 값이다. 정확한 실행 옵션이나 threshold 값이 로그만으로 복원되지 않는 경우는 `확인 필요`로 표시한다.

## 2. 데이터와 모델

| 항목 | 경로 | 확인된 규모 |
|---|---|---:|
| 기본 rail segmentation dataset | `data/processed/yolo_railseg_v1` | 890 images |
| ego-track hard-case dataset | `data/processed/yolo_ego_track_v1` | 41 images |
| low-light ego-track dataset | `data/processed/yolo_ego_track_lowlight_v1` | 137 images |
| hard-case image pool | `data/hard_cases/images` | 42 images |
| normal ego-track model | `runs/seg/ego_track_yolo_v1/weights/last.pt` | 확인 필요 |
| low-light ego-track model | `runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt` | 확인 필요 |

## 3. Stable v1.0 Full LRF Batch

Stable v1.0은 track identity memory, target lock, predictive hold를 기본값으로 사용하지 않는 기준선이다. 주요 구성은 illumination routing, normal/low-light ego-track model routing, runtime quality, temporal filtering, rail geometry prior, fail-closed visualization이다.

집계 대상: `outputs/logs/lrf_full_stable_v1`, `test_*` 로그 제외.

| 지표 | 값 |
|---|---:|
| total frames | 13,180 |
| accepted rate | 0.7708 |
| no valid track rate | 0.2300 |
| hold previous rate | 0.2093 |
| lost rate | 0.0170 |
| mean FPS | 12.6091 |
| mean quality score | 0.7243 |

### Stable v1.0 Per-Video

| video | frames | accepted | no valid | hold | lost | fps | quality |
|---|---:|---:|---:|---:|---:|---:|---:|
| DJI_20260326102148_0005_D | 3,939 | 0.8533 | 0.1475 | 0.1297 | 0.0152 | 13.7172 | 0.8150 |
| DJI_20260403163824_0034_D | 2,248 | 0.5173 | 0.4844 | 0.4186 | 0.0560 | 12.6369 | 0.4234 |
| DJI_20260423143306_0057_D | 2,108 | 0.8416 | 0.1584 | 0.1561 | 0.0009 | 12.7280 | 0.8198 |
| DJI_20260423144353_0060_D | 753 | 0.9960 | 0.0040 | 0.0040 | 0.0000 | 13.9083 | 0.9705 |
| DJI_20260429143513_0074_D | 1,112 | 0.7878 | 0.2122 | 0.2086 | 0.0000 | 11.8291 | 0.7230 |
| DJI_20260429150141_0080_D | 3,020 | 0.7401 | 0.2609 | 0.2457 | 0.0119 | 11.0235 | 0.7022 |

0034 영상은 stable v1.0에서도 가장 어려운 구간으로 보인다. no valid rate와 hold previous rate가 모두 높아, mask/model 품질 문제와 temporal reacquisition 문제가 함께 나타나는 것으로 해석된다.

## 4. Dynamic Corridor Tuning e00-e07

집계 대상: `outputs/logs/single_dynamic_corridor_tuning_e00_base`부터 `e07`까지. 대상 영상은 `DJI_20260326102148_0005_D`로 확인된다. 각 실험의 정확한 threshold 변경값은 로그 이름과 summary만으로 완전히 복원되지 않아 확인 필요이다.

| experiment | accepted | no valid | switch suspected | corridor reject | mean overlap | bottom overlap | bottom jump |
|---|---:|---:|---:|---:|---:|---:|---:|
| e00 base | 0.8543 | 0.1462 | 0.0028 | 0.0023 | 0.9985 | 0.9974 | 0.0051 |
| e01 | 0.8543 | 0.1462 | 0.0028 | 0.0023 | 0.9985 | 0.9975 | 0.0051 |
| e02 | 0.8543 | 0.1462 | 0.0028 | 0.0023 | 0.9985 | 0.9975 | 0.0050 |
| e03 | 0.8528 | 0.1475 | 0.0046 | 0.0041 | 0.9967 | 0.9954 | 0.0054 |
| e04 | 0.8543 | 0.1462 | 0.0028 | 0.0023 | 0.9985 | 0.9974 | 0.0051 |
| e05 | 0.8545 | 0.1457 | 0.0038 | 0.0033 | 0.9988 | 0.9978 | 0.0051 |
| e06 | 0.8520 | 0.1488 | 0.0020 | 0.0020 | 0.9991 | 0.9988 | 0.0049 |
| e07 | 0.8555 | 0.1452 | 0.0028 | 0.0023 | 0.9985 | 0.9974 | 0.0052 |

해석: e07은 accepted rate와 no valid rate 기준으로 가장 공격적인 성능을 보이지만, e06은 overlap과 bottom jump 측면에서 더 보수적인 안정성을 보인다. 단일 영상 결과이므로 전체 LRF batch로 일반화하기 전 추가 검증이 필요하다.

## 5. Dynamic Corridor 계열 단일 영상 비교

대상 영상: `DJI_20260326102148_0005_D`.

| experiment | accepted | no valid | hold | lost | quality | dynamic available | corridor reject | drift confirmed | lockout reject | safety reject |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dynamic corridor v1 | 0.8543 | 0.1462 | 0.1264 | 0.0152 | 0.8163 | 0.8566 | 0.0023 | 확인 필요 | 확인 필요 | 확인 필요 |
| drift guard v1 | 0.8479 | 0.1523 | 0.1247 | 0.0175 | 0.8176 | 0.8507 | 0.0071 | 21 | 확인 필요 | 확인 필요 |
| lockout v1 | 0.8517 | 0.1485 | 0.1236 | 0.0160 | 0.8187 | 0.8512 | 0.0069 | 3 | 0.0043 | 확인 필요 |
| safety gate v1 | 0.8327 | 0.1678 | 0.1170 | 0.0160 | 0.8223 | 0.8500 | 0.0211 | 8 | 0.0152 | 0.0320 |

해석: safety gate는 accepted rate를 낮추지만, unsafe active path를 줄이는 방향으로 동작한다. 이는 fail-closed 목적과 일치한다. 성능 비교에서는 accepted rate만 볼 것이 아니라 wrong active path 억제와 no valid track 증가의 trade-off를 함께 봐야 한다.

## 6. Safety Gate Full LRF Batch

집계 대상: `outputs/logs/lrf_full_safety_gate_v1`, `test_*` 로그 제외.

| 지표 | 값 |
|---|---:|
| total frames | 13,180 |
| accepted rate | 0.7213 |
| no valid track rate | 0.2788 |
| hold previous rate | 0.1769 |
| lost rate | 0.0196 |
| mean FPS | 12.6800 |
| mean quality score | 0.7410 |
| dynamic corridor available rate | 0.7517 |
| dynamic safety gate reject rate | 0.0788 |
| dynamic active blocked rate | 0.0414 |

### Safety Gate Per-Video

| video | frames | accepted | no valid | hold | lost | safety reject | active blocked | quality |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DJI_20260326102148_0005_D | 3,939 | 0.8327 | 0.1678 | 0.1170 | 0.0160 | 0.0320 | 0.0218 | 0.8223 |
| DJI_20260403163824_0034_D | 2,248 | 0.4093 | 0.5907 | 0.3594 | 0.0654 | 0.1584 | 0.0698 | 0.4451 |
| DJI_20260423143306_0057_D | 2,108 | 0.8363 | 0.1637 | 0.1423 | 0.0009 | 0.0194 | 0.0057 | 0.8270 |
| DJI_20260423144353_0060_D | 753 | 0.9960 | 0.0040 | 0.0040 | 0.0000 | 0.0000 | 0.0000 | 0.9705 |
| DJI_20260429143513_0074_D | 1,112 | 0.7257 | 0.2743 | 0.1547 | 0.0000 | 0.1178 | 0.0719 | 0.7559 |
| DJI_20260429150141_0080_D | 3,020 | 0.6579 | 0.3421 | 0.1944 | 0.0152 | 0.1272 | 0.0695 | 0.7323 |

해석: safety gate는 0034, 0074, 0080처럼 어려운 영상에서 active path를 더 많이 숨긴다. 이는 성능 저하처럼 보일 수 있으나, 잘못된 track을 확신 있게 표시하지 않는 safety objective와 연결된다.

## 7. 대표 실행 명령

Stable v1.0 실행 패턴:

```powershell
python scripts/run_latrack_runtime.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source <video_or_folder> `
  --out <output_path> `
  --log-csv <log_csv> `
  --mode adaptive `
  --fallback true
```

Dynamic safety candidate 실행 패턴:

```powershell
python scripts/run_latrack_runtime_dynamic_corridor.py `
  --normal-weights runs/seg/ego_track_yolo_v1/weights/last.pt `
  --lowlight-weights runs/seg/ego_track_yolo_lowlight_v1_ft/weights/last.pt `
  --source <video_or_folder> `
  --out <output_path> `
  --log-csv <log_csv> `
  --mode adaptive `
  --fallback true
```

정확한 dynamic corridor 옵션명과 threshold 옵션은 현재 실행 스크립트 상태 확인이 필요하다.

## 8. 결론

Stable v1.0은 baseline으로 사용할 수 있는 가장 안정적인 기준선이다. Safety gate 계열은 accepted rate를 낮추는 대신 unsafe active path 표시를 줄이는 방향의 실험적 후보이다. 다음 단계에서는 HardCase-v2 label과 정량 GT 기반 평가가 필요하다.
