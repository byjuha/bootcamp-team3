# 박출률 추정 실험

Aug2 다중 클래스 U-Net의 검증 결과를 사용했다. 학습과 시연에는 아래 실험을 다시 실행할 필요가 없다. [현재 평가 코드](../../ef_final/)와 [시연 앱](../../ef_clean_final/)은 별도로 관리한다.

| 검증 조건 | CAMUS 기록 EF 대비 MAE (%p) |
|---|---:|
| 2CH 단일 단면 | 9.3332 |
| 4CH 단일 단면 | 8.3729 |
| 두 단면 Biplane Simpson | 8.2521 |
| 중심축을 포함한 구간으로 너비 측정 | 8.2209 |
| 두 단면 하프 시퀀스와 Robust3 | 7.6161 |

기존 저장소의 데이터 폴더 및 모델 경로를 사용한다. ED·ES 실험에는 검증 예측 배열 val_pred.npy, 프레임 정보 val_frames.csv, 다중 클래스 정답, 검증 영상과 원본 CAMUS가 필요하다. 아래 명령은 저장소 루트에서 실행한다. 결과는 모델 폴더 아래에 저장되므로 재실행 전 기존 실험 결과를 보관한다.

```bash
python experiments/ef/camus_ef_single.py --split val --view both
python experiments/ef/camus_ef.py --split val
python experiments/ef/camus_ef_center.py --split val
python experiments/ef/camus_volume_check.py --split val
python experiments/ef/camus_ef_audit.py --self-test
```

camus_ef_temporal.py는 하프 시퀀스 회귀를 시도한 초기 코드다. 일부 환자에서 시점 인덱스 문제가 있었으므로 50명 검증 결과를 재현하려면 `python ef_final/validate.py --split val`을 사용한다. 이 버전은 ED·ES 영상과 시퀀스 프레임을 대조한다. [검증 결과](../../results/ef_validation.csv) · [테스트 결과](../../results/ef_test.json)
