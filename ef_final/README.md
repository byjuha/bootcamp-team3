# 2026 AI 부트캠프 · 3팀

C 드라이브의 bootcamp 폴더에 ef_final 폴더를 놓고 WSL에서 실행합니다.

```bash
cd /mnt/c/bootcamp
source ~/venv/bin/activate
bash ef_final/start.sh
```

http://localhost:8506 에서 검증 환자를 선택하고 분석 시작을 누릅니다. PyTorch, Streamlit, pandas, NumPy, OpenCV, SimpleITK가 설치된 기존 환경을 사용합니다.

기존 camus_400_50_50/multiclass_lv_runs/aug2/unet/model.pt와 data/CAMUS/database_nifti를 사용합니다. 검증 환자 선택에는 multiclass4/baseline의 manifest.csv와 val_masks.npy, camus_preprocessed/val_images.npy가 필요합니다. 검증 EF 표에는 가중치 해시가 일치하는 ef_v2/val/summary.json을 사용합니다.

2CH와 4CH 하프 시퀀스에서 Biplane Simpson으로 용적을 추정한 뒤 Robust3를 적용합니다. 보정은 적용하지 않습니다. 두 시점만으로 계산할 때는 화면에 ED·ES로 표시합니다. 단일 이미지는 분할만 지원합니다. PNG와 JPG에서는 물리적 면적을 제공하지 않습니다.

테스트 Dice와 EF는 기존 실험 집계값입니다. 보정 전후를 비교한 뒤 웹 기본값을 정했습니다. 이 수치는 독립 외부 검증 결과가 아닙니다. 교육용이며 진단에 사용할 수 없습니다.

## 설치 및 실행 순서

저장소 전체를 사용한다. 성능 비교 화면은 상위 results 폴더의 집계 파일을 읽는다. 기존 PyTorch 환경에서 필요한 패키지만 설치한다.

```bash
python -m pip install -r ef_final/requirements.txt
```

가중치가 없는 경우 [다중 클래스 학습](../docs/multiclass.md)에 따라 원본과 마스크를 준비한 뒤 저장소 루트에서 `python train_multiclass4_lv.py --dataset aug2 --model unet`을 실행한다. 재학습 결과는 기존 실험과 달라질 수 있다.

## 박출률 평가 재현

웹 시연만 할 때는 평가를 다시 실행할 필요가 없다. 재현 시 검증 명령이 로컬 ef_v2/val 집계와 보정 파일을 다시 작성하므로 기존 실험 결과를 보존하려면 별도 작업 경로를 사용한다.

```bash
python ef_final/validate.py --split val
python ef_final/run_test.py
```

1. 검증 시 훈련 환자의 전문가 마스크로 계산한 EF와 CAMUS 기록 EF 간 차이의 중앙값을 구한다. 검증 환자 50명으로 계산 방식을 비교한다.
2. 테스트 시 가중치 해시와 환자 분할, 보정값을 확인한다. 같은 환자에서 얻은 보정 전후 예측을 CAMUS 기록 EF와 비교한다. 결과는 모델 폴더의 ef_v2/test 아래 실행 시각별로 저장한다.
3. [검증 결과](../results/ef_validation.csv)와 [테스트 결과](../results/ef_test.json)는 기존 실험 기록이다. 단위는 %p이며 within5는 오차 5%p 이내 환자 수다. 검증표는 로컬 가중치와 일치하는 검증 결과가 있으면 해당 값을 우선 표시한다.

| 테스트 50명 | MAE | 평균 편향 | RMSE | 5%p 이내 |
|---|---:|---:|---:|---:|
| Robust3 | 5.731 | +4.429 | 7.238 | 27명 |
| Robust3 + 보정 | 5.715 | −3.506 | 6.713 | 25명 |

검토 표시 42명도 집계에 포함했다. 보정으로 절대오차가 감소한 환자는 22명, 증가한 환자는 28명이다. 평균 절대오차 변화의 환자 단위 부트스트랩 95% 신뢰구간은 −1.835~+1.699%p였다. 두 방법 모두 목표 MAE 5%p를 넘었으며 웹 분석에는 보정 전 값을 사용한다.
