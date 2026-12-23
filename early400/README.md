# CAMUS 400/50/50 · 환경 설정과 이진 분할 실행

Windows에 WSL 2와 Ubuntu를 설치한 뒤 Ubuntu 셸에서 실행한다. 기존 Git 저장소가 없는 새 PC 기준이다. C 드라이브의 bootcamp 폴더에 이미 파일이 있다면 빈 경로를 사용한다.

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip unzip
git clone https://github.com/byjuha/bootcamp-team3.git /mnt/c/bootcamp
cd /mnt/c/bootcamp
python3 -m venv ~/venv
source ~/venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

학교에서 사용한 패키지 버전 전체는 기록되지 않았다. 아래는 Python 3.12 및 CUDA 12.8을 지원하는 NVIDIA 드라이버를 사용하는 PC용 설치 예시다. WSL에서 nvidia-smi로 GPU를 먼저 확인한다. 다른 GPU 환경은 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)를 참고한다.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, numpy, SimpleITK, cv2; print(torch.__version__, torch.cuda.is_available())"
```

CPU에서만 실행한다면 위 torch 설치 대신 다음을 실행하고 학습 및 테스트 명령에 --cpu를 붙인다.

```bash
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

원본 영상과 모델 가중치, 환자별 기록은 개인적으로 옮겨야 한다. 저장소에는 코드와 집계 점수만 포함된다. 새 터미널에서는 프로젝트 폴더로 이동하고 가상환경을 다시 활성화한다.

```bash
cd /mnt/c/bootcamp
source ~/venv/bin/activate
```

## 1. 데이터 준비

- 학교에서 camus_400_50_50 폴더 전체를 복사했다면 아래 생성 과정을 건너뛰고 --check만 실행한다. 기존 결과를 보려면 CAMUS_Dice.html을 Chrome 또는 Edge에서 열고 camus_400_50_50 폴더를 선택한다.
- 기존 450명용 camus_preprocessed 폴더만 복사했다면 두 번째 명령부터 실행한다.
- 원본부터 시작하면 data/CAMUS/database_nifti/patient0001 등의 환자 폴더 500개를 준비한다. 기존에 따로 지정한 테스트 ID가 있다면 첫 명령에 --test-ids test_ids.txt를 추가한다.

```bash
python prepare_camus.py
python early400/prepare_split_wsl.py
python early400/prepare_split_wsl.py --check
```

기존 결과가 있으면 다시 생성하지 않는다. 새로 학습하려면 기존 학교 결과를 별도로 보관하고 결과 폴더가 없는 새 작업 경로에서 시작한다. prepare_split_wsl.py는 폴더 이동 없이 저장한다. train_early.py는 검증 함수가 있는 prepare_split.py도 사용하므로 두 파일 모두 유지한다.

| 분할 | 환자 | 영상 | 증강 |
|---|---:|---:|---|
| train | 400 | 1,600 | 모델 조건별 고정 |
| val | 50 | 200 | 없음 |
| test | 50 | 200 | 없음 |

기존 훈련 환자 ID 450개를 정렬하고 시드 42로 검증 환자 50명을 비복원 추출한다. 기존 테스트 환자와 프레임 순서는 유지한다. 각 환자의 2CH ED, 2CH ES, 4CH ED, 4CH ES는 한 분할에 속한다. 환자 목록은 새 폴더 아래 camus_preprocessed/patients.csv에서 확인한다. manifest.csv의 source_split과 source_index는 원본 위치를 가리킨다.

검증·테스트 영상과 마스크는 새 camus_preprocessed 폴더에만 보관하고 네 실험에서 공유한다. 개선 1~3 폴더에는 훈련 데이터만 저장한다. 기존 450명용 증강 폴더를 잘라 쓰면 균등 배정이 달라질 수 있어 400명에 맞춰 새로 배정한다.

| 학습 조건 | 누적 적용 기법 | 훈련 영상 분포 |
|---|---|---|
| baseline | 기존 비율 유지, 패딩, 정규화 | 1,600장 |
| aug1 | 회전 ±15도 이내 | 2조합 × 800장 |
| aug2 | 회전, 밝기 ±0.1과 대비 0.8~1.2 | 4조합 × 400장 |
| aug3 | 회전, 밝기·대비, 가우시안 블러 3×3 및 σ 0.5~1.0 | 8조합 × 200장 |

기법마다 800장에 적용한다. 단계 간 공통 변환은 같은 영상에 같은 값으로 적용한다. 회전 시 마스크에는 최근접 보간을 사용하며 좌심실 마스크가 잘리는 각도를 제외한다. 밝기·대비와 블러는 영상에만 적용한다.

## 2. 학습과 검증

```bash
python early400/train_early.py
```

네 모델은 같은 초기 가중치에서 독립적으로 학습한다. 기존 450명 학습 가중치는 새 검증 환자를 본 적이 있어 사용하지 않는다. 최대 30에폭, 배치 8, Adam, 학습률 0.0003, weight decay 0, CosineAnnealingLR(T_max=30, eta_min=0.00001), BCEWithLogits 0.5와 soft Dice loss 0.5, 임계값 0.5, 시드 42로 설정한다.

에폭마다 eval 모드에서 검증 200장의 개별 Dice를 평균한다. 모든 환자에게 영상이 4장씩 있어 환자별 평균의 평균과 같다. 검증 Dice가 이전 최고값을 초과하면 해당 에폭을 기록한다. 동점이면 먼저 달성한 에폭을 유지한다. 5에폭 연속 최고점을 넘지 못하면 종료한다. 예를 들어 12에폭이 최고점이고 13~17에폭에서 갱신하지 못하면 17에폭에서 멈추고 12에폭의 가중치를 저장한다. 5는 초기 설정이며 최적값으로 검증된 수치는 아니다. 학습을 시작할 때 --patience 옵션으로 변경할 수 있다.

중단된 학습은 다음 명령으로 마지막 완료 에폭부터 이어간다. 처음에 patience를 바꿨다면 같은 옵션을 붙인다.

```bash
python early400/train_early.py --resume
```

## 3. 최종 테스트

검증 결과로 모델 선택과 실험 조건을 확정한 뒤 다음 명령으로 네 모델을 평가한다. 이미 완료된 테스트 결과는 다시 계산하지 않는다.

```bash
python early400/train_early.py --test
```

결과 폴더는 camus_400_50_50/unet_runs/all 이다.

| 파일 | 용도 |
|---|---|
| validation.csv | 모델별 실제 학습 에폭 수, 최적 에폭, 검증 Dice와 손실 |
| comparison.csv | 테스트 단면·시점별 Dice, 평균과 직전 조건 대비 차이 |
| 각 모델의 history.csv | 에폭별 학습·검증 손실과 Dice, 최고점 및 대기 횟수 |
| 각 모델의 model.pt | 검증 Dice 최고 에폭의 모델 가중치 |
| 각 모델의 last.pt | 마지막 완료 에폭과 최적 가중치를 포함한 재개용 체크포인트 |
| 각 모델의 val_dice.csv, test_dice.csv | 환자 ID와 프레임별 점수 |

기존 CAMUS_Dice.html에서 새 테스트 결과를 읽으려면 camus_400_50_50 폴더를 선택한다. 단일 조건만 별도 실행하려면 학습과 테스트 양쪽 명령에 같은 --experiment baseline 등의 옵션을 붙인다.

## 해석 시 주의점

이전 실험에서 같은 테스트 환자의 집계 점수를 이미 확인했다. 이후 조정은 검증 점수만으로 진행하고, 발표에서는 테스트 환자 재사용 사실을 명시한다. 이전 450명 고정 30에폭 실험과는 훈련 인원, 증강 배정, 종료 규칙이 함께 바뀌었다. 조기 종료의 효과만 비교하려면 같은 새 분할과 증강 배정에서 고정 30에폭 모델도 대조군으로 학습해야 한다.

## 4. 추가 실험 1~5차

[검증 결과 전체 보기](trial_validation.csv) · [5차 모델 구현](train_trial5.py)

고정된 400/50/50 분할과 기존 전처리 배열을 사용한다. 각 조건은 최대 30에폭, Patience 10, 배치 8, 시드 42, Adam과 CosineAnnealingLR을 사용한다. 최고 검증 Dice로 에폭을 선택한다. 아래 명령은 저장소 루트에서 실행하며 테스트 점수는 계산하지 않는다.

| 순서 | 비교 조건 | 실행 명령 |
|---|---|---|
| 1 | Aug2 기준 실험 | `python early400/train_early.py --experiment aug2 --patience 10` |
| 2 | Adam 가중치 감쇠 0.0001 | `python early400/train_aug2_wd.py` |
| 3 | BCE 0.3, Soft Dice 0.7 | `python early400/train_aug2_loss.py` |
| 4 | Baseline과 Aug2에서 초기 학습률 0.0003과 0.0001 비교 | `python early400/train_trial4.py` |
| 5 | 두 데이터셋에서 4차의 학습률 0.0003 조건과 Attention U-Net 비교 | `python early400/train_trial5.py` |

모든 스크립트가 이 폴더의 공통 모듈을 사용한다. 저장소 전체를 함께 업데이트한다. 학습 도중 중단된 실험은 같은 명령에 `--resume`을 붙인다. 각 모델은 동일한 공통 레이어 초기값에서 독립적으로 학습하며, 4차의 Aug2 대조군은 조건과 가중치 검사를 통과하면 1차 모델을 재사용한다. 집계 CSV에서도 같은 조건은 한 번만 기록했다. 빈칸은 원본 실행 로그에서 확인하지 못한 값이다.

5차는 기존 U-Net의 네 스킵 연결에 공간 어텐션을 추가했다. 별도 실험인 [attention_unet](../attention_unet/)과는 게이트 구조와 체크포인트 형식이 다르다. 5차 가중치는 `train_trial5.py`의 `load_attention_model`로 읽는다. Aug2에서 검증 Dice가 0.941715에서 0.941916으로 0.0201%p 상승했고, Baseline에서는 0.0312%p 하락했다. 단일 시드의 검증 결과이며 5차 테스트 평가는 아직 수행하지 않았다.

출력은 `camus_400_50_50/unet_runs/` 아래 각 실험의 폴더에 저장한다. 5차는 `trial5_attention/validation.csv`에 점수를 기록한다. 4차 설정과 공통 초기값이 일치하면 `comparison.csv`에 변화량도 기록한다.

### TensorBoard

```bash
python -m pip install tensorboard
python camus_curves.py --run trial5_attention
```

`--run`은 순서대로 `aug2`, `aug2_p10_wd0p0001`, `aug2_p10_bce03_dice07`, `trial4_lr`, `trial5_attention` 중 하나를 지정한다. 생략하면 초기 네 모델의 `all` 기록을 읽는다. 학습 기록이 있는 PC에서 실행하면 `curve_reports/`에 요약과 로그가 생성된다.

## 5. 6차 Attention U-Net 실험

[6차 집계 결과](trial6_results.csv) · [기존 U-Net 테스트 결과](test_summary.csv)

5차 Attention U-Net을 같은 초기 가중치에서 시작해 baseline, aug1, aug2, aug3에 각각 독립적으로 학습했다. 훈련 400명에만 증강을 적용했다. 검증 50명과 테스트 50명은 모든 조건에서 같은 전처리 영상을 사용했다. 학습률은 0.0003, 최대 30에폭, 조기 종료 대기 횟수는 10회다.

1. 저장소 루트에서 `python early400/train_trial6_attention.py`를 실행한다. 재개할 때는 `--resume`을 붙인다. 결과는 `camus_400_50_50/unet_runs/trial6_attention_only/`에 저장한다. 기존 학습 결과가 있으면 이 단계를 건너뛴다.
2. `python early400/test_final_attention.py`는 기록된 aug3 12에폭 모델 전용이다. 검증 점수, 가중치 해시, 데이터 구성을 확인하며 완료된 결과가 있으면 기존 요약을 표시한다. 최초 실행 시 `final_test_aug3/`에 집계표, 프레임별·환자별 Dice와 예측 마스크를 저장한다. `test_dice.csv`의 mask_index는 `pred_masks.npy`의 첫 번째 축 인덱스다. 개별 환자 자료는 로컬에만 보관한다.

검증 평균 Dice는 aug3 0.942737, aug1 0.942536, aug2 0.941916, baseline 0.940168이었다. 검증 1위와 2위 차이는 0.0201%p다. 집계표의 빈칸은 공유된 검증 로그에 단면별 점수가 없음을 뜻한다.

테스트 평균 Dice는 0.931266이었다. 기존 U-Net의 aug3보다 약 0.3346%p 높고 U-Net baseline보다 약 0.3034%p 낮았다. 기존 실험에서 같은 테스트 환자를 평가했고 조기 종료 조건도 달라 이 차이를 어텐션만의 효과로 해석하기 어렵다.

## 6. 7차 ES 손실 가중치 비교

[실행 코드](train_phase_dice.py) · [결과와 변화량](../results/)

```bash
python early400/train_phase_dice.py
```

기본 U-Net과 Baseline 영상에서 조기 종료 대기 횟수를 5회로 맞췄다. ED 가중치는 1로 고정하고 ES 가중치만 1에서 1.5로 바꿨다. 영상별 손실에 가중치를 곱한 뒤 배치 가중치 합으로 나눈다. 검증에는 가중치를 적용하지 않는다.

기존 대조군의 설정과 초기값, 저장 모델 해시가 일치하면 재사용한다. 중단 후에는 `--resume`을 붙인다. 결과는 `camus_400_50_50/unet_runs/phase_dice_es15/comparison.csv`에 저장한다. 이 실험은 테스트를 실행하지 않는다.

## 7. 다중 클래스 확장

세 구조를 함께 분할하려면 [다중 클래스 실행 안내](../docs/multiclass.md)를 따른다. 기존 이진 모델과 같은 영상과 분할을 사용하며 마스크와 모델은 별도로 저장한다.
