# 좌심실 내강·심근·좌심방 다중 클래스 분할

[프로젝트 개요](../README.md) · [마스크 생성 코드](../prepare_multiclass4.py) · [모델과 학습 코드](../train_multiclass4.py) · [결과 모음](../results/)

기존 좌심실 내강 분할에서 사용한 환자 분할과 영상을 유지한다. 원본 정답에서 배경 0, 좌심실 내강 1, 좌심실 심근 2, 좌심방 3을 복원한다. 다중 클래스 모델은 새로 초기화한다.

## 1. 마스크 생성

[WSL 및 환자 분할 준비](../early400/README.md)를 마친 뒤 저장소 루트에서 실행한다. 기존 이진 마스크에서 심근과 좌심방을 복원할 수 없으므로 원본 `*_gt.nii.gz`가 필요하다.

```bash
python early400/prepare_split_wsl.py --check
python prepare_multiclass4.py
```

- 원본 경로가 다르면 `--raw /원본/database_nifti`를 지정한다. 미리보기가 필요 없으면 `--no-preview`를 붙인다.
- `camus_400_50_50/multiclass4/complete.json`이 있으면 생성이 끝난 상태다. 기존 폴더를 덮어쓰지 않으므로 바로 학습으로 넘어간다. 중단된 폴더는 이름을 바꾼 뒤 재시도한다.
- `multiclass4/index.html`에서 조건, 분할, 환자를 선택하면 2CH·4CH의 ED·ES 입력과 정답을 비교할 수 있다. 미리보기는 로컬에서만 사용한다.

각 조건에 `train_masks.npy`, `val_masks.npy`, `test_masks.npy`와 `manifest.csv`를 저장한다. 영상은 기존 배열을 읽는다. 훈련 마스크에는 원본과 같은 크기 조정·패딩, 기록된 각도의 최근접 보간 회전만 적용한다. 밝기·대비와 블러는 영상에만 적용한다.

### 실제 전처리 검사 결과

| 조건 | 훈련 LV 일치 | 검증 LV 일치 | 테스트 LV 일치 | 경계 접촉 장수 (훈련 / 검증 / 테스트) |
|---|---:|---:|---:|---:|
| Baseline | 1,600/1,600 | 200/200 | 200/200 | 29 / 4 / 0 |
| Aug1 | 1,600/1,600 | 200/200 | 200/200 | 30 / 4 / 0 |
| Aug2 | 1,600/1,600 | 200/200 | 200/200 | 30 / 4 / 0 |
| Aug3 | 1,600/1,600 | 200/200 | 200/200 | 30 / 4 / 0 |

실제 생성 로그에서 12개 배열 모두 심근과 좌심방이 모든 프레임에 존재했다. LV 일치는 새 마스크의 클래스 1과 기존 이진 정답 간 픽셀 일치다. 경계 접촉은 한 구조 이상이 가장자리에 닿았다는 뜻이다. 잘림 여부는 `touches_border=1`인 행과 원본을 대조해야 한다.

## 2. 8차 · 좌심실 내강 기준 학습

[8차 코드](../train_multiclass4_lv.py) · [검증 및 테스트 결과](../results/)

훈련 손실은 기존 방식과 동일하다. 검증 LV Dice가 5회 연속 개선되지 않으면 학습을 종료하고 LV 최고 에폭의 가중치를 사용한다. 아래 명령은 저장소 루트에서 실행한다.

```bash
python train_multiclass4_lv.py --dataset all
python train_multiclass4_lv.py --test --dataset aug2 --model unet
```

출력 경로는 `camus_400_50_50/multiclass_lv_runs/`다. 검증 결과는 `validation.csv`, 선정 모델의 테스트 점수는 `test.csv`와 `aug2/unet/test_groups.csv`에 저장된다. 훈련 기록이 있는 PC에서 Matplotlib을 설치하고 `python results/curves_lv.py`를 실행하면 같은 결과 폴더에 `learning_curves.png`가 생성된다. 훈련·검증 평균과 검증 LV를 구분해 표시한다.

## 3. 세 구조 평균 기준 학습

```bash
# Baseline에서 U-Net, Attention U-Net 순서로 학습
python train_multiclass4.py

# 네 조건 모두 학습. 이미 완료된 모델은 불러와서 검증
python train_multiclass4.py --dataset all

# 특정 조합만 실행하는 예
python train_multiclass4.py --dataset aug3 --model attention
```

`--dataset`은 baseline, aug1, aug2, aug3, all을 지원한다. `--model`은 unet, attention, both를 지원한다. GPU 없이 실행하려면 `--cpu`를 사용한다. 학습이 중단되면 같은 명령을 다시 실행한다. 설정 및 데이터가 일치해야 마지막 완료 에폭부터 재개한다.

| 항목 | 공통 설정 |
|---|---|
| 네트워크 | 4단계 U-Net, 채널 32 → 64 → 128 → 256 → 512. Attention 버전은 6차와 같은 네 개의 게이트 사용 |
| 입력과 정답 | 영상 [B, 1, 256, 256], 정답 [B, 256, 256], 출력 [B, 4, 256, 256] |
| 학습 | 시드 42, 배치 8, Adam, 초기 학습률 0.0003, 가중치 감쇠 0, GPU에서 AMP |
| 스케줄 | CosineAnnealingLR, T_max 30, 최소 학습률 0.00001 |
| 손실 | 배경 포함 Cross Entropy 0.5 + 전경 세 구조의 Soft Dice Loss 0.5 |
| 선택 | 최대 30에폭, 검증 평균 Dice가 5회 연속 개선되지 않으면 종료 |

## 4. 평균 기준 실험의 검증과 테스트 구분

예측은 픽셀별 최대 로짓의 클래스 번호로 결정한다. 구조별로 영상 Dice를 평균하고, LV·심근·좌심방 세 평균에 동일한 가중치를 준다. 정답과 예측이 모두 비어 있는 구조는 해당 프레임의 평균 집계에서 제외한다. 이진 모델과 비교할 때는 같은 환자와 단면의 **LV Dice**를 사용한다.

먼저 `camus_400_50_50/multiclass_runs/validation.csv`를 확인한다. 평가할 모델을 검증 결과로 선택한 후 해당 조합 하나만 테스트한다. 다음은 Baseline U-Net을 선택했을 때의 예시다.

```bash
python train_multiclass4.py --test --dataset baseline --model unet
```

| 결과 경로 (multiclass_runs 기준) | 내용 |
|---|---|
| `validation.csv`, `test.csv` | 각각 검증과 별도 테스트에서 완료한 조합의 점수 |
| `조건/모델/history.csv` | 학습·검증 손실과 Dice, 구조별 검증 Dice |
| `조건/모델/model.pt`, `last.pt` | 최적 모델, 재개용 체크포인트 |
| `조건/모델/val_groups.csv`, `val_frames.csv` | 단면·시점별 평균 및 영상별 점수 |
| `조건/모델/val_pred.npy`, `val_lowest.png` | 예측 마스크와 단면·시점별 최저 점수 사례 |

테스트 결과는 같은 위치에 `test_` 접두어로 저장된다. 공개 공유 시에는 집계 결과만 사용한다.
