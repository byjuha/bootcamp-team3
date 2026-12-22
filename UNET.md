# CAMUS 좌심실 내강 분할 실험

같은 U-Net을 네 번 처음부터 학습한다. 실험마다 훈련 영상 1,800장과 공통 테스트 영상 200장을 사용한다. 검증세트와 조기 종료는 사용하지 않는다. 이 패키지에는 학습 코드가 들어 있으며 실제 환자 데이터와 학습된 가중치는 들어 있지 않다.

## WSL에서 실행

`unet.py`와 `train_unet.py`를 전처리 폴더들이 있는 `C:\bootcamp`에 나란히 둔다. Windows용 Python 대신 PyTorch와 NumPy가 설치된 WSL 가상환경을 사용한다. PyTorch의 `torch.amp.GradScaler`를 지원해야 한다.

```bash
cd /mnt/c/bootcamp
source ~/venv/bin/activate
python train_unet.py --check
```

GPU 이름과 `AMP: True`, 마지막에 `Check OK`가 표시되면 아래 명령으로 본 학습을 시작한다. 검사는 훈련 한 배치로 순전파와 역전파를 수행하고 가중치를 버린다. CUDA가 없으면 검사만 CPU에서 자동 실행할 수 있다.

```bash
python train_unet.py
```

| 실험 | 필요한 폴더 | 훈련 영상 |
|---|---|---|
| baseline | camus_preprocessed | 비율 유지, 중앙 패딩, 0~1 정규화 |
| aug1 | camus_aug1 | 회전 추가 |
| aug2 | camus_aug2_balanced | 밝기·대비 추가 |
| aug3 | camus_aug3_balanced_sigma05 | 가우시안 블러 추가, σ 0.5~1.0 |

각 폴더의 `manifest.csv`, `train_images.npy`, `train_masks.npy`, `test_images.npy`, `test_masks.npy`를 사용한다. 환자 중복, 프레임 순서, 증강 조합별 개수, 테스트 배열의 동일 여부를 검사한다. 훈련 중 추가 증강은 없다.

## 중단과 재개

기본 결과 경로는 `unet_runs/all/`이다. 기존 결과는 덮어쓰지 않는다. 마지막으로 저장된 에폭 다음부터 이어서 실행하려면 아래 명령을 사용한다. 마친 실험의 모델은 그대로 사용한다.

```bash
python train_unet.py --resume
```

폴더가 다른 위치에 있으면 `--root /경로/상위폴더`를 사용한다. 단독 실행은 `python train_unet.py --experiment baseline`으로 가능하다. 실험명은 baseline, aug1, aug2, aug3 중 하나다. 단독 실행도 공통 테스트셋 대조를 위해 baseline 폴더가 필요하다. 별도로 시작한 단독 실행은 전체 실행과 결과 폴더가 다르다. 재개할 때는 앞서 사용한 옵션을 유지한다.

새로 반복할 때는 `--out unet_runs/repeat01`처럼 새 경로를 지정한다. GPU 메모리가 부족하면 다른 GPU 작업을 종료하고 다시 검사한다. CPU 훈련은 `--cpu`로 명시해야 하며 상당한 시간이 걸릴 수 있다.

## 실험 설정

- 한 채널 256×256 영상에서 좌심실 내강을 1로 표시한 이진 마스크를 예측한다. 인코더 채널은 32, 64, 128, 256이며 병목층은 512채널이다. 각 블록은 3×3 합성곱, BatchNorm, ReLU를 두 번 적용한다. 네 번의 MaxPool과 전치 합성곱, 스킵 연결을 사용한다.
- 모델이 반환하는 값은 로짓이다. 손실은 BCEWithLogits와 프레임별 Soft Dice 손실의 평균에 각각 0.5를 곱해 더한다.
- Adam, 초기 학습률 0.0003, weight decay 0, 배치 크기 8, 훈련 셔플 사용, 시드 42, 총 30에폭이다. CosineAnnealingLR은 T_max 30, eta_min 0.00001이며 매 에폭이 끝나면 한 번 갱신한다. 기록한 학습률은 그 에폭에 실제 적용한 값이다.
- 실험마다 동일한 초기 가중치와 동일한 에폭별 셔플 순서를 사용한다. 옵티마이저, 스케줄러, AMP 상태는 각각 새로 시작한다. GPU 종류와 라이브러리 버전에 따라 수치 차이는 생길 수 있다.
- CUDA 훈련은 AMP를 사용한다. 손실과 최종 평가에는 float32를 사용한다. 테스트 점수는 선택한 실험의 학습이 모두 끝난 뒤 30에폭 모델로 계산한다. 테스트 결과를 보고 학습 조건을 바꾸면 독립적인 최종 평가로 해석하기 어렵다.

## 결과 읽기

| 기본 실행의 결과 파일 | 내용 |
|---|---|
| unet_runs/all/comparison.csv | 실험별 2CH ED·ES, 4CH ED·ES, 전체 평균 Dice와 직전 단계 대비 변화량 |
| unet_runs/all/config.json | 설정, PyTorch 버전, 데이터 일치 확인용 해시 |
| unet_runs/all/initial.pt | 모든 실험이 공유하는 초기 가중치 |
| unet_runs/all/각실험/history.csv | 에폭별 학습률, 훈련 손실, 훈련 Dice, 훈련 시간 |
| unet_runs/all/각실험/model.pt | 30에폭 최종 가중치 |
| unet_runs/all/각실험/last.pt | 재개에 필요한 모델, 옵티마이저, 스케줄러, AMP 상태와 훈련 기록 |
| unet_runs/all/각실험/test_dice.csv | 테스트 영상 인덱스, 단면·시점, 프레임별 Dice |

확률이 0.5 이상인 픽셀을 좌심실로 분류한다. 각 프레임에서 Dice = 2×교집합 면적 / (예측 면적 + 정답 면적)을 계산한다. 단면·시점별 50장씩 평균을 내고 전체 200장의 산술평균을 mean_dice로 표시한다. delta_vs_previous가 0.01이면 직전 단계보다 Dice가 0.01 높다는 뜻이다. 훈련 Dice는 각 미니배치를 업데이트하기 직전 값의 에폭 평균이다. 검증 점수는 없으므로 이 기록으로 최적 에폭이나 과적합 여부를 판단할 수 없다.

## 이후 추론에 사용하기

```python
import numpy as np
import torch
from unet import load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model("unet_runs/all/baseline/model.pt", device)
x = np.load("camus_preprocessed/test_images.npy", allow_pickle=False)[:1]
with torch.inference_mode():
    prob = model(torch.from_numpy(x).to(device)).sigmoid()
    mask = (prob >= 0.5).cpu().numpy()[0, 0]
```
