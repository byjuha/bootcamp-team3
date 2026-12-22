# Attention U-Net for CAMUS

## 1. Overview

CAMUS (Cardiac Acquisitions for Multi-structure Ultrasound Segmentation) 데이터셋을 활용한 좌심실(Left Ventricle) 분할 프로젝트입니다.

기존 U-Net 구조에 Attention Gate를 적용한 Attention U-Net을 구현하고, 심장 초음파 영상에서 좌심실 영역을 분할하는 실험을 진행했습니다.

## 2. Dataset

- Dataset: CAMUS
- Train: 400 patients / 1,600 images
- Validation: 50 patients / 200 images
- Test: 50 patients / 200 images
- Image size: 256 × 256
- Input channel: 1
- Output: Binary segmentation mask

데이터는 환자 단위로 분리하여 Train, Validation, Test 간 환자 중복이 없도록 구성했습니다.

## 3. Model Architecture

**Attention U-Net**

- Encoder: 이미지의 특징 추출
- Bottleneck: 고차원 특징 학습
- Decoder: 공간 해상도 복원 및 분할 결과 생성
- Attention Gate: Skip Connection을 통해 전달되는 특징 중 중요한 영역에 집중

## 4. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 3e-4 |
| Weight Decay | 1e-4 |
| Batch Size | 8 |
| Epochs | Maximum 30 |
| Scheduler | CosineAnnealingLR |
| Minimum Learning Rate | 1e-5 |
| Loss | 0.5 BCE + 0.5 Soft Dice |
| Threshold | 0.5 |
| Base Channels | 32 |

Early Stopping을 적용하여 Validation Dice를 기준으로 최적 모델을 저장했습니다.

## 5. Experimental Results

최종 선택 모델의 성능입니다.

| Metric | Score |
|---|---:|
| Validation Mean Dice | 0.94021 |
| Test Mean Dice | 0.93380 |

### Test Dice by Image Group

| Group | Dice |
|---|---:|
| 2CH_ED | 0.94411 |
| 2CH_ES | 0.91608 |
| 4CH_ED | 0.95010 |
| 4CH_ES | 0.92490 |

## 6. Loss Function

사용한 손실 함수는 BCEWithLogitsLoss와 Soft Dice Loss를 결합한 형태입니다.

\[
L = 0.5 L_{BCE} + 0.5 L_{Dice}
\]

BCE Loss는 픽셀별 분류 오차를 계산하고, Soft Dice Loss는 예측 마스크와 정답 마스크의 겹치는 정도를 학습합니다.

## 7. Files

```text
attention_unet/
├── README.md
├── train_attention.py
├── unet.py
└── models/
    └── attention_unet.py
```

- `models/attention_unet.py`: Attention U-Net 모델 및 Attention Gate 구현
- `train_attention.py`: 학습 및 검증 코드
- `unet.py`: Loss Function 및 Dice Metric 구현

## 8. Notes

- 데이터셋 원본 및 전처리 데이터는 저장소에 포함하지 않습니다.
- 학습된 모델 가중치 파일은 포함하지 않습니다.
- 데이터셋을 준비한 후 학습 스크립트의 데이터 경로를 환경에 맞게 설정해야 합니다.
