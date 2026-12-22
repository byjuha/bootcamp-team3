**Attention U-Net**

* 구성요소
1. Encoder	: 이미지 특징 추출 및 압축
2. Bottleneck : 깊은 수준의 특징 학습
3. Decoder : 압축된 특징을 복원
4. Skip Connection :  Encoder의 특징을 Decoder로 전달
5. Attention Gate	: 중요한 영역의 특징 강조
6. ConvBlock : 합성곱을 통한 특징 추출

* U-net과의 차이점 
U-Net : 인코더에서 추출한 특징을 skip connection으로 디코터에 전달
attention U-Net : 이 과정에서 중요한 특징을 강조하고 중요하지 않은 특징은 억제

* 학습 과정
1. Train 데이터 불러오기
2. Attention U-Net에 이미지 입력
3. 예측 결과 생성
4. GT Mask와 예측 결과 비교
5. Loss 계산  -BCEWithLogitsLoss와 Soft Dice Loss를 결합한 형태 (L = 0.5 L_{BCE} + 0.5 L_{Dice})
6. Backpropagation
7. 가중치 업데이트
8. Validation Dice 계산
9. 최적 모델 저장

* 사용한 학습 설정
Optimizer : Adam
Learning Rate : 0.0003
Batch Size : 8
Epoch : 최대 30
Scheduler : CosineAnnealingLR
Minimum LR : 0.00001
Weight Decay : 0
Loss : BCE 0.5 + Soft Dice 0.5
Threshold : 0.5
Early Stopping : Patience 5

* 학습 결과
최적 에포크 : 14
Validation dice : 0.93801
Test : 0.93353

* 개선
(1) Learning Rate 변경 ( 기존 0.0003 -> 변경 후 0.0001 )
결과
최적 에포크 4
validation dice : 0.92633
Test : 0.93917

(2) Weight Decay변경 ( 기존 0-> 변경 후 0.0001)
결과
최적 에포크 10
Validation Dice : 0.94021
test : 0.93380

(3) LOSS 비율 바꾸기 ( 1. BCE 0.3, Soft Dice 0.7 / 2. BCE 0.7, Soft Dice 0.3 )
결과
Validation Dice : 0.93708
Validation Dice : 93945

 * 파일 구성
 text
attention_unet/
├── README.md
├── train_attention.py
├── unet.py
└── models/
    └── attention_unet.py

* 최종 모델 성능
| Metric | Score |
|---|---:|
| Validation Mean Dice | 0.94021 |
| Test Mean Dice | 0.93380 |
    
- `models/attention_unet.py`: Attention U-Net 모델 및 Attention Gate 구현
- `train_attention.py`: 학습 및 검증 코드
- `unet.py`: Loss Function 및 Dice Metric 구현



