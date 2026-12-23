# CAMUS 좌심실 분할

**[실험 결과 모아보기 · 검증과 테스트 Dice](results/)** · [전체 결과 CSV](results/dice.csv)

[집에서 WSL 환경 설정 및 400/50/50 학습 실행](early400/README.md) · [테스트 결과](early400/test_summary.csv) · [기존 450명 학습](UNET.md)

[6차 Attention U-Net 검증 및 테스트](early400/trial6_results.csv) · [실행 방법](early400/README.md)

[U-Net 개선 실험 1~5차](early400/README.md) · [검증 Dice 비교표](early400/trial_validation.csv)

## 세 모델의 Dice 비교

![기본 U-Net과 두 Attention U-Net의 검증 및 테스트 Dice](docs/camus_dice_pandas.png)

[검증과 테스트 점수 차이 보기](docs/camus_three_models.png) · [팀원 Attention U-Net 실험 기록](attention_unet/README.md)

기본 U-Net은 baseline, 6차 Attention U-Net은 aug3, 팀원 Attention U-Net은 팀원 README의 최종 설정을 사용했다. 그래프는 각 실험의 집계값을 표시한다. 팀원 모델의 평가 환자 명단이 같은지는 확인되지 않았다.

### 같은 영상에서 분할 경계 비교

저장소 루트에서 `python compare_camus.py`를 실행한다. 검증 환자 50명의 2CH·4CH, ED·ES 영상을 사용한다. 다음 가중치가 필요하다.

- 기본 U-Net — `camus_400_50_50/unet_runs/all/baseline/model.pt`
- 6차 Attention U-Net — `camus_400_50_50/unet_runs/trial6_attention_only/aug3/model.pt`
- 팀원 모델(선택) — 저장소 루트의 `team_model.pt` 또는 `--team 경로`로 지정한 최종 가중치

브라우저에서 `camus_400_50_50/compare_val_2.html` 또는 세 모델을 사용한 경우 `compare_val_3.html`을 연다. 정답 경계와 예측, 과분할·누락 영역을 비교할 수 있다. HTML에 환자 영상이 포함되므로 로컬에서만 열람한다.

7차에서는 ES 가중치 1.5를 적용했다. ES 검증 Dice는 93.2252%에서 92.9297%로 하락했다.

## 초기 실험 기록

초기 검증 실험은 `early400/`에서 훈련 400명, 검증 50명, 테스트 50명으로 진행했다. 검증 Dice 기준으로 모델을 선택했고, 최대 30에폭에 조기 종료 대기 횟수는 5회다. 환자 데이터, 가중치, 개별 학습 로그는 포함하지 않는다. 아래는 기존 실험 기록이다.

전체 흐름
camus 데이터셋 다운

베이스라인 데이터셋 256*256 리사이즈
256*256 리사이즈 과정에서 원본영상의 비율이 왜곡되는 현상이 있어서 비율유지+패딩 방식으로 256*256 전처리를 수행.

*개선과정은 순차적으로 중첩해서 적용*
*균등할당방식으로 적용* 증강기법에 따른 성능 변화를 분석하기 위함. 모든 조합이 포함되는것을 보장할 수 있기때문. << 차별화

#개선1 증강 추가
+- 15도 증강 50% (1800장 중 900장 랜덤, 테스트 세트엔 증강 적용 X)

#개선2 밝기, 대비 추가 
하이퍼파라미터 조정
BRIGHTNESS_RANGE = (-0.1, 0.1)  /밝기(중간 정도)
CONTRAST_RANGE = (0.8, 1.2)   /대비 (적당한 대비)
AUGMENT_RATIO = 0.5  /1800장 중 900장 (50%)
SEED = 42  
 

#개선3 가우시안 블러 
하이퍼파라미터 조정
BLUR_RATIO = 0.50 /50%
KERNEL_SIZE = (3, 3)   /커널 조정
SIGMA_RANGE = (0.5, 1.0)     /표준편차 
SEED = 42


*최종 학습용 데이터셋*
실험	폴더명	적용 기법
Baseline	   camus_preprocessed	                        비율 유지 + 패딩
개선 1	   camus_aug1	                                + 회전 ±15°
개선 2	   camus_aug2_balanced	                + 밝기·대비
개선 3	   camus_aug3_balanced_sigma05   	+ 가우시안 블러

*최종 실험 조건*
- 모델 — U-Net
- 학습 — 450명, 1,800장
- 테스트 — 50명, 200장
- 평가 지표 — Dice Score
- 분할 대상 — 좌심실 내강(LV)
- 실험별 동일한 학습 하이퍼파라미터 적용

U-net 하이퍼파라미터 조정작업
-에폭 40 
-배치 크기 8 	메모리와 학습 효율의 균형
-학습률 0.0003 
-옵티마이저 Adam 	Momentum과 RMSProp의 핵심 아이디어 결합
	- 과거 기울기의 방향을 고려
	- 가중치별 업데이트 크기를 적응적으로 조절
	- 초기 학습이 비교적 빠른 편
	- 다양한 딥러닝 모델에서 활용하기 편리함
-손실 함수 BCE + Dice Loss    
BCE Loss : 각 픽셀이 좌심실인지 배경인지 얼마나 정확하게 예측했는지 계산
Dice Loss: 예측한 좌심실 영역과 실제 좌심실 영역이 얼마나 겹치는지 계산

-BCE / Dice Loss 가중치  0.5 두 손실에 동일한 계수 적용 / 평가지표가  Dice이므로 0.3 + 0.7 조합도 고려

-가중치 감쇠 0 검증세트 부재로 사용 안함

-LR Scheduler 
-조기종료 미사용
-임계값 0.5 모델이 출력한 확률값을 실제 정답 마스크와 같은 0 또는 1로 변환하는 기준
-랜덤 시드 42
-서플 True


*U-Net 모델 구조*
하이퍼파라미터	설정값
Input Size	256×256
Input Channel	1
Output Channel	1
Base Channel	32
채널 구성	32 → 64 → 128 → 256 → 512
Depth	4
Kernel Size	3×3
Padding	1
Activation	ReLU
Normalization	BatchNorm
Pooling	MaxPool 2×2
Upsampling	ConvTranspose2d
Dropout	미사용
Output Activation	Sigmoid

최종 U-Net 학습 하이퍼파라미터
하이퍼파라미터	설정값	선정 근거
Epoch	30	충분한 학습 기회 확보 및 실험 조건 통일
Batch Size	8	RTX 4060 8GB 메모리 고려
Learning Rate	0.0003	학습 안정성과 수렴 속도 고려
Optimizer	Adam	가중치별 적응적 업데이트
Loss Function	BCE + Dice Loss	픽셀과 영역 단위 학습 결합
BCE Weight	0.5	픽셀별 분류 오류 반영
Dice Weight	0.5	좌심실 영역의 겹침 반영
Weight Decay	0	추가적인 가중치 규제 미적용
LR Scheduler	CosineAnnealingLR	학습 후반부 세밀한 가중치 조정
T_max	30	전체 학습 기간과 일치
eta_min	0.00001	최소 학습률 설정
Early Stopping	미사용	검증세트 부재
Threshold	0.5	이진 분할 기본 임계값
Random Seed	42	실험 재현성 확보
Shuffle	True	데이터 순서에 따른 편향 완화
AMP	True	GPU 메모리 및 연산 효율 개선
평가 지표	Dice Score	좌심실 분할 영역 일치도 평가

#결과 
baseline test Dice 2CH_ED 0.94291 | 2CH_ES 0.91838 | 4CH_ED 0.94547 | 4CH_ES 0.92647 | mean_dice 0.93331
aug1 test Dice 2CH_ED 0.94392 | 2CH_ES 0.91945 | 4CH_ED 0.94572 | 4CH_ES 0.92770 | mean_dice 0.93420
aug2 test Dice 2CH_ED 0.94293 | 2CH_ES 0.91512 | 4CH_ED 0.94647 | 4CH_ES 0.92953 | mean_dice 0.93351
aug3 test Dice 2CH_ED 0.94308 | 2CH_ES 0.91577 | 4CH_ED 0.94614 | 4CH_ES 0.92851 | mean_dice 0.93338

유의미한 큰 차이가 없음. 검증세트 만들어서 얼리스탑 적용해서 재학습 시켜보기로 함.

#검증세트 추가, 얼리스탑 적용 결과

experiment		epochs_run		best_epoch		2CH_ED	2CH_ES		4CH_ED			4CH_ES			mean_dice			loss
baseline		21			16		0.943638661	0.931825284	0.953958017	0.932678858	0.940525205		0.053728045
01-Aug		17			12		0.946976604	0.929893335	0.951755892	0.930772823	0.939849664		0.058686576
02-Aug		17			12		0.948367276	0.92797455		0.955262071	0.931864288	0.940867046		0.057608767
03-Aug		17			12		0.945418637	0.928754766	0.95260892		0.931937249	0.939679893		0.059133736
	







화질 구별해서 좋은 화질 영상엔 블러 적용해보기(참고_)


#교수님 피드백
텐서보드 연결해서 러닝커브 확인. WNB

*실험 조건*
- GPU — RTX 4060 8GB
- Train — 450명, 1,800장
- Test — 50명, 200장
- Validation — 미사용 방향
- 평가 지표 — Dice Score
- Baseline, 개선 1·2·3 각각 독립 학습
- 동일한 초기 가중치 및 학습 조건 적용
차례대로 데이터셋 Unet 모델에 학습시키고 테스트세트 DIce값 비교 




























AI 활용 부분
-전처리 단계 코드 도움
-개선 과정에서 코드 도움
