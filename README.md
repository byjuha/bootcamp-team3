# CAMUS 심장 초음파 분할

CAMUS 환자 500명의 심장 초음파에서 **좌심실 내강**을 분할하고, U-Net과 Attention U-Net의 성능을 비교했다. 현재는 **좌심실 심근과 좌심방**까지 함께 분할하도록 두 모델을 확장했다.

**[실험 결과 한눈에 보기](results/)** · [이진 Dice CSV](results/dice.csv) · [WSL 설치와 이진 분할](early400/README.md) · [다중 클래스 실행](docs/multiclass.md)

**[발표용 웹 앱 실행](ef_clean_final/)** · [기본 웹 앱 및 평가](ef_final/) · [박출률 검증 결과](results/ef_validation.csv) · [박출률 테스트 결과](results/ef_test.json) · [5-Fold 이진 분할 실험](5_fold/)

웹 앱은 Aug2 다중 클래스 U-Net으로 두 단면의 하프 시퀀스를 분할한다. Biplane Simpson으로 용적을 추정하고 Robust3로 수축기 용적 곡선을 구한다. 보정 전 테스트 MAE는 5.731%p였다. 실행에는 로컬 CAMUS 데이터와 학습 가중치가 필요하다.

[발표 그래프와 표](docs/presentation/) · [박출률 추정 실험](experiments/ef/)

![CAMUS 학습 및 추론 파이프라인](docs/presentation/CAMUS_pipeline_clean.png)

### 시연 실행

원본 영상과 전처리 데이터, Aug2 가중치가 준비된 WSL 환경에서 저장소 루트로 이동한 뒤 실행한다.

```bash
source ~/venv/bin/activate
python -m pip install -r ef_final/requirements.txt
bash ef_clean_final/start.sh
```

[발표용 앱](http://localhost:8505)은 정답 마스크 비교와 용적 곡선을 제공한다. 기본값은 U-Net과 보정 전 Robust3다. 고정 설정으로 실행하려면 `bash ef_final/start.sh`로 [기본 앱](http://localhost:8506)을 연다.

## 1. 실험 흐름

| 단계 | 확인한 질문 | 결과 및 진행 상황 |
|---|---|---|
| [초기 학습](UNET.md) | 증강 조합에 따라 Dice가 달라지는가? | 훈련 450명, 테스트 50명으로 30에폭 고정 학습 |
| [검증 도입](early400/README.md) | 최적 에폭을 어떻게 고를까? | 400명 훈련, 50명 검증, 50명 테스트로 분할하고 조기 종료 적용 |
| [1~4차](early400/trial_validation.csv) | 학습 설정을 바꾸면 개선되는가? | 조기 종료 대기 횟수, 가중치 감쇠, 손실 비율, 학습률 비교 |
| [5~6차](early400/trial6_results.csv) | 어텐션과 데이터 증강은 어떤 조합이 좋은가? | 네 조건 중 Attention U-Net Aug3의 검증 Dice가 94.2737%로 가장 높았다. |
| [7차](early400/train_phase_dice.py) | 수축기 말(ES) 손실 가중치를 높이면 도움이 되는가? | ES 검증 Dice가 93.2252%에서 92.9297%로 하락해 기존 가중치 유지 |
| [다중 클래스 확장](docs/multiclass.md) | 세 구조를 동시에 분할할 수 있는가? | [8차 결과](results/) · U-Net Aug2 검증 LV 94.2831%, 테스트 LV 93.4144% |

## 2. 다중 클래스와 이진 분할 결과

8차는 검증 LV Dice로 모델을 선택했다. **U-Net Aug2**의 테스트 Dice는 좌심실 내강 **93.4144%**, 심근 **87.0261%**, 좌심방 **89.0221%**다. [8개 조합의 검증 순위와 단면별 테스트 결과](results/)에서 확인할 수 있다.

### 기존 이진 분할 후보

| 후보 | 최적 에폭 | 검증 Dice | 테스트 Dice |
|---|---:|---:|---:|
| U-Net · Baseline | 16 | 94.0525% | **93.4300%** |
| Attention U-Net · Aug3 | 12 | **94.2737%** | 93.1266% |
| [팀원 Attention U-Net](attention_unet/README.md) | 10 | 94.0210% | 93.3800% |

검증과 테스트에서 순위가 달랐다. 팀원 모델의 평가 환자 명단이 같은지는 확인되지 않았다. 이전 실험에서도 같은 테스트 환자를 평가했으므로 모델 선택에는 검증 점수를 사용한다.

![세 모델의 좌심실 내강 검증 및 테스트 Dice](docs/camus_dice_pandas.png)

[검증과 테스트 점수 차이](docs/camus_three_models.png) · [실험별 대조군과 변화량](results/)

## 3. 데이터와 전처리

환자마다 2CH와 4CH에서 이완기 말(ED)과 수축기 말(ES) 영상을 한 장씩 사용한다. 총 2,000장이다. 같은 환자의 네 영상은 항상 같은 세트에 속한다.

| 조건 | 훈련 영상에 적용한 처리 | 폴더 |
|---|---|---|
| Baseline | 비율 유지, 중앙 패딩, 256×256, 0~1 정규화 | `camus_preprocessed` |
| Aug1 | Baseline에 ±15° 이내 회전 추가 | `camus_aug1` |
| Aug2 | Aug1에 밝기 −0.1~0.1, 대비 0.8~1.2 추가 | `camus_aug2_balanced` |
| Aug3 | Aug2에 가우시안 블러 추가, 3×3 커널, σ 0.5~1.0 | `camus_aug3_balanced_sigma05` |

훈련 1,600장 중 기법별로 800장에 적용했다. Aug3의 8개 조합은 각각 200장이다. 네 조건은 같은 검증 200장과 테스트 200장을 사용하며 각 모델을 독립적으로 학습한다.

## 4. 실행 순서

[환경 설정](early400/README.md)을 마친 뒤 저장소 루트에서 실행한다. 원본은 `data/CAMUS/database_nifti/`에 둔다.

```bash
# 원본에서 처음 시작할 때만 실행
python prepare_camus.py
python early400/prepare_split_wsl.py

# 기존 분할이 있는 경우 여기부터 실행
python early400/prepare_split_wsl.py --check
```

| 목적 | 실행 명령 |
|---|---|
| 좌심실 내강 U-Net 학습 | `python early400/train_early.py` |
| 6차 Attention U-Net 검증 | `python early400/train_trial6_attention.py` |
| 7차 ES 가중치 비교 | `python early400/train_phase_dice.py` |
| 다중 클래스 마스크 최초 생성 | `python prepare_multiclass4.py` |
| 다중 클래스 Baseline 두 모델 학습 | `python train_multiclass4.py` |
| 다중 클래스 평균 기준 학습 | `python train_multiclass4.py --dataset all` |
| 8차 LV 기준 학습 | `python train_multiclass4_lv.py --dataset all` |

8차 결과는 `camus_400_50_50/multiclass_lv_runs/validation.csv`, 평균 기준 다중 클래스 결과는 `camus_400_50_50/multiclass_runs/validation.csv`에서 확인한다. 배경을 제외한 세 구조의 평균 Dice와 기존 좌심실 단독 Dice는 평가 범위가 다르다.

<details>
<summary>기존 이진 모델의 분할 경계 비교 방법</summary>

저장소 루트에서 `python compare_camus.py`를 실행한다. 검증 환자 50명의 2CH·4CH, ED·ES 영상을 사용한다. 다음 가중치가 필요하다.

- 기본 U-Net — `camus_400_50_50/unet_runs/all/baseline/model.pt`
- 6차 Attention U-Net — `camus_400_50_50/unet_runs/trial6_attention_only/aug3/model.pt`
- 팀원 모델(선택) — 저장소 루트의 `team_model.pt` 또는 `--team 경로`로 지정한 최종 가중치

브라우저에서 `camus_400_50_50/compare_val_2.html` 또는 세 모델을 사용한 경우 `compare_val_3.html`을 연다. 정답 경계와 예측, 과분할·누락 영역을 비교할 수 있다. HTML에 환자 영상이 포함되므로 로컬에서만 열람한다.

</details>

## 5. 실험 기록과 데이터 관리

- [학습 조건과 TensorBoard 실행](early400/README.md) · [초기 설계 및 실험 메모](https://github.com/byjuha/bootcamp-team3/blob/b548b71fa6817d86719fa1983ffea9f9262cc7b3/README.md)
- 환자 영상, 마스크, 개별 예측, 미리보기, 모델 가중치는 로컬에서 관리한다. 저장소에는 코드와 집계 결과만 공개한다.
- 전처리와 실험 코드 작성에 AI 도구를 활용했다.
