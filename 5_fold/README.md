# 좌심실 이진 분할 · 5-Fold 비교 실험

팀원의 U-Net과 Attention U-Net 실험이다. 최종 웹 앱은 좌심실과 좌심방 경계가 필요해 [다중 클래스 U-Net](../ef_final/)을 사용한다.

원본 450/50 분할의 camus_preprocessed와 early400/unet.py가 필요하다. 450명을 환자 단위로 나눠 매 폴드에서 360명으로 훈련하고 90명으로 검증한다. 최종 웹 모델의 테스트 50명과 동일한지는 두 분할 명단을 직접 대조해야 한다.

저장소 루트에서 다음을 실행한다. config.example.json은 제공받은 설정 기록이며 학습 인자는 명령행으로 전달한다.

```bash
python 5_fold/train_5fold.py --experiment baseline --out 5_fold/all/baseline
python 5_fold/evaluate_ensemble.py oof
```

OOF는 환자마다 해당 환자를 훈련에서 제외한 폴드의 모델로 예측한다. 5_fold/oof/oof_metrics.csv를 보고 unet, attention_unet, ensemble_50_50 중 하나를 정한다. 아래는 앙상블을 선택한 경우에만 실행하는 테스트 명령이다.

```bash
python 5_fold/evaluate_ensemble.py test --rule ensemble_50_50
```

테스트 앙상블은 두 구조의 5개 폴드에서 나온 총 10개 확률 맵을 평균한 뒤 0.5를 기준으로 이진화한다. 실측 점수와 가중치는 제공된 자료에 포함되지 않았다. 로컬에서 생성되는 환자별 결과와 가중치는 공개하지 않는다.
