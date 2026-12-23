# 2026 AI 부트캠프 3팀 발표 자료

![학습과 추론 흐름](CAMUS_pipeline_clean.png)

[확대용 SVG](CAMUS_pipeline_clean.svg) · [시연 앱](../../ef_clean_final/)

| 발표 주제 | 도표 |
|---|---|
| 모델 선택 | [검증 LV Dice](01_model_comparison.png) |
| 최종 모델 | [구조별 비교 그래프](02_final_dice_chart.png) · [수치 표](03_final_dice_table.png) |
| 박출률 추정 | [검증 MAE 비교](ef_improvement_5steps.png) · [보정 전후 비교](05_calibration.png) |
| 테스트 | [단면·시점별 Dice](06_view_dice.png) · [박출률 평가 표](07_final_ef_table.png) |

단일 단면 2CH와 4CH는 각각의 비교 조건이다. 최종 시연에는 두 단면의 하프 시퀀스와 보정 전 Robust3를 사용한다. 검증 및 테스트는 각각 50명이다.

`python docs/presentation/generate.py`는 스크립트에 기록된 집계값으로 차트와 표를 generated 폴더에 다시 그린다. 발표용 파이프라인과 5개 방법 비교 이미지는 별도 편집본이다. 원자료는 [실험 결과](../../results/)에서 확인할 수 있다.
