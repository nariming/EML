# 모델 성능 평가 및 비교

## 실험 조건
- 공통 feature CSV의 190개 feature 및 공통 train/test CSV의 sample_id를 사용했다. train/test ID 중복 및 label 불일치는 없었다.
- Closed-world: 95개 클래스, train 15,200 / test 3,800. Open-world: 96개 클래스, train 23,200 / test 5,800 (monitored 3,800, unmonitored 2,000).
- SVM 및 k-NN은 기존 실행 결과를 사용했다. k-NN의 저장된 예측값은 공통 test ID 및 라벨과 대조하고 정확도와 Macro-F1을 재계산하여 일치함을 검증했다. SVM은 노트북의 저장된 실행 출력에 근거하며 독립 재실행하지 않았다.
- Random Forest는 공통 split으로 새로 학습했다. 훈련 데이터에 StandardScaler를 fit하고, 20개 트리(entropy)로 feature 중요도를 산출한 후 상위 20개만 선택했다. 최종 학습은 기존 튜닝 결과의 gini, n_estimators=200(Closed-world), 100(Open-world)를 재사용했다. random_state=42, scikit-learn 1.8.0. 별도 GridSearch는 수행하지 않았다.
- 기존 Random Forest의 하이퍼파라미터 선정에 사용된 별도 split은 새 공통 test와 겹칠 가능성이 있으므로 완전히 독립적인 모델 선택 평가로 해석할 수 없다. 동일 test에서 비교한 파이프라인 결과이며, feature 수와 튜닝 방식은 모델별로 다르다. k-NN의 Open-world는 훈련 내부 검증으로 임계값을 선정하는 방식이며 SVM/RF는 다중 클래스 예측값을 monitored 여부로 환산했다.

## 결과
| Model | CW Accuracy | CW Macro-F1 | OW Accuracy | OW Macro-F1 |
|---|---:|---:|---:|---:|
| SVM | 90.00% | 0.9000 | 86.29% | 0.8561 |
| k-NN | 89.21% | 0.8912 | 86.74% | 0.8643 |
| Random Forest | 94.05% | 0.9404 | 92.38% | 0.9210 |

| Model | TPR | FPR | Precision | Binary F1 |
|---|---:|---:|---:|---:|
| SVM | 89.08% | 6.60% | 96.25% | 0.9252 |
| k-NN | 86.26% | 4.10% | 97.56% | 0.9156 |
| Random Forest | 93.03% | 2.25% | 98.74% | 0.9580 |

## 결과 해석
공통 테스트 데이터에서 Random Forest가 두 분류 환경 모두 가장 높은 Accuracy와 Macro-F1을 기록했다. Closed-world 대비 Open-world 정확도 감소폭은 SVM 3.71%p, k-NN 2.47%p, Random Forest 1.67%p였다. Random Forest는 monitored 탐지 평가에서도 TPR 93.03%, FPR 2.25%로 비교한 세 모델 중 가장 높은 탐지율과 가장 낮은 오탐률을 기록했다. 단, 이는 해당 데이터와 각 모델의 선택된 운영점에서의 결과이며 다른 환경의 성능이나 통계적 유의성을 보장하지 않는다.

Base-rate 민감도 분석은 측정된 TPR/FPR이 유지된다는 가정하에 precision = TPR/(TPR + r×FPR), r=unmonitored/monitored로 계산하였다. r=100에서 SVM 11.89%, k-NN 17.38%, Random Forest 29.25%로 추정되었다. 높은 테스트 정밀도에도 불구하고 클래스 사전확률이 변하면 정밀도가 크게 낮아질 수 있다. 이는 실제 환경에서 추가 검증한 결과가 아니라 가정 기반 추정이다.

## 파일 구성 및 재현
- classification_results.csv, detection_results.csv, base_rate_results.csv: 결과표 원본(비율은 0~1).
- 01~04 PNG: 분류 성능, 탐지 성능, base-rate 민감도, 이진 탐지 confusion matrix.
- rf_*_results.json, rf_*_predictions.csv, rf_*_feature_importance.csv: 재학습 결과 및 근거.
- random_forest_common.py: RF 재실험 코드. 원본 CSV 4개가 있는 디렉터리에서 실행하거나 DATA_DIR을 수정한다.
- compare_models.py: 비교표/그래프 생성 코드. 이 스크립트가 있는 폴더의 상위 폴더에 원본 SVM.ipynb, KNN_Results_and_Code.zip, openworld_test.csv를 둔 뒤 실행한다.
- ROC-AUC는 k-NN의 연속 점수 저장본이 없어 비교표에서 결측으로 남겼다. 서로 다른 실행 환경의 학습시간은 비교하지 않았다.
