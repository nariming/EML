# SVM — Website Fingerprinting (Tor traces)

팀 EML 머신러닝 프로젝트 중 **SVM 파트**입니다. Tor 트래픽 trace의 packet 기반 feature로 어떤 웹사이트에 접속했는지 분류합니다. (담당: 박나림)

- Closed-world: 95개 monitored 사이트 중 하나로 분류
- Open-world multi-class: 95개 monitored + unmonitored(`-1`) = 96개 클래스로 분류
- Open-world binary: monitored(`1`) vs unmonitored(`-1`) 이진 분류

---

## 1. 최종 결과

모든 결과는 팀 공통 feature(190개)와 공통 train/test split 기준입니다.

### Closed-world (95 클래스)

| 지표 | 값 |
|---|---|
| Accuracy | 0.9000 |
| Macro-F1 | 0.9000 |
| Top-5 Accuracy | 0.9616 |
| 5-fold CV Accuracy | 0.8917 ± 0.0070 |

### Open-world multi-class (96 클래스)

| 지표 | 값 |
|---|---|
| Accuracy | 0.8629 |
| Macro-F1 | 0.8561 |
| TPR (monitored 탐지율) | 0.8908 |
| FPR (unmonitored 오탐률) | 0.0660 |
| Precision | 0.9625 |
| ROC-AUC | 0.9525 |
| Average Precision | 0.9714 |
| Confusion (TP / FN / FP / TN) | 3385 / 415 / 132 / 1868 |
| Precision (monitored:unmonitored = 1:100 가정) | 0.1189 |

### Open-world binary

| 지표 | 값 |
|---|---|
| Accuracy | 0.9026 |
| TPR | 0.9405 |
| FPR | 0.1695 |
| Precision | 0.9134 |

> 최적 하이퍼파라미터: **RBF kernel, C = 100, gamma = 'scale'**
> Base rate 1:100 환경에서는 FPR이 낮아도 Precision이 크게 떨어지는 점을 `base_rate_table`로 따로 확인했습니다.

---

## 2. 파일 구성

| 파일 | 설명 |
|---|---|
| `SVM.ipynb` | 전체 코드 (Colab에서 위에서부터 순서대로 실행) |
| `svm_summary.json` | 핵심 지표 요약 |
| `svm_result_table.csv` | 결과 비교용 표 |
| `closed_world_grid_results.csv` | Closed-world GridSearchCV 결과 |
| `open_world_multiclass_grid_results.csv` | Open-world GridSearchCV 결과 |
| `svm_closed_world_classification_report.csv` | Closed-world 클래스별 precision/recall/F1 |
| `svm_open_world_classification_report.csv` | Open-world 클래스별 precision/recall/F1 |
| `svm_closed_world_predictions.csv` | Closed-world test 예측값 |
| `svm_open_world_predictions.csv` | Open-world test 예측값 |
| `svm_grid_search.png` | 하이퍼파라미터 탐색 결과 그래프 |
| `svm_per_class_confusion.png` | 클래스별 오분류 분석 |
| `svm_roc_pr.png` | ROC / Precision-Recall 곡선 |
| `svm_closed_world.joblib` | 학습된 Closed-world 모델 (약 39MB) |
| `svm_open_world_multiclass.joblib` | 학습된 Open-world multi-class 모델 (약 56MB) |
| `svm_open_world_binary.joblib` | 학습된 Open-world binary 모델 (약 11MB) |

---

## 3. 실행 환경

- Google Colab (Python 3, 기본 런타임) 기준으로 작성했습니다.
- 사용 라이브러리: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`
  - Colab에는 모두 기본 설치되어 있어 별도 설치가 필요 없습니다.
  - 로컬에서 실행한다면: `pip install numpy pandas scikit-learn matplotlib joblib`

## 4. 필요한 데이터

팀 공유 폴더의 **4개 파일**이 필요합니다.

| 파일 | 내용 |
|---|---|
| `mon_features.csv` | monitored trace feature (19,000행) |
| `unmon_features.csv` | unmonitored trace feature (10,000행) |
| `openworld_train.csv` | 공통 split — train (23,200행) |
| `openworld_test.csv` | 공통 split — test (5,800행) |

- Feature는 **190개**입니다. 조교님 공지의 leakage 패턴 때문에 각 trace의 **앞 14개 packet은 제외**했습니다.
- train/test는 `sample_id` 기준으로 나뉘어 있고, 팀원 전체(KNN, Tree Ensemble, SVM)가 같은 split을 씁니다.
- 라벨: monitored는 `0~94`(95개 사이트), unmonitored는 `-1`.

## 5. 실행 방법 (Colab)

1. [Google Colab](https://colab.research.google.com)에서 `SVM.ipynb`를 엽니다. (GitHub 탭에서 `nariming/EML`, 브랜치 `SVM` 선택)
2. 왼쪽 파일 탭(📁)에 위 **CSV 4개를 업로드**합니다. 업로드 위치는 `/content`입니다.
   - Drive를 마운트해서 쓰는 경우 `/content/drive/MyDrive` 아래에 두어도 코드가 자동으로 찾습니다.
3. **Cell 2**의 설정을 확인합니다. (기본값 그대로 실행하면 됩니다)

   | 변수 | 기본값 | 설명 |
   |---|---|---|
   | `DATA_DIR` | `'/content'` | CSV가 있는 폴더 |
   | `SEARCH_ROOTS` | `['/content/drive/MyDrive', '/content']` | 파일을 못 찾을 때 탐색할 위치 |
   | `OUT_DIR` | `'/content/svm_results'` | 결과 저장 폴더 |
   | `TUNE_SUBSAMPLE` | `8000` | GridSearch에 쓰는 subsample 크기 |
   | `RUN_FINAL_CV` | `True` | 5-fold CV 실행 여부 |
   | `RUN_BINARY` | `True` | binary 분류 실행 여부 |

4. 메뉴 **런타임 → 모두 실행**(또는 Cell을 위에서부터 순서대로 실행)합니다.
5. 마지막 셀이 `svm_results` 폴더를 `svm_results_all.zip`으로 묶어 내 컴퓨터로 다운로드합니다.

### 셀 구성

| Cell | 내용 |
|---|---|
| 1–2 | 라이브러리 import, 설정 |
| 3–4 | 데이터 로드, feature/split 구성 |
| 5–6 | Pipeline(StandardScaler + SVC), GridSearchCV 정의 |
| 7 | **Closed-world** 학습·평가 |
| 8 | 시각화 |
| 9 | **Open-world** (multi-class / binary) 학습·평가, 모델 저장 |
| 마지막 | 결과 zip 다운로드, 최종 결과 요약 |

> ⚠️ 성능 평가 담당(`compare_models.py`)이 **Cell 7과 Cell 9의 출력**을 읽어서 비교표를 만듭니다. 셀을 추가하거나 순서를 바꾸면 인덱스가 밀려서 비교 코드가 깨지므로, 수정할 때는 이 두 셀의 위치를 유지해 주세요.

## 6. 저장된 모델 사용법

모델은 `StandardScaler`가 포함된 sklearn `Pipeline`이므로, **스케일링하지 않은 원본 feature 190개**를 그대로 넣으면 됩니다.

```python
import joblib

model = joblib.load("svm_closed_world.joblib")
pred = model.predict(X_test)   # X_test: (n_samples, 190) 원본 feature
```

Open-world binary 모델(`svm_open_world_binary.joblib`)은 `1`(monitored) / `-1`(unmonitored)를 반환합니다.
Open-world multi-class 모델의 monitored 점수는 unmonitored 클래스의 `decision_function` 값에 `-1`을 곱해서 ROC/PR 계산에 사용했습니다.

## 7. 방법 요약

- **모델**: `Pipeline(StandardScaler → SVC)`
- **튜닝**: GridSearchCV 3-fold, 8,000개 subsample 기준
  - RBF: C ∈ {1, 10, 100, 1000} × gamma ∈ {'scale', 0.001, 0.01}
  - Linear: C ∈ {0.01, 0.1, 1}
- **최종 평가**: 공통 test set + 5-fold CV(Closed-world)
- **Open-world 평가**: TPR / FPR / Precision / ROC-AUC / AP, 그리고 monitored:unmonitored = 1:100 base rate에서의 Precision

## 8. 참고 사항

- **클래스 수**: 조교 공지에는 100/101개로 적혀 있지만, 실제 데이터·proposal·전처리 노트북은 **95/96개**입니다. 이 프로젝트는 실제 데이터 기준(95/96)으로 진행했습니다.
- **다른 모델과 비교할 때**: KNN은 SVM과 같은 split·feature(190개)를 사용했습니다. Random Forest는 공통 split으로 재학습했지만 상위 20개 feature를 사용했기 때문에, SVM·KNN과 feature 수가 달라 직접 비교에는 주의가 필요합니다.
