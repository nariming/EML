# SVM — Website Fingerprinting on Tor Traffic

This is the **SVM part** of team EML's machine learning project. Using packet-based features of Tor traffic traces, the model classifies which website was visited. (Author: Narim Park)

| Setting | Task | Classes |
|---|---|---|
| Closed-world | Classify a trace into one of the monitored websites | 95 |
| Open-world (multi-class) | 95 monitored websites + unmonitored (`-1`) | 96 |
| Open-world (binary) | Monitored (`1`) vs. unmonitored (`-1`) | 2 |

---

## 1. Final Results

All results use the team's common feature set (190 features) and the common train/test split.
Best hyperparameters: **RBF kernel, C = 100, gamma = 'scale'**.

### Closed-world (95 classes)

| Metric | Value |
|---|---|
| Accuracy | 0.9000 |
| Macro-F1 | 0.9000 |
| Top-5 Accuracy | 0.9616 |
| 5-fold CV Accuracy | 0.8917 ± 0.0070 |

### Open-world multi-class (96 classes)

| Metric | Value |
|---|---|
| Accuracy | 0.8629 |
| Macro-F1 | 0.8561 |
| TPR (monitored detection rate) | 0.8908 |
| FPR (unmonitored false-alarm rate) | 0.0660 |
| Precision | 0.9625 |
| ROC-AUC | 0.9525 |
| Average Precision | 0.9714 |
| Confusion (TP / FN / FP / TN) | 3385 / 415 / 132 / 1868 |
| Precision at a 1:100 monitored:unmonitored base rate | 0.1189 |

### Open-world binary

| Metric | Value |
|---|---|
| Accuracy | 0.9026 |
| TPR | 0.9405 |
| FPR | 0.1695 |
| Precision | 0.9134 |

> Precision is 0.9625 on the test set, but drops to 0.1189 when unmonitored visits outnumber monitored ones 100 to 1. A low FPR alone is not enough in a realistic open world (the base rate fallacy).

---

## 2. Repository Structure

```
SVM/
├── README.md
├── SVM.ipynb          # Full code (run top to bottom in Colab)
├── results/           # Metrics, predictions, and figures
└── models/            # Trained models (.joblib)
```

### `results/`

| File | Description |
|---|---|
| `svm_summary.json` | Key metrics of all three settings |
| `svm_result_table.csv` | Result table used for model comparison |
| `closed_world_grid_results.csv` | GridSearchCV results (closed-world) |
| `open_world_multiclass_grid_results.csv` | GridSearchCV results (open-world) |
| `svm_closed_world_classification_report.csv` | Per-class precision / recall / F1 (closed-world) |
| `svm_open_world_classification_report.csv` | Per-class precision / recall / F1 (open-world) |
| `svm_closed_world_predictions.csv` | Test-set predictions (closed-world) |
| `svm_open_world_predictions.csv` | Test-set predictions (open-world) |
| `svm_grid_search.png` | Hyperparameter search plot |
| `svm_per_class_confusion.png` | Per-class misclassification analysis |
| `svm_roc_pr.png` | ROC and precision-recall curves |

### `models/`

| File | Description | Size |
|---|---|---|
| `svm_closed_world.joblib` | Closed-world model | about 39 MB |
| `svm_open_world_multiclass.joblib` | Open-world multi-class model | about 56 MB |
| `svm_open_world_binary.joblib` | Open-world binary model | about 11 MB |

---

## 3. Requirements

- Written for Google Colab (Python 3, default runtime).
- Libraries: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib` (all preinstalled in Colab)
- To run locally:

```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

## 4. Data

Get these **4 files** from the team's shared folder.

| File | Content |
|---|---|
| `mon_features.csv` | Monitored trace features (19,000 rows) |
| `unmon_features.csv` | Unmonitored trace features (10,000 rows) |
| `openworld_train.csv` | Common split: train (23,200 rows) |
| `openworld_test.csv` | Common split: test (5,800 rows) |

- Each trace has **190 features**. The **first 14 packets are excluded** because of the leakage pattern noted in the TA's announcement.
- The train/test split is defined by `sample_id` and is shared by every model (SVM, k-NN, Tree Ensemble).
- Labels: `0`–`94` for monitored websites, `-1` for unmonitored.

## 5. How to Run (Colab)

1. Open `SVM.ipynb` in [Google Colab](https://colab.research.google.com): **File → Open notebook → GitHub**, enter `nariming/EML`, and choose the `SVM` branch.
2. Upload the 4 CSV files to `/content` from the file panel (📁) on the left.
   If you mount Google Drive instead, put them under `/content/drive/MyDrive`; the code also searches there.
3. Check the settings in **Cell 2**. The defaults work as they are.

   | Variable | Default | Description |
   |---|---|---|
   | `DATA_DIR` | `'/content'` | Folder containing the CSV files |
   | `SEARCH_ROOTS` | `['/content/drive/MyDrive', '/content']` | Where to look if a file is not found |
   | `OUT_DIR` | `'/content/svm_results'` | Output folder |
   | `TUNE_SUBSAMPLE` | `8000` | Subsample size for the grid search |
   | `RUN_FINAL_CV` | `True` | Run the 5-fold CV |
   | `RUN_BINARY` | `True` | Run the binary task |

4. **Runtime → Run all.**
5. The last cell zips `svm_results/` into `svm_results_all.zip` and downloads it.
   The files in this branch's `results/` and `models/` folders come from that output.

### Cell Overview

| Cell | Content |
|---|---|
| 1–2 | Imports and settings |
| 3–4 | Data loading, feature and split setup |
| 5–6 | Pipeline (StandardScaler + SVC) and GridSearchCV definitions |
| 7 | **Closed-world** training and evaluation |
| 8 | Visualization |
| 9 | **Open-world** (multi-class and binary) training, evaluation, and model saving |
| Last | Results zip download and final summary |

> ⚠️ The performance-comparison script (`compare_models.py` in the [`Testing`](https://github.com/nariming/EML/tree/Testing) branch) reads the saved outputs of **Cell 7 and Cell 9** of `SVM.ipynb`. Do not clear the notebook outputs, and do not add or reorder cells before these two.

## 6. Using the Saved Models

Each model is a scikit-learn `Pipeline` that already includes `StandardScaler`, so pass the **raw (unscaled) 190 features**.

```python
import joblib

model = joblib.load("models/svm_closed_world.joblib")
pred = model.predict(X_test)   # X_test: (n_samples, 190) raw features
```

- `models/svm_open_world_binary.joblib` returns `1` (monitored) or `-1` (unmonitored).
- For `models/svm_open_world_multiclass.joblib`, the monitored score used for ROC / PR is the `decision_function` value of the unmonitored class multiplied by `-1`.

## 7. Method

- **Model:** `Pipeline(StandardScaler → SVC)`
- **Tuning:** 3-fold GridSearchCV on an 8,000-sample subsample of the training set
  - RBF: C ∈ {1, 10, 100, 1000} × gamma ∈ {'scale', 0.001, 0.01}
  - Linear: C ∈ {0.01, 0.1, 1}
- **Final evaluation:** common test set, plus 5-fold CV for closed-world
- **Open-world metrics:** TPR, FPR, precision, ROC-AUC, average precision, and precision at a 1:100 base rate
