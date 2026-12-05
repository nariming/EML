# SVM — Website Fingerprinting (Tor traces)

This is the **SVM part** of team EML's machine learning project. Using packet-based features of Tor traffic traces, the model classifies which website was visited. (Author: Narim Park)

- Closed-world: classify a trace into one of 95 monitored websites
- Open-world multi-class: 95 monitored websites + unmonitored (`-1`) = 96 classes
- Open-world binary: monitored (`1`) vs. unmonitored (`-1`)

---

## 1. Final Results

All results use the team's common feature set (190 features) and the common train/test split.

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

> Best hyperparameters: **RBF kernel, C = 100, gamma = 'scale'**
> We also checked with `base_rate_table` that, at a 1:100 base rate, precision drops sharply even when the FPR is low.

---

## 2. Files

| File | Description |
|---|---|
| `SVM.ipynb` | Full code (run top to bottom in Colab) |
| `svm_summary.json` | Summary of the key metrics |
| `svm_result_table.csv` | Result table used for model comparison |
| `closed_world_grid_results.csv` | GridSearchCV results (closed-world) |
| `open_world_multiclass_grid_results.csv` | GridSearchCV results (open-world) |
| `svm_closed_world_classification_report.csv` | Per-class precision/recall/F1 (closed-world) |
| `svm_open_world_classification_report.csv` | Per-class precision/recall/F1 (open-world) |
| `svm_closed_world_predictions.csv` | Test-set predictions (closed-world) |
| `svm_open_world_predictions.csv` | Test-set predictions (open-world) |
| `svm_grid_search.png` | Hyperparameter search plot |
| `svm_per_class_confusion.png` | Per-class misclassification analysis |
| `svm_roc_pr.png` | ROC and precision-recall curves |
| `svm_closed_world.joblib` | Trained closed-world model (about 39 MB) |
| `svm_open_world_multiclass.joblib` | Trained open-world multi-class model (about 56 MB) |
| `svm_open_world_binary.joblib` | Trained open-world binary model (about 11 MB) |

---

## 3. Requirements

- Written for Google Colab (Python 3, default runtime).
- Libraries: `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `joblib`
  - All of them are preinstalled in Colab, so no extra installation is needed.
  - To run locally: `pip install numpy pandas scikit-learn matplotlib joblib`

## 4. Data

You need the following **4 files** from the team's shared folder.

| File | Content |
|---|---|
| `mon_features.csv` | Monitored trace features (19,000 rows) |
| `unmon_features.csv` | Unmonitored trace features (10,000 rows) |
| `openworld_train.csv` | Common split: train (23,200 rows) |
| `openworld_test.csv` | Common split: test (5,800 rows) |

- There are **190 features**. Because of the leakage pattern in the TA's announcement, the **first 14 packets of each trace are excluded**.
- The train/test split is defined by `sample_id`, and every team member (k-NN, Tree Ensemble, SVM) uses the same split.
- Labels: `0`–`94` for monitored (95 websites) and `-1` for unmonitored.

## 5. How to Run (Colab)

1. Open `SVM.ipynb` in [Google Colab](https://colab.research.google.com). (From the GitHub tab, choose `nariming/EML` and the `SVM` branch.)
2. Upload the **4 CSV files** above using the file panel (📁) on the left. Upload them to `/content`.
   - If you mount Google Drive instead, you can place them under `/content/drive/MyDrive`; the code searches there automatically.
3. Check the settings in **Cell 2** (the defaults work as they are).

   | Variable | Default | Description |
   |---|---|---|
   | `DATA_DIR` | `'/content'` | Folder containing the CSV files |
   | `SEARCH_ROOTS` | `['/content/drive/MyDrive', '/content']` | Locations searched if a file is not found |
   | `OUT_DIR` | `'/content/svm_results'` | Output folder |
   | `TUNE_SUBSAMPLE` | `8000` | Subsample size used for the grid search |
   | `RUN_FINAL_CV` | `True` | Whether to run the 5-fold CV |
   | `RUN_BINARY` | `True` | Whether to run the binary classification |

4. Choose **Runtime → Run all** (or run the cells from top to bottom).
5. The last code cell zips the `svm_results` folder into `svm_results_all.zip` and downloads it to your computer.

### Cell Overview

| Cell | Content |
|---|---|
| 1–2 | Imports and settings |
| 3–4 | Data loading, feature/split setup |
| 5–6 | Pipeline (StandardScaler + SVC) and GridSearchCV definitions |
| 7 | **Closed-world** training and evaluation |
| 8 | Visualization |
| 9 | **Open-world** (multi-class / binary) training and evaluation, model saving |
| Last | Results zip download and final summary |

> ⚠️ The performance-comparison script (`compare_models.py`) reads the **outputs of Cell 7 and Cell 9** to build the comparison table. Adding or reordering cells shifts these indices and breaks the script, so please keep these two cells in place when editing.

## 6. Using the Saved Models

Each model is a scikit-learn `Pipeline` that includes `StandardScaler`, so pass the **unscaled raw 190 features** directly.

```python
import joblib

model = joblib.load("svm_closed_world.joblib")
pred = model.predict(X_test)   # X_test: (n_samples, 190) raw features
```

The open-world binary model (`svm_open_world_binary.joblib`) returns `1` (monitored) or `-1` (unmonitored).
For the open-world multi-class model, the monitored score used for ROC/PR is the `decision_function` value of the unmonitored class multiplied by `-1`.

## 7. Method Summary

- **Model:** `Pipeline(StandardScaler → SVC)`
- **Tuning:** 3-fold GridSearchCV on an 8,000-sample subsample
  - RBF: C ∈ {1, 10, 100, 1000} × gamma ∈ {'scale', 0.001, 0.01}
  - Linear: C ∈ {0.01, 0.1, 1}
- **Final evaluation:** common test set, plus 5-fold CV for closed-world
- **Open-world evaluation:** TPR / FPR / Precision / ROC-AUC / AP, and precision at a 1:100 monitored:unmonitored base rate

## 8. Notes

- **Number of classes:** Following the proposal and the provided data, there are 95 monitored classes plus 1 unmonitored class (96 in total).
