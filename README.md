# k-NN — Website Fingerprinting (Tor traces)

This is the **k-NN part** of team EML's machine learning project. Using packet-based features of Tor traffic traces, the model classifies which website was visited. (Author: Seoyeon Choi)

- Closed-world: classify a trace into one of 95 monitored websites
- Open-world: 95 monitored websites + unmonitored (`-1`) = 96 classes, with a monitored-vs-unmonitored detection score

---

## 1. Final Results

All results use the team's common feature set (190 features) and the common train/test split.

### Closed-world (95 classes)

| Metric | Value |
|---|---|
| Test samples | 3,800 |
| Accuracy | 0.8921 |
| Macro-F1 | 0.8912 |

### Open-world (96 classes)

| Metric | Value |
|---|---|
| Test samples | 5,800 |
| Accuracy | 0.8674 |
| Macro-F1 | 0.8643 |
| TPR (monitored detection rate) | 0.8626 |
| FPR (unmonitored false-alarm rate) | 0.0410 |
| Precision | 0.9756 |
| Confusion (TP / FN / FP / TN) | 3278 / 522 / 82 / 1918 |
| Precision at a 1:100 monitored:unmonitored base rate | 0.1738 |

> Best settings: **closed-world = Manhattan 1-NN (distance-weighted)**, **open-world = mean distance to the 3 nearest neighbors in each group, threshold = 0.0720**.
> The base-rate figure assumes the TPR and FPR measured on the test set stay the same while unmonitored traces outnumber monitored ones 100 to 1. Even with a low FPR, precision drops sharply (base rate fallacy).
> The threshold was chosen only on the training data, and the open-world result is a follow-up evaluation that reuses the common test set.

---

## 2. Files

| File | Description |
|---|---|
| `KNN.ipynb` | Full code (training, evaluation, saved-model example) |
| `knn_final.py` | Open-world functions (`fit_open`, `score_open`, `predict_open`, `calibrate_open`) and result helpers, same as notebook cell 4 |
| `team_data.py` | Data loading and consistency checks (`load_data`), same as notebook cell 5 |
| `requirements.txt` | Package versions |
| `KNN_Results.csv` | Result table used for model comparison |
| `KNN_ClosedWorld_Predictions.csv` | Test-set predictions (closed-world, 3,800 rows) |
| `KNN_OpenWorld_Predictions.csv` | Test-set predictions (open-world, 5,800 rows) |
| `KNN_OpenWorld_Confusion.png` | Open-world confusion matrix |
| `KNeighborsClassifier_ClosedWorld.joblib` | Trained closed-world model (about 17 MB) |
| `KNeighborsClassifier_OpenWorld.joblib` | Trained open-world model (about 25 MB) |

---

## 3. Requirements

- Written for Google Colab (Python 3).
- Libraries: `scikit-learn==1.8.0`, `numpy`, `pandas`, `matplotlib`, `joblib`, `threadpoolctl` (see `requirements.txt`)
  - Cell 1 of the notebook installs the pinned versions. **If the versions change, restart the session** (Runtime → Restart session) and run again from Cell 2.
  - The saved `.joblib` models should be loaded with the same scikit-learn version (1.8.0).

## 4. Data

You need the following **5 files** from the team's shared folder.

| File | Content | Where |
|---|---|---|
| `mon_features.csv` | Monitored trace features (19,000 rows) | Feature Extraction output |
| `unmon_features.csv` | Unmonitored trace features (10,000 rows) | Feature Extraction output |
| `openworld_train.csv` | Common split: train (23,200 rows) | `DataAnalysis&Preprocessing` branch |
| `openworld_test.csv` | Common split: test (5,800 rows) | `DataAnalysis&Preprocessing` branch |
| `monitored_features_split.csv` | Closed-world split (monitored only) | `DataAnalysis&Preprocessing` branch |

- There are **190 features**; the first 14 packets of each trace are excluded in feature extraction.
- Labels: `0`–`94` for monitored (95 websites) and `-1` for unmonitored.
- `load_data` checks that the schemas match, that train and test do not overlap, and that the labels agree with the split files. It stops with an error if any check fails.

## 5. How to Run (Colab)

1. Open `KNN.ipynb` in [Google Colab](https://colab.research.google.com). (From the GitHub tab, choose `nariming/EML` and the `KNN` branch.)
2. Put the **5 data files** in your Google Drive. The notebook mounts Drive, so you will be asked to allow access.
3. Set the paths in **Cell 2** to match where your files are.

   | Variable | Description |
   |---|---|
   | `TEAM_DIR` | Root folder in Drive (the notebook uses `/content/drive/MyDrive/기계학습_EML`) |
   | `FEATURE_DIR` | Folder containing `mon_features.csv` and `unmon_features.csv` |
   | `SPLIT_DIR` | Folder containing `openworld_train.csv`, `openworld_test.csv`, `monitored_features_split.csv` |
   | `MODEL_DIR` | Folder containing the two saved `.joblib` models (only needed for the prediction example in Section 4 of the notebook) |
   | `OUT_DIR` | Output folder (`/content/knn_results`) |

4. Choose **Runtime → Run all** (or run the cells from top to bottom).
5. Training writes the two models, the two prediction files and `KNN_Results.csv` to `OUT_DIR`.

### Cell Overview

| Cell | Content |
|---|---|
| 1 | Install pinned packages |
| 2 | Drive mount and path settings |
| 4–5 | Function definitions (open-world model, data loading) |
| 6 | **Closed-world** and **open-world** training, evaluation, model saving |
| 9 | Prediction example with the saved models |

To run outside Colab, remove the `google.colab` Drive mount in Cell 2 and set the five paths to local folders.

## 6. Using the Saved Models

**Closed-world** is a scikit-learn `Pipeline` (`StandardScaler` → `KNeighborsClassifier`), so pass the **unscaled raw 190 features**.

```python
import joblib, numpy as np

closed = joblib.load("KNeighborsClassifier_ClosedWorld.joblib")
X = X.loc[:, closed.feature_names_in_].replace([np.inf, -np.inf], np.nan).fillna(0.0)
pred = closed.predict(X)   # X: DataFrame with the 190 shared features
```

**Open-world** is a dictionary (scaler, one neighbor index per group, site labels, feature list, threshold). Use `predict_open` from `knn_final.py`; it returns the predicted website, or `-1` for unmonitored.

```python
import joblib
from knn_final import predict_open

open_model = joblib.load("KNeighborsClassifier_OpenWorld.joblib")
pred = predict_open(open_model, X)   # X: DataFrame with the 190 shared features
```

## 7. Method Summary

- **Preprocessing:** `inf` → `NaN` → `0.0` (a fixed replacement that needs no statistics from the test set), then `StandardScaler`.
- **Closed-world:** `KNeighborsClassifier(n_neighbors=1, metric='manhattan', weights='distance', algorithm='brute')`.
- **Open-world:**
  - Fit one 3-nearest-neighbor index on the monitored training traces and another on the unmonitored ones (Manhattan distance).
  - Score = `(d_unmon − d_mon) / (d_unmon + d_mon)`, where each `d` is the mean distance to the 3 nearest neighbors in that group.
  - If the score is at least the threshold, predict the label of the nearest monitored neighbor; otherwise predict `-1`.
  - **Threshold:** chosen with 3-fold stratified cross-validation inside the training set, taking the highest TPR with FPR ≤ 5%. Validation FPR 0.050, validation recall 0.8274, threshold 0.0720. The final model is refit on the full training set.
- **Final evaluation:** common test set (closed-world 3,800 / open-world 5,800).

## 8. Notes

- **Number of classes:** 95 monitored classes plus 1 unmonitored class (96 in total).
- The common train/test split is defined by `sample_id`, and all team members use the same split.
