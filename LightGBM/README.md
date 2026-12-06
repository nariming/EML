# Extra Credit — LightGBM (single-fragment classification)

This is the **LightGBM part of the Extra Credit** of team EML's machine learning project. The final model is a **two-stage LightGBM**: it classifies one fragment file (`*_split_0.cell` – `*_split_4.cell` from the course ZIPs) as one of 25 monitored websites (`0`–`24`) or unmonitored (`-1`). (Author: Seoyeon Choi)

- Input: one single-fragment `.cell` file per sample
- Output classes: 25 monitored websites + 1 unmonitored class (`-1`) = 26 classes

---

## 1. Final Results

| Metric | Value |
|---|---|
| Test samples | 10,000 fragments (5,000 monitored + 5,000 unmonitored) |
| 26-class accuracy | 0.5389 |
| Macro-F1 | 0.2421 |
| Website accuracy on truly monitored fragments | 0.1650 |
| Monitored detection precision | 0.7834 |
| Monitored detection recall (TPR) | 0.3154 |
| Monitored detection FPR | 0.0872 |
| ROC-AUC (monitored score) | 0.7166 |
| Confusion (TP / FN / FP / TN) | 1577 / 3423 / 436 / 4564 |

> Half of the test fragments are unmonitored, so labeling every sample as unmonitored gives an accuracy of 0.5000. The final model is **+3.89 percentage points** above this baseline.
> The test set is the hold-out reused from earlier experiments; the threshold and the model were selected only on a validation split inside the training data.

---

## 2. Files

| File | Description |
|---|---|
| `train.py` | Training, validation-based selection of the decision rule, final fit, test evaluation |
| `predict.py` | Predict one `.cell` file with the saved model |
| `richer.py` | Feature computation (609 features), metrics, and decision-score helpers used by `train.py` and `predict.py` |
| `extract_features.py` | Reads the course ZIP files, builds visit IDs and fragment numbers from file names |
| `team_features.py` | Team feature functions (copied from the team `Extra_credit/features.py`) |
| `requirements.txt` | Package versions |
| `visit_split.csv` | Visit-level split (8,000 train / 2,000 test visits) |
| `model_config.json` | Hyperparameters of both LightGBM models, decision rule, and threshold |
| `validation.csv` | Validation results for every decision rule and threshold that was tried |
| `test_predictions.csv` | Test-set predictions, 10,000 rows (written by `train.py`) |
| `metrics.json` | Final test metrics (`train.py` writes this content as `result.json`) |
| `monitored_confusion.csv` | Detection confusion matrix (monitored vs. unmonitored) |
| `ExtraCredit_Final.joblib` | Final model in one file: detector, site classifier, decision rule (about 2 MB) |

Model SHA-256: `714fe177498b67d362dd88a71997320cbc5d78cc36bccac2ee3e4ba3ada6cb5a`

---

## 3. Requirements

- Python 3.12 (the version used to run the experiments)
- Libraries: `numpy==2.3.5`, `pandas==2.2.3`, `scikit-learn==1.8.0`, `joblib==1.5.3`, `matplotlib==3.10.8`, `lightgbm==4.6.0` (see `requirements.txt`)

```bash
python -m pip install -r requirements.txt
```

## 4. Data

This part uses the Extra Credit data, which is **different from the main project's feature CSV files** even though some file names are similar.

| File | Content |
|---|---|
| `mon_25.zip` | Monitored fragment files, 25 websites |
| `unmon_5000.zip` | Unmonitored fragment files, 5,000 visits |
| `visit_split.csv` | In this folder. Visit-level split used for training and testing |

- Download `mon_25.zip` and `unmon_5000.zip` from the team's shared `Extra_credit` folder and put them in the same folder as the code.
- The original visit ID is built from the file name. Each visit has 5 fragments, and all 5 always go to the same partition, so fragments of one visit never appear in both train and test.
- The provided `*_join.cell` files (all fragments of one visit joined) are **not** used for training or testing.
- Inside the training visits, a second visit-level split (6,000 / 2,000, stratified by class, seed 42) is used for validation.
- The first 14 packets are excluded, the time origin is reset, and 609 numeric features are computed (per-direction times and gaps, bursts, direction patterns, and so on). Visit ID, fragment number, and class label are **not** features.

## 5. How to Run

1. Unzip or clone this folder, install the requirements (Section 3), and put `mon_25.zip` and `unmon_5000.zip` next to the code.
2. Train and evaluate:

   ```bash
   python train.py --mon mon_25.zip --unmon unmon_5000.zip --split visit_split.csv --out results --cache feature_cache
   ```

   | Argument | Description |
   |---|---|
   | `--mon`, `--unmon` | The two input ZIP files |
   | `--split` | `visit_split.csv` |
   | `--out` | Output folder (model, `validation.csv`, `test_predictions.csv`, `result.json`) |
   | `--cache` | Folder for the feature cache. Use a **new path** whenever the data or the features change |

   The final run recorded in `metrics.json` took about 166 seconds.

3. Predict one fragment with the saved model:

   ```bash
   python predict.py --model ExtraCredit_Final.joblib path/to/example_split_0.cell
   ```

   Example output format: `label=... monitored_score=... gate_score=...`

   - `label=-1` means unmonitored.
   - `monitored_score` is the output of the detector. `gate_score` is the score used for the final decision.
   - `predict.py` accepts only one `*_split_0.cell` – `*_split_4.cell` file. A `*_join.cell` file is rejected.

## 6. Method Summary

- **Stage 1 — detector:** `LGBMClassifier` (monitored vs. unmonitored). 180 trees, `num_leaves=31`, `min_child_samples=45`.
- **Stage 2 — site classifier:** `LGBMClassifier` trained on monitored fragments only (25 classes). 100 trees, `num_leaves=15`, `min_child_samples=35`.
- **Shared settings:** `learning_rate=0.08`, `colsample_bytree=0.65`, `max_bin=47`, `random_state=42`, deterministic mode (all in `model_config.json`).
- **Decision rule:** the candidate rules and thresholds were compared on the validation split by the mean of accuracy and Macro-F1. The chosen rule is **`joint_site`** with threshold **0.30** (validation score 0.3774). If the score is at least the threshold, the predicted website is returned; otherwise `-1`.
- **Final model:** refit on all training visits with the selected rule, then evaluated once on the test visits. Reloading the saved model reproduces the 10,000 saved test predictions.

## 7. Modifying the Experiment

- To change the models, edit the model-creation function (`fit_model`) in `train.py`, or the threshold ranges in `train.py`.
- If you change the code, **select the threshold again** from the new `validation.csv`, and record the new results in a separate file instead of overwriting the existing test results.
- When comparing with other single-fragment models, share `visit_split.csv`, and decide features, model, and threshold only on the validation split inside training.

## 8. Notes

- Reference work: [TrafficSliver](https://orbilu.uni.lu/handle/10993/44415), [Tik-Tok](https://www.petsymposium.org/popets/2020/popets-2020-0043.php)
- The `Data_Preparation/` folder in this branch is reserved for Minju Yoon's Extra Credit data preparation.
