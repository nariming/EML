# Random Forest - Website Fingerprinting Classification

## Input & Output

### Input

* `mon_features.csv`: Monitored website traffic features (95 classes, 19,000 samples × 192 columns)
* `unmon_features.csv`: Unmonitored website traffic features (label `-1`, 10,000 samples × 192 columns)
* `openworld_train.csv`: Training dataset mapping (`sample_id`, `label`, 23,200 samples)
* `openworld_test.csv`: Test dataset mapping (`sample_id`, `label`, 5,800 samples)

### Output

* `RandomForestClassifier_ClosedWorld.joblib`
* `RandomForestClassifier_OpenWorld_Bin.joblib`
* `RandomForestClassifier_OpenWorld.joblib`
* Output files are saved in `Tree_Ensembles_Model.zip`



---

## How to Run

1. **Upload Data**: Upload the 4 input CSV files to `/content/` in Google Colab
2. **Check Dependencies**: Ensure `pandas`, `numpy`, `scikit-learn`, `seaborn`, `matplotlib`, and `joblib` are installed.
3. **Execute Cells**: Run the notebook cells sequentially from data preprocessing through the 3 training and tuning pipelines.

---

## Tunable Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `CSV_MON`, `CSV_UNMON`, `CSV_TRAIN`, `CSV_TEST` | `/content/*.csv` | Input CSV file paths |
| `UNMON_LABEL` | `-1` | Class label for unmonitored traffic |
| `n_estimators` | `20` | Number of trees for initial feature importance extraction |
| `criterion` | `"entropy"` | Split quality criterion (`"gini"` or `"entropy"`) |
| `feature_imp.head(20)` | `20` | Number of top features selected out of 190 |

---

## Saved Model Files (Tree_Ensembles_Models.zip)

* **`RandomForestClassifier_ClosedWorld.joblib`**: Multi-class classifier (95 classes) identifying specific monitored websites.
* **`RandomForestClassifier_OpenWorld_Bin.joblib`**: Binary classifier (2 classes: `1` vs. `-1`) distinguishing monitored vs. unmonitored traffic.
* **`RandomForestClassifier_OpenWorld.joblib`**: Multi-class classifier (96 classes) identifying 95 monitored classes (`0`–`94`) and 1 unmonitored class (`-1`).
