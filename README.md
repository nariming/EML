# Model Performance Evaluation and Comparison

## 1. Requirements

Install the following dependencies in a Python 3 environment:

```bash
python -m pip install numpy pandas matplotlib scikit-learn==1.8.0
```

The original Random Forest experiment used scikit-learn 1.8.0. The exact Python version and versions of the other libraries were not recorded in the supplied scripts.

## 2. Directory Structure

Arrange the input files and scripts as follows. The `evaluation` directory name is an example; the relative file locations must be preserved.

```text
project/
├── mon_features.csv
├── unmon_features.csv
├── openworld_train.csv
├── openworld_test.csv
├── SVM.ipynb
├── KNN_Results_and_Code.zip
└── evaluation/
    ├── README.md
    ├── random_forest_common.py
    └── compare_models.py
```

The KNN ZIP archive must contain the following files at its root:

- `KNN_Results.csv`
- `KNN_ClosedWorld_Predictions.csv`
- `KNN_OpenWorld_Predictions.csv`

Do not clear the saved outputs in `SVM.ipynb`. The comparison script reads JSON results directly from notebook cells at zero-based indices 7 and 9. The ZIP archive does not need to be extracted.

## 3. Run the Experiments

From the `project` directory, execute the following commands in order.

### Step 1: Train and Evaluate Random Forest

```bash
python evaluation/random_forest_common.py
```

This runs both Closed-world and Open-world experiments using the common train/test split. It selects the top 20 features using training data only and trains the final Random Forest models with a fixed random seed of 42.

To run each scenario separately, use:

```bash
python evaluation/random_forest_common.py cw
python evaluation/random_forest_common.py ow
```

Both scenarios must be completed before running the comparison script, unless their result JSON files already exist.

### Step 2: Generate Model Comparison Results

```bash
python evaluation/compare_models.py
```

This script loads the saved SVM and k-NN results and the newly generated Random Forest results. It checks the saved k-NN predictions against the common test sample IDs and labels, verifies Accuracy and Macro-F1, and generates comparison tables and figures.

Neither SVM nor k-NN is retrained by this script. Jupyter Notebook is not required to run the two Python scripts.

## 4. Generated Files

All generated files are saved in the `evaluation` directory.

### Random Forest Results

For each scenario (`cw` and `ow`):

| File | Description |
|---|---|
| `rf_<mode>_results.json` | Evaluation metrics and experiment settings |
| `rf_<mode>_predictions.csv` | Sample IDs, true labels, and predicted labels (including monitored scores for Open-world) |
| `rf_<mode>_feature_importance.csv` | Feature importance scores |

### Model Comparison Tables

| File | Description |
|---|---|
| `classification_results.csv` | Closed-world and Open-world Accuracy and Macro-F1 |
| `detection_results.csv` | Binary detection metrics, confusion matrix counts, and available ROC-AUC scores |
| `base_rate_results.csv` | Estimated precision at different unmonitored-to-monitored ratios |

### Visualizations

| File | Description |
|---|---|
| `01_classification.png` | Classification performance comparison |
| `02_openworld_detection.png` | Open-world TPR, FPR, and Precision comparison |
| `03_base_rate.png` | Base-rate sensitivity analysis |
| `04_confusion_matrices.png` | Binary detection confusion matrices |

## 5. Reproducibility Notes

- The feature CSV files must contain the same 190 features, unique sample IDs, and consistent labels. The common split files must contain `sample_id`, `label`, `split`, and `binary_y` columns. The label `-1` represents unmonitored samples.
- The comparison script expects the original saved k-NN predictions and SVM notebook output structure. Modified results may fail its validation checks.
- Random Forest is retrained using previously selected hyperparameters; no additional grid search is performed. The earlier tuning split may overlap with the common test set.
- SVM and k-NN results are reused rather than independently reproduced through model training.
- ROC-AUC is unavailable for k-NN because continuous prediction scores are not provided.
- Base-rate precision estimates assume that the measured TPR and FPR remain constant.
