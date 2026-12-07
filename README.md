# EML — Website Fingerprinting on Tor Traffic

This repository contains the code and results of team **EML** for our machine learning course project. We compare machine learning models for website fingerprinting (WF) using features of encrypted Tor traffic, in both closed-world and open-world settings.

The `main` branch holds this overview only. The code of each part is in its own branch, linked below.

## Background

Website fingerprinting is a traffic-analysis attack that infers which website a user visits from encrypted traffic patterns, without access to the page contents. Even when users rely on an anonymity system such as Tor, a passive local eavesdropper (e.g., a network administrator, an ISP, or a malicious Tor guard relay) can observe metadata such as packet directions and timing between the user and the entry relay. The adversary only observes traffic; it never inserts, modifies, or drops packets. Because different websites produce distinguishable traffic patterns, a machine learning classifier can exploit them to infer browsing activity.

Open-world WF adds a further challenge. When visits to unmonitored websites far outnumber visits to monitored ones, even a small false-positive rate leads to low precision (the base rate fallacy). Our central question is how reliably visited websites can be identified from observable traffic metadata, and how performance changes once unmonitored websites are included.

## Tasks

| Setting | Task | Classes |
|---|---|---|
| Closed-world | Classify a trace into one of the monitored websites | 95 (labels 0–94) |
| Open-world (binary) | Monitored (`1`) vs. unmonitored (`-1`) | 2 |
| Open-world (multi-class) | 95 monitored websites + one unmonitored class (`-1`) | 96 |

## Data

Each trace is a sequence of packet timestamps and directions collected while visiting a website through Tor.

- **Monitored:** 95 websites × 10 subpages × 20 visits = 19,000 traces
- **Unmonitored:** 10,000 traces from websites outside the monitored set
- **Features:** fixed-length vectors of 190 features extracted from the traces
- **Split:** one common train/test split (train 23,200 / test 5,800) shared by all models, so that differences in performance come from the model and not from the data

Candidate feature groups were packet direction, packet timing, cumulative traffic, burst features, and summary statistics (packet counts, direction ratios, duration).

## Evaluation

- Closed-world: accuracy (with K-fold cross-validation on the training data)
- Open-world: true positive rate, false positive rate, precision, precision-recall curve, and ROC
- Hyperparameters are tuned with cross-validation on the training set; final performance is measured on the held-out test set

## Team

**Team Lead:** Narim Park (박나림)

| Member | Role | Code |
|---|---|---|
| Kanghee Lim (임강희) | Data analysis and preprocessing | [`DataAnalysis&Preprocessing`](https://github.com/nariming/EML/tree/DataAnalysis%26Preprocessing) |
| Jiayi Liu (유가의) | Feature extraction | [`FeatureExtraction`](https://github.com/nariming/EML/tree/FeatureExtraction) |
| Narim Park (박나림) | SVM | [`SVM`](https://github.com/nariming/EML/tree/SVM) |
| Minju Yoon (윤민주) | Tree Ensemble | [`TreeEnsembles`](https://github.com/nariming/EML/tree/TreeEnsembles) |
| Seoyeon Choi (최서연) | k-NN | [`KNN`](https://github.com/nariming/EML/tree/KNN) |
| Sejin Hwang (황세진) | Performance comparison | [`Testing`](https://github.com/nariming/EML/tree/Testing) |

All members contributed to the result analysis and the final presentation.

## How to Run

Instructions for running each part are in the README of its branch.

| Part | README |
|---|---|
| Data analysis and preprocessing | [README](https://github.com/nariming/EML/blob/DataAnalysis%26Preprocessing/README.md) |
| Feature extraction | [README](https://github.com/nariming/EML/blob/FeatureExtraction/README.md) |
| SVM | [README](https://github.com/nariming/EML/blob/SVM/README.md) |
| Tree Ensemble | [README](https://github.com/nariming/EML/blob/TreeEnsembles/README.md) |
| k-NN | [README](https://github.com/nariming/EML/blob/KNN/README.md) |
| Performance comparison | [README](https://github.com/nariming/EML/blob/Testing/README.md) |

## Extra Credit — Single-fragment Website Fingerprinting

For the Extra Credit, we classify a **single fragment** of a visit instead of a full trace: each sample is one `.cell` fragment file, labeled as one of 25 monitored websites (`0`–`24`) or unmonitored (`-1`). This uses separate Extra Credit data, not the feature CSV files of the main project.

All Extra Credit work is in the [`ExtraCredit`](https://github.com/nariming/EML/tree/ExtraCredit) branch.

| Part | Member | Code and README |
|---|---|---|
| Data preparation | Minju Yoon (윤민주) | [`Data_Preparation/`](https://github.com/nariming/EML/blob/ExtraCredit/Data_Preparation) · [README](https://github.com/nariming/EML/blob/ExtraCredit/Data_Preparation/README.md) |
| Two-stage LightGBM classifier | Seoyeon Choi (최서연) | [`LightGBM/`](https://github.com/nariming/EML/tree/ExtraCredit/LightGBM) · [README](https://github.com/nariming/EML/blob/ExtraCredit/LightGBM/README.md) |

## References

1. N. Mathews et al., "SoK: A Critical Evaluation of Efficient Website Fingerprinting Defenses," IEEE S&P, 2023.
2. M. S. Rahman et al., "Tik-Tok: The Utility of Packet Timing in Website Fingerprinting Attacks," PoPETs, 2020.
3. J. Hayes and G. Danezis, "k-fingerprinting: A Robust Scalable Website Fingerprinting Technique," USENIX Security, 2016.
4. T. Wang, "High Precision Open-World Website Fingerprinting," IEEE S&P, 2020.
