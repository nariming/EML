# Feature Extraction: Shared Features for WF on Tor Traffic

This directory contains the code that turns raw Tor traces into the feature tables shared by all models of team EML.

## Overview

Each trace is a list of signed timestamps, where the sign is the packet direction. For every trace we compute 190 features. The first 14 packets are skipped, because they follow almost the same pattern in monitored traces, which would make it too easy to tell monitored and unmonitored traces apart.

## Data

- **Input:** `mon_standard.pkl` and `unmon_standard10.pkl` (course data, unzipped)
- **Output:** `mon_features.csv` (19,000 traces) and `unmon_features.csv` (10,000 traces)
- **Features:** 190 per trace, computed from the 15th packet onward
- **Labels:** monitored websites 0-94, unmonitored -1

## How to Run

1. Open `shared_features.ipynb` in Google Colab.
2. Upload both `.pkl` files to `/content/` and wait until the upload finishes.
3. Run all cells (Runtime > Run all). It takes about 1-2 minutes.
4. Download `mon_features.csv` and `unmon_features.csv`.

Expected output:

```
feature count: 190
mon_features.csv: (19000, 192) | sites: 95
unmon_features.csv: (10000, 192)
```

To run locally, change `MON_PATH` and `UNMON_PATH` in Cell 1. Requires Python 3, `numpy` and `pandas`.

## Output Format

Each row is one trace with the columns `sample_id`, 190 features, and `label`.

- **`sample_id`:** row index over both files (monitored 0-18,999, unmonitored 19,000-28,999)
- **`label`:** monitored website 0-94, unmonitored -1

| Feature group | Count |
| --- | --- |
| Packet counts, ratios, duration | 6 |
| First 30 packets (outgoing / incoming) | 2 |
| Inter-arrival time statistics (all / out / in) | 15 |
| Burst statistics | 7 |
| First 10 burst lengths | 10 |
| Outgoing packets per 20-packet chunk | 50 |
| Cumulative signed packet count (CUMUL) | 100 |

## Using the Tables

```python
import pandas as pd

mon = pd.read_csv('mon_features.csv')
unmon = pd.read_csv('unmon_features.csv')

# Closed-world: monitored websites only
X = mon.drop(columns=['sample_id', 'label'])
y = mon['label']

# Open-world: monitored + unmonitored
data = pd.concat([mon, unmon], ignore_index=True)
X = data.drop(columns=['sample_id', 'label'])
y = data['label']
```
