```markdown
# Extra Credit — Data Preparation

This script extracts 190 statistical and packet-level features from network traffic traces (`.cell`) protected by the Traffic Sliver BWF defense, generating datasets ready for Website Fingerprinting (WFP) classification models.

* **Reference Implementation**: [nariming/EML - shared_features.ipynb by Gaeui Yu](https://github.com/nariming/EML/blob/FeatureExtraction/shared_features.ipynb)

---

## 1. Requirements

- Python 3.12 (the version used to run the experiments)
- Libraries: `numpy`, `pandas`

```bash
pip install numpy pandas

```

### 2. How to Run

1. Update the dataset directory paths at the top of `features.py` to match your local environment:
```python
MON_PATH = 'path/to/mon_25'       # e.g., './dataset/mon_25'
UNMON_PATH = 'path/to/unmon_5000' # e.g., './dataset/unmon_5000'

```


2. Run the feature extraction script:
```bash
python features.py

```


3. Once execution completes, `mon_features.csv` and `unmon_features.csv` will be generated in the same directory as the script.

---

## 3. Input

All `.cell` files inside `MON_PATH` (`mon_25`) and `UNMON_PATH` (`unmon_5000`) are processed as input.

| Item | Specification | Description |
| --- | --- | --- |
| Directory Paths | `MON_PATH` (`mon_25`)<br>

<br>`UNMON_PATH` (`unmon_5000`) | Folders containing split and merged traffic traces (`.cell`) |
| Filename Format (Split) | `{site_id}-{sample_id}_split_{split_id}.cell` | Individual sub-traces split across paths (e.g., `0-0_split_0.cell`) |
| Filename Format (Join) | `{site_id}-{sample_id}_join.cell` | Merged traffic trace combining splits (e.g., `0-0_join.cell`) |
| Internal Format | Tab-separated (`\t`), no header | Two columns per packet: `timestamp` and `direction` (`+1` outgoing, `-1` incoming) |

> **Note**: For unmonitored files (`unmon_5000`), the `{site_id}` prefix in the filename is ignored during labeling and assigned `-1` uniformly.

---

## 4. Output

Extracted feature vectors are saved as CSV files with floating-point values formatted to four decimal places (`%.4f`).

### Overview

| Output File | Source Folder | Shape (Rows × Cols) | Description |
| --- | --- | --- | --- |
| **`mon_features.csv`** | `mon_25` | `30000 × 192` | Extracted features for monitored websites (`0 ~ 24`) |
| **`unmon_features.csv`** | `unmon_5000` | `30000 × 192` | Extracted features for unmonitored background websites |

### Column Schema

| Column Index | Column Name(s) | Description |
| --- | --- | --- |
| **`0 ~ 189`** | `total_pkts`, ..., `cumul_100` | 190 traffic features computed via `feats()` |
| **`190`** | `label` | Website class ID (`-1` denotes unmonitored) |
| **`191`** | `split` | Split index (`0 ~ 4` for `_split_X`, `-1` for `_join`) |

---

## 5. Edge-Case Handling

* Initial Packet Skipping (`SKIP = 14`): To exclude connection establishment and handshake noise, the first 14 packets of each trace are discarded, and timestamps are reset to `0` starting from the 15th packet.
* Zero-Padding for Empty or Short Traces: Unlike unsplit datasets (`mon_standard`, `unmon_standard10`), Traffic Sliver splitting (`mon_25`, `unmon_5000`) can produce sub-traces with 0 bytes (0 packets) or 14 or fewer packets (`len <= SKIP`) on underutilized paths. To prevent indexing and array-length errors inside `feats()`, traces with `len <= 14` bypass feature calculation and are **zero-padded across all 190 feature columns (`0.0000`)**.





```

```