"""Predict a provided single-fragment .cell file with the release model."""
import argparse
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from richer import representation, gate_scores, SKIP
from train import score

def predict_features(bundle, vectors):
    with threadpool_limits(2):
        probability, site, confidence = score(bundle, vectors)
    decision = dict(gate_scores(probability, confidence))[bundle["gate"]]
    return np.where(decision >= bundle["threshold"], site, -1), probability, decision


def predict_cell(bundle, path):
    if path.suffix != ".cell" or path.stem.endswith("_join"):
        raise ValueError("Provide one *_split_0.cell through *_split_4.cell file")
    if path.stat().st_size:
        packets = np.loadtxt(path, usecols=(0, 1), ndmin=2)
        trace = packets[SKIP:, 0] * packets[SKIP:, 1]
    else:
        trace = np.empty(0)
    return predict_features(bundle, representation(trace)[None, :])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model", type=Path, required=True)
    args.add_argument("cell", type=Path)
    params = args.parse_args()
    prediction, monitored_score, gate = predict_cell(joblib.load(params.model), params.cell)
    print(f"label={int(prediction[0])} monitored_score={monitored_score[0]:.6f} gate_score={gate[0]:.6f}")
