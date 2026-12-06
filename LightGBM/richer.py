"""Single-fragment Extra Credit experiment on the team's archived dataset."""
from pathlib import Path, PurePosixPath
import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from extract_features import NAME, SKIP, open_cell_archive

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
PROBABILITIES = np.arange(0.30, 0.801, 0.05)
QUANTILES = np.array([.05, .15, .25, .5, .75, .85, .95, 1])
TIME_BINS = np.r_[0, np.geomspace(.003, 120, 30), np.inf]
GAP_BINS = np.r_[0, np.geomspace(.0001, 20, 24), np.inf]
SEQUENCE_LEN = 128


def describe(values):
    if not len(values):
        return np.zeros(len(QUANTILES) + 2)
    return np.r_[np.quantile(values, QUANTILES), np.mean(values), np.std(values)]


def representation(trace):
    n = len(trace)
    times = np.abs(trace)
    if n:
        times -= times[0]
        times = np.maximum(times, 0)
    direction = (trace > 0).astype(np.int8)
    incoming, outgoing = times[direction == 0], times[direction == 1]
    elapsed = times[-1] if n else 0
    parts = [[n, len(incoming), len(outgoing), elapsed, len(outgoing)/max(1,n)]]
    for stream in (times, incoming, outgoing):
        gaps = np.maximum(np.diff(stream), 0)
        parts.extend([
            describe(stream), describe(gaps),
            np.histogram(stream, bins=TIME_BINS)[0],
            np.histogram(gaps, bins=GAP_BINS)[0],
        ])
        if n and elapsed > 0:
            parts.append(np.histogram(stream/elapsed,bins=np.linspace(0,1,21))[0])
        else:
            parts.append(np.zeros(20))
    cut = np.flatnonzero(np.diff(direction))+1
    starts = np.r_[0,cut] if n else np.array([],dtype=int)
    length = np.diff(np.r_[starts,n])
    for d in (0,1):
        parts.append(describe(length[direction[starts]==d]))
    for width in (3,5,7):
        weights = 2**np.arange(width)
        ngrams = sliding_window_view(direction,width) @ weights if n >= width else np.empty(0,dtype=int)
        parts.append(np.bincount(ngrams,minlength=2**width)/max(1,len(ngrams)))
    ordered = np.zeros(SEQUENCE_LEN)
    sample = direction[:SEQUENCE_LEN]
    ordered[:len(sample)] = 2*sample-1
    parts.append(ordered)
    return np.concatenate(parts).astype(np.float32)


def load(path, mon):
    rows, features = [], []
    with open_cell_archive(path) as z:
        for e in z.infolist():
            name = PurePosixPath(e.filename).name
            if not name.endswith(".cell") or name.startswith("._"):
                continue
            match = NAME.fullmatch(name)
            if match is None:
                raise ValueError(f"Unexpected cell file {name}")
            visit, part = match.group("visit", "part")
            if part is None:
                continue
            if e.file_size:
                with z.open(e) as stream:
                    packets = np.loadtxt(stream, usecols=(0,1), ndmin=2)
                trace = packets[SKIP:,0]*packets[SKIP:,1]
            else:
                trace = np.empty(0)
            prefix = "mon" if mon else "unmon"
            rows.append((f"{prefix}:{visit}", int(part), int(visit.split("-")[0]) if mon else -1,
                         len(trace)))
            features.append(representation(trace))
    return pd.DataFrame(rows,columns=["visit_id","part","label","retained_packets"]),np.stack(features)


def measure(y, pred, score):
    act, det = y != -1, pred != -1
    tn, fp, fn, tp = map(int,confusion_matrix(act,det,labels=[False,True]).ravel())
    return dict(accuracy=accuracy_score(y,pred), macro_f1=f1_score(y,pred,average="macro"),
                monitored_site_accuracy=accuracy_score(y[act],pred[act]), recall=tp/(tp+fn),
                precision=tp/(tp+fp) if tp+fp else 0, fpr=fp/(fp+tn), auc=roc_auc_score(act,score),
                tn=tn,fp=fp,fn=fn,tp=tp)


def site_scores(model, method, x):
    if method == "extra_trees":
        probabilities = model.predict_proba(x)
        winner = probabilities.argmax(axis=1)
        return model.classes_[winner], probabilities.max(axis=1)
    return model.predict(x), None


def gate_scores(score, confidence):
    yield "monitored", score
    if confidence is not None:
        joint = score*confidence
        yield "joint_site", joint/np.maximum(joint+1-score, 1e-12)


