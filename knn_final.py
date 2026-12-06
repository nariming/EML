import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

CLOSED_FILE = "KNeighborsClassifier_ClosedWorld.joblib"
OPEN_FILE = "KNeighborsClassifier_OpenWorld.joblib"


def fit_open(features, labels):
    scaler = StandardScaler().fit(features)
    vectors = scaler.transform(features)
    monitored = labels.to_numpy() != -1
    models = [
        NearestNeighbors(n_neighbors=3, algorithm="brute", metric="manhattan", n_jobs=2)
        .fit(vectors[mask])
        for mask in (monitored, ~monitored)
    ]
    return dict(scaler=scaler, monitored=models[0], unmonitored=models[1],
                site_labels=labels.to_numpy()[monitored], features=list(features.columns))


def score_open(model, features):
    clean = features.loc[:, model["features"]].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    query = model["scaler"].transform(clean)
    with threadpool_limits(2):
        d_mon, i_mon = model["monitored"].kneighbors(query)
        d_unmon = model["unmonitored"].kneighbors(query, return_distance=True)[0]
    d_mon = d_mon.mean(axis=1)
    d_unmon = d_unmon.mean(axis=1)
    score = (d_unmon - d_mon) / np.maximum(d_unmon + d_mon, 1e-12)
    return score, model["site_labels"][i_mon[:, 0]]


def predict_open(model, features):
    score, site = score_open(model, features)
    return np.where(score >= model["threshold"], site, -1)


def calibrate_open(features, labels):
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    scores = np.empty(len(labels))
    for fit, val in cv.split(features, labels):
        fold_model = fit_open(features.iloc[fit], labels.iloc[fit])
        scores[val], _ = score_open(fold_model, features.iloc[val])
    fpr, tpr, thresholds = roc_curve(labels.ne(-1), scores, drop_intermediate=False)
    best = min(np.flatnonzero(fpr <= 0.05), key=lambda i: (-tpr[i], fpr[i], -thresholds[i]))
    model = fit_open(features, labels)
    model["threshold"] = float(thresholds[best])
    return model, float(fpr[best]), float(tpr[best])


def result(scenario, labels, prediction):
    row = dict(scenario=scenario, n_test=len(labels), accuracy=accuracy_score(labels, prediction),
               macro_f1=f1_score(labels, prediction, average="macro"))
    if labels.eq(-1).any():
        monitored = labels.ne(-1).to_numpy()
        detected = prediction != -1
        tp, fp = int(sum(monitored & detected)), int(sum(~monitored & detected))
        row.update(tp=tp, fp=fp, fn=int(sum(monitored))-tp, tn=int(sum(~monitored))-fp,
                   fpr=fp/sum(~monitored), precision=tp/(tp+fp) if tp+fp else 0.0,
                   recall=tp/sum(monitored))
    return row


def save_predictions(out, name, labels, prediction):
    pd.DataFrame(dict(y_true=labels, y_pred=prediction)).to_csv(
        out / name, index_label="sample_id")
