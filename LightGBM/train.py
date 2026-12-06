"""Visit-grouped LightGBM comparison on the course's single-fragment files."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from richer import load, measure, gate_scores


def fit_model(x, y):
    shared = dict(n_jobs=2, random_state=42, verbosity=-1, max_bin=47,
                  learning_rate=.08, colsample_bytree=.65, deterministic=True, force_col_wise=True)
    detector = LGBMClassifier(n_estimators=180, num_leaves=31, min_child_samples=45, **shared)
    detector.fit(x, y != -1)
    mon = y != -1
    sites = LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=35, **shared)
    sites.fit(x[mon], y[mon])
    return dict(detector=detector, site_model=sites)


def score(model, x):
    detector = model["detector"]
    site_model = model["site_model"]
    data = pd.DataFrame(x, columns=detector.feature_name_)
    p_mon = detector.predict_proba(data)[:, 1]
    probs = site_model.predict_proba(data)
    return p_mon, site_model.classes_[probs.argmax(axis=1)], probs.max(axis=1)


def main(mon, unmon, split, out, cache):
    started = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    if (cache / "matrix.npy").is_file() and (cache / "rows.csv").is_file():
        meta = pd.read_csv(cache / "rows.csv")
        x = np.load(cache / "matrix.npy")
    else:
        m, mx = load(mon, True)
        u, ux = load(unmon, False)
        meta, x = pd.concat([m, u], ignore_index=True), np.concatenate([mx, ux])
        cache.mkdir(parents=True, exist_ok=True)
        meta.to_csv(cache / "rows.csv", index=False)
        np.save(cache / "matrix.npy", x)
    print(f"Loaded {len(meta)} fragments, {x.shape[1]} features in {time.perf_counter()-started:.1f}s", flush=True)
    visits = pd.read_csv(split)
    assert len(x) == len(meta)
    assert meta.groupby("visit_id").part.agg(lambda parts: sorted(parts) == list(range(5))).all()
    pd.testing.assert_series_equal(meta.groupby("visit_id").label.first().sort_index(),
                                   visits.set_index("visit_id").label.sort_index())
    pool = visits[visits.partition.eq("train")]
    fit, val = train_test_split(pool, test_size=.25, stratify=pool.label, random_state=42)
    fit_mask, val_mask, train_mask, test_mask = [meta.visit_id.isin(ids).to_numpy() for ids in (
        fit.visit_id, val.visit_id, pool.visit_id, visits.loc[visits.partition.eq("test"), "visit_id"])]
    assert not (fit_mask & val_mask).any() and not (train_mask & test_mask).any()
    y = meta.label.to_numpy()
    with threadpool_limits(2):
        model = fit_model(x[fit_mask], y[fit_mask])
        probability, labels, confidence = score(model, x[val_mask])
        candidates = []
        for gate, gate_score in gate_scores(probability, confidence):
            settings = np.arange(.3, .801, .05) if gate == "monitored" else np.arange(.1, .551, .05)
            for threshold in np.round(settings, 2):
                row = measure(y[val_mask], np.where(gate_score >= threshold, labels, -1), probability)
                candidates.append(dict(gate=gate, threshold=threshold,
                                       selection_score=(row["accuracy"]+row["macro_f1"])/2, **row))
        val_table = pd.DataFrame(candidates).sort_values(["selection_score","macro_f1"], ascending=False)
        val_table.to_csv(out/"validation.csv", index=False)
        best = val_table.iloc[0]
        print(best.to_json(), flush=True)
        final = fit_model(x[train_mask], y[train_mask])
        final.update(gate=str(best.gate), threshold=float(best.threshold), n_features=x.shape[1])
        model_path = out/"ExtraCredit_Final.joblib"
        joblib.dump(final, model_path, compress=3)
        saved = joblib.load(model_path)
        p, site, confidence = score(saved, x[test_mask])
        gate = dict(gate_scores(p,confidence))[saved["gate"]]
    pred = np.where(gate>=saved["threshold"], site, -1)
    result = dict(method="LightGBM two-stage", gate=saved["gate"], threshold=saved["threshold"],
                  n_features=x.shape[1], n_test=int(test_mask.sum()), validation_score=float(best.selection_score),
                  wall_seconds=time.perf_counter()-started, **measure(y[test_mask],pred,p))
    meta.loc[test_mask].assign(y_pred=pred,score_mon=p,score_gate=gate,candidate_site=site).to_csv(
        out/"test_predictions.csv",index=False)
    (out/"result.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2), flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("mon","unmon","split","out","cache"):
        p.add_argument(f"--{name}",required=True,type=Path)
    main(**vars(p.parse_args()))
