import numpy as np
import pandas as pd

UNMON = -1


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_data(common, splits):
    mon = pd.read_csv(common / "mon_features.csv")
    unmon = pd.read_csv(common / "unmon_features.csv")
    require(mon.columns.equals(unmon.columns), "Shared schemas differ")
    require(UNMON not in set(mon.label) and set(unmon.label) == {UNMON},
            "Unexpected monitored/unmonitored labels")
    features = [c for c in mon if c not in {"sample_id", "label"}]
    require(len(features) == 190, "Unexpected shared feature count")
    shared = pd.concat([mon, unmon], ignore_index=True).set_index(
        "sample_id", verify_integrity=True
    )
    train, test = [
        pd.read_csv(splits / f"openworld_{name}.csv").set_index(
            "sample_id", verify_integrity=True
        ) for name in ("train", "test")
    ]
    closed = pd.read_csv(splits / "monitored_features_split.csv").set_index(
        "sample_id", verify_integrity=True
    )
    require(train.index.intersection(test.index).empty, "Train/test overlap")
    require(set(train.index) | set(test.index) == set(shared.index),
            "Split IDs do not cover the shared data")
    for name, frame in (("train", train), ("test", test)):
        require(frame.split.eq(name).all(), f"Unexpected split column in {name}")
        require(frame.label.eq(shared.loc[frame.index, "label"]).all(),
                f"Label mismatch in {name}")
        require(frame.binary_y.eq(frame.label.ne(UNMON).astype(int)).all(),
                f"Binary label mismatch in {name}")
        monitored = frame.loc[frame.label.ne(UNMON), "label"].sort_index()
        require(closed.loc[closed.split.eq(name), "label"].sort_index().equals(monitored),
                f"Closed-world CSV disagrees with {name}")
    # SVM uses a fixed zero replacement. It requires no statistics from test.
    x = shared[features].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return x, train.label, test.label


