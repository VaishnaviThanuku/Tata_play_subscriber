# Task 2(c): the same random forest with and without the two leaky columns
import os
import sys

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import (CATEGORICAL, LEAKY_CATEGORICAL, LEAKY_NUMERIC, NUMERIC, OUT, SEED, TARGET,
                           build_table, make_preprocessor, split, xy)


def train_and_score(train, val, numeric, categorical):
    model = Pipeline([
        ("prep", make_preprocessor(numeric, categorical)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=SEED)),
    ])
    model.fit(*xy(train, numeric, categorical))

    X_val, y_val = xy(val, numeric, categorical)
    pred = model.predict(X_val)
    return accuracy_score(y_val, pred), f1_score(y_val, pred)


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val, _test = split(build_table())

    runs = [
        ("with leaky columns", NUMERIC + LEAKY_NUMERIC, CATEGORICAL + LEAKY_CATEGORICAL),
        ("without leaky columns", NUMERIC, CATEGORICAL),
    ]
    rows = []
    for label, numeric, categorical in runs:
        acc, f1 = train_and_score(train, val, numeric, categorical)
        rows.append({
            "features": label,
            "n_features": len(numeric) + len(categorical),
            "val_accuracy": round(acc, 3),
            "val_f1_churn": round(f1, 3),
        })
    leak = pd.DataFrame(rows)
    leak.to_csv(os.path.join(OUT, "leakage_experiment.csv"), index=False)

    print("== (c) leakage experiment (RandomForest, 100 trees, validation set) ==")
    print(leak.to_string(index=False))

    # why the leaky columns are so strong
    by_closure = train.groupby("closure_request_logged")[TARGET].agg(["size", "mean"]).round(3)
    blank_next = pd.crosstab(train["next_cycle_recharge_inr"].isna(), train[TARGET])
    print("\ntraining rows, churn rate by closure_request_logged:", by_closure.to_dict("index"))
    print("training rows, next_cycle_recharge_inr blank vs churned:", blank_next.to_dict())


if __name__ == "__main__":
    main()
