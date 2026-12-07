# Task 4: train / validation rows, model pipeline and scoring shared by the sub-tasks
import os
import sys

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import OUT, build_table, make_preprocessor, split, xy


def train_val():
    train, val, _test = split(build_table())
    X_train, y_train = xy(train)
    X_val, y_val = xy(val)
    return X_train, y_train, X_val, y_val


def pipe(model):
    return Pipeline([("prep", make_preprocessor()), ("model", model)])


def scores(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    pred = model.predict(X_val)
    return {
        "train_accuracy": accuracy_score(y_train, model.predict(X_train)),
        "val_accuracy": accuracy_score(y_val, pred),
        "val_precision": precision_score(y_val, pred, zero_division=0),
        "val_recall": recall_score(y_val, pred),
        "val_f1": f1_score(y_val, pred, zero_division=0),
    }


def score_models(models, filename, title):
    os.makedirs(OUT, exist_ok=True)
    data = train_val()

    rows = []
    for name, model in models.items():
        rows.append({"model": name, **scores(model, *data)})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(os.path.join(OUT, filename), index=False)

    print(f"== {title} (validation; precision / recall / F1 for the churn class) ==")
    print(table.to_string(index=False))
    return table
