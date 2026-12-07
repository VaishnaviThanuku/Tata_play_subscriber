# Part B: table, split, preprocessing and tuned models shared by every task
import json
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# feature lists and recharge features live in src/features.py (also used by Part D)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from features import (CATEGORICAL, LEAKY_CATEGORICAL, LEAKY_NUMERIC, NUMERIC, SNAPSHOT,  # noqa: F401
                      add_recharge_features)

CLEAN = os.path.join("data", "clean")
OUT = "outputs"
TARGET = "churned"
SEED = 42

COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300


def build_table():
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    rech = pd.read_csv(os.path.join(CLEAN, "recharges.csv"), parse_dates=["recharge_date"])
    return add_recharge_features(subs, rech)


def split(table):
    # 20% test first, then the rest into train (60% of all) and validation (20% of all)
    rest, test = train_test_split(table, test_size=0.2, stratify=table[TARGET], random_state=SEED)
    train, val = train_test_split(rest, test_size=0.25, stratify=rest[TARGET], random_state=SEED)
    return train, val, test


def make_preprocessor(numeric=NUMERIC, categorical=CATEGORICAL):
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)])


def xy(df, numeric=NUMERIC, categorical=CATEGORICAL):
    return df[numeric + categorical], df[TARGET]


# Tasks 6-7: rebuild both models with the parameters Task 5 found
def tuned_pipelines():
    with open(os.path.join(OUT, "tuned_params.json"), encoding="utf-8") as f:
        best = json.load(f)

    rf = RandomForestClassifier(random_state=SEED, **best["random_forest"])
    lr = LogisticRegression(max_iter=1000, **best["logistic_regression"])
    return {
        "random_forest": Pipeline([("prep", make_preprocessor()), ("model", rf)]),
        "logistic_regression": Pipeline([("prep", make_preprocessor()), ("model", lr)]),
    }
