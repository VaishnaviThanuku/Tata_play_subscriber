# Task 3: fit the preprocessor on the training rows only
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import build_table, make_preprocessor, split, xy


def fit_on_training_rows():
    table = build_table()
    train, val, _test = split(table)
    X_train, _ = xy(train)
    X_val, _ = xy(val)
    prep = make_preprocessor().fit(X_train)
    return table, train, X_train, X_val, prep
