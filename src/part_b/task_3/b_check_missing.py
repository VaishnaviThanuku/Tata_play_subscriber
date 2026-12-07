# Task 3(b): check no missing value is left after the transform
import os

import numpy as np
import pandas as pd

from utils import fit_on_training_rows
from part_b_common import OUT


def dense(matrix):
    return matrix.toarray() if hasattr(matrix, "toarray") else matrix


def main():
    os.makedirs(OUT, exist_ok=True)
    _table, _train, X_train, X_val, prep = fit_on_training_rows()

    rows = []
    for name, X in [("training", X_train), ("validation", X_val)]:
        before = int(X.isna().sum().sum())
        after = int(np.isnan(dense(prep.transform(X))).sum())
        rows.append({"rows": name, "missing_before": before, "missing_after": after})
    check = pd.DataFrame(rows)
    check.to_csv(os.path.join(OUT, "preprocess_missing_check.csv"), index=False)

    assert (check["missing_after"] == 0).all(), "missing values remain after the transform"

    print("== (b) missing values before and after the transform ==")
    print(check.to_string(index=False))
    print("no missing value remains after the transform")


if __name__ == "__main__":
    main()
