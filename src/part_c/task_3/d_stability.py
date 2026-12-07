# Task 3(d): how much the hours_watched_per_week coefficient moves, LinearRegression vs Ridge(alpha=30)
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from utils import pipe, spend_split
from part_c_common import OUT, SPEND_FEATURES


def hours_coef(model, X, y):
    i = SPEND_FEATURES.index("hours_watched_per_week")
    return pipe(model).fit(X, y).named_steps["model"].coef_[i]


def main():
    os.makedirs(OUT, exist_ok=True)
    X_train, _X_test, y_train, _y_test = spend_split()

    # five random 80% subsamples of the training rows
    rows = []
    for k in range(5):
        Xs = X_train.sample(frac=0.8, random_state=k)
        ys = y_train.loc[Xs.index]
        rows.append({
            "subsample": k,
            "linear_regression": hours_coef(LinearRegression(), Xs, ys),
            "ridge_alpha_30": hours_coef(Ridge(alpha=30), Xs, ys),
        })
    stab = pd.DataFrame(rows)
    stab.round(4).to_csv(os.path.join(OUT, "coefficient_stability.csv"), index=False)

    cols = ["linear_regression", "ridge_alpha_30"]
    summary = pd.DataFrame({
        "std_population_ddof0": stab[cols].apply(np.std, ddof=0),
        "std_sample_ddof1": stab[cols].std(ddof=1),
        "mean": stab[cols].mean(),
    })
    ridge_std = summary.loc["ridge_alpha_30", "std_population_ddof0"]
    linear_std = summary.loc["linear_regression", "std_population_ddof0"]
    assert ridge_std < linear_std, "Ridge should be more stable than LinearRegression"

    print("== (d) hours_watched_per_week coefficient on five 80% subsamples ==")
    print(stab.round(3).to_string(index=False))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
