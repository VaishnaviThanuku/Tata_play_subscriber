# Task 3(b): predict next-cycle recharge with LinearRegression, Ridge and Lasso
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score

from utils import ALPHAS, pipe, spend_split
from part_c_common import OUT, RIDGE_PATH, SPEND_FEATURES


def main():
    os.makedirs(OUT, exist_ok=True)
    X_train, X_test, y_train, y_test = spend_split()
    print(f"== (b) {len(X_train) + len(X_test)} subscribers with churned = 0: "
          f"{len(X_train)} train, {len(X_test)} test rows ==")

    # each entry: (fitted pipeline, best alpha, cross-validated R2)
    fitted = {}

    linear = pipe(LinearRegression()).fit(X_train, y_train)
    linear_cv = cross_val_score(pipe(LinearRegression()), X_train, y_train, cv=5, scoring="r2").mean()
    fitted["LinearRegression"] = (linear, None, linear_cv)

    # Ridge and Lasso: choose alpha with 5-fold CV on the training rows
    for name, model in [("Ridge", Ridge()), ("Lasso", Lasso(max_iter=10000))]:
        search = GridSearchCV(pipe(model), {"model__alpha": ALPHAS}, cv=5, scoring="r2")
        search.fit(X_train, y_train)
        fitted[name] = (search.best_estimator_, search.best_params_["model__alpha"], search.best_score_)

    rows = []
    for name, (model, alpha, cv_r2) in fitted.items():
        pred = model.predict(X_test)
        rows.append({
            "model": name,
            "best_alpha": alpha,
            "cv_r2": round(cv_r2, 4),
            "test_r2": round(r2_score(y_test, pred), 4),
            "test_mae": round(mean_absolute_error(y_test, pred), 2),
            "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
        })
    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(OUT, "spend_models.csv"), index=False)

    coefs = pd.DataFrame({name: m.named_steps["model"].coef_ for name, (m, _, _) in fitted.items()},
                         index=SPEND_FEATURES)
    coefs.round(4).rename_axis("feature").to_csv(os.path.join(OUT, "spend_coefficients.csv"))

    # Task 4 uses the best Ridge pipeline
    joblib.dump(fitted["Ridge"][0], RIDGE_PATH)

    print(results.to_string(index=False))
    print("\ncoefficients (per standard deviation of each feature, INR):")
    print(coefs.round(3).to_string())
    print(f"\nsaved the best Ridge pipeline to {RIDGE_PATH}")


if __name__ == "__main__":
    main()
