# Task 5: tune logistic regression and random forest with 5-fold CV on the training rows
import json
import os
import sys
import warnings

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import OUT, SEED, build_table, make_preprocessor, split, xy

# harmless numpy warning raised inside GridSearchCV
warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
GRIDS = {
    "logistic_regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
    ),
    "random_forest": (
        RandomForestClassifier(random_state=SEED),
        {"model__n_estimators": [50, 100, 150], "model__max_depth": [3, 4, 5, 6, 8], "model__max_features": [3, 4, 5]},
    ),
}


def tune(estimator, grid, X, y):
    model = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
    search = GridSearchCV(model, grid, scoring="f1", cv=CV)
    search.fit(X, y)
    return search


def results_table(search):
    res = pd.DataFrame(search.cv_results_)
    params = [c for c in res.columns if c.startswith("param_")]
    renames = {c: c.replace("param_model__", "") for c in params}
    renames |= {"mean_test_score": "mean_cv_f1", "std_test_score": "std_cv_f1", "rank_test_score": "rank"}

    table = res[params + ["mean_test_score", "std_test_score", "rank_test_score"]].rename(columns=renames)
    return res, table.sort_values("rank").round(4)


def main():
    os.makedirs(OUT, exist_ok=True)
    train, _val, _test = split(build_table())
    X_train, y_train = xy(train)
    folds = CV.get_n_splits()

    summary, best_params = [], {}
    for name, (estimator, grid) in GRIDS.items():
        search = tune(estimator, grid, X_train, y_train)
        res, table = results_table(search)
        table.to_csv(os.path.join(OUT, f"cv_{name}.csv"), index=False)

        n_comb = len(res)
        best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        best_params[name] = best
        i = search.best_index_
        summary.append({
            "model": name,
            "combinations": n_comb,
            "folds": folds,
            "fits": n_comb * folds,
            "best_params": json.dumps(best),
            "best_mean_cv_f1": round(res.loc[i, "mean_test_score"], 3),
            "best_std_cv_f1": round(res.loc[i, "std_test_score"], 3),
        })

        print(f"== {name}: {n_comb} combinations x {folds} folds = {n_comb * folds} fits ==")
        print(table.head(10).to_string(index=False))
        print()

    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(OUT, "cv_summary.csv"), index=False)

    # Task 6 rebuilds the models from these
    with open(os.path.join(OUT, "tuned_params.json"), "w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=2)

    print("== Summary ==")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
