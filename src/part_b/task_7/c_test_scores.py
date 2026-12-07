# Task 7(c): score the test set with the saved model, write test_scores.csv
import os

import joblib
import pandas as pd

from utils import MODEL_PATH, sets
from part_b_common import OUT, TARGET, xy


def main():
    _train, _val, test = sets()
    X_test, y_test = xy(test)

    model = joblib.load(MODEL_PATH)
    scores = pd.DataFrame({
        "subscriber_id": test["subscriber_id"].values,
        "churn_probability": model.predict_proba(X_test)[:, 1],
        "churned": y_test.values,
    })
    scores.to_csv(os.path.join(OUT, "test_scores.csv"), index=False)

    top5 = scores.sort_values("churn_probability", ascending=False).head(5).round(3)
    print(f"== (c) outputs/test_scores.csv: {len(scores)} rows, columns {list(scores.columns)}, "
          f"{scores[TARGET].sum()} churners ==")
    print(top5.to_string(index=False))


if __name__ == "__main__":
    main()
