# Task 3(a): what the preprocessor learned from the training rows
import os

import pandas as pd

from utils import fit_on_training_rows
from part_b_common import CATEGORICAL, NUMERIC, OUT


def main():
    os.makedirs(OUT, exist_ok=True)
    table, train, _X_train, _X_val, prep = fit_on_training_rows()

    names = prep.get_feature_names_out()
    num = prep.named_transformers_["num"]
    cat = prep.named_transformers_["cat"]

    median_age = num.named_steps["impute"].statistics_[NUMERIC.index("age")]
    scaler_mean_tenure = num.named_steps["scale"].mean_[NUMERIC.index("tenure_months")]
    full_mean_tenure = table["tenure_months"].mean()
    train_mean_tenure = train["tenure_months"].mean()

    summary = pd.DataFrame([
        ("output columns", len(names)),
        ("numeric output columns", len(NUMERIC)),
        ("one-hot output columns", len(names) - len(NUMERIC)),
        ("learned median age (imputer)", round(float(median_age), 2)),
        ("scaler mean tenure_months (training rows)", round(float(scaler_mean_tenure), 2)),
        ("full-data mean tenure_months (all 2,400 rows)", round(float(full_mean_tenure), 2)),
    ], columns=["item", "value"], dtype=object)
    summary.to_csv(os.path.join(OUT, "preprocess_summary.csv"), index=False)
    pd.Series(names, name="output_column").to_csv(os.path.join(OUT, "preprocess_columns.csv"), index=False)

    onehot_counts = {col: len(cats) for col, cats in zip(CATEGORICAL, cat.named_steps["onehot"].categories_)}
    most_frequent = dict(zip(CATEGORICAL, cat.named_steps["impute"].statistics_))

    print("== (a) preprocessor fitted on the training rows ==")
    print(summary.to_string(index=False))
    print("\none-hot columns per categorical feature:", onehot_counts)
    print("most-frequent values learned for the categorical imputer:", most_frequent)
    print(f"check: training-row mean tenure {train_mean_tenure:.4f} = scaler mean {scaler_mean_tenure:.4f}")


if __name__ == "__main__":
    main()
