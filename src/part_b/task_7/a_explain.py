# Task 7(a): random-forest importances and logistic-regression coefficients
import os

import pandas as pd

from utils import fitted_models, sets
from part_b_common import OUT


def main():
    train, _val, _test = sets()
    models = fitted_models(train)
    rf = models["random_forest"]
    lr = models["logistic_regression"]

    rf_names = rf.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf.named_steps["model"].feature_importances_, index=rf_names, name="importance")
    imp = imp.sort_values(ascending=False)
    imp.round(4).rename_axis("feature").reset_index().to_csv(
        os.path.join(OUT, "rf_feature_importances.csv"), index=False)

    lr_names = lr.named_steps["prep"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["model"].coef_[0], index=lr_names, name="coefficient")
    coef_table = coef.round(4).rename_axis("feature").reset_index()
    coef_table.sort_values("coefficient", key=abs, ascending=False).to_csv(
        os.path.join(OUT, "lr_coefficients.csv"), index=False)

    numeric_coef = coef[[c for c in coef.index if c.startswith("num__")]].sort_values()

    print("== (a) random forest: five most important features ==")
    print(imp.head(5).round(3).to_string())
    print("\n== (a) logistic regression: coefficients (numeric features are standardised) ==")
    print(numeric_coef.round(3).to_string())


if __name__ == "__main__":
    main()
