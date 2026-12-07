# Task 7(b): save the selected model, reload it, check it gives the same test predictions
import os

import joblib
import numpy as np
import pandas as pd

from utils import MODEL_PATH, fitted_models, sets, threshold_choice
from part_b_common import OUT, xy


def main():
    train, _val, test = sets()
    X_test, _ = xy(test)

    choice = threshold_choice()
    selected = choice["selected_model"]
    threshold = choice[selected]["threshold"]

    model = fitted_models(train, [selected])[selected]
    joblib.dump(model, MODEL_PATH)
    reloaded = joblib.load(MODEL_PATH)

    proba = reloaded.predict_proba(X_test)[:, 1]
    alert = (proba >= threshold).astype(int)

    # round_trip reads the floats back exactly
    original = pd.read_csv(os.path.join(OUT, "test_predictions.csv"), float_precision="round_trip")
    assert (original["subscriber_id"].values == test["subscriber_id"].values).all()

    same_proba = np.array_equal(proba, original[f"{selected}_probability"].values)
    same_alert = np.array_equal(alert, original[f"{selected}_alert"].values)
    same_in_memory = np.array_equal(proba, model.predict_proba(X_test)[:, 1])
    assert same_proba and same_alert and same_in_memory, "reloaded model does not reproduce the test predictions"

    size_mb = os.path.getsize(MODEL_PATH) / 1e6
    print(f"== (b) saved {MODEL_PATH} ({size_mb:.1f} MB): {selected}, alert threshold {threshold:.2f} ==")
    print(f"reloaded model vs Task 6 test predictions: probabilities identical {same_proba}, "
          f"alerts identical {same_alert} ({alert.sum()} alerts); vs the in-memory model: identical {same_in_memory}")


if __name__ == "__main__":
    main()
