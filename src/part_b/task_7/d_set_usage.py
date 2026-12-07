# Task 7(d): order in which the sets were used, and a check that test rows stayed apart
import os

import pandas as pd

from utils import sets
from part_b_common import OUT

# step, task, training (1,440), validation (480), test (480)
ORDER = [
    (1, "Task 2 - split; leakage experiment", "fit", "score", "held out"),
    (2, "Task 3 - fit the preprocessor, report what it learned", "fit", "transform only", "-"),
    (3, "Task 4 - baseline, simple models, depth sweep", "fit", "score", "-"),
    (4, "Task 5 - grid searches with 5-fold CV", "fit and score (within folds)", "-", "-"),
    (5, "Task 6 - threshold per model, then model choice", "fit", "choose threshold and model", "-"),
    (6, "Task 6 - one evaluation, settings already fixed", "-", "-", "score once"),
    (7, "Task 7 - explain, save, reload, write test_scores.csv", "fit", "-", "predict (same model as step 6)"),
]


def main():
    train, val, test = sets()
    train_ids, val_ids, test_ids = (set(df["subscriber_id"]) for df in (train, val, test))

    # the sets share no subscriber
    assert not (train_ids & test_ids or val_ids & test_ids or train_ids & val_ids), "sets overlap"

    # the test prediction files hold exactly the test subscribers, in the same order
    for name in ("test_predictions.csv", "test_scores.csv"):
        ids = pd.read_csv(os.path.join(OUT, name))["subscriber_id"]
        assert list(ids) == list(test["subscriber_id"]), f"{name} does not match the test set"

    order = pd.DataFrame(ORDER, columns=["step", "task", "training", "validation", "test"])
    order.to_csv(os.path.join(OUT, "set_usage_order.csv"), index=False)

    print(f"== (d) sets: training {len(train_ids)}, validation {len(val_ids)}, test {len(test_ids)} - no overlap ==")
    print("test_predictions.csv and test_scores.csv hold exactly the 480 test subscribers")
    print("\norder in which the sets were used:")
    print(order.to_string(index=False))


if __name__ == "__main__":
    main()
