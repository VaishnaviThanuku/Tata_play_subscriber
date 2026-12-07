# Task 4(d): decision tree max_depth from 1 to 10
import os

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from utils import pipe, scores, train_val
from part_b_common import OUT, SEED


def main():
    os.makedirs(OUT, exist_ok=True)
    data = train_val()

    rows = []
    for depth in range(1, 11):
        r = scores(pipe(DecisionTreeClassifier(max_depth=depth, random_state=SEED)), *data)
        rows.append({
            "max_depth": depth,
            "train_accuracy": r["train_accuracy"],
            "val_f1": r["val_f1"],
            "gap": r["train_accuracy"] - r["val_accuracy"],
            "val_accuracy": r["val_accuracy"],
        })
    sweep = pd.DataFrame(rows).round(3)
    sweep.to_csv(os.path.join(OUT, "depth_sweep.csv"), index=False)

    best = sweep.loc[sweep["val_f1"].idxmax()]
    print("== (d) decision tree max_depth sweep ==")
    print(sweep.to_string(index=False))
    print(f"best validation F1 {best.val_f1:.3f} at max_depth {int(best.max_depth)}")


if __name__ == "__main__":
    main()
