# Task 2(b): split into train / validation / test
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import OUT, TARGET, build_table, split


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val, test = split(build_table())
    sets = [("train", train), ("validation", val), ("test", test)]

    rows = []
    for name, df in sets:
        rows.append({
            "set": name,
            "rows": len(df),
            "churners": int(df[TARGET].sum()),
            "churn_pct": round(100 * df[TARGET].mean(), 2),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(OUT, "split_summary.csv"), index=False)

    # no subscriber may appear in two sets
    train_ids, val_ids, test_ids = (set(df["subscriber_id"]) for _, df in sets)
    assert not (train_ids & val_ids or train_ids & test_ids or val_ids & test_ids), "a subscriber appears in two sets"

    print("== (b) three-way split (test_size=0.2, then test_size=0.25; stratified; random_state=42) ==")
    print(summary.to_string(index=False))
    print("no subscriber appears in two sets")


if __name__ == "__main__":
    main()
