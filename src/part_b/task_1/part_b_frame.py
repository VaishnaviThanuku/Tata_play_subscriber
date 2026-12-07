# Task 1: class balance of the target and the cost of each kind of error
import os

import pandas as pd

CLEAN = os.path.join("data", "clean")
OUT = "outputs"
TARGET = "churned"
COST_MISSED_CHURNER = 1200
COST_NEEDLESS_OFFER = 300


def main():
    os.makedirs(OUT, exist_ok=True)
    y = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))[TARGET]

    balance = pd.DataFrame({"churned": [0, 1], "label": ["stayed", "churned"]})
    balance["subscribers"] = balance["churned"].map(y.value_counts())
    balance["share_pct"] = (100 * balance["subscribers"] / len(y)).round(2)
    balance.to_csv(os.path.join(OUT, "class_balance.csv"), index=False)

    ratio = COST_MISSED_CHURNER // COST_NEEDLESS_OFFER
    print(f"target column: {TARGET} (values {sorted(y.unique())}, dtype {y.dtype})")
    print(balance.to_string(index=False))
    print(f"churners: {y.sum()} of {len(y):,} ({100 * y.mean():.2f}%)")
    print(f"cost of a missed churner INR {COST_MISSED_CHURNER:,} vs a needless offer INR {COST_NEEDLESS_OFFER:,} "
          f"-> a miss costs {ratio}x as much")


if __name__ == "__main__":
    main()
