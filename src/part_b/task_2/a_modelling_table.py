# Task 2(a): modelling table with the three recharge features
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import CATEGORICAL, NUMERIC, OUT, build_table


def main():
    os.makedirs(OUT, exist_ok=True)
    table = build_table()
    table.to_csv(os.path.join(OUT, "modelling_table.csv"), index=False)

    no_recharges = (table["n_success_6m"] == 0) & (table["n_failed_6m"] == 0)

    print(f"== (a) modelling table: {len(table)} rows ==")
    print(table[["n_success_6m", "n_failed_6m", "recency_days"]].describe().round(2).to_string())
    print(f"recency_days missing: {table['recency_days'].isna().sum()}")
    print(f"subscribers with no recharge rows at all: {no_recharges.sum()}")
    print(f"features: {len(NUMERIC)} numeric, {len(CATEGORICAL)} categorical")
    print("numeric:", ", ".join(NUMERIC))
    print("categorical:", ", ".join(CATEGORICAL))


if __name__ == "__main__":
    main()
