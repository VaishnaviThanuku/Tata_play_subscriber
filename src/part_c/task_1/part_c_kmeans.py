# Task 1: K-means for K = 2 to 8, inertia and silhouette
import os
import sys

import pandas as pd
from sklearn.metrics import silhouette_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_c_common import CHOSEN_K, OUT, fit_kmeans, load_subscribers

ROUNDING = {"inertia": 1, "inertia_drop": 1, "inertia_drop_pct": 1, "silhouette": 3}


def main():
    os.makedirs(OUT, exist_ok=True)
    subs = load_subscribers()

    rows = []
    for k in range(2, 9):
        _scaler, kmeans, X = fit_kmeans(subs, k)
        smallest = pd.Series(kmeans.labels_).value_counts().min()
        rows.append({
            "K": k,
            "inertia": kmeans.inertia_,
            "silhouette": silhouette_score(X, kmeans.labels_),
            "smallest_cluster": int(smallest),
        })

    table = pd.DataFrame(rows)

    # how much inertia drops from the previous K (for reading the elbow)
    table["inertia_drop"] = -table["inertia"].diff()
    table["inertia_drop_pct"] = 100 * table["inertia_drop"] / table["inertia"].shift()

    table = table[["K", "inertia", "inertia_drop", "inertia_drop_pct", "silhouette", "smallest_cluster"]]
    table = table.round(ROUNDING)
    table.to_csv(os.path.join(OUT, "kmeans_k_table.csv"), index=False)

    print(f"== K-means on {len(subs)} subscribers, standardised columns ==")
    print(table.to_string(index=False))
    print(f"\nchosen K: {CHOSEN_K}")


if __name__ == "__main__":
    main()
