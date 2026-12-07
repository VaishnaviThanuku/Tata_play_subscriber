# Part C: settings and helpers shared by every task
import os

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

CLEAN_DIR = os.path.join("data", "clean")
OUT = "outputs"
SEED = 42

# segmentation (Tasks 1-2)
SEGMENT_COLUMNS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
CHOSEN_K = 4

# spend model (Tasks 3-4)
SPEND_FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
                  "sports_hours_per_week", "channels_watched", "support_calls_90d"]
SPEND_TARGET = "next_cycle_recharge_inr"
RIDGE_PATH = os.path.join(OUT, "spend_model_ridge.joblib")


def load_subscribers():
    return pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"))


def fit_kmeans(subs, k):
    scaler = StandardScaler().fit(subs[SEGMENT_COLUMNS])
    X = scaler.transform(subs[SEGMENT_COLUMNS])
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X)
    return scaler, kmeans, X
