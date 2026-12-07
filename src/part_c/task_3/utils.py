# Task 3: spend-model data split and pipeline shared by the sub-tasks
import os
import sys

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_c_common import SEED, SPEND_FEATURES, SPEND_TARGET, load_subscribers

VIEWING = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]


def pipe(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def spend_split():
    # only subscribers who stayed have a next-cycle recharge
    stayed = load_subscribers().query("churned == 0")
    X = stayed[SPEND_FEATURES]
    y = stayed[SPEND_TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=SEED)
