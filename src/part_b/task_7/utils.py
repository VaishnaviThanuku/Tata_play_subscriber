# Task 7: sets, Task 6's model choice and fitted tuned models shared by the sub-tasks
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import OUT, build_table, split, tuned_pipelines, xy

MODEL_PATH = os.path.join(OUT, "churn_model.joblib")


def sets():
    return split(build_table())


def threshold_choice():
    with open(os.path.join(OUT, "threshold_choice.json"), encoding="utf-8") as f:
        return json.load(f)


def fitted_models(train, names=None):
    # fitted on the training rows only
    X_train, y_train = xy(train)
    pipelines = tuned_pipelines()
    names = names or list(pipelines)
    return {name: pipelines[name].fit(X_train, y_train) for name in names}
