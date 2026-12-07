# Task 4(c): unrestricted decision tree and default random forest
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from utils import pipe, score_models
from part_b_common import SEED


def main():
    models = {
        "DecisionTree (unrestricted)": pipe(DecisionTreeClassifier(random_state=SEED)),
        "RandomForest (100 trees)": pipe(RandomForestClassifier(n_estimators=100, random_state=SEED)),
    }
    score_models(models, "baseline_tree_forest.csv", "(c) decision tree and random forest")


if __name__ == "__main__":
    main()
