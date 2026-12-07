# Task 4(a): majority-class baseline, always predicts "stays"
from sklearn.dummy import DummyClassifier

from utils import pipe, score_models


def main():
    models = {"majority baseline (always 'stays')": pipe(DummyClassifier(strategy="most_frequent"))}
    score_models(models, "baseline_majority.csv", "(a) majority-class baseline")


if __name__ == "__main__":
    main()
