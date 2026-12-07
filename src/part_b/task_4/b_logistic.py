# Task 4(b): logistic regression
from sklearn.linear_model import LogisticRegression

from utils import pipe, score_models


def main():
    models = {"LogisticRegression(max_iter=1000)": pipe(LogisticRegression(max_iter=1000))}
    score_models(models, "baseline_logistic.csv", "(b) logistic regression")


if __name__ == "__main__":
    main()
