# Task 6: pick each model's threshold by cost on validation, choose a model, then test once
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_b_common import (COST_MISSED_CHURNER, COST_NEEDLESS_OFFER, OUT, build_table, split, tuned_pipelines,
                           xy)

THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)


def cost(y_true, alert):
    tn, fp, fn, tp = confusion_matrix(y_true, alert, labels=[0, 1]).ravel()
    return COST_MISSED_CHURNER * fn + COST_NEEDLESS_OFFER * fp, (tn, fp, fn, tp)


def choose_thresholds(models, X_train, y_train, X_val, y_val):
    curve, choice = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        p_val = model.predict_proba(X_val)[:, 1]

        costs = []
        for t in THRESHOLDS:
            c, (tn, fp, fn, tp) = cost(y_val, (p_val >= t).astype(int))
            costs.append(c)
            curve.append({"model": name, "threshold": t, "val_cost_inr": c, "missed_churners": fn,
                          "needless_offers": fp, "caught_churners": tp})

        # cheapest threshold; on a tie, the lower one
        i = int(np.argmin(costs))
        choice[name] = {"threshold": float(THRESHOLDS[i]), "val_cost_inr": int(costs[i])}
    return pd.DataFrame(curve), choice


def evaluate_on_test(models, choice, selected, test):
    X_test, y_test = xy(test)
    no_action_cost = COST_MISSED_CHURNER * int(y_test.sum())

    rows = []
    preds = {"subscriber_id": test["subscriber_id"].values, "churned": y_test.values}
    for name, model in models.items():
        t = choice[name]["threshold"]
        p_test = model.predict_proba(X_test)[:, 1]
        alert = (p_test >= t).astype(int)
        c, (tn, fp, fn, tp) = cost(y_test, alert)
        rows.append({
            "policy": name + (" (selected)" if name == selected else ""),
            "threshold": t,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": round(precision_score(y_test, alert), 3),
            "recall": round(recall_score(y_test, alert), 3),
            "f1": round(f1_score(y_test, alert), 3),
            "cost_inr": c,
            "cost_vs_no_action_pct": round(100 * c / no_action_cost, 1),
        })
        preds[f"{name}_probability"] = p_test
        preds[f"{name}_alert"] = alert

    # the two reference policies
    for name, offer_all in [("no action (offer nobody)", 0), ("offer everybody", 1)]:
        alert = np.full(len(y_test), offer_all)
        c, (tn, fp, fn, tp) = cost(y_test, alert)
        rows.append({
            "policy": name,
            "threshold": None,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "precision": None,
            "recall": round(recall_score(y_test, alert), 3),
            "f1": None,
            "cost_inr": c,
            "cost_vs_no_action_pct": round(100 * c / no_action_cost, 1),
        })
    return pd.DataFrame(rows), pd.DataFrame(preds), y_test


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val, test = split(build_table())
    X_train, y_train = xy(train)
    X_val, y_val = xy(val)

    # step 1: thresholds on the validation set
    models = tuned_pipelines()
    curve, choice = choose_thresholds(models, X_train, y_train, X_val, y_val)
    curve.to_csv(os.path.join(OUT, "validation_cost_curve.csv"), index=False)

    # step 2: pick one model on validation cost, before the test set
    selected = min(choice, key=lambda m: choice[m]["val_cost_inr"])
    choice["selected_model"] = selected
    with open(os.path.join(OUT, "threshold_choice.json"), "w", encoding="utf-8") as f:
        json.dump(choice, f, indent=2)

    print("== Validation: cheapest threshold per model ==")
    for name in models:
        print(f"{name}: threshold {choice[name]['threshold']:.2f}, validation cost INR {choice[name]['val_cost_inr']:,}")
    print(f"selected on validation cost: {selected}")

    # step 3: only now, the test set, once
    results, preds, y_test = evaluate_on_test(models, choice, selected, test)
    results.to_csv(os.path.join(OUT, "test_results.csv"), index=False)
    preds.to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)

    n_churn, n_stay = int(y_test.sum()), int((y_test == 0).sum())
    print(f"\n== Test set ({len(y_test)} rows: {n_churn} churners, {n_stay} stayed) ==")
    print(results.to_string(index=False))

    sel = results[results["policy"].str.endswith("(selected)")].iloc[0]
    bars = {
        "cost <= 60% of no action (INR 74,160)": sel.cost_inr <= 0.6 * COST_MISSED_CHURNER * n_churn,
        "recall >= 0.55": sel.recall >= 0.55,
        "F1 >= 0.50": sel.f1 >= 0.50,
    }
    print("\nselected model against the test-set bars:", {k: bool(v) for k, v in bars.items()})


if __name__ == "__main__":
    main()
