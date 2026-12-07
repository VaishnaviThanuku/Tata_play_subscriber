# Task 4: revenue at risk for the Part B test subscribers, top 15 priority list
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_c_common import OUT, RIDGE_PATH, SPEND_FEATURES, load_subscribers

TOP_N = 15
COLUMNS = ["subscriber_id", "churn_probability", "predicted_next_recharge_inr", "revenue_at_risk_inr",
           "segment_name", "churned"]


def main():
    scores = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    subs = load_subscribers()
    segments = pd.read_csv(os.path.join(OUT, "segments.csv"))
    ridge = joblib.load(RIDGE_PATH)

    test = scores.merge(subs[["subscriber_id"] + SPEND_FEATURES], on="subscriber_id", how="left",
                        validate="one_to_one")
    assert len(test) == 480 and test[SPEND_FEATURES].notna().all().all()

    # score every test subscriber, including those who left
    test["predicted_next_recharge_inr"] = ridge.predict(test[SPEND_FEATURES]).round(2)
    test["revenue_at_risk_inr"] = (test["churn_probability"] * test["predicted_next_recharge_inr"]).round(2)
    test = test.merge(segments[["subscriber_id", "segment_name"]], on="subscriber_id", how="left",
                      validate="one_to_one")

    ranked = test.sort_values(["revenue_at_risk_inr", "subscriber_id"], ascending=[False, True])
    ranked[COLUMNS].to_csv(os.path.join(OUT, "revenue_at_risk_test.csv"), index=False)

    top = ranked.head(TOP_N)[COLUMNS].reset_index(drop=True)
    top.to_csv(os.path.join(OUT, "retention_priority.csv"), index=False)

    n_churned = int(top["churned"].sum())
    assert n_churned >= 9, "fewer than 9 of the top 15 churned"

    print(f"== Top {TOP_N} of {len(test)} test subscribers by revenue at risk ==")
    print(top.round(3).to_string(index=False))
    print(f"\nsum of their revenue at risk: INR {top['revenue_at_risk_inr'].sum():,.2f}")
    print(f"actually churned: {n_churned} of {TOP_N} (test-set base rate {test['churned'].mean():.1%})")
    print(f"total revenue at risk, all {len(test)} test subscribers: INR {test['revenue_at_risk_inr'].sum():,.2f}")
    print("segments in the top 15:", top["segment_name"].value_counts().to_dict())


if __name__ == "__main__":
    main()
