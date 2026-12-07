# Task 2(a): profile and name the segments, write segments.csv
import os

from utils import ACTIONS, segment_subscribers
from part_c_common import CHOSEN_K, OUT


def main():
    os.makedirs(OUT, exist_ok=True)
    subs, _scaler, _kmeans, profile, names = segment_subscribers()

    profile["segment_name"] = profile.index.map(names)
    profile["label"] = ""
    profile.loc[profile["monthly_recharge_inr"].idxmax(), "label"] = "Premium"
    profile.loc[profile["churn_rate"].idxmax(), "label"] = "At-Risk"
    profile["recommended_action"] = profile["segment_name"].map(ACTIONS)
    profile.round(3).to_csv(os.path.join(OUT, "segment_profiles.csv"))

    subs["segment_name"] = subs["segment_id"].map(names)
    subs[["subscriber_id", "segment_id", "segment_name"]].to_csv(os.path.join(OUT, "segments.csv"), index=False)

    shown = profile.drop(columns="recommended_action").round(
        {"tenure_months": 1, "hours_watched_per_week": 1, "monthly_recharge_inr": 1, "churn_rate": 3})
    print(f"== (a) K = {CHOSEN_K} segment profiles (segment numbers are labels only, with no order) ==")
    print(shown.to_string())
    print(f"\noutputs/segments.csv: {len(subs)} rows")


if __name__ == "__main__":
    main()
