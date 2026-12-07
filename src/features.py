"""features.py - the feature-building code shared by Part B (training) and copilot.py (re-scoring one subscriber).

Both read subscriber rows and recharge rows - Part B from the clean CSVs, the copilot from the SQLite database - and
pass them to add_recharge_features, so a subscriber's features are computed in exactly the same way in both places.
"""
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")        # observation window ends here; churn is measured in April 2026

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week",
           "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
FEATURES = NUMERIC + CATEGORICAL
# Not known on 2026-03-31: they are recorded while or after a subscriber leaves. Never used as features.
LEAKY_NUMERIC = ["next_cycle_recharge_inr"]
LEAKY_CATEGORICAL = ["closure_request_logged"]


def recharge_features(rech):
    """Per subscriber, as of SNAPSHOT: successful and failed recharge counts and days since the last success.
    recharge_date may be text (from SQLite) or already a date (from the CSV); it is parsed here either way."""
    rech = rech.assign(recharge_date=pd.to_datetime(rech["recharge_date"]))
    rech = rech[rech["recharge_date"] <= SNAPSHOT]
    success = rech[rech["status"] == "success"]
    return pd.DataFrame({
        "n_success_6m": success.groupby("subscriber_id").size(),
        "n_failed_6m": rech[rech["status"] == "failed"].groupby("subscriber_id").size(),
        "recency_days": (SNAPSHOT - success.groupby("subscriber_id")["recharge_date"].max()).dt.days,
    })


def add_recharge_features(subs, rech):
    """The subscriber rows with n_success_6m, n_failed_6m and recency_days joined on.
    No recharge row of a kind -> a count of 0 (like a NULL SUM treated as 0); recency_days stays missing when the
    subscriber never recharged successfully."""
    table = subs.merge(recharge_features(rech), left_on="subscriber_id", right_index=True, how="left")
    table[["n_success_6m", "n_failed_6m"]] = table[["n_success_6m", "n_failed_6m"]].fillna(0).astype(int)
    return table
