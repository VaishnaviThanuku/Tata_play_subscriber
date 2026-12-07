# Task 2: fit K-means with the chosen K, profile and name the segments
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from part_c_common import CHOSEN_K, fit_kmeans, load_subscribers

ACTIONS = {
    "Premium Heavy Viewers": "Protect, do not discount: priority service, early access to new sports and HD content, "
                             "and a named contact for any fault.",
    "At-Risk New Joiners": "Onboard early: a welcome check-in in the first three months, help setting up auto-renew, "
                           "and fast resolution of first support calls.",
    "Budget Light Viewers": "Keep it cheap and relevant: suggest the best-value pack and remind them of content they "
                            "already pay for, rather than upselling.",
    "Loyal Mid-Tier": "Grow the relationship: offer an HD or premium-pack upgrade trial and reward their long tenure.",
}


def name_segments(profile):
    premium = profile["monthly_recharge_inr"].idxmax()
    at_risk = profile["churn_rate"].idxmax()
    assert premium != at_risk, "the Premium and At-Risk segments coincide"

    # of the two left, the one that watches least is Budget, the other Loyal Mid-Tier
    rest = profile.drop([premium, at_risk])
    light = rest["hours_watched_per_week"].idxmin()
    mid = rest.drop(light).index[0]

    return {
        premium: "Premium Heavy Viewers",
        at_risk: "At-Risk New Joiners",
        light: "Budget Light Viewers",
        mid: "Loyal Mid-Tier",
    }


def segment_subscribers():
    subs = load_subscribers()
    scaler, kmeans, _X = fit_kmeans(subs, CHOSEN_K)
    subs["segment_id"] = kmeans.labels_

    # churn only describes the segments, it is not used to build them
    profile = subs.groupby("segment_id").agg(
        size=("subscriber_id", "size"),
        tenure_months=("tenure_months", "mean"),
        hours_watched_per_week=("hours_watched_per_week", "mean"),
        monthly_recharge_inr=("monthly_recharge_inr", "mean"),
        churn_rate=("churned", "mean"),
    )
    names = name_segments(profile)
    return subs, scaler, kmeans, profile, names
