# Task 4: clean the recharges table and copy plans
import os
import shutil

import pandas as pd

from utils import CLEAN_DIR, RAW_DIR, CleaningLog, drop_exact_duplicates, load_clean, load_raw, print_log, save

VALID_STATUSES = {"success", "failed", "pending"}


def clean(rech, subs):
    log = CleaningLog()

    # 1. exact duplicates
    rech = drop_exact_duplicates(rech, "recharge_id", log)

    # 2. recharges for subscribers that don't exist
    known = rech["subscriber_id"].isin(subs["subscriber_id"])
    unknown_ids = sorted(rech.loc[~known, "subscriber_id"].unique())
    rech = rech[known].reset_index(drop=True)
    log.add(f"Remove rows whose subscriber_id does not exist in subscribers ({unknown_ids[0]}-{unknown_ids[-1]})",
            (~known).sum())

    # 3. status
    old = rech["status"].copy()
    rech["status"] = old.str.lower()
    log.add("status: lower-case (SUCCESS/Success -> success, FAILED -> failed)", (old != rech["status"]).sum())

    leftover = set(rech["status"]) - VALID_STATUSES
    if leftover:
        raise ValueError(f"unexpected status values: {leftover}")

    # 4. amount_inr: rebuild text amounts like "INR 498" from monthly_recharge_inr
    text = rech["amount_inr"].astype(str)
    amount = pd.to_numeric(text, errors="coerce")
    is_text = amount.isna()

    monthly_by_id = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    monthly = rech["subscriber_id"].map(monthly_by_id)

    number_in_text = pd.to_numeric(text[is_text].str.extract(r"(\d+)")[0])
    matches = (number_in_text == monthly[is_text]).sum()

    rech["amount_inr"] = amount.fillna(monthly).astype(int)
    log.add("amount_inr: convert to a number; where conversion fails (e.g. 'INR 498'), "
            "rebuild it as the subscriber's monthly_recharge_inr", is_text.sum())

    # 5. recharge_date
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d", errors="raise")
    log.add("recharge_date: parse as a date (format YYYY-MM-DD)", len(rech))

    return rech, log.to_frame(), matches


def main():
    rech, log, matches = clean(load_raw("recharges"), load_clean("subscribers"))
    save("recharges", rech, log, date_format="%Y-%m-%d")
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))

    print_log(log)

    rebuilt = int(log.loc[log["rule"].str.startswith("amount_inr"), "changed"].iloc[0])
    print(f"\n== Clean recharges: {len(rech)} rows, {rech['recharge_id'].nunique()} distinct recharge_id ==")
    print(f"amounts rebuilt: {rebuilt} (text figure equals monthly_recharge_inr in {matches} of {rebuilt})")

    status_counts = rech["status"].value_counts()
    print("status:", ", ".join(f"{status} {n:,}" for status, n in status_counts.items()))

    successful = rech[rech["status"] == "success"]
    print(f"total successful recharge amount: INR {successful['amount_inr'].sum():,}")

    first, last = rech["recharge_date"].min(), rech["recharge_date"].max()
    print(f"recharge_date: {rech['recharge_date'].dtype}, {first:%Y-%m-%d} to {last:%Y-%m-%d}")

    print("\n== data/clean ==")
    for name in ["subscribers", "recharges", "plans"]:
        df = load_clean(name)
        print(f"{name}.csv: {df.shape[0]} rows x {df.shape[1]} columns")


if __name__ == "__main__":
    main()
