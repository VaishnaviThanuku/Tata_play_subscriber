# Task 3: clean the subscribers table
import pandas as pd

from utils import CleaningLog, drop_exact_duplicates, load_raw, print_log, save

AGE_MIN = 10
AGE_MAX = 100

CITY_MAP = {
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "new delhi": "Delhi",
    "chennai": "Chennai", "madras": "Chennai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}


def standardise(values, mapping, column):
    key = values.str.strip().str.lower()

    unknown = sorted(set(key.dropna()) - set(mapping))
    if unknown:
        raise ValueError(f"{column}: no mapping for {unknown}")

    return key.map(mapping)


def clean(subs):
    log = CleaningLog()

    # 1. exact duplicates
    subs = drop_exact_duplicates(subs, "subscriber_id", log)

    # 2. city
    old = subs["city"].copy()
    subs["city"] = standardise(old, CITY_MAP, "city")
    changed = (old != subs["city"]).sum()
    log.add("city: trim spaces, ignore case, map Bangalore->Bengaluru, Bombay->Mumbai, Madras->Chennai, "
            "Calcutta->Kolkata, New Delhi->Delhi, Hyd->Hyderabad", changed)

    # 3. auto_renew
    old = subs["auto_renew"].copy()
    subs["auto_renew"] = standardise(old, AUTO_RENEW_MAP, "auto_renew")
    changed = (old != subs["auto_renew"]).sum()
    log.add("auto_renew: map Y/yes -> Yes and N/no -> No", changed)

    # 4. impossible ages become missing
    bad_age = subs["age"].notna() & ~subs["age"].between(AGE_MIN, AGE_MAX)
    subs.loc[bad_age, "age"] = pd.NA
    subs["age"] = subs["age"].astype("Int64")
    log.add(f"age: set values outside {AGE_MIN}-{AGE_MAX} to missing", bad_age.sum())

    return subs, log.to_frame()


def main():
    subs, log = clean(load_raw("subscribers"))
    save("subscribers", subs, log)

    print_log(log)

    print(f"\n== Clean subscribers: {len(subs)} rows, {subs['subscriber_id'].nunique()} distinct subscriber_id ==")

    city_counts = subs["city"].value_counts()
    print("city:", ", ".join(f"{city} {n}" for city, n in city_counts.items()))

    renew_counts = subs["auto_renew"].value_counts()
    print("auto_renew:", ", ".join(f"{value} {n:,}" for value, n in renew_counts.items()))

    print(f"missing age: {subs['age'].isna().sum()}, missing payment_mode: {subs['payment_mode'].isna().sum()}")
    print(f"churned: {subs['churned'].sum()} ({100 * subs['churned'].mean():.2f}%)")


if __name__ == "__main__":
    main()
