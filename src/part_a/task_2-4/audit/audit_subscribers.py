# Task 2: audit the raw subscribers table
from utils import AGE_MAX, AGE_MIN, distinct_spellings, load_raw, report


def bad_ages(subs):
    age = subs["age"]
    return age.notna() & ~age.between(AGE_MIN, AGE_MAX)


def subscriber_checks(subs):
    return [
        ("rows", len(subs)),
        ("exact duplicate rows", subs.duplicated().sum()),
        ("distinct subscriber_id", subs["subscriber_id"].nunique()),
        ("blank age", subs["age"].isna().sum()),
        (f"age values outside {AGE_MIN}-{AGE_MAX}", bad_ages(subs).sum()),
        ("blank payment_mode", subs["payment_mode"].isna().sum()),
        ("distinct raw city spellings", subs["city"].nunique()),
        ("distinct raw auto_renew spellings", subs["auto_renew"].nunique()),
        ("blank next_cycle_recharge_inr", subs["next_cycle_recharge_inr"].isna().sum()),
    ]


def main():
    subs = load_raw("subscribers")

    impossible_ages = subs.loc[bad_ages(subs), "age"].astype(int)
    examples = {
        "city spellings": distinct_spellings(subs["city"]),
        "auto_renew spellings": distinct_spellings(subs["auto_renew"]),
        f"ages outside {AGE_MIN}-{AGE_MAX}": sorted(impossible_ages),
    }

    report("subscribers", subs, subscriber_checks(subs), examples)


if __name__ == "__main__":
    main()
