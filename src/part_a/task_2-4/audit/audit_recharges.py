# Task 2: audit the raw recharges table
from utils import PLAIN_NUMBER, distinct_spellings, load_raw, report


def not_plain_amounts(rech):
    amount = rech["amount_inr"].astype(str).str.strip()
    return ~amount.str.fullmatch(PLAIN_NUMBER)


def unknown_subscribers(rech, subs):
    return ~rech["subscriber_id"].isin(subs["subscriber_id"])


def recharge_checks(rech, subs):
    return [
        ("rows", len(rech)),
        ("exact duplicate rows", rech.duplicated().sum()),
        ("distinct recharge_id", rech["recharge_id"].nunique()),
        ("amount_inr values that are not plain numbers", not_plain_amounts(rech).sum()),
        ("distinct raw status spellings", rech["status"].nunique()),
        ("rows whose subscriber_id does not exist in subscribers.csv", unknown_subscribers(rech, subs).sum()),
    ]


def main():
    rech = load_raw("recharges")
    subs = load_raw("subscribers")

    odd_amounts = rech.loc[not_plain_amounts(rech), "amount_inr"].astype(str).str.strip()
    missing_ids = rech.loc[unknown_subscribers(rech, subs), "subscriber_id"]
    examples = {
        "status spellings": distinct_spellings(rech["status"]),
        "amounts that are not plain numbers, examples": distinct_spellings(odd_amounts)[:5],
        "unknown subscriber_id": distinct_spellings(missing_ids),
    }

    report("recharges", rech, recharge_checks(rech, subs), examples)


if __name__ == "__main__":
    main()
