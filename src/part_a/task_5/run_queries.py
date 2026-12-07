# Task 5: run the SQL queries in sql/queries.sql
import os
import re
import sqlite3
import sys

import pandas as pd

DB_PATH = os.path.join("data", "tataplay.db")
SQL_FILE = os.path.join("sql", "queries.sql")
OUTPUT_DIR = "outputs"
TABLES = ["subscribers", "recharges", "plans"]


# split queries.sql into {"Q1": (title, sql), ...}
def load_queries():
    with open(SQL_FILE, encoding="utf-8") as f:
        text = f.read()

    parts = re.split(r"^-- (Q\d+): *(.*)$", text, flags=re.M)

    queries = {}
    for i in range(1, len(parts), 3):
        query_id, title, sql = parts[i], parts[i + 1], parts[i + 2]
        queries[query_id] = (title, sql)
    return queries


def parse_choice(answer, queries):
    answer = answer.strip().upper()
    if answer == "ALL":
        return list(queries)

    if not answer.startswith("Q"):
        answer = "Q" + answer
    if answer in queries:
        return [answer]
    return None


# ask which query to run
def ask_user(queries):
    for query_id, (title, _) in queries.items():
        print(f"  {query_id[1:]}  {title}")

    while True:
        try:
            answer = input(f"Which query do you want to run? (1-{len(queries)}, or 'all'): ")
        except EOFError:
            sys.exit("No answer given. Pass the choice instead, e.g.:  python src/part_a/task_5/run_queries.py all")

        choice = parse_choice(answer, queries)
        if choice:
            return choice
        print(f"'{answer.strip()}' is not a query number. Type 1-{len(queries)} or 'all'.")


# Q1: revenue by plan, checked against pandas
def summary_q1(result, con):
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    rech = pd.read_sql_query("SELECT * FROM recharges", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)

    paid = rech[rech["status"] == "success"]
    paid = paid.merge(subs[["subscriber_id", "plan_id"]]).merge(plans[["plan_id", "plan_name"]])
    by_plan = paid.groupby("plan_name").agg(
        revenue_inr=("amount_inr", "sum"),
        avg_amount_inr=("amount_inr", "mean"),
        subscribers=("subscriber_id", "nunique"),
    )

    top = result.iloc[0]
    check = by_plan.loc[top["plan_name"]]
    same = (check["revenue_inr"] == top["revenue_inr"]
            and round(check["avg_amount_inr"], 2) == top["avg_amount_inr"]
            and check["subscribers"] == top["subscribers"])
    if not same:
        raise AssertionError(f"Q1 and pandas disagree for {top['plan_name']}")

    return [
        result.to_string(index=False),
        f"pandas groupby, {top['plan_name']}: revenue {int(check['revenue_inr']):,}, "
        f"average {check['avg_amount_inr']:.2f}, subscribers {int(check['subscribers'])} - same as SQL",
    ]


# Q2: subscribers who never successfully recharged
def summary_q2(result, con):
    new_joiners = (result["tenure_months"] == 0).sum()
    return [f"{len(result)} subscribers never successfully recharged; {new_joiners} of them "
            f"have tenure_months = 0 (full list in outputs/sql_q2.csv)"]


# Q3: ranking within a city
def summary_q3(result, con):
    rank_1 = result[result["rank_no"] == 1].groupby("city").size()
    row_1 = result[result["row_no"] == 1].groupby("city").size()
    kolkata = result[result["city"] == "Kolkata"].head(4)

    return [
        "subscribers with RANK() = 1: " + ", ".join(f"{city} {n}" for city, n in rank_1.items()),
        "subscribers with ROW_NUMBER() = 1: " + ", ".join(f"{city} {n}" for city, n in row_1.items()),
        "Kolkata, first four rows:",
        kolkata.to_string(index=False),
    ]


# Q4: running total for one subscriber
def summary_q4(result, con):
    final_total = result["running_total_inr"].iloc[-1]
    return [result.to_string(index=False), f"{len(result)} rows; running total ends at {final_total:,}"]


SUMMARIES = {"Q1": summary_q1, "Q2": summary_q2, "Q3": summary_q3, "Q4": summary_q4}


def run(query_ids, queries, con):
    lines = []
    for query_id in query_ids:
        title, sql = queries[query_id]
        result = pd.read_sql_query(sql, con)
        result.to_csv(os.path.join(OUTPUT_DIR, f"sql_{query_id.lower()}.csv"), index=False)

        lines.append(f"{query_id} - {title}")
        lines.extend(SUMMARIES[query_id](result, con))
        lines.append("")
    return lines


def main():
    if not os.path.exists(DB_PATH):
        sys.exit(f"{DB_PATH} not found. Build it first:  python src/part_a/task_5/create_db.py")

    queries = load_queries()

    if len(sys.argv) > 1:
        chosen = parse_choice(sys.argv[1], queries)
        if not chosen:
            sys.exit(f"'{sys.argv[1]}' is not a query number. Use 1-{len(queries)} or 'all'.")
    else:
        chosen = ask_user(queries)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    counts = {table: con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES}
    lines = run(chosen, queries, con)
    con.close()

    # all four queries: also save the full report
    if chosen == list(queries):
        header = f"{DB_PATH} row counts: " + ", ".join(f"{table} {n:,}" for table, n in counts.items())
        report = "\n".join([header, ""] + lines[:-1]) + "\n"
        with open(os.path.join(OUTPUT_DIR, "sql_report.txt"), "w", encoding="utf-8") as f:
            f.write(report)
        print(report)
    else:
        print("\n".join(lines))
        print("Saved: " + ", ".join(f"outputs/sql_{q.lower()}.csv" for q in chosen))


if __name__ == "__main__":
    main()
