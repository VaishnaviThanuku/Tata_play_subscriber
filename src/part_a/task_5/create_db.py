# Task 5: store the three clean tables in a SQLite database
import os
import sqlite3

import pandas as pd

CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
TABLES = ["subscribers", "recharges", "plans"]


def load_clean_tables():
    return {
        "subscribers": pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), dtype={"age": "Int64"}),
        "recharges": pd.read_csv(os.path.join(CLEAN_DIR, "recharges.csv")),
        "plans": pd.read_csv(os.path.join(CLEAN_DIR, "plans.csv")),
    }


def build_db(tables, path=DB_PATH):
    if os.path.exists(path):
        os.remove(path)

    con = sqlite3.connect(path)
    for name, df in tables.items():
        df.to_sql(name, con, index=False)
    return con


def count_rows(con):
    counts = {}
    for table in TABLES:
        counts[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return counts


def main():
    tables = load_clean_tables()
    con = build_db(tables)
    counts = count_rows(con)
    con.close()

    # check the database has the same number of rows as each CSV
    print(f"== {DB_PATH} ==")
    for name, n in counts.items():
        if n != len(tables[name]):
            raise AssertionError(f"{name}: {n} rows in the database but {len(tables[name])} in the CSV")
        print(f"{name}: {n:,} rows x {tables[name].shape[1]} columns")


if __name__ == "__main__":
    main()
