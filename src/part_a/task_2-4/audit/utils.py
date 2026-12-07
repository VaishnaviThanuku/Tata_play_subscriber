# Task 2: helper functions shared by both audit scripts
import os

import pandas as pd

RAW_DIR = os.path.join("data", "raw")
OUTPUT_DIR = "outputs"

AGE_MIN = 10
AGE_MAX = 100
PLAIN_NUMBER = r"\d+"


def load_raw(table):
    path = os.path.join(RAW_DIR, table + ".csv")
    return pd.read_csv(path)


# data type and missing values of every column
def column_audit(df, table):
    missing = df.isna().sum()
    missing_pct = (100 * missing / len(df)).round(2)

    return pd.DataFrame({
        "table": table,
        "rows": len(df),
        "columns": df.shape[1],
        "column": df.columns,
        "dtype": [str(t) for t in df.dtypes],
        "missing_count": missing.values,
        "missing_pct": missing_pct.values,
    })


def checks_frame(table, checks):
    rows = []
    for name, count in checks:
        rows.append({"table": table, "check": name, "count": int(count)})
    return pd.DataFrame(rows, columns=["table", "check", "count"])


def distinct_spellings(series):
    return sorted(series.dropna().unique())


# save the audit to outputs/ and print it
def report(table, df, checks, examples):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    columns = column_audit(df, table)
    figures = checks_frame(table, checks)
    columns.to_csv(os.path.join(OUTPUT_DIR, f"audit_{table}_columns.csv"), index=False)
    figures.to_csv(os.path.join(OUTPUT_DIR, f"audit_{table}_checks.csv"), index=False)

    print(f"== {table}.csv: shape {df.shape} ==")
    print(columns[["column", "dtype", "missing_count", "missing_pct"]].to_string(index=False))

    print(f"\n== {table}.csv: audit figures ==")
    print(figures[["check", "count"]].to_string(index=False))

    print(f"\n== {table}.csv: what lies behind them ==")
    for label, values in examples.items():
        print(f"{label}: {values}")

    return columns, figures
