# Tasks 3-4: helper functions shared by both cleaning scripts
import os

import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
OUTPUT_DIR = "outputs"


def load_raw(table):
    return pd.read_csv(os.path.join(RAW_DIR, table + ".csv"))


def load_clean(table):
    return pd.read_csv(os.path.join(CLEAN_DIR, table + ".csv"))


# records each cleaning rule and how many rows/values it changed
class CleaningLog:
    def __init__(self):
        self.rows = []

    def add(self, rule, changed):
        self.rows.append({"rule": rule, "changed": int(changed)})

    def to_frame(self):
        return pd.DataFrame(self.rows)


def drop_exact_duplicates(df, id_column, log):
    rows_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.add("Remove exact duplicate rows", rows_before - len(df))
    assert df[id_column].is_unique, f"{id_column} is still not unique after removing exact duplicates"
    return df


def save(table, df, log, **csv_options):
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(CLEAN_DIR, table + ".csv"), index=False, **csv_options)
    log.to_csv(os.path.join(OUTPUT_DIR, f"clean_{table}_log.csv"), index=False)


def print_log(log):
    print("== Cleaning rules (rows or values changed) ==")
    print(log.to_string(index=False))
