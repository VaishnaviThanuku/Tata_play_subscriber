# Tata Play Subscriber Retention & Support Copilot

## Overview

This is my retention and support copilot for a (fictional) Tata Play subscriber base. All the data is synthetic and
every amount is in Indian Rupees (INR). The two supplied files, `generate_data.py` and `mock_llm.py`, are used exactly
as they were given to me. Every language-model call in the project goes through `mock_llm.py`, so the whole thing runs
offline. You don't need an API key, an account or any money to reproduce it.

The project has four parts:

| Part | What I did | Main outputs |
|---|---|---|
| A - Data foundation | Audited and cleaned the raw exports, loaded them into SQLite and queried them with SQL | `data/clean/*.csv`, `data/tataplay.db`, `sql/queries.sql` |
| B - Churn model | Predicted April 2026 churn using only what's known on 2026-03-31, and picked the alert threshold by cost | `outputs/churn_model.joblib`, `outputs/test_scores.csv` |
| C - Segments and revenue at risk | K-means segments, a next-cycle spend model and a revenue-at-risk priority list | `outputs/segments.csv`, `outputs/retention_priority.csv` |
| D - Support Copilot | A reliable LLM client, ticket classification and extraction, policy RAG and retention briefs | `outputs/ticket_classification.csv`, `ticket_extractions.jsonl`, `rag_eval.csv`, `retention_briefs.jsonl` |

All the code is in `src/`, with one folder per part. Every script is meant to be run from the repository root, in the
order listed under Reproduce.

```
src/
|-- features.py              feature building shared by Part B and the Part D copilot
|-- part_a/
|   |-- task_2-4/
|   |   |-- audit/           audit_subscribers.py, audit_recharges.py, utils.py
|   |   `-- clean/           clean_subscribers.py, clean_recharges.py, utils.py
|   `-- task_5/              create_db.py, run_queries.py
|-- part_b/                  part_b_common.py (features, split, preprocessing, costs, tuned pipelines)
|   `-- task_1/ ... task_7/  one script per task
|-- part_c/                  part_c_common.py (segment and spend-model settings)
|   `-- task_1/ ... task_4/  Tasks 2 and 3 have one script per sub-task
`-- part_d/                  llm_client.py, chains.py, rag.py (shared modules)
    `-- task_1/ ... task_5/  Tasks 1 and 4 have one script per sub-task; copilot.py is in task_5/
sql/queries.sql              Part A queries
data/                        raw/ and policies/ come from generate_data.py; clean/ and tataplay.db from Part A
outputs/                     everything the scripts write
```

## Reproduce

You need **Python 3.12**. Run everything from the repository root. The commands below are for Linux/macOS:

1. `python3.12 -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/part_a/task_2-4/audit/audit_subscribers.py` then `python src/part_a/task_2-4/audit/audit_recharges.py`
6. `python src/part_a/task_2-4/clean/clean_subscribers.py`
7. `python src/part_a/task_2-4/clean/clean_recharges.py`
8. `python src/part_a/task_5/create_db.py` then `python src/part_a/task_5/run_queries.py all`
9. `python src/part_b/task_1/part_b_frame.py`
10. `python src/part_b/task_2/a_modelling_table.py`, then `python src/part_b/task_2/b_split.py`, then
    `python src/part_b/task_2/c_leakage.py`
11. `python src/part_b/task_3/a_fit_preprocessor.py`, then `python src/part_b/task_3/b_check_missing.py`
12. `python src/part_b/task_4/a_baseline.py`, then `python src/part_b/task_4/b_logistic.py`, then
    `python src/part_b/task_4/c_tree_forest.py`, then `python src/part_b/task_4/d_depth_sweep.py`
13. `python src/part_b/task_5/part_b_tune.py` (takes about 30 seconds)
14. `python src/part_b/task_6/part_b_threshold_test.py`
15. `python src/part_b/task_7/a_explain.py`, then `python src/part_b/task_7/b_save_reload.py`, then
    `python src/part_b/task_7/c_test_scores.py`, then `python src/part_b/task_7/d_set_usage.py`
16. `python src/part_c/task_1/part_c_kmeans.py`
17. `python src/part_c/task_2/a_profile_name.py`, then `python src/part_c/task_2/b_assign_new.py`
18. `python src/part_c/task_3/a_correlation.py`, then `python src/part_c/task_3/b_spend_models.py`, then
    `python src/part_c/task_3/c_lasso_zeros.py`, then `python src/part_c/task_3/d_stability.py`
19. `python src/part_c/task_4/part_c_revenue_at_risk.py`
20. `python src/part_d/task_1/a_errors.py`, then `python src/part_d/task_1/b_length.py`, then
    `python src/part_d/task_1/c_memory.py`, then `python src/part_d/task_1/d_rate_limit.py`
21. `python src/part_d/task_2/part_d_classify.py`
22. `python src/part_d/task_3/part_d_extract.py`
23. `python src/part_d/task_4/a_chunk.py`, then `python src/part_d/task_4/b_embed_store.py` (the first run downloads
    the all-MiniLM-L6-v2 embedding model, roughly 90 MB), then `python src/part_d/task_4/c_evaluate.py`, then
    `python src/part_d/task_4/d_ground.py`, then `python src/part_d/task_4/e_chunk_size.py`
24. `python src/part_d/task_5/copilot.py`

On Windows, use `py -3.12 -m venv .venv` for step 1 and `.venv\Scripts\activate` for step 2. Everything else is the
same.

## Part A

**How the code is laid out.** I grouped Part A by task under `src/part_a/`. Inside `task_2-4/`, the `audit/` and
`clean/` folders each have a `utils.py` with the functions both scripts in that folder need, so each script only
holds the rules for its own table.

| Folder | Scripts | What's in `utils.py` |
|---|---|---|
| `audit/` (Task 2) | `audit_subscribers.py`, `audit_recharges.py` | `load_raw`, `column_audit` (shape, dtype, missing count and % per column), `checks_frame`, `distinct_spellings`, `report` (saves both audit CSVs and prints them), plus the settings `AGE_MIN`/`AGE_MAX` = 10/100 and `PLAIN_NUMBER` |
| `clean/` (Tasks 3-4) | `clean_subscribers.py`, `clean_recharges.py` | `load_raw`, `load_clean`, `CleaningLog` (records each rule and how many rows/values it changed), `drop_exact_duplicates` (drops exact duplicates, logs the count and checks the ID is unique afterwards), `save` (writes `data/clean/<table>.csv` and `outputs/clean_<table>_log.csv`), `print_log` |
| `task_5/` (Task 5) | `create_db.py`, `run_queries.py` | no utils file. `create_db.py` builds `data/tataplay.db` and `run_queries.py` runs the queries in `sql/queries.sql` (it asks which one unless you pass something like `all`) |

Every file starts with a one-line comment saying which task it belongs to, and the cleaning scripts number their steps
in the same order as the rule tables further down.

One thing I was strict about: **I didn't fill any missing values in Part A.** Blanks in the raw data stay blank. The
only new missing values are the 6 impossible ages that I turn into missing in Task 3.

### Task 1 - Set up and generate

- I made a virtual environment `.venv` with Python 3.12.16 and installed the allowed libraries.
- `requirements.txt` comes from `pip freeze`. Since I don't know what platform it'll be graded on, I added
  `; platform_system == "Linux"` to the 19 Linux-only packages that PyTorch pulls in (`nvidia-*`, `cuda-*`, `triton`)
  and `; sys_platform != "win32"` to `uvloop`. These are the same conditions their parent packages use. It installs
  on Linux, Windows and Apple Silicon Macs (macOS 14+). It won't install on Intel Macs, because the pinned onnxruntime
  and torch versions don't ship wheels for them.
- `.gitignore` covers `.env`, `.venv` and `__pycache__/`.
- The last line `python generate_data.py` prints is:
  `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

### Task 2 - Audit the raw tables

The two scripts in `src/part_a/task_2-4/audit/` only read the raw CSVs, they don't change anything.

- `audit_subscribers.py` writes `outputs/audit_subscribers_columns.csv` (one row per column) and
  `outputs/audit_subscribers_checks.csv` (the figures below).
- `audit_recharges.py` writes `outputs/audit_recharges_columns.csv` and `outputs/audit_recharges_checks.csv`. It also
  reads `subscribers.csv` so it can count recharges that belong to subscribers who don't exist.

**subscribers.csv: 2,415 rows, 17 columns**

| Column | dtype | Missing | Missing % |
|---|---|---:|---:|
| subscriber_id | object | 0 | 0.00 |
| city | object | 0 | 0.00 |
| plan_id | object | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | object | 116 | 4.80 |
| auto_renew | object | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | object | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

`age` shows up as `float64` instead of an integer because pandas stores blanks in numeric columns as NaN, which is a
float.

**recharges.csv: 13,055 rows, 6 columns**

| Column | dtype | Missing | Missing % |
|---|---|---:|---:|
| recharge_id | object | 0 | 0.00 |
| subscriber_id | object | 0 | 0.00 |
| recharge_date | object | 0 | 0.00 |
| amount_inr | object | 0 | 0.00 |
| status | object | 0 | 0.00 |
| channel | object | 0 | 0.00 |

`amount_inr` is `object` (text) rather than a number because some values come in as text like `INR 449`.
`recharge_date` is just text until I parse it.

**What the audit found**

| Table | Check | Count |
|---|---|---:|
| subscribers | rows | 2,415 |
| subscribers | exact duplicate rows | 15 |
| subscribers | distinct subscriber_id | 2,400 |
| subscribers | blank age | 99 |
| subscribers | age values outside 10-100 | 6 |
| subscribers | blank payment_mode | 116 |
| subscribers | distinct raw city spellings | 22 |
| subscribers | distinct raw auto_renew spellings | 6 |
| subscribers | blank next_cycle_recharge_inr | 516 |
| recharges | rows | 13,055 |
| recharges | exact duplicate rows | 60 |
| recharges | distinct recharge_id | 12,995 |
| recharges | amount_inr values that aren't plain numbers | 366 |
| recharges | distinct raw status spellings | 6 |
| recharges | rows whose subscriber_id isn't in subscribers.csv | 10 |

Digging into those numbers:

- **City (22 spellings for 7 cities):** different casing (`mumbai`, `PUNE`), a trailing space (`BENGALURU `) and old
  or short names (Bangalore, Bombay, Madras, Calcutta, New Delhi, Hyd).
- **auto_renew (6 spellings):** `Yes`, `yes`, `Y`, `No`, `no`, `N`.
- **Ages outside 10-100:** -1, -1, 0, 0, 150, 150.
- **status (6 spellings):** `success`, `Success`, `SUCCESS`, `failed`, `FAILED`, `pending`.
- **Non-numeric amounts:** every one of them looks like `INR 449`.
- **Unknown subscribers:** the 10 rows belong to TP09000-TP09009, which aren't in subscribers.csv.
- **Duplicates:** 2,415 rows but 2,400 distinct IDs, and 13,055 rows but 12,995 distinct recharge IDs. In both tables
  the gap is exactly the number of exact duplicate rows (15 and 60), and dropping those makes every ID unique. So every
  repeated ID is just a full copy of its row.
- **next_cycle_recharge_inr:** it's blank for exactly the 516 churned rows (they never made a next recharge). Just like
  `closure_request_logged`, it isn't known at prediction time, so I never use it as a feature.

### Task 3 - Clean subscribers

`src/part_a/task_2-4/clean/clean_subscribers.py` reads `data/raw/subscribers.csv` and writes
`data/clean/subscribers.csv`. The rule counts also go into `outputs/clean_subscribers_log.csv`. Loading, duplicate
removal, the log and saving come from `clean/utils.py`, and the city, auto_renew and age rules live in the script. No
missing value gets filled. If the script runs into a city or auto_renew spelling that none of my rules cover, it
stops with an error, so a new variant can't sneak through unmapped.

| # | Rule | Rows / values changed |
|---|---|---:|
| 1 | Drop exact duplicate rows | 15 rows |
| 2 | `city`: trim spaces, ignore case, then map Bangalore->Bengaluru, Bombay->Mumbai, Madras->Chennai, Calcutta->Kolkata, New Delhi->Delhi, Hyd->Hyderabad | 892 values |
| 3 | `auto_renew`: map Y / yes to Yes and N / no to No | 695 values |
| 4 | `age`: set anything outside 10-100 to missing | 6 values |

The rules run in that order, so the counts for rules 2-4 are on the 2,400 rows left after rule 1.

Rule 2 broken down (892 values):

| Raw spelling | Becomes | Changed |
|---|---|---:|
| `Bangalore` | Bengaluru | 57 |
| `BENGALURU ` (trailing space) | Bengaluru | 43 |
| `bengaluru` | Bengaluru | 45 |
| `Bombay` | Mumbai | 91 |
| `mumbai` | Mumbai | 96 |
| `Madras` | Chennai | 73 |
| `chennai` | Chennai | 79 |
| `Calcutta` | Kolkata | 26 |
| `kolkata` | Kolkata | 32 |
| `New Delhi` | Delhi | 84 |
| `delhi` | Delhi | 82 |
| `Hyd` | Hyderabad | 51 |
| `hyderabad` | Hyderabad | 48 |
| `PUNE` | Pune | 41 |
| `pune` | Pune | 44 |

Rule 3 broken down (695 values): `N` to No 205, `no` to No 182, `Y` to Yes 155, `yes` to Yes 153.

Rule 4: the six values were -1, -1, 0, 0, 150 and 150.

**After cleaning**

| Check | Value |
|---|---|
| rows | 2,400 (2,400 distinct subscriber_id) |
| city (exactly seven) | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| auto_renew | No 1,355, Yes 1,045 |
| missing age | 104 (98 blank after de-duplication + the 6 that rule 4 set to missing) |
| missing payment_mode | 114 (116 blank in the raw file, 2 of which were in duplicate rows) |
| churned | 514 (21.42%) |

### Task 4 - Clean recharges

`src/part_a/task_2-4/clean/clean_recharges.py` reads `data/raw/recharges.csv` plus the clean subscribers from Task 3
(I need them for the list of real subscribers and their `monthly_recharge_inr`), and writes `data/clean/recharges.csv`.
Like Task 3, the shared bits come from `clean/utils.py` and the unknown-subscriber, status, amount and date rules are
in the script. It also copies `data/raw/plans.csv` as-is to `data/clean/plans.csv`. Rule counts go to
`outputs/clean_recharges_log.csv`.

| # | Rule | Rows / values changed |
|---|---|---:|
| 1 | Drop exact duplicate rows | 60 rows |
| 2 | Drop rows whose `subscriber_id` doesn't exist in subscribers (TP09000-TP09009) | 10 rows |
| 3 | `status`: lower-case it (`Success` to success 2,352, `SUCCESS` to success 2,266, `FAILED` to failed 481) | 5,099 values |
| 4 | `amount_inr`: convert to a number, and where that fails (text like `INR 498`), rebuild it from the subscriber's `monthly_recharge_inr` | 364 values rebuilt |
| 5 | `recharge_date`: parse as a date (YYYY-MM-DD, every value parsed) | 12,985 values |
| - | `plans`: copied unchanged | 0 |

Again, each count is on whatever rows the earlier rules left. The audit found 366 text amounts, but 2 of them were in
duplicate rows that rule 1 dropped, which is why rule 4 rebuilds 364. As a sanity check, the number inside each text
amount (`INR 498` -> 498) matches the rebuilt monthly_recharge_inr in all 364 cases.

The clean `recharges.csv` keeps the original row order. Dates are written as YYYY-MM-DD and go from 2025-10-01 to
2026-03-28.

**After cleaning**

| Check | Value |
|---|---|
| rows | 12,985 (12,985 distinct recharge_id) |
| amounts rebuilt | 364 |
| status | success 11,442, failed 1,422, pending 121 |
| total successful recharge amount | INR 6,457,573 |

**Clean tables in `data/clean/`:** subscribers.csv 2,400 x 17, recharges.csv 12,985 x 6, plans.csv 6 x 5.

### Task 5 - Store and query

There are two scripts in `src/part_a/task_5/`:

- `create_db.py` writes the three clean tables into `data/tataplay.db` using `sqlite3` and `DataFrame.to_sql`
  (subscribers 2,400 rows, recharges 12,985, plans 6). It rebuilds the file from scratch every time and checks that
  each table's row count in the database matches its CSV.
- `run_queries.py` runs the queries from `sql/queries.sql` against that database. With no argument it lists the four
  queries and asks you which one to run (`1`-`4` or `all`). You can also pass the choice directly, e.g.
  `python src/part_a/task_5/run_queries.py 3`. In Reproduce I use `all` so it never sits waiting for input.

With `all`, it runs all four from Python, saves each full result to `outputs/sql_q1.csv` ... `outputs/sql_q4.csv` and
writes the numbers below to `outputs/sql_report.txt`. I only count successful recharges (`status = 'success'`).

**Q1 - Revenue by plan** (INNER JOIN of recharges, subscribers and plans, ordered by revenue)

| plan_name | SUM amount_inr (INR) | AVG amount_inr (INR) | COUNT(DISTINCT subscriber_id) |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

I double-checked this with a pandas `groupby` on the clean CSVs. Premium comes out at revenue 1,471,199, average
860.35 and 339 subscribers, same as the SQL. The script raises an error if the two ever disagree.

**Q2 - Subscribers who never recharged successfully** (LEFT JOIN subscribers to their successful recharges and keep
the rows where `recharge_id IS NULL`)

**76 subscribers, and 68 of them have `tenure_months = 0`** (full list in `outputs/sql_q2.csv`). The
`status = 'success'` condition has to go in the `ON` clause. If you put it in `WHERE` instead, it also throws away the
NULL rows and the query returns 0.

An INNER JOIN only keeps subscribers with at least one matching successful recharge, so these 76 just disappear and
you get 2,324 subscribers instead of 2,400. Nothing errors or warns, so unless someone checks the count, nobody
notices they're gone.

**Q3 - Ranking within a city** (total successful recharge amount per subscriber, with `RANK()`, `DENSE_RANK()` and
`ROW_NUMBER()` side by side, each `OVER (PARTITION BY city ORDER BY total DESC)`; `ROW_NUMBER()` breaks ties by
`subscriber_id`)

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
|---|---:|---:|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

First four rows for Kolkata:

| subscriber_id | total (INR) | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "top spender per city" I'd go with `RANK() = 1`, because it gives you everyone tied for the top total.
`ROW_NUMBER()` keeps exactly one person and quietly drops the rest (in Bengaluru that's 9 tied top spenders lost).
`DENSE_RANK()` agrees with `RANK()` at position 1, but it closes the gaps after ties, so any "top N" you build on it
returns too many people (dense rank <= 2 in Kolkata gives you 4 subscribers, not 2).

**Q4 - Running total for TP00010** (`SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id)`)

| recharge_id | recharge_date | amount_inr (INR) | running total (INR) |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

That's 5 rows and the running total ends at **INR 2,490**. TP00010's November 2025 recharge (R000054) failed, which
is why it isn't in the list.

## Part B

The goal here is to predict which subscribers will cancel in April 2026, using only what we'd actually know on
2026-03-31. Part B reads `data/clean/subscribers.csv` and `data/clean/recharges.csv` from Part A.

**How the code is laid out.** Each script sits in the folder of the task it belongs to. Anything more than one task
needs is in `src/part_b/part_b_common.py`, which every script imports.

| Folder | Script(s) | Task |
|---|---|---|
| `task_1/` | `part_b_frame.py` | Frame the problem |
| `task_2/` | `a_modelling_table.py`, `b_split.py`, `c_leakage.py` | Modelling table (a), three-way split (b), leakage (c) |
| `task_3/` | `a_fit_preprocessor.py`, `b_check_missing.py` (+ `utils.py`) | Fit the preprocessor and report on it (a), check nothing is missing (b) |
| `task_4/` | `a_baseline.py`, `b_logistic.py`, `c_tree_forest.py`, `d_depth_sweep.py` (+ `utils.py`) | Majority baseline (a), logistic regression (b), tree and forest overfitting (c), depth sweep (d) |
| `task_5/` | `part_b_tune.py` | Tune with cross-validation |
| `task_6/` | `part_b_threshold_test.py` | Pick the threshold by cost, then test once |
| `task_7/` | `a_explain.py`, `b_save_reload.py`, `c_test_scores.py`, `d_set_usage.py` (+ `utils.py`) | Explain (a), save and reload (b), test scores (c), order the sets were used in (d) |

`tuned_pipelines()`, which rebuilds both tuned models from `outputs/tuned_params.json`, is in `part_b_common.py`
since Tasks 6 and 7 both need it.

Each file opens with a one-line comment naming its task (e.g. `# Task 6: pick each model's threshold by cost on
validation, choose a model, then test once`). I kept other comments short and only where a step needed a label. For
Task 6 in particular, I split the script into `choose_thresholds` and `evaluate_on_test` so the order (validation
first, test set only once at the very end) is obvious just from reading the code.

### Task 1 - Frame the problem

| Question | My answer |
|---|---|
| What decision does the prediction drive? | Which subscribers the retention desk should contact with an offer before their April 2026 recharge is due. |
| Who acts on it, and what do they do differently? | The retention desk. Instead of waiting for someone to ask to cancel, they reach out to everyone the model flags and make whatever offer the retention policy allows: a 15% loyalty discount, a free add-on pack, or an auto-renew setup call with a grace extension. Anyone not flagged is left alone. |
| Exact target column | `churned` in `data/clean/subscribers.csv`: 1 = cancelled in April 2026, 0 = stayed. |
| Is the target a number, a category or missing? | A category with two classes (churned / stayed), so it's binary classification. It's filled in for every subscriber, so the model can learn from labelled examples. |
| What does a wrong prediction cost? | Missing someone who then leaves (false negative) costs **INR 1,200** in lost revenue. Making an offer to someone who'd have stayed anyway (false positive) costs **INR 300**. A miss costs four times as much as an unnecessary offer, so the threshold should lean towards catching churners rather than avoiding extra offers. |

**Class balance** (`src/part_b/task_1/part_b_frame.py`, saved to `outputs/class_balance.csv`):

| churned | Subscribers | Share |
|---|---:|---:|
| 0 - stayed | 1,886 | 78.58% |
| 1 - churned | 514 | 21.42% |

514 of the 2,400 subscribers churned (21.42%). The classes are imbalanced. A model that always says "stays" would be
78.6% accurate and still catch zero churners, so accuracy on its own is misleading here.

### Task 2 - Modelling table, split and leakage

There's one script per sub-task in `src/part_b/task_2/`. They all use the shared definitions in
`src/part_b/part_b_common.py` (features, split and preprocessing), so every later task works on exactly the same table
and rows.

| Sub-task | Script | Writes |
|---|---|---|
| (a) modelling table | `a_modelling_table.py` | `outputs/modelling_table.csv` |
| (b) three-way split | `b_split.py` | `outputs/split_summary.csv` |
| (c) leakage | `c_leakage.py` | `outputs/leakage_experiment.csv` |

Each script rebuilds the table (and for b and c, the split) itself using `build_table()` and `split()`. Both are
deterministic (`random_state=42`), so all three scripts see the same rows and any of them can be run on its own.

**(a) Modelling table** (`a_modelling_table.py` -> `outputs/modelling_table.csv`, 2,400 rows). I built three features
from the clean recharges as of 2026-03-31 and joined them onto each subscriber:

| Feature | Definition |
|---|---|
| `n_success_6m` | number of successful recharges from October 2025 to March 2026 |
| `n_failed_6m` | number of failed recharges in the same window |
| `recency_days` | days from 2026-03-31 back to the last successful recharge (missing if there isn't one) |

- **recency_days is missing for 76 subscribers.** These are the same 76 that Q2 in Part A found had never recharged
  successfully. I leave it missing here and let the median imputer inside each pipeline fill it (Task 3).
- 68 of them have no recharge rows at all (all 68 have `tenure_months = 0`, so they joined in March), and they get 0
  for both counts. The other 8 only have failed or pending recharges.
- **Features: 12 numeric** (tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week,
  hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m,
  recency_days) **and 4 categorical** (city, plan_id, payment_mode, auto_renew).

**(b) Three-way split** (`b_split.py` -> `outputs/split_summary.csv`). I used `train_test_split`, stratified on
`churned` with `random_state=42`. First I hold out 20% as the test set (`test_size=0.2`), then split the remaining 80%
into train and validation (`test_size=0.25`).

| Set | Rows | Churners | Churn % |
|---|---:|---:|---:|
| train | 1,440 | 308 | 21.39 |
| validation | 480 | 103 | 21.46 |
| test | 480 | 103 | 21.46 |

The script checks that no subscriber ends up in two sets. I use the training set to fit every model and preprocessing
step, the validation set to compare models and pick settings like tree depth and the alert threshold, and the test set
exactly once at the very end to report how the already-chosen model performs.

**(c) Leakage** (`c_leakage.py` -> `outputs/leakage_experiment.csv`). Here's every column in the subscriber table and
when its value actually becomes known:

| Column | Known when | Usable as a feature? |
|---|---|---|
| subscriber_id | at sign-up | no, it's an identifier |
| city, plan_id, tenure_months, age, payment_mode, auto_renew, add_on_count, monthly_recharge_inr | on 2026-03-31 (account profile) | yes |
| hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched | on 2026-03-31 (viewing up to the snapshot) | yes |
| support_calls_90d | on 2026-03-31 (last 90 days) | yes |
| n_success_6m, n_failed_6m, recency_days | on 2026-03-31 (built from recharges up to the snapshot) | yes |
| **closure_request_logged** | **while the subscriber is leaving**, i.e. after the prediction date | **no, leakage** |
| **next_cycle_recharge_inr** | **after the next (April) billing cycle**, i.e. after the prediction date | **no, leakage** |
| churned | end of April 2026 | no, it's the target |

`closure_request_logged` and `next_cycle_recharge_inr` wouldn't exist yet on 2026-03-31, so I keep them out of every
model. To show how much damage they'd do, I trained the same `RandomForestClassifier(n_estimators=100,
random_state=42)` pipeline on the training rows twice: once with the two columns added (`closure_request_logged` as a
categorical, `next_cycle_recharge_inr` as a numeric with its blanks left for the same median imputer) and once
without. Then I scored both on validation (`outputs/leakage_experiment.csv`):

| Features | Validation accuracy | Validation churn-class F1 |
|---|---:|---:|
| with the two leaky columns (18 features) | **0.983** | **0.961** |
| without them (16 features) | 0.823 | 0.514 |

You can see why in the training rows: 89.3% of subscribers with a closure request logged churned, versus 1.3% of
those without one, and `next_cycle_recharge_inr` is blank for all 308 churners and for none of the 1,132 who stayed.

The 0.983 model isn't something you could ship. Both columns only get filled in once a subscriber is already on their
way out, so on 31 March, when the prediction actually has to be made, neither value exists. The model would basically
be reading the answer instead of predicting it. In real use it wouldn't get that signal and would drop back to roughly
the 0.82 accuracy and 0.51 F1 of the honest model, after the retention desk had been promised something much better.

### Task 3 - Preprocess without leakage

I use a single `ColumnTransformer` (`make_preprocessor` in `src/part_b/part_b_common.py`):

| Columns | Steps |
|---|---|
| 12 numeric | `SimpleImputer(strategy="median")` then `StandardScaler()` |
| 4 categorical | `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")` |

It's fitted on the 1,440 training rows only. Every model after this is a `Pipeline` with this transformer as step one,
so whenever a pipeline gets fitted (including inside each CV fold in Task 5), the imputers, scaler and encoder only
learn from the rows that pipeline is trained on. The two scripts in `src/part_b/task_3/` share a `utils.py` that
builds the table, splits it and fits the transformer on the training rows:

| Sub-part | Script | Writes |
|---|---|---|
| (a) fit and report what it learned | `a_fit_preprocessor.py` | `outputs/preprocess_summary.csv`, `outputs/preprocess_columns.csv` (output column names) |
| (b) confirm nothing is missing afterwards | `b_check_missing.py` | `outputs/preprocess_missing_check.csv` |

| Figure | Value |
|---|---:|
| output columns | **31** (12 numeric + 19 one-hot: city 7, plan_id 6, payment_mode 4, auto_renew 2) |
| median age learned by the imputer | **38.0** |
| mean tenure_months learned by the scaler (training rows) | **22.65** |
| mean tenure_months over all 2,400 rows | **22.46** |
| missing values before -> after the transform | training 171 -> 0, validation 63 -> 0 |

The two means are different because the scaler was fitted on the 1,440 training rows and learned their mean. The
full-data mean also includes the validation and test rows, which the preprocessing should never see.

`b_check_missing.py` asserts there are no missing values left after the transform and errors out if there are. In this
task I only transform the training and validation rows; the test rows aren't touched.

### Task 4 - Baseline, simple models and overfitting

One script per sub-part in `src/part_b/task_4/`, sharing a `utils.py` (train/validation rows, the pipeline and the
scoring). Each model is the Task 3 preprocessor plus the classifier in a `Pipeline`, fitted on training and scored on
validation. Precision, recall and F1 are all for the churn class.

| Sub-part | Script | Writes |
|---|---|---|
| (a) majority-class baseline | `a_baseline.py` | `outputs/baseline_majority.csv` |
| (b) logistic regression | `b_logistic.py` | `outputs/baseline_logistic.csv` |
| (c) unrestricted tree and default forest | `c_tree_forest.py` | `outputs/baseline_tree_forest.csv` |
| (d) `max_depth` sweep | `d_depth_sweep.py` | `outputs/depth_sweep.csv` |

Results for (a)-(c):

| Model | Train accuracy | Validation accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| majority-class baseline (always "stays") | 0.786 | **0.785** | 0.000 | 0.000 | **0** |
| `LogisticRegression(max_iter=1000)` | 0.833 | **0.833** | **0.646** | **0.495** | **0.560** |
| `DecisionTreeClassifier(random_state=42)`, unrestricted | **1.000** | 0.750 | 0.429 | 0.495 | **0.459** |
| `RandomForestClassifier(n_estimators=100, random_state=42)` | **1.000** | 0.823 | 0.625 | 0.437 | **0.514** |

The baseline gets 78.5% accuracy without catching a single churner, which is exactly why I care about churn-class F1
and not accuracy. Both tree models fit the training data perfectly (1.000) but still score worse on validation than
logistic regression.

**(d) Decision tree `max_depth` sweep** (`d_depth_sweep.py` -> `outputs/depth_sweep.csv`):

| max_depth | Train accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.862 | 0.529 |
| **6** | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy keeps going up, from 0.815 to 0.957, but validation F1 peaks at depth 6 (0.545) and drops to 0.440
by depth 10.

That widening gap tells me that past depth 6, every extra level is helping the tree memorise the 1,440 training rows
instead of learning patterns that carry over to new subscribers. It gets better on data it's seen and worse on data it
hasn't. A decision tree is grown greedily: at each node it takes whatever split best separates the training rows in
front of it, with no look-ahead and no penalty for complexity. So if you don't restrict it, it just keeps splitting
until even tiny groups are pure, and it ends up fitting the noise exactly (training accuracy 1.000).

### Task 5 - Tune with cross-validation

`src/part_b/task_5/part_b_tune.py` runs `GridSearchCV(..., scoring="f1")` with
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on the 1,440 training rows only. Since the preprocessor
is inside each pipeline, in every fold the imputers, scaler and encoder are fitted on that fold's four training parts
and never see the part being scored. The best parameters are saved to `outputs/tuned_params.json` for Task 6, and the
full results are in `outputs/cv_logistic_regression.csv`, `outputs/cv_random_forest.csv` and `outputs/cv_summary.csv`.

| Model | Grid | Combinations | Fits (x 5 folds) | Best parameters | Best mean CV F1 | Std |
|---|---|---:|---:|---|---:|---:|
| logistic regression | C in {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | **0.507** | **0.035** |
| random forest (`random_state=42`) | n_estimators in {50, 100, 150} x max_depth in {3, 4, 5, 6, 8} x max_features in {3, 4, 5} | **45** | **225** | max_depth = 8, max_features = 5, n_estimators = 100 | **0.439** | **0.061** |

Logistic regression, every C:

| C | Mean CV F1 | Std |
|---:|---:|---:|
| 0.01 | 0.415 | 0.032 |
| 0.1 | 0.500 | 0.041 |
| 1 | 0.503 | 0.029 |
| 10 | 0.505 | 0.032 |
| **100** | **0.507** | 0.035 |

Every C from 0.1 upwards is within 0.01 of the best, so C barely matters as long as the regularisation isn't too
strong. Only C = 0.01 is clearly worse.

Random forest, top 5 out of 45:

| max_depth | max_features | n_estimators | Mean CV F1 | Std |
|---:|---:|---:|---:|---:|
| **8** | **5** | **100** | **0.439** | 0.061 |
| 8 | 5 | 50 | 0.425 | 0.065 |
| 8 | 4 | 150 | 0.421 | 0.048 |
| 8 | 5 | 150 | 0.420 | 0.055 |
| 8 | 4 | 50 | 0.419 | 0.023 |

**Logistic regression is the more consistent of the two.** Its F1 varies by 0.035 across the five folds compared to
0.061 for the random forest, and it has the higher mean as well. This matters because the retention desk is going to
run the model on new subscribers every month. A model whose score jumps around more from one sample to the next is
less predictable in practice, and its best CV score is more likely to be partly down to a lucky split.

### Task 6 - Alert threshold by cost, then one test-set evaluation

`src/part_b/task_6/part_b_threshold_test.py` rebuilds both tuned pipelines from `outputs/tuned_params.json` and fits
them on the training rows. After that it goes through three steps, strictly in this order:

1. **Validation only: pick a threshold for each model.** I get churn probabilities from `predict_proba` on the
   validation set and try every threshold from 0.10 to 0.90 in steps of 0.05, with cost =
   1,200 x (missed churners) + 300 x (unnecessary offers). The cheapest threshold for each model is kept
   (`outputs/validation_cost_curve.csv`).
2. **Validation only: pick the model**, based on validation cost (`outputs/threshold_choice.json`).
3. **Only then, the test set, once**, with the thresholds and model already locked in (`outputs/test_results.csv`).

**Validation cost curve** (INR, cheapest per model in bold):

| Threshold | Random forest | Logistic regression |
|---:|---:|---:|
| 0.10 | 76,800 | 65,400 |
| 0.15 | 63,600 | 61,200 |
| 0.20 | 55,800 | **56,400** |
| 0.25 | 54,300 | 60,600 |
| **0.30** | **53,100** | 61,500 |
| 0.35 | 58,800 | 62,400 |
| 0.40 | 58,200 | 63,900 |
| 0.45 | 66,000 | 66,600 |
| 0.50 | 75,600 | 72,300 |
| 0.60 | 100,500 | 79,500 |
| 0.70 | 109,200 | 85,800 |
| 0.80 | 122,400 | 91,800 |
| 0.90 | 123,600 | 109,200 |

(0.55, 0.65, 0.75 and 0.85 are in the CSV too.) From this curve: **random forest at threshold 0.30 with a validation
cost of INR 53,100, and logistic regression at 0.20 with INR 56,400.** Both are well below the default 0.5, which is
what you'd expect when a missed churner costs four times as much as an unnecessary offer.

**Test set** (480 subscribers: 103 churners, 377 stayed), evaluated once:

| Policy | Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) | % of no-action cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **random forest (selected)** | 0.30 | 310 | 67 | 29 | 74 | 0.525 | **0.718** | **0.607** | **54,900** | **44.4%** |
| logistic regression | 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |
| no action (offer nobody) | - | 377 | 0 | 103 | 0 | - | 0.000 | - | 123,600 | 100% |
| offer everybody | - | 0 | 377 | 0 | 103 | - | 1.000 | - | 113,100 | 91.5% |

The selected random forest clears all three bars: cost INR 54,900 <= INR 74,160 (60% of no action), recall
0.718 >= 0.55 and F1 0.607 >= 0.50. Both models cut the cost of doing nothing by more than half, and they beat
offering everyone by around INR 58,000-62,000.

**Why I went with the random forest.** It had the lower validation cost (INR 53,100 vs 56,400), and I locked that
choice in before I ever looked at the test set. Logistic regression does come out cheaper on test (INR 51,000 vs
54,900), but switching because of that would turn the test set into a second validation set. The two are close
enough anyway that the difference is within the noise you'd expect from such a flat cost curve. I'll admit logistic
regression is easier to explain to the retention desk, since each coefficient tells you directly whether a feature
pushes risk up or down, whereas with 100 trees you only really have feature importances to go on. But that gap is
smaller than it sounds: the forest's top drivers (support calls, how recently they last recharged, tenure; see Task 7)
make intuitive sense and line up with the logistic regression signs, so the desk can still be told *why* someone got
flagged. Overall, the lower validation cost and the higher test precision (fewer wasted offers per alert) outweigh the
simpler story for me. If the desk really needs per-subscriber reasons, logistic regression is a reasonable fallback.

### Task 7 - Explain, persist and score

One script per sub-task in `src/part_b/task_7/`, sharing a `utils.py` (the three sets, Task 6's model choice, and the
tuned pipelines fitted on training rows only):

| Sub-task | Script | Writes |
|---|---|---|
| (a) explain both models | `a_explain.py` | `outputs/rf_feature_importances.csv`, `outputs/lr_coefficients.csv` (full lists) |
| (b) save, reload, reproduce | `b_save_reload.py` | `outputs/churn_model.joblib` |
| (c) test scores | `c_test_scores.py` | `outputs/test_scores.csv` |
| (d) order the sets were used in | `d_set_usage.py` | `outputs/set_usage_order.csv` |

All the coefficients and importances below come from the tuned pipelines refitted on the training rows.

**(a) Random forest: top 5 features** (`feature_importances_`, with names from the pipeline's
`get_feature_names_out()`):

| Rank | Feature | Importance | What it means for the business |
|---:|---|---:|---|
| 1 | `num__support_calls_90d` | **0.196** | Lots of calls to support in the last 90 days is by far the strongest warning sign. Frustrated subscribers leave. |
| 2 | `num__recency_days` | **0.091** | The longer it's been since their last successful recharge, the more likely they've already drifted away. |
| 3 | `num__tenure_months` | **0.082** | How long someone's been a customer matters. New subscribers haven't built the habit yet. |
| 4 | `num__n_success_6m` | 0.079 | Fewer successful recharges in six months means a patchier, less committed payment history. |
| 5 | `num__hd_hours_per_week` | 0.067 | People who watch a lot of HD get more out of the service and are less likely to cancel. |

**Logistic regression: coefficient signs** (numeric features are standardised, so each coefficient is the change in
log-odds of churn for one standard deviation more of that feature):

| Feature | Coefficient | Sign | What it means for the business |
|---|---:|:---:|---|
| `support_calls_90d` | **+1.075** | + | Each extra standard deviation of support calls pushes churn risk up sharply, so fix whatever's behind the calls. |
| `tenure_months` | **-0.511** | - | Long-standing subscribers are less likely to leave. The first few months are the riskiest. |
| `recency_days` | +0.273 | + | A long gap since the last successful recharge raises risk. A lapse often comes right before a cancellation. |
| `n_failed_6m` | **+0.211** | + | Failed recharges raise risk. Payment trouble pushes people out, which is why the retention policy offers an auto-renew setup call. |
| `monthly_recharge_inr` | -0.223 | - | Subscribers on bigger packs are less likely to leave, which fits with Q1 in Part A. |

The two models agree with each other: support calls, recency and tenure are at the top of the forest's importances,
and logistic regression gives them the signs you'd expect.

**(b) Persist.** I save the selected random forest pipeline (preprocessor + model, fitted on the training rows) with
`joblib.dump` to **`outputs/churn_model.joblib`** (1.5 MB) and load it back with `joblib.load`. The reloaded pipeline
gives exactly the same test predictions as Task 6: all 480 probabilities match `outputs/test_predictions.csv`
bit-for-bit, and at the 0.30 threshold it raises the same 141 alerts. The script errors out if anything differs. The
0.30 threshold is stored alongside the model in `outputs/threshold_choice.json`. Part D has to apply it to
`predict_proba` rather than call `predict`, because `predict` uses 0.5.

**(c) Scores.** `c_test_scores.py` loads the saved `outputs/churn_model.joblib` and writes
**`outputs/test_scores.csv`**, one row per test subscriber (**480 rows**), with the columns `subscriber_id`,
`churn_probability` (the selected model's churn probability) and `churned` (the true label, 103 churners). Part C reads
this file.

**(d) No leakage into the test set.** No imputer, scaler, encoder, grid search or threshold search ever saw a test
row. All preprocessing is inside a pipeline and only fitted on training rows (inside each CV fold, only on that fold's
training part). The thresholds and the model choice were made on validation, and the two leaky columns were left out
of every model. `d_set_usage.py` checks the parts of this that can actually be checked in code (the three sets don't
share any subscriber, and `outputs/test_predictions.csv` and `outputs/test_scores.csv` contain exactly the 480 test
subscribers) and saves the order below to `outputs/set_usage_order.csv`. This is the order I used the sets in:

| Step | Part B task | Training (1,440) | Validation (480) | Test (480) |
|---:|---|:---:|:---:|:---:|
| 1 | Task 2: split, leakage experiment | fit | score | held out |
| 2 | Task 3: fit the preprocessor, report what it learned | fit | transform only | - |
| 3 | Task 4: baseline, simple models, depth sweep | fit | score | - |
| 4 | Task 5: grid searches with 5-fold CV | fit and score (within folds) | - | - |
| 5 | Task 6: threshold per model, then model choice | fit | **choose threshold and model** | - |
| 6 | Task 6: one evaluation with settings already fixed | - | - | **score once** |
| 7 | Task 7: explain, save, reload, write test_scores.csv | fit | - | predict (same model as step 6) |

## Part C

In this part I segment the subscribers, model their next-cycle spend, and rank the test subscribers by revenue at
risk. Part C reads `data/clean/subscribers.csv` (from Part A) and `outputs/test_scores.csv` (from Part B).

**How the code is laid out.** Same idea as Part B: each script is in the folder of its task. Tasks 2 and 3 have one
script per sub-task with a `utils.py` for the shared bits. Settings used by more than one task (the segment columns,
the chosen K, the spend-model features and the path of the saved Ridge pipeline) are in
`src/part_c/part_c_common.py`.

| Folder | Script(s) | Task |
|---|---|---|
| `task_1/` | `part_c_kmeans.py` | Cluster with K-means |
| `task_2/` | `a_profile_name.py`, `b_assign_new.py` (+ `utils.py`) | Profile and name the segments and write `segments.csv` (a); assign the new subscriber by hand (b) |
| `task_3/` | `a_correlation.py`, `b_spend_models.py`, `c_lasso_zeros.py`, `d_stability.py` (+ `utils.py`) | Correlation (a), spend models (b), Lasso zeros (c), stability (d) |
| `task_4/` | `part_c_revenue_at_risk.py` | Revenue at risk and the priority list |

As before, every file opens with a one-line comment naming its task (e.g. `# Task 3(d): how much the
hours_watched_per_week coefficient moves, LinearRegression vs Ridge(alpha=30)`), and I only added other comments where
a step needed a name, like the three steps of the hand assignment in Task 2(b): scale with the fitted scaler, compute
the Euclidean distance to every centroid, check against `kmeans.predict`.

### Task 1 - Cluster with K-means

`src/part_c/task_1/part_c_kmeans.py` (shared settings in `src/part_c/part_c_common.py`) takes `tenure_months`,
`hours_watched_per_week` and `monthly_recharge_inr` for all 2,400 clean subscribers, standardises them with
`StandardScaler`, and fits `KMeans(n_clusters=K, n_init=10, random_state=42)` for every K from 2 to 8
(`outputs/kmeans_k_table.csv`). The churn label isn't used at all here.

| K | Inertia | Drop from K-1 | Drop % | Silhouette |
|---:|---:|---:|---:|---:|
| 2 | 3,728.2 | - | - | **0.420** |
| 3 | 2,813.0 | 915.3 | 24.5 | 0.346 |
| **4** | **2,193.9** | 619.0 | 22.0 | **0.340** |
| 5 | 1,781.1 | 412.8 | 18.8 | 0.343 |
| 6 | 1,502.5 | 278.6 | 15.6 | 0.344 |
| 7 | 1,292.8 | 209.6 | 14.0 | 0.364 |
| 8 | 1,191.4 | 101.4 | 7.8 | 0.336 |

**Reading the elbow.** There's no sharp kink in the curve, but the gains get smaller after K=4. Going from 3 to 4
clusters still knocks off 619 units of inertia, while every step after that removes a lot less (413, then 279, 210 and
101). So the bend is roughly at K=4.

**I chose K = 4.** Out of the allowed values {3, 4, 5}, the silhouette scores are basically the same (0.346, 0.340,
0.343), so they don't help me choose. The elbow points to 4, and K=4 gives four segments that are clearly different
from each other and each call for a different action: light viewers on cheap plans, recent joiners, loyal mid-tier
subscribers and premium heavy viewers (profiled in Task 2). With K=3, the light viewers get merged into a broader
long-tenure group. With K=5, the recent joiners split into two groups that mostly differ in spend, which gives me an
extra segment without an extra action.

K=8 will always have lower inertia than K=2, because inertia is the total squared distance from each subscriber to its
nearest centroid, and adding more centroids can only keep that distance the same or make it shorter. It keeps falling
until it hits 0 when every subscriber is its own cluster. K=2 has the best silhouette here because a single coarse
split leaves two broad groups that are far apart compared to how spread out they are, while every extra split cuts
through dense regions and puts close neighbours in different clusters. So neither number can pick K on its own.
Inertia would always pick the biggest K, and the silhouette prefers a split that's too coarse for the retention desk to
do anything useful with. I had to look at the elbow, the silhouette and whether the segments make business sense all
together.

### Task 2 - Profile, name and assign

Two scripts in `src/part_c/task_2/`, sharing a `utils.py` that refits K-means with K = 4 on the same standardised
columns, profiles each segment and names it:

| Part | Script | Writes |
|---|---|---|
| (a) profile, name, recommend an action, label every subscriber | `a_profile_name.py` | `outputs/segment_profiles.csv`, `outputs/segments.csv` |
| (b) assign the new subscriber by hand | `b_assign_new.py` | `outputs/new_subscriber_assignment.csv` |

Segment profiles (`a_profile_name.py`). I only use the churn label to describe the segments, never to build them.

| segment_id | Name | Label | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate |
|---:|---|---|---:|---:|---:|---:|---:|
| 0 | Budget Light Viewers | | 593 | 23.6 | 7.1 | 301.3 | 22.4% |
| 1 | Loyal Mid-Tier | | 543 | 34.2 | 22.2 | 559.7 | 13.4% |
| 2 | Premium Heavy Viewers | **Premium** (highest mean recharge) | 480 | 34.2 | 33.6 | **942.3** | 10.6% |
| 3 | At-Risk New Joiners | **At-Risk** (highest churn rate) | 784 | **6.3** | 14.9 | 513.5 | **32.8%** |

The cluster numbers 0-3 are just labels. They don't have any order or meaning, and K-means could easily number the
same four groups differently on another run. So I name them using fixed rules in the code: Premium is the segment with
the highest mean monthly recharge, At-Risk is the one with the highest churn rate, and of the remaining two, the one
that watches the least is Budget Light Viewers.

| Segment | What I'd recommend |
|---|---|
| Premium Heavy Viewers | Protect them, don't discount. Priority service, early access to new sports and HD content, and a named contact for any fault. |
| At-Risk New Joiners | Onboard them early. A welcome check-in in the first three months, help setting up auto-renew, and quick resolution of their first support calls. |
| Budget Light Viewers | Keep it cheap and relevant. Suggest the best-value pack and remind them of content they're already paying for instead of upselling. |
| Loyal Mid-Tier | Grow the relationship. Offer an HD or premium-pack upgrade trial and reward their long tenure. |

**Assigning the new subscriber by hand** (`b_assign_new.py`; tenure 4 months, 15 hours a week, monthly recharge
INR 520; `outputs/new_subscriber_assignment.csv`):

1. Scale with the fitted scaler, (value - mean) / standard deviation: tenure -1.206, hours -0.323, recharge -0.143.
2. Euclidean distance to each centroid:

   | Segment | Distance |
   |---|---:|
   | At-Risk New Joiners | **0.153** |
   | Budget Light Viewers | 1.708 |
   | Loyal Mid-Tier | 2.094 |
   | Premium Heavy Viewers | 3.117 |

3. The closest centroid is **At-Risk New Joiners** (0.153, way closer than the next one at 1.708), and
   `kmeans.predict` gives the same answer. The script errors out if they ever disagree. Someone four months into
   their subscription is exactly who the onboarding action is meant for, so this makes sense.

**`outputs/segments.csv`** (`a_profile_name.py`) has 2,400 rows with the columns `subscriber_id`, `segment_id` and
`segment_name`.

### Task 3 - Collinearity, and a spend model with Ridge and Lasso

One script per sub-task in `src/part_c/task_3/`, sharing a `utils.py` (the churned = 0 rows and their 80/20 split,
and the `StandardScaler` + model pipeline):

| Sub-task | Script | Writes |
|---|---|---|
| (a) correlation | `a_correlation.py` | `outputs/viewing_correlation.csv` |
| (b) spend models | `b_spend_models.py` | `outputs/spend_models.csv`, `outputs/spend_coefficients.csv`, `outputs/spend_model_ridge.joblib` |
| (c) Lasso zeros | `c_lasso_zeros.py` | `outputs/lasso_zero_coefficients.csv` (reads the coefficients from (b)) |
| (d) stability | `d_stability.py` | `outputs/coefficient_stability.csv` |

**(a) Correlation between the viewing columns** (all 2,400 subscribers, `outputs/viewing_correlation.csv`):

| | hours | HD hours | sports hours | channels |
|---|---:|---:|---:|---:|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with an absolute correlation above 0.9: **hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports
0.927, HD-channels 0.921**. Sports-channels (0.891) just misses. Basically, all four columns are measuring the same
thing: how much someone watches.

**(b) Spend model.** Only subscribers with `churned = 0` (1,886 of them) have a next-cycle recharge, so they're the
only ones I can use. The target is `next_cycle_recharge_inr` and the features are monthly_recharge_inr, tenure_months,
hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched and support_calls_90d. I split with
`train_test_split(test_size=0.2, random_state=42)`, giving **1,508 train and 378 test rows**. Each model is a pipeline
of `StandardScaler` and the model. For Ridge and Lasso I pick alpha with `GridSearchCV(cv=5, scoring="r2")` over
{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100} on the training rows. Linear regression has no alpha, so its CV R² is
just `cross_val_score(cv=5, scoring="r2")` on the same rows. From `outputs/spend_models.csv`:

| Model | Best alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
|---|---:|---:|---:|---:|---:|
| LinearRegression | - | 0.994 | **0.993** | 20.16 | 24.70 |
| Ridge | **0.01** | 0.994 | **0.993** | 20.16 | 24.70 |
| Lasso (`max_iter=10000`) | **0.1** | 0.994 | **0.993** | 20.11 | 24.65 |

All three predict next month's recharge to within about INR 20 on average. The best alphas are tiny, which tells me
prediction doesn't need much regularisation here. In practice the three models are the same.

Coefficients (INR per standard deviation of each feature, `outputs/spend_coefficients.csv`):

| Feature | LinearRegression | Ridge (alpha = 0.01) | Lasso (alpha = 0.1) |
|---|---:|---:|---:|
| monthly_recharge_inr | 269.90 | 269.90 | 269.60 |
| tenure_months | 0.01 | 0.01 | **0** |
| hours_watched_per_week | -5.19 | -5.18 | **0** |
| hd_hours_per_week | 33.83 | 33.83 | 30.98 |
| sports_hours_per_week | 25.16 | 25.16 | 23.87 |
| channels_watched | 0.98 | 0.98 | **0** |
| support_calls_90d | -1.03 | -1.03 | -0.93 |

**(c) Lasso drops features.** It sets the coefficients for **tenure_months, hours_watched_per_week and
channels_watched** to exactly zero. Lasso's L1 penalty charges for the size of every coefficient. Hours and channels
are 0.94-0.98 correlated with HD and sports hours, which already carry the same information, so keeping them adds
penalty without really improving the fit. The cheapest solution is to zero out the redundant ones and keep the column
that explains the most. Tenure gets dropped for a different reason: it just adds almost nothing to the prediction
(coefficient 0.01 even without any penalty).

**(d) Stability experiment.** I took five random 80% subsamples of the training rows
(`X_train.sample(frac=0.8, random_state=k)`, k = 0-4). On each one I refitted a `StandardScaler + LinearRegression`
and a `StandardScaler + Ridge(alpha=30)` pipeline and recorded the `hours_watched_per_week` coefficient
(`outputs/coefficient_stability.csv`):

| Subsample k | LinearRegression | Ridge(alpha=30) |
|---:|---:|---:|
| 0 | -5.73 | 13.26 |
| 1 | -1.71 | 15.55 |
| 2 | -4.84 | 13.58 |
| 3 | -7.74 | 13.02 |
| 4 | -4.73 | 13.79 |
| **std, population (`np.std`, ddof = 0), the figure I report** | **1.95** | **0.90** |
| std, sample (ddof = 1), just for comparison | 2.17 | 1.00 |

The Ridge coefficient moves around about half as much. When features are this correlated, the data can't really tell
them apart, so plain linear regression splits their shared effect more or less arbitrarily. Its hours coefficient
bounces between -7.7 and -1.7 depending on the subsample, and it's even negative, even though people who watch more
spend more. So you shouldn't read individual coefficients of correlated features as "the effect of this feature". The
predictions are still excellent (R² 0.993) while the single coefficients are unreliable. Ridge shrinks the weights and
spreads them across the correlated group, which gives steadier coefficients with a sensible sign.

### Task 4 - Revenue at risk

`src/part_c/task_4/part_c_revenue_at_risk.py` takes the 480 test subscribers from Part B (`outputs/test_scores.csv`,
churn probabilities from the selected random forest) and predicts the next-cycle recharge for every one of them,
including the ones who left, using the best Ridge pipeline from Task 3 (alpha = 0.01, saved as
`outputs/spend_model_ridge.joblib`). Then `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`
(I round the predicted recharge to the paisa first). All 480 are in `outputs/revenue_at_risk_test.csv`, and the 15
with the highest revenue at risk are in **`outputs/retention_priority.csv`**:

| subscriber_id | Churn probability | Predicted next recharge (INR) | Revenue at risk (INR) | Segment | Churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.818 | 973.55 | 795.99 | Premium Heavy Viewers | 1 |
| TP02346 | 0.727 | 1,012.06 | 735.79 | Premium Heavy Viewers | 1 |
| TP02228 | 0.583 | 1,194.10 | 695.89 | Premium Heavy Viewers | 1 |
| TP00923 | 0.532 | 1,298.76 | 690.81 | Premium Heavy Viewers | 1 |
| TP00986 | 0.705 | 908.66 | 640.20 | At-Risk New Joiners | 1 |
| TP00453 | 0.576 | 1,037.07 | 597.15 | At-Risk New Joiners | 1 |
| TP00061 | 0.689 | 866.39 | 596.67 | At-Risk New Joiners | 1 |
| TP01620 | 0.653 | 893.39 | 583.63 | At-Risk New Joiners | 1 |
| TP00188 | 0.657 | 784.09 | 515.33 | Loyal Mid-Tier | 1 |
| TP02317 | 0.443 | 1,116.04 | 494.27 | Premium Heavy Viewers | 1 |
| TP01548 | 0.366 | 1,320.75 | 483.72 | Premium Heavy Viewers | 0 |
| TP01015 | 0.402 | 1,195.13 | 480.61 | Premium Heavy Viewers | 0 |
| TP00834 | 0.651 | 726.82 | 473.37 | At-Risk New Joiners | 1 |
| TP00447 | 0.443 | 1,059.25 | 469.76 | At-Risk New Joiners | 0 |
| TP02113 | 0.745 | 621.59 | 463.34 | Loyal Mid-Tier | 1 |

**Their revenue at risk adds up to INR 8,716.53, and 12 of the 15 actually churned** (80%, compared to a test-set
base rate of 21.5%). Weighting by spend pulls high-value subscribers up the list: 7 of the 15 are Premium Heavy
Viewers, even though their churn probabilities are often lower than those of cheaper subscribers.

Note that this list is built from test-set subscribers whose outcome we already know, so it shows how the method works
rather than being a real forward-looking evaluation.

## Part D

This is the language-model side of the Copilot. Every model call goes through the supplied offline `mock_llm.py`, so
there's no key, no network and no cost.

**How the code is laid out.** Three shared modules sit at the top of `src/part_d/` because several tasks use them:

- `llm_client.py`: the Task 1 client. Every model call in Part D goes through it.
- `chains.py`: the prompt -> model -> parser step and the parse-and-retry loop used in Tasks 3 and 5.
- `rag.py`: chunking, the Chroma store, retrieval and the grounded answer from Task 4, which Task 5 also uses.

Each script is in the folder of its task. Tasks 1 and 4 have one script per sub-task with a `utils.py` for shared
bits.

| Folder | Script(s) | Task |
|---|---|---|
| `task_1/` | `a_errors.py`, `b_length.py`, `c_memory.py`, `d_rate_limit.py` (+ `utils.py`) | Client demos (a)-(d); the client itself is `src/part_d/llm_client.py` |
| `task_2/` | `part_d_classify.py` | Prompt design and few-shot classification |
| `task_3/` | `part_d_extract.py` | Validated structured extraction |
| `task_4/` | `a_chunk.py`, `b_embed_store.py`, `c_evaluate.py`, `d_ground.py`, `e_chunk_size.py` (+ `utils.py`) | Chunk (a), embed and store (b), evaluate retrieval (c), calibrate and ground (d), chunk size (e) |
| `task_5/` | `copilot.py` | The Retention Copilot |

Each file opens with a one-line comment naming its task (e.g. `# Task 4(e): chunk size 400/60 versus 200/30`). I
kept some docstrings on purpose: every function in `llm_client.py` has a one-line docstring since Task 1 asks for
that, and the Pydantic models `TicketRecord` (Task 3) and `RetentionBrief` (Task 5) keep theirs because the parser
puts them into the prompt as the schema description.

The Chroma collection lives in memory, so each Task 4 script builds its own copy with `build_collection()`. The
embeddings are deterministic, so every copy comes out identical. Task 4 (a) and (b) also save what they produce to
`outputs/rag_chunks.csv` and `outputs/rag_store.csv`.

### Task 1 - A reliable client for the chat API

`src/part_d/llm_client.py` provides `call_llm(messages, temperature=0.0, max_tokens=300)`. Every function in it has a
docstring.

| Behaviour | How I handle it |
|---|---|
| headers | `Authorization: Bearer ...` and `Content-Type: application/json` (`build_headers`) |
| payload | model `"openai/gpt-4o-mini"`, messages, temperature, max_tokens (`build_payload`) |
| default transport | `mock_llm.post(mock_llm.URL, headers=..., json=...)` |
| success | the reply text is only returned on HTTP 200 |
| 429 rate limit | retried, at most 3 times, waiting `BASE_DELAY * 2**n` seconds before retry n (n = 0, 1, 2; `BASE_DELAY = 0.05`). Still 429 after that -> `LLMError` |
| 400, 401, 404 | `LLMError` with the status code and a plain-English reason, raised straight away with no retry |
| `finish_reason == "length"` | logs a warning and counts it, so cut-off replies don't go unnoticed |

The counters (`STATS`: posts, rate-limited responses, recoveries, cut-off replies) are reset with `reset_stats()`.

**Switching to a real endpoint (config only, no code change).** By default the client talks to the mock. If you set
the environment variable **`LLM_MODE=live`**, the same `call_llm` sends the same request with `requests.post` to a
real OpenRouter-style endpoint. The key is read from the environment variable **`LLM_API_KEY`** and is never in the
code (if it's missing, `call_llm` stops with a clear 401-style error before sending anything). `LLM_URL` and
`LLM_MODEL` can optionally override the URL (default `https://openrouter.ai/api/v1/chat/completions`) and the model
(default `openai/gpt-4o-mini`). For example:

```bash
export LLM_MODE=live
export LLM_API_KEY=...        # your own key; keep it in the shell or an untracked .env file, never in the repo
python src/part_d/task_2/part_d_classify.py
```

I didn't make any live calls in this project. Everything below uses the mock.

**Demos.** One script per demo in `src/part_d/task_1/`, with `mock_llm.reset()` before each one. Each asserts its
expected result and saves it to `outputs/llm_demo_<name>.json`:

| | Script | Output |
|---|---|---|
| (a) | `a_errors.py` | `outputs/llm_demo_a_errors.json` |
| (b) | `b_length.py` | `outputs/llm_demo_b_length.json` |
| (c) | `c_memory.py` | `outputs/llm_demo_c_memory.json` |
| (d) | `d_rate_limit.py` | `outputs/llm_demo_d_rate_limit.json` |

Results:

| | Request | Result |
|---|---|---|
| (a) | no `Authorization` header | **401**, "unauthorised (missing or invalid key)", 1 post, no retry |
| (a) | wrong URL (`.../chat/complete`) | **404**, "wrong URL (not found)", 1 post, no retry |
| (b) | `max_tokens=3` | reply `"I am"`, **finish_reason `"length"`**, warning logged |
| (c) | "What is my name?" on its own | **"I do not know your name."** |
| (c) | "My name is Asha." + an assistant reply + "What is my name?" in one messages list | **"Your name is Asha."** |
| (d) | 30 simple calls in a loop | **3 rate-limited responses, all 3 recovered by the retry, 33 calls to `post` in total** |

(c) shows the model has no memory of its own. It only knows what's in the messages list of the current request, so
the whole conversation has to be sent again every time. (d) happens because the mock rate-limits every 9th call to
`post` (calls 9, 18 and 27). Each retry succeeds, so 30 answers cost 33 posts.

### Task 2 - Prompt design and few-shot classification

`src/part_d/task_2/part_d_classify.py`. Each classifier is a chain `ChatPromptTemplate.from_messages([...]) | llm_step |
StrOutputParser()`. `llm_step` (in `src/part_d/chains.py`) is a plain Python function that takes the prompt value,
converts `.to_messages()` into chat messages based on their `.type` (system / human / ai -> system / user /
assistant), calls `call_llm` and returns the text. The human message is the ticket text. I ran the 146 readable
tickets (I dropped the four `...` ones) through three system prompts, calling `mock_llm.reset()` before each run:

| Prompt | System message |
|---|---|
| weak | `TICKET CLASSIFIER. Classify the ticket.` |
| strong zero-shot | `TICKET CLASSIFIER.` + a role ("support-desk assistant for a satellite TV provider") + the task ("decide which team should handle it") + the four allowed labels + "Respond with only the label, exactly as written above, and nothing else." + "Do not create new labels: if unsure, choose the closest of the four." |
| few-shot | the strong prompt + the 13 examples from `few_shot_examples.csv`, each written as `Ticket: <text>` / `Label: <label>` |

Results (`outputs/classification_summary.csv`; per-ticket labels in `outputs/ticket_classification.csv`):

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| weak | **0 of 146** | 0 | 0% | 18 |
| strong zero-shot | **146 of 146** | **123** | **84.25%** | 18 |
| few-shot | **146 of 146** | **142** | **97.26%** | 18 |

The weak prompt never gives back a usable label. It answers with a full sentence like "This looks like a cancellation
ticket because the customer mentions cancel." because nothing tells it to reply with just the label. Each run of 146
tickets takes 164 calls to `post`, 18 of which get rate-limited and recovered by the retry.

**The four tickets few-shot still gets wrong:**

| Ticket | Text | True | Few-shot |
|---|---|---|---|
| T0041 | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. | plan_change | billing |
| T0094 | I want to cancel my subscription because the picture keeps freezing. | cancellation | signal |
| T0110 | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. | signal | cancellation |
| T0136 | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. | signal | cancellation |

All four mention **two intents**: the actual request plus a second topic that's either mentioned in passing or
explicitly denied ("my last recharge went through fine", "because the picture keeps freezing", "I do not want to
cancel"), and the classifier goes with the topic words instead of the request. To fix this, I'd add few-shot examples
of exactly this pattern (a ticket that mentions or rules out one topic but asks for another, labelled by what the
customer actually wants done) and tell the model the label is the action being requested, ignoring any topics that
are just background or negated. If that's still not enough, tickets whose words point at two labels could be sent to
a human instead of guessed.

Chain-of-thought prompting is worth the extra tokens when the answer needs several reasoning steps, for example
weighing two intents against each other or checking a subscriber against several policy conditions, and when getting
it wrong costs more than the extra output tokens on every single call. I don't think it's needed here. Each ticket is
one or two short sentences mapped to one of four labels, few-shot already gets 97%, and the output has to be just the
label. Adding reasoning text would multiply the tokens per ticket to fix at most four tickets.

### Task 3 - Validated structured extraction with retry and graceful failure

`src/part_d/task_3/part_d_extract.py`. The Pydantic model:

```python
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool
```

What Pydantic does with three inputs I made up by hand:

| Input | Result | Field | Error type |
|---|---|---|---|
| `urgency="3"` (a string) | accepted, converted to the integer **3** | - | - |
| `urgency=9` | **ValidationError** | `urgency` | `less_than_equal` |
| `category="refund"` | **ValidationError** | `category` | `literal_error` |

The chain is `prompt | llm_step | PydanticOutputParser(pydantic_object=TicketRecord)`. The system message starts with
`TICKET EXTRACTOR` and includes `parser.get_format_instructions()`, which I insert using the prompt's `partial`
method. The human message is just the ticket text, with nothing added before or after. All 150 tickets go through in
file order after `mock_llm.reset()`. When parsing fails (`OutputParserException`), the pipeline retries up to 2 times.
Each retry appends the model's bad reply as an assistant message, followed by a user message that starts with
`VALIDATION ERROR:` and then the error text (`parse_with_retry` in `src/part_d/chains.py`). If a ticket still fails
after that, it's marked `manual_review` and the run just carries on. Each ticket gets one line in
`outputs/ticket_extractions.jsonl` (`ticket_id`, `status`, `attempts`, and the record from `model_dump_json()` or
null), and every first-attempt failure is listed in `outputs/extraction_failures.csv`.

| Outcome | Tickets |
|---|---:|
| valid on the first attempt | **118** |
| valid after one retry | **28** |
| `manual_review` after 3 attempts | **4** (T0018, T0059, T0104, T0141, the four `...` tickets) |

**The 32 first-attempt failures:**

| Kind | Count |
|---|---:|
| not valid JSON: the record wrapped in chatty text ("Sure! Here is the extracted record: ..." with single quotes) | 12 |
| not valid JSON: unreadable ticket ("I am unable to extract anything from this ticket.") | 4 |
| valid JSON but breaks the schema: `urgency` 7, outside 1-5 | 6 |
| valid JSON but breaks the schema: `category` "Billing Issue", not in the list | 10 |
| **total** | **32** (16 not valid JSON + 16 schema violations) |

All 28 fixable failures were sorted out by the first retry. The 4 unreadable tickets failed all three attempts.
**23 rate-limited responses** were recovered along the way. Of the **146 valid records, 31 have `wants_refund` true
and 75 have a null `subscriber_id`** (the ticket text doesn't give an ID).

In production, I'd send the `manual_review` tickets to a human queue with the original text, the model's replies and
the validation errors attached, so an agent can classify them by hand or ask the customer for more detail. They
should never be acted on automatically. I'd also keep an eye on what share of tickets end up there, since a sudden
jump would point to a change in ticket format or a problem with the model.

### Task 4 - Retrieval-augmented policy assistant

`src/part_d/rag.py` has the chunking, store, retrieval and answering functions. Each sub-task in `src/part_d/task_4/`
has its own script that uses them, and they share a `utils.py` (the 16 questions, the retrieval table, the keyword
baseline and the threshold calculation):

| Sub-task | Script | Writes |
|---|---|---|
| (a) chunk | `a_chunk.py` | `outputs/rag_chunks.csv` |
| (b) embed and store | `b_embed_store.py` | `outputs/rag_store.csv` |
| (c) evaluate retrieval | `c_evaluate.py` | `outputs/rag_retrieval.csv` |
| (d) calibrate and ground | `d_ground.py` | `outputs/rag_eval.csv` |
| (e) chunk size | `e_chunk_size.py` | `outputs/rag_chunk_sizes.csv` |

**(a) Chunk.** `chunk_text(text, size=400, overlap=60)` starts chunks at 0, 340, 680, ... and only uses a start while
`start + overlap < len(text)`. That gives **13 chunks**: cancellation 2, plan change 3, recharge and refund 3,
retention offers 3, technical support 2.

**(b) Embed and store.** `chromadb.Client()` (in memory), one collection using **cosine distance**
(`metadata={"hnsw:space": "cosine"}`), with similarity reported as 1 - distance, chunk ids like `<file>#<n>` and
metadata `{source, chunk}`. For embeddings I use
**`embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`** (PyTorch is installed,
so I didn't need the ONNX fallback). `retrieve(collection, query, k=3)` returns the source, chunk, similarity and text.
I turned off ChromaDB's anonymous usage telemetry.

**(c) Retrieval on the 16 questions in `policy_eval.csv`** (`outputs/rag_retrieval.csv`):

| Measure | Result |
|---|---|
| answerable questions with the correct file in the top 3 | **12 of 12** |
| answerable questions with the correct file at top 1 | **12 of 12** |
| top-1 similarity, 12 answerable questions | **0.334 to 0.637** (mean 0.514) |
| top-1 similarity, 4 unanswerable questions | cricket **0.069**, paneer recipe **-0.047**, student discount **0.295**, roaming **0.304** |
| keyword baseline (shared words minus `mock_llm.STOP`, ties go to the alphabetically first file), top-1 correct | **9 of 12** |

The keyword baseline gets three wrong: "My top-up money was deducted..." and "What happens if my automatic payment does
not go through?" both go to the cancellation policy, and "Can I switch to a cheaper pack right away?" goes to
retention offers. Customers ask in their own words (top-up, money returned, cheaper pack, picture breaking up) while
the policies say recharge, refund, downgrade and pixelation. Counting shared words ends up rewarding accidental
overlaps, whereas sentence embeddings put paraphrases with the same meaning close together. Out of the unanswerable
questions, **"Is international roaming available on the mobile app?" (0.304)** is the one that comes closest to
passing as answerable, with "Does the company offer a student discount?" (0.295) right behind it. Both sound like
reasonable questions about this provider's services and offers (the student discount one even pulls up the
retention-offers policy, which is all about discounts), so they land near real policy text even though no policy
actually answers them. The cricket and recipe questions, on the other hand, are obviously off-topic.

**(d) Calibrate and ground.** I set the threshold at the midpoint between the lowest answerable (0.334) and the highest
unanswerable (0.304) top-1 similarity, which is **0.319**. The margin is thin: the gap between the two ranges is only
**0.030** wide, so the threshold is 0.015 away from the hardest answerable question ("My picture keeps breaking up and
freezing...") and 0.015 away from the roaming question. A different embedding build could easily push either one
across it. On this build, nothing flipped.

`answer(collection, question)` returns exactly `I don't have enough information to answer that.` without calling the
model when the best similarity is below the threshold. Otherwise it sends a system message starting with
`POLICY ASSISTANT` that says to answer only from the context below and to say it doesn't have enough information if
it can't, plus a user message in the form `CONTEXT:` / the three chunks, each preceded by `[<file name>]` and
separated by blank lines / `QUESTION:` / the question. It returns the answer and its sources. I count a fact as
present if it appears in the answer after collapsing whitespace (chunk boundaries can leave stray line breaks).

| Check (`outputs/rag_eval.csv`) | Result |
|---|---|
| grounded answers containing the expected fact | **12 of 12** |
| unanswerable questions given the exact fallback sentence | **4 of 4** |
| ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | all 16 questions get the same confident made-up answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

That ungrounded answer is wrong for every answerable question (the real figures are 5 or 10 working days, INR 250,
INR 1,000 and so on) and it invents an answer for the unanswerable ones too. That's exactly what grounding and the
threshold are there to stop.

**(e) Chunk size matters.** I rebuilt the collection with `size=200, overlap=30`, kept the same threshold and ran the
12 answerable questions again (`outputs/rag_chunk_sizes.csv`):

| Chunks | Number of chunks | Expected fact in the top-3 chunks | Grounded answers containing the fact |
|---|---:|---:|---:|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | **25** | **11 of 12** | **8 of 12** |

At 200 characters, a lot of policy sentences don't fit in one chunk any more, so a fact gets separated from the words
that make it findable or give it meaning. For the automatic-payment question, the chunk with "twice" in it no longer
makes the top 3. For the cash-refund and loyalty-discount questions, the answer gets stitched together from two halves
of a sentence that was split across chunks. Smaller chunks also carry less surrounding context, so the best-matching
sentence can come from the wrong place: the "cheaper pack" question gets answered with a fragment of the
retention-offers policy.

### Task 5 - The Retention Copilot

`src/part_d/task_5/copilot.py` provides `build_brief(subscriber_id)` and runs it for the 15 subscribers in
`outputs/retention_priority.csv`. For each one:

1. **SQLite.** I read `tenure_months` and the number of failed recharges up to 2026-03-31 from `data/tataplay.db`
   with SQL (`COALESCE(SUM(...), 0)`, so someone with no recharges gets 0). The full feature row is built from the
   subscriber's SQLite rows with `add_recharge_features` from **`src/features.py`**, which is the same file Part B
   imports (`part_b_common.py` gets its feature lists and feature-building function from there, so Part B and the
   copilot can't drift apart). SQL NULLs that come back as `None` are converted to NaN before scoring, and I check the
   SQL failed-recharge count against the one in the feature row.
2. **Probability and risk band.** `churn_probability` comes from the priority file. I also re-score the subscriber with
   `outputs/churn_model.joblib` loaded inside the script and assert that the two agree to 4 decimal places (all 15
   do). Risk band: High if >= 0.40, Medium if >= 0.20, otherwise Low.
3. **Segment** from `outputs/segments.csv`.
4. **Policy chunks:** the top 3 for `retention offer for a {risk_band} risk subscriber with {tenure_months} months
   tenure and {n_failed} failed recharges` (using the 400/60 collection).
5. **Model call:** a system message starting with `RETENTION BRIEF` that asks for a single JSON object and says to use
   only the policy context, and a user message `FACTS:` / `subscriber_id: ...`, `risk_band: ...`,
   `tenure_months: ...`, `failed_recharges_6m: ...`, `segment: ...` / blank line / `POLICY CONTEXT:` / the three
   chunks, each preceded by `[<file name>]`. Tenure and failed recharges are written as integers.
6. **Validation:** Pydantic `RetentionBrief` (`subscriber_id` str, `risk_band` Literal High / Medium / Low,
   `recommended_action` str, `policy_source` str) goes through the same parse-and-retry loop as Task 3. On top of that
   I added consistency checks: the returned `subscriber_id` and `risk_band` have to match what was sent, and
   `policy_source` has to be a real policy file. If a check fails it's treated as a validation error and retried.

Each subscriber gets one line in **`outputs/retention_briefs.jsonl`** with the facts sent, both probabilities, the
query, the retrieved chunks and the validated brief.

**Results: all 15 briefs were valid and consistent on the first attempt, and all 15 cite
`retention_offers_policy.txt`.**

| Risk band | Briefs |
|---|---:|
| High | **14** |
| Medium | **1** |
| Low | 0 |

| Recommended action | Briefs |
|---|---:|
| Offer an auto-renew setup call and a 7 day grace extension. | **4** |
| Offer a loyalty discount of 15 percent on the next three recharges. | **4** |
| Offer a free add-on pack for 2 months. | **6** |
| No retention offer applies; keep monitoring the account. | **1** |

**The rule from the retention offers policy, and how the briefs follow it:**

| Condition (checked in this order) | Offer | Briefs | Subscribers |
|---|---|---:|---|
| High and 3 or more failed recharges | auto-renew setup call and 7-day grace extension | 4 | TP00798, TP02346, TP00188, TP02113 |
| otherwise High and tenure >= 12 months | 15 percent loyalty discount | 4 | TP02228, TP00923, TP02317, TP01015 |
| otherwise High | free add-on pack for 2 months | 6 | TP00986, TP00453, TP00061, TP01620, TP00834, TP00447 |
| Medium or Low | no retention offer | 1 | TP01548 |

The script also works out the expected offer for each subscriber from their band, tenure and failed recharges,
completely separately from the model, and compares it with every brief. All 15 match.

My counts are different from the example in the assignment brief (13 High / 2 Medium), and that's only because of
subscribers sitting close to the 0.40 cut-off, which the brief itself says can happen. On my build, **TP01015 has a
probability of 0.4021, just over 0.40, so it's High** (and with 16 months of tenure it gets the 15 percent discount).
TP00447 (0.4435) and TP02317 (0.4429) are High as well. TP01548 (0.3662) is the only Medium one. My counts are
consistent with my own probabilities and the rule.

## Limitations and Next Steps

1. **The data is synthetic.** Every table comes from a generator with known rules (churn, for example, is driven by a
   fixed formula of support calls, auto-renew, failed recharges and tenure), so the models find cleaner patterns than
   they would in real subscriber data. *Next:* run the whole pipeline on real, anonymised data before trusting any of
   these numbers.
2. **There's only one time window.** The model is trained and tested on a single snapshot (2026-03-31) and a single
   churn month (April 2026), so I've never checked it on a later month. *Next:* retrain every month, test each model
   on the following month (out-of-time validation), and watch for drift in the features and the churn rate.
3. **The LLM is a deterministic mock, not a real model.** All the Part D results are exact because `mock_llm.py`
   follows fixed keyword rules. A real model would be less predictable, with different wording, different failure
   modes and accuracy that varies. The live switch (`LLM_MODE=live`) is there but I never actually used it. *Next:*
   rerun Part D against a real endpoint and re-measure classification accuracy, extraction failures and grounding.
4. **The priority list uses test-set subscribers whose outcome is already known.** It shows how the method works but
   isn't a forward-looking evaluation. 12 out of 15 having churned is a result on data the desk couldn't have acted on.
   *Next:* score the current active subscribers and check the list against the following month's churn.
5. **The retrieval threshold has a very thin margin.** The rejection threshold (0.319) sits in a window just 0.030
   wide between the hardest answerable question and the most plausible unanswerable one, and it was tuned on only 16
   questions. *Next:* build a bigger evaluation set and re-calibrate, and maybe add a reranker or a second check that
   the answer is actually supported by the context.
6. **The cut-offs are sensitive.** Both the alert threshold (0.30) and the High risk band (0.40) are hard lines, and
   TP01015 is sitting at 0.402, so a tiny change in the model could move a subscriber from one offer to another.
   *Next:* report a margin around each cut-off and send borderline subscribers to a person instead of an automatic
   offer.
7. **The spend model was only trained on subscribers who stayed.** `next_cycle_recharge_inr` only exists for them,
   but I apply the model to people who left, and their spending might be different. *Next:* check its errors on recent
   leavers before relying on the revenue-at-risk numbers.
8. **The costs are fixed assumptions.** INR 1,200 and INR 300 are assumptions, and I'm assuming an offer keeps every
   churner it reaches. *Next:* measure the real take-up and value of each offer and pick the threshold based on those.
