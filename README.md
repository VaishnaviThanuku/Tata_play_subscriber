# Tata Play Subscriber Retention & Support Copilot

This is my capstone project. The goal was to help a (made up) Tata Play retention team work out who is likely to
cancel, how much money is at stake, and what offer to make, plus a small LLM "copilot" for support tickets and policy
questions. All the data is synthetic and amounts are in INR.

I didn't modify `generate_data.py` or `mock_llm.py`, the two files we were given. Every LLM call goes through the mock, so the
whole project runs offline with no API key.

## What's in here

- **Part A**: audit and clean the raw CSVs, load them into SQLite, write some SQL
- **Part B**: churn model for April 2026, with the alert threshold chosen by cost
- **Part C**: customer segments, a spend model, and a revenue-at-risk priority list
- **Part D**: LLM client, ticket classification and extraction, policy RAG, and retention briefs

Code is in `src/` (one folder per part, one folder per task inside that). Shared helpers are in `src/features.py`,
`part_b_common.py`, `part_c_common.py`, and `llm_client.py` / `chains.py` / `rag.py` for Part D. SQL is in
`sql/queries.sql`, and everything the scripts produce ends up in `outputs/`.

## How to run it

You need Python 3.12. Run everything from the repo root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: py -3.12 -m venv .venv  and  .venv\Scripts\activate
pip install -r requirements.txt
python generate_data.py
```

Then run the scripts in order: Part A, B, C, D, and the task folders in number order inside each part. Inside a
folder, run the `a_`, `b_`, `c_` ... files alphabetically. A few things to know:

- Part A: run the audit scripts first, then `clean_subscribers.py`, then `clean_recharges.py`, then
  `task_5/create_db.py` and `task_5/run_queries.py all`
- `part_b/task_5/part_b_tune.py` takes about 30 seconds
- `part_d/task_4/b_embed_store.py` downloads the all-MiniLM-L6-v2 model (~90 MB) the first time
- The last script is `part_d/task_5/copilot.py`

`requirements.txt` is a `pip freeze` with platform markers on the Linux-only torch/CUDA packages, so it installs on
Linux, Windows and Apple Silicon Macs. It won't work on Intel Macs because there are no torch/onnxruntime wheels for
them.

## Part A: Data cleaning and SQL

The raw data had the usual mess:

- 15 duplicate subscriber rows and 60 duplicate recharge rows (every repeated ID was a full copy of the same row)
- 22 different spellings for 7 cities (`Bombay`, `mumbai`, `BENGALURU ` with a trailing space, `Hyd`, etc.)
- `auto_renew` as Yes/yes/Y/No/no/N, and `status` in three different casings
- 6 impossible ages (-1, 0, 150)
- 366 amounts stored as text like `INR 449`
- 10 recharges for subscribers who don't exist (TP09000-TP09009)

What I did about it: dropped duplicates, mapped cities and yes/no values to one spelling each, set the bad ages to
missing, lower-cased the status, rebuilt the text amounts from the subscriber's monthly recharge (all 364 that were
left matched the number inside the text), and dropped the orphan recharges. I didn't fill in any missing values in
this part. The cleaning scripts stop with an error if they find a spelling they don't have a rule for, so new
variants can't slip through.

After cleaning there are 2,400 subscribers (514 churned, 21.4%) and 12,985 recharges. Every cleaning step and how many
rows it changed is logged in `outputs/clean_*_log.csv`.

Things I noticed when writing the SQL queries:

- **Revenue by plan**: Premium brings in the most (INR 1.47M). I checked the SQL result against a pandas groupby.
- **Subscribers who never recharged successfully**: there are 76, and 68 of them joined this month. The
  `status = 'success'` filter has to go in the `ON` clause. If you put it in `WHERE`, the query returns 0 rows. An
  INNER JOIN also drops these 76 without any warning.
- **Top spender per city**: I'd use `RANK() = 1`. Bengaluru has 10 people tied for first, and `ROW_NUMBER()` silently
  keeps only one of them.
- **Running total for TP00010**: ends at INR 2,490. The failed November recharge is correctly left out.

## Part B: Churn model

The idea is that on 31 March 2026 we flag subscribers likely to cancel in April so the retention desk can call them
with an offer. A missed churner costs INR 1,200 and an unnecessary offer costs INR 300, so it's better to flag a few
too many people than to miss them.

I added three features from the recharge history (successful and failed recharges in the last 6 months, and days
since the last successful recharge). I split the data 60/20/20 into train, validation and test, stratified on the
churn label.

**Leakage:** `closure_request_logged` and `next_cycle_recharge_inr` only get filled in once someone is already leaving.
With those two columns a random forest scores 0.98 accuracy, and without them it gets 0.82. The 0.98 is fake, so I
left both columns out of every model.

All preprocessing (imputation, scaling, one-hot encoding) sits inside a sklearn `Pipeline`, so it only ever learns from
the training rows (including inside each CV fold).

First results on the validation set (churn-class F1):

| Model | F1 |
|---|---:|
| Always predict "stays" | 0 (but 78.5% accuracy, which is why I don't trust accuracy here) |
| Logistic regression | 0.56 |
| Decision tree, no depth limit | 0.46 (100% on train, so it's clearly overfitting) |
| Random forest, default settings | 0.51 |

When I tried different tree depths, the best validation F1 was at depth 6. Deeper trees did better on the training data
and worse on validation.

I tuned both models with 5-fold CV. Logistic regression had a higher and more stable CV F1 (0.507 ± 0.035) than the
forest (0.439 ± 0.061). Then I picked a threshold for each model by minimising cost on the validation set: 0.30 for the
forest and 0.20 for logistic regression. Both are well below 0.5, which makes sense given a miss costs 4x more than an
extra offer.

The forest had the lower validation cost, so I went with it, and only then ran the test set once:

| | Recall | F1 | Cost (INR) |
|---|---:|---:|---:|
| Random forest @ 0.30 (chosen) | 0.72 | 0.61 | 54,900 |
| Logistic regression @ 0.20 | 0.84 | 0.59 | 51,000 |
| Do nothing | 0 | - | 123,600 |
| Offer everyone | 1.0 | - | 113,100 |

Logistic regression ended up slightly cheaper on the test set, but I didn't switch models, because then the test set
would basically become a second validation set. Either model costs less than half of doing nothing.

The top churn drivers make sense: support calls in the last 90 days (by far the strongest), days since the last
recharge, and tenure. New subscribers and people who keep calling support are the risky ones. The logistic regression
coefficients point the same way.

The final pipeline is saved to `outputs/churn_model.joblib`. Reloading it gives exactly the same predictions. Test-set
scores are in `outputs/test_scores.csv`.

## Part C: Segments and revenue at risk

**Segments.** I ran K-means on tenure, weekly viewing hours and monthly recharge. There was no clear elbow and the
silhouette scores for K = 3, 4 and 5 were almost the same, so I went with K=4 because those four groups each need a
different action:

| Segment | Size | Churn | What I'd do |
|---|---:|---:|---|
| At-Risk New Joiners | 784 | 32.8% | onboarding check-ins, help setting up auto-renew |
| Budget Light Viewers | 593 | 22.4% | suggest value packs, don't upsell |
| Loyal Mid-Tier | 543 | 13.4% | HD or premium upgrade trial |
| Premium Heavy Viewers | 480 | 10.6% | priority service, no discounts needed |

I name the segments with fixed rules in the code (highest spend = Premium, highest churn = At-Risk, etc.) because
K-means cluster numbers can change between runs. For the "new subscriber" example (4 months, 15 hrs/week, INR 520), I
worked out the nearest centroid by hand. It came out as At-Risk New Joiners, and `kmeans.predict` gives the same
answer.

**Spend model.** The four viewing columns are 0.89-0.98 correlated with each other, so they're all really measuring
the same thing. I predicted next month's recharge for the subscribers who stayed, using linear regression, Ridge and
Lasso. All three get a test R² of 0.993 with an average error of around INR 20. Lasso set hours watched, channels
watched and tenure to zero. When I refit on five random subsamples, the plain linear regression coefficient for hours
watched jumped around (and was even negative), while Ridge(alpha=30) kept it about twice as stable. So the predictions
are fine, but I wouldn't read anything into the individual coefficients.

**Revenue at risk** = churn probability × predicted next recharge. `outputs/retention_priority.csv` has the top 15 test
subscribers by this number. 12 of those 15 actually churned (against a 21.5% base rate), and 7 of them are Premium
Heavy Viewers, which makes sense since weighting by spend pushes the bigger customers up the list.

## Part D: Support copilot

**LLM client** (`llm_client.py`): retries 429 rate limits with exponential backoff (up to 3 times), fails straight
away with a clear message on 400/401/404, and logs a warning when a reply gets cut off. Setting `LLM_MODE=live` and
`LLM_API_KEY` switches it to a real OpenRouter-style endpoint without changing any code. I never actually tried it
against a live endpoint, though. The demo scripts also show that the model has no memory beyond the messages you send
it in each request.

**Ticket classification:**

| Prompt | Accuracy (146 tickets) |
|---|---:|
| Weak ("Classify the ticket.") | 0%, because it never replies with just a label |
| Clear zero-shot instructions | 84% |
| Few-shot (13 examples) | 97% |

The four tickets it still gets wrong all mention two topics, like "I don't want to cancel, but there's no signal". I
think more few-shot examples of that pattern would help. I didn't use chain-of-thought because it would add a lot of
tokens to every ticket just to fix four.

**Structured extraction:** I used a Pydantic `TicketRecord` with `PydanticOutputParser`, and when parsing fails I
retry with the validation error sent back to the model. Results: 118 tickets were valid on the first try, 28 were
fixed by one retry, and 4 unreadable tickets went to `manual_review` without crashing the run.

**Policy RAG:** I split the policy files into 400-character chunks with 60 characters of overlap, stored them in Chroma
with MiniLM embeddings and cosine distance, and retrieve the top 3. All 12 answerable questions found the right policy
at the top result, compared with 9/12 for a simple keyword-matching approach. If the best similarity is below 0.319 the
assistant says "I don't have enough information", and that caught all 4 off-topic questions. That cutoff doesn't
leave much room though, only 0.03 between the hardest real question and the closest fake one. Without grounding, the
model confidently gives the same made-up answer to every question. I also tried smaller chunks (200/30), and grounded
accuracy dropped from 12/12 to 8/12 because sentences got split between chunks.

**Retention copilot** (`copilot.py`): for each of the 15 priority subscribers it pulls their facts from SQLite, checks
the churn score against the saved model, looks up their segment, retrieves the relevant retention policy, and asks the
LLM for a JSON brief that gets validated with Pydantic. All 15 were valid on the first try, and all 15 recommended the
offer that the policy rules say they should get (I check this separately in the code). I got 14 High and 1 Medium
rather than the 13/2 in the assignment brief. That's because TP01015 is at 0.402, just above the 0.40 cut-off.

## Limitations

- The data is synthetic, so the patterns are cleaner than real data would be.
- There's only one snapshot and one churn month, with no out-of-time check.
- The LLM is a deterministic mock. A real model would be messier, and I never ran the live mode.
- The priority list is built from test subscribers whose outcomes we already know, so it isn't a real forward-looking
  test.
- The RAG cutoff and the 0.40 risk band both have very thin margins. Borderline cases should probably go to a person.
- The spend model only learned from people who stayed, but I also use it to predict spend for people who left.
- INR 1,200 / 300 are assumed costs. It would be better to measure what the offers actually achieve.
