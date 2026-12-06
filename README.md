# Tata Play Subscriber Retention & Support Copilot

## Overview

An internal Copilot, built in four connected Parts, for a fictional satellite-TV and broadband operator. **All data is synthetic** (produced by `generate_data.py`); the brand name only frames the scenario. All money is in INR.

- **Part A** audits and cleans the raw exports and stores them in SQLite.
- **Part B** predicts which subscribers will cancel in April 2026, avoiding leakage and choosing the alert threshold by cost.
- **Part C** groups subscribers into segments, predicts next-cycle spend and ranks revenue at risk.
- **Part D** adds the language-model side: a reliable chat client, a ticket classifier, validated ticket extraction, a policy question-answering assistant grounded in retrieved policy text, and a retention-brief writer that combines A, B, C and the policy retrieval.

Every language-model call goes through the supplied offline `mock_llm.py` (no key, no network). `generate_data.py` and `mock_llm.py` are the supplied files, committed unmodified.

| File | Role |
|---|---|
| `generate_data.py`, `mock_llm.py` | Supplied, unmodified: synthetic data generator and offline chat-API mock |
| `part_a.py`, `sql/queries.sql` | Part A: audit, clean, store in `data/tataplay.db`, run Q1–Q4 |
| `features.py` | Shared feature building (recharge features, preprocessor) used by Part B and `copilot.py` |
| `part_b.py` | Part B: split, leakage experiment, models, CV tuning, cost threshold, persistence |
| `part_c.py` | Part C: K-means, collinearity, Ridge/Lasso spend model, revenue at risk |
| `llm_client.py` | Part D: reliable `call_llm` client (retry on 429, clear errors, live-mode switch) |
| `part_d_client_demo.py` | Part D1: client demonstrations |
| `part_d_classify.py` | Part D2: weak / zero-shot / few-shot ticket classifier |
| `part_d_extract.py` | Part D3: `TicketRecord` extraction with validation and retry |
| `rag.py`, `part_d_rag.py` | Part D4: chunking, Chroma store, retrieval, grounded answers, evaluation |
| `copilot.py` | Part D5: `build_brief` retention briefs for the 15 priority subscribers |
| `data/clean/`, `data/tataplay.db` | Part A outputs |
| `outputs/` | `churn_model.joblib`, `test_scores.csv`, `segments.csv`, `retention_priority.csv`, `ticket_classification.csv`, `ticket_extractions.jsonl`, `rag_eval.csv`, `retention_briefs.jsonl` (plus `selected_model.json`) |

**Environment.** Python 3.12.10. Library versions (from `requirements.txt`, a full `pip freeze`): pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9, sentence-transformers 6.3.0, torch 2.15.0, joblib 1.6.0, requests 2.34.2.

**Embedding function.** `SentenceTransformerEmbeddingFunction` with `all-MiniLM-L6-v2` (confirmed in the Part D4 run output).

## Reproduce

Run from the repository root with Python 3.11 or 3.12. `part_b.py` takes several minutes (225 random-forest fits for the grid). `part_d_rag.py` needs a one-time internet download (about 90 MB) of the embedding model. Run the steps in order: Part C reads Part B's output, and `copilot.py` reads the outputs of Parts A, B and C.

1. `python -m venv .venv`
2. Activate it: Windows `.venv\Scripts\activate`; macOS/Linux `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py` (last line: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`)
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d_client_demo.py`
9. `python part_d_classify.py`
10. `python part_d_extract.py`
11. `python part_d_rag.py`
12. `python copilot.py`

## Part A

Everything downstream trusts this Part. Raw exports are audited and cleaned in pandas, written to `data/clean/` and `data/tataplay.db` (tables `subscribers`, `recharges`, `plans`), and queried with `sql/queries.sql` from `part_a.py`.

### A1. Set up and generate

Virtual environment, `requirements.txt` written with `pip freeze`, `.gitignore` lists `.env`, `.venv/` and `__pycache__/` (and `logs/`). `python generate_data.py` ended with exactly: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`. The two supplied files are committed unmodified.

### A2. Audit of the raw tables

**subscribers.csv** — shape (2415, 17)

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.00 |
| city | str | 0 | 0.00 |
| plan_id | str | 0 | 0.00 |
| tenure_months | int64 | 0 | 0.00 |
| age | float64 | 99 | 4.10 |
| payment_mode | str | 116 | 4.80 |
| auto_renew | str | 0 | 0.00 |
| add_on_count | int64 | 0 | 0.00 |
| monthly_recharge_inr | int64 | 0 | 0.00 |
| hours_watched_per_week | float64 | 0 | 0.00 |
| hd_hours_per_week | float64 | 0 | 0.00 |
| sports_hours_per_week | float64 | 0 | 0.00 |
| channels_watched | int64 | 0 | 0.00 |
| support_calls_90d | int64 | 0 | 0.00 |
| closure_request_logged | str | 0 | 0.00 |
| next_cycle_recharge_inr | float64 | 516 | 21.37 |
| churned | int64 | 0 | 0.00 |

**recharges.csv** — shape (13055, 6)

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.00 |
| subscriber_id | str | 0 | 0.00 |
| recharge_date | str | 0 | 0.00 |
| amount_inr | str | 0 | 0.00 |
| status | str | 0 | 0.00 |
| channel | str | 0 | 0.00 |

**Audit figures**

| Figure | Value |
|---|---|
| subscribers rows | 2,415 |
| subscribers exact duplicate rows | 15 |
| subscribers distinct `subscriber_id` | 2,400 |
| blank age | 99 |
| age outside 10–100 | 6 |
| blank `payment_mode` | 116 |
| distinct raw city spellings | 22 |
| distinct raw `auto_renew` spellings | 6 |
| blank `next_cycle_recharge_inr` | 516 |
| recharges rows | 13,055 |
| recharges exact duplicate rows | 60 |
| recharges distinct `recharge_id` | 12,995 |
| `amount_inr` values that are not plain numbers | 366 |
| distinct raw status spellings | 6 |
| recharge rows whose `subscriber_id` is not in subscribers | 10 |

### A3. Cleaning rules and what each changed

| Rule | Effect (from the run output) |
|---|---|
| Subscribers: remove exact duplicate rows | 15 rows removed, 2,400 remain |
| City: trim spaces, ignore case, map Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad | 22 raw spellings become exactly 7 cities; 892 values changed |
| `auto_renew`: map Y/yes→Yes, N/no→No | 6 raw spellings become 2 (No 1,355 / Yes 1,045); 695 values changed |
| Age outside 10–100 becomes missing | 6 values set to missing (104 missing ages remain) |
| Recharges: remove exact duplicate rows | 60 rows removed |
| Recharges: remove rows whose subscriber does not exist | 10 rows removed, 12,985 remain |
| Recharges: lower-case `status` | 6 raw spellings become 3; 5,099 values changed |
| Recharges: convert `amount_inr` to number; text such as "INR 498" rebuilt as that subscriber's `monthly_recharge_inr` | 364 amounts rebuilt |
| Recharges: parse `recharge_date` as a date | all rows |
| `plans.csv` | copied unchanged |

**Clean results**

| Item | Value |
|---|---|
| City counts | Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156 |
| `auto_renew` | No 1,355 / Yes 1,045 |
| Missing age / missing `payment_mode` remaining | 104 / 114 |
| Churned subscribers | 514 (21.42%) |
| Recharge status | success 11,442, failed 1,422, pending 121 |
| Total successful recharge amount | INR 6,457,573 |

**No missing value was filled in Part A.** Imputation belongs inside the Part B pipeline, after the split, so that no test row can influence the values used to fill blanks. Missing `age`, `payment_mode` and `next_cycle_recharge_inr` therefore stay blank in `data/clean/subscribers.csv`.

### A4. Q1 — revenue by plan (successful recharges only)

| plan_name | SUM(amount_inr) | AVG(amount_inr) | COUNT(DISTINCT subscriber_id) |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

A pandas `groupby` on the same joined data reproduces every row (for example Premium: sum 1,471,199, mean 860.35).

### A5. Q2 — subscribers who never successfully recharged

**76** subscribers, of whom **68** have `tenure_months = 0`. An INNER JOIN keeps only subscribers with at least one matching successful-recharge row, so these 76 have no match and are dropped without any error or warning. Any revenue or "per subscriber" figure built on an INNER JOIN would therefore silently exclude them.

### A6. Q3 — ranking within a city

| City | Subscribers with RANK() = 1 | Subscribers with ROW_NUMBER() = 1 |
|---|---|---|
| Bengaluru | 10 | 1 |
| Chennai | 10 | 1 |
| Delhi | 5 | 1 |
| Hyderabad | 5 | 1 |
| Kolkata | 2 | 1 |
| Mumbai | 6 | 1 |
| Pune | 4 | 1 |

Kolkata, first four rows:

| subscriber_id | total | RANK | DENSE_RANK | ROW_NUMBER |
|---|---|---|---|---|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" use `ROW_NUMBER()` (with a tie-breaker), because it returns exactly one row per city; `RANK()` and `DENSE_RANK()` return every tied subscriber (for example 10 for Bengaluru), so the list would be longer than one per city.

### A7. Q4 — running total for TP00010

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

5 rows; the running total ends at **2,490**.

## Part B

### B1. Framing the problem

| Question | Answer |
|---|---|
| Decision the prediction drives | Whether to make a retention offer to a subscriber before April 2026 |
| Who acts and what they do differently | The retention desk calls or offers a deal to flagged subscribers instead of treating everyone the same |
| Exact target column | `churned` (1 = cancelled in April 2026) |
| Target type | Category (binary classification) |
| Cost of a wrong prediction | Missed churner: INR 1,200 (lost revenue). Needless offer to a subscriber who would have stayed: INR 300 |

Class balance: **514 of 2,400 churned (21.42%)**. The costs are assumptions given in the brief, not measured values.

### B2. Modelling table, split and leakage

**Features.** Three recharge features are computed from the clean recharges as of 2026-03-31 by `features.py` (shared with `copilot.py`): `n_success_6m`, `n_failed_6m` (0 for subscribers with no recharge rows) and `recency_days` (missing for **76** subscribers with no successful recharge).

| Group | Features |
|---|---|
| 12 numeric | tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days |
| 4 categorical | city, plan_id, payment_mode, auto_renew |

**Split** (`train_test_split`: 20% test with `stratify=y`, `random_state=42`; then 25% of the rest as validation, stratified, `random_state=42`):

| Set | Rows | Churners | Purpose |
|---|---|---|---|
| Train | 1,440 | 308 | Fit the preprocessing, the models and the grid searches |
| Validation | 480 | 103 | Compare models and choose each alert threshold |
| Test | 480 | 103 | Final, one-time estimate of real-world performance; used only after the model and threshold are fixed |

**Leakage.** From the data dictionary's "Known when" column, `closure_request_logged` (recorded while the subscriber is leaving, in the label window) and `next_cycle_recharge_inr` (known only after the next cycle, blank if the subscriber left) would not exist at prediction time, so they are excluded from every model. Experiment: `RandomForestClassifier(n_estimators=100, random_state=42)`, validation set, `closure_request_logged` treated as categorical, `next_cycle_recharge_inr` as numeric with blanks left to the pipeline's median imputer.

| Features | Accuracy | Churn-class F1 |
|---|---|---|
| With the two leaky columns | 0.983 | 0.961 |
| Without them (real features) | 0.823 | 0.514 |

The 0.961 F1 comes from columns that are effectively the answer: a logged closure request or a blank next-cycle amount exists essentially only for subscribers who are leaving. Such a model would look near-perfect in the notebook and be useless in production, because those values do not yet exist for the subscribers we want to warn.

### B3. Preprocessing without leakage

One `ColumnTransformer`: numeric columns get `SimpleImputer(strategy="median")` then `StandardScaler`; categorical columns get `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`. It is fitted on the training rows only, and every model is a `Pipeline` that contains it.

| Item | Value |
|---|---|
| Output columns | 31 |
| Median age learned by the imputer | 38.0 |
| Scaler mean of `tenure_months` (training rows) | 22.65 |
| Full-data mean of `tenure_months` (all 2,400 rows) | 22.46 |
| Missing values left after the transform (train / validation / test) | 0 / 0 / 0 |

The two means differ because the scaler learned its mean from the 1,440 training rows only, which is the point: statistics come from training data, not from the whole dataset.

### B4. Baseline, simple models and overfitting (validation set)

| Model | Accuracy | Precision | Recall | Churn F1 | Train accuracy |
|---|---|---|---|---|---|
| Majority class (always "stays") | 0.785 | 0.000 | 0.000 | 0.000 | – |
| LogisticRegression(max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | – |
| DecisionTreeClassifier(random_state=42), unrestricted | – | – | – | 0.459 | 1.000 |
| RandomForestClassifier(n_estimators=100, random_state=42) | – | – | – | 0.514 | 1.000 |

Decision-tree `max_depth` sweep:

| max_depth | Train accuracy | Validation churn F1 |
|---|---|---|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | **0.545** |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Validation F1 peaks at depth 6 and then falls while training accuracy keeps rising, so the widening gap shows the tree is memorising training rows rather than learning patterns that carry over. A greedy tree always takes the split that best fits the rows it currently sees, so with enough depth it keeps carving leaves around individual noisy subscribers until training accuracy reaches 1.000.

### B5. Tuning with cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `GridSearchCV(scoring="f1")`, training rows only.

| Model | Grid | Combinations | Model fits | Best parameters | Mean CV F1 | Std |
|---|---|---|---|---|---|---|
| Logistic regression | C in {0.01, 0.1, 1, 10, 100} | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | n_estimators {50, 100, 150} x max_depth {3, 4, 5, 6, 8} x max_features {3, 4, 5} | 45 | 225 | max_depth 8, max_features 5, n_estimators 100 | 0.439 | 0.061 |

Logistic-regression mean CV F1 by C: 0.01 → 0.415, 0.1 → 0.500, 1 → 0.503, 10 → 0.505, 100 → 0.507. Logistic regression is the more consistent across folds (std 0.035 versus 0.061), which matters because a model whose score swings from fold to fold is less predictable on next month's subscribers.

### B6. Alert threshold chosen by cost, then one test evaluation

Cost of a threshold = 1,200 x missed churners + 300 x needless offers, computed on the **validation** set for thresholds 0.10 to 0.90 in steps of 0.05.

| Threshold | Logistic regression (INR) | Random forest (INR) |
|---|---|---|
| 0.10 | 65,400 | 76,800 |
| 0.15 | 61,200 | 63,600 |
| 0.20 | **56,400** | 55,800 |
| 0.25 | 60,600 | 54,300 |
| 0.30 | 61,500 | **53,100** |
| 0.35 | 62,400 | 58,800 |
| 0.40 | 63,900 | 58,200 |
| 0.45 | 66,600 | 66,000 |
| 0.50 | 72,300 | 75,600 |
| 0.55 | 75,300 | 89,700 |
| 0.60 | 79,500 | 100,500 |
| 0.65 | 80,400 | 107,100 |
| 0.70 | 85,800 | 109,200 |
| 0.75 | 88,500 | 118,800 |
| 0.80 | 91,800 | 122,400 |
| 0.85 | 98,400 | 122,400 |
| 0.90 | 109,200 | 123,600 |

Chosen thresholds (cheapest on validation): logistic regression **0.20** (INR 56,400); random forest **0.30** (INR 53,100). The curves are fairly flat near their minimum, so the exact threshold is not precise.

Test set, used once after both thresholds were fixed. Reference policies: no action = INR 123,600; offer everybody = INR 113,100.

| Model | TN | FP | FN | TP | Precision | Recall | F1 | Cost (INR) |
|---|---|---|---|---|---|---|---|---|
| Random forest @ 0.30 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 |
| Logistic regression @ 0.20 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 |
| No action | | | | | | | | 123,600 |
| Offer everybody | | | | | | | | 113,100 |

**Model selection (made on validation cost, not on the test result).** The random forest is selected: its cheapest validation cost (INR 53,100 at threshold 0.30) beats the logistic regression's (INR 56,400 at 0.20). The forest also makes fewer needless offers (67 versus 102 false positives on test), which matters when each offer has a real cost. The logistic regression is easier to explain to the retention desk because every coefficient has a direction, and it happens to be slightly cheaper on the test set (INR 51,000 versus 54,900); that small gap is a reminder that the two models are close. I keep the pre-declared rule of choosing by validation cost, accepting a less transparent model and offering the importance and coefficient views in B7 to compensate.

**Bars for the selected model on the test set**

| Bar | Requirement | Result | Passes |
|---|---|---|---|
| Cost | at most 60% of no-action cost = INR 74,160 | INR 54,900 (44.4% of no-action) | Yes |
| Recall | at least 0.55 | 0.718 | Yes |
| F1 | at least 0.50 | 0.607 | Yes |

### B7. Explain, persist and score

**Top five random-forest features** (`feature_importances_`, names from `get_feature_names_out()`):

| Feature | Importance | Business reading |
|---|---|---|
| `num__support_calls_90d` | 0.196 | Repeated calls to support are the strongest sign of an unhappy subscriber |
| `num__recency_days` | 0.091 | A long gap since the last successful recharge signals disengagement |
| `num__tenure_months` | 0.082 | Newer subscribers are less settled |
| `num__n_success_6m` | 0.079 | Fewer successful recharges means a shakier payment relationship |
| `num__hd_hours_per_week` | 0.067 | Viewing intensity separates engaged from casual subscribers |

**Logistic-regression coefficients** (standardised numeric features, tuned model):

| Feature | Coefficient | Sign | Business reading |
|---|---|---|---|
| `num__support_calls_90d` | +1.075 | positive | More support calls, higher churn risk |
| `num__tenure_months` | −0.511 | negative | Longer-standing subscribers are less likely to leave |
| `num__n_failed_6m` | +0.211 | positive | Failed recharges raise churn risk |
| `num__recency_days` | +0.273 | positive | Longer since the last successful recharge, higher risk |
| `cat__auto_renew_Yes` | −1.324 | negative | Auto-renew is strongly protective |
| `cat__auto_renew_No` | +0.289 | positive | Without auto-renew, risk rises |

**Persistence.** The selected pipeline is saved with `joblib.dump` to `outputs/churn_model.joblib`; reloading it with `joblib.load` reproduces the original test predictions and probabilities exactly (check printed `True`). `outputs/test_scores.csv` has **480** rows with columns `subscriber_id, churn_probability, churned`.

### B8. Leakage safeguards and order of use

No imputer, scaler, encoder or threshold search saw test rows. Order in which the sets were used:

1. **Train (1,440 rows):** fit the preprocessing, the models and both grid searches (cross-validation inside the training rows).
2. **Validation (480 rows):** compare models and choose each model's threshold by cost.
3. **Test (480 rows):** scored once, after the model and threshold were fixed.

## Part C

### C1. K-means (tenure_months, hours_watched_per_week, monthly_recharge_inr; standardised; all 2,400 subscribers)

`KMeans(n_clusters=K, n_init=10, random_state=42)` for K = 2 to 8.

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

**Elbow and choice.** Inertia falls steeply from K=2 to K=4 and then more slowly (1781.1 at K=5, 1502.5 at K=6), with no sharp elbow. Silhouette is almost flat for K=3, 4 and 5 (0.346, 0.340, 0.343). **K = 4 is chosen** because the elbow starts to flatten around it and it gives four distinct segments that the business can act on (a premium group, an at-risk newcomer group and two mainstream groups), whereas K=3 gives fewer, broader groups.

K=8 always has lower inertia than K=2 because every extra centroid can only shrink the within-cluster distances, so inertia falls as K grows by construction. K=2 has the best silhouette here because the data splits into two broad blobs, and silhouette penalises finer groups that overlap. Neither fact alone picks K: inertia always favours more clusters and silhouette favours the coarse split, so the elbow and interpretability decide.

### C2. Segment profiles (K = 4)

The churn label is used only to describe the segments, never to build them. Cluster numbers are only labels and carry no order.

| Segment id | Name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|---|
| 3 | **At-Risk** (highest churn) | 784 | 6.32 | 14.85 | 513.51 | 0.33 | Onboarding call, auto-renew set-up, early retention offer |
| 2 | **Premium** (highest recharge) | 480 | 34.20 | 33.64 | 942.32 | 0.11 | Protect with loyalty perks and priority support |
| 1 | Engaged Family | 543 | 34.16 | 22.24 | 559.73 | 0.13 | Cross-sell HD and add-on packs |
| 0 | Budget Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 0.22 | Low-cost plan nudges; watch for price-driven exits |

`outputs/segments.csv` has all 2,400 subscribers with `subscriber_id, segment_id, segment_name`.

**Assigning a new subscriber by hand** (tenure 4 months, 15 hours per week, monthly recharge INR 520). Scaled with the fitted scaler: (−1.206, −0.323, −0.143). Euclidean distance to each centroid:

| Segment | Distance |
|---|---|
| 0 Budget Light Viewers | 1.708 |
| 1 Engaged Family | 2.094 |
| 2 Premium | 3.117 |
| 3 At-Risk | **0.153** |

The nearest centroid is the At-Risk segment (segment 3), and `kmeans.predict` also returns segment 3, so the hand computation agrees.

### C3. Collinearity

Correlation matrix:

| | hours_watched_per_week | hd_hours_per_week | sports_hours_per_week | channels_watched |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with absolute correlation above 0.9: hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927, HD–channels 0.921 (sports–channels 0.891 is below the line).

### C4. Spend model with Ridge and Lasso

Subscribers with `churned = 0`; target `next_cycle_recharge_inr`; seven features (monthly_recharge_inr, tenure_months, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d); `train_test_split(test_size=0.2, random_state=42)` gives **1,508 train / 378 test** rows. Each model is `StandardScaler` then the estimator; Ridge and Lasso alpha chosen by `GridSearchCV(cv=5, scoring="r2")` over {0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}.

| Model | Best alpha | CV R² | Test R² | MAE | RMSE |
|---|---|---|---|---|---|
| LinearRegression | none | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

**Lasso zeros.** Coefficients that are exactly zero: `tenure_months`, `hours_watched_per_week`, `channels_watched`. The L1 penalty charges for every non-zero coefficient, so when several features carry almost the same information (the viewing features are correlated above 0.9) Lasso keeps one or two representatives and zeroes the redundant ones, at almost no cost in accuracy (test R² is unchanged at 0.9930).

**Stability experiment.** Five random 80% subsamples of the training rows (`X_train.sample(frac=0.8, random_state=k)`, k = 0 to 4); standardised coefficient of `hours_watched_per_week`:

| Model | Coefficients across the 5 fits | Std, ddof=0 (np.std) | Std, ddof=1 |
|---|---|---|---|
| StandardScaler + LinearRegression | −5.73, −1.71, −4.84, −7.74, −4.73 | **1.945** | 2.175 |
| StandardScaler + Ridge(alpha=30) | 13.26, 15.55, 13.58, 13.02, 13.79 | **0.896** | 1.001 |

The Ridge figure is clearly smaller. With correlated features, individual coefficients are unstable and swing from sample to sample, so a single coefficient should not be read as the effect of one feature; the predictions stay stable, but the attribution to individual correlated features does not.

### C5. Revenue at risk

For the 480 test subscribers, the best Ridge pipeline predicts next-cycle recharge for every test subscriber (including those who left) and `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`. The top 15 are written to `outputs/retention_priority.csv`.

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---|---|---|---|---|
| TP00798 | 0.82 | 973.55 | 796.00 | Premium | 1 |
| TP02346 | 0.73 | 1012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.58 | 1194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.53 | 1298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.70 | 908.66 | 640.20 | At-Risk | 1 |
| TP00453 | 0.58 | 1037.07 | 597.15 | At-Risk | 1 |
| TP00061 | 0.69 | 866.39 | 596.67 | At-Risk | 1 |
| TP01620 | 0.65 | 893.39 | 583.63 | At-Risk | 1 |
| TP00188 | 0.66 | 784.09 | 515.33 | Engaged Family | 1 |
| TP02317 | 0.44 | 1116.04 | 494.27 | Premium | 1 |
| TP01548 | 0.37 | 1320.75 | 483.71 | Premium | 0 |
| TP01015 | 0.40 | 1195.13 | 480.60 | Premium | 0 |
| TP00834 | 0.65 | 726.82 | 473.37 | At-Risk | 1 |
| TP00447 | 0.44 | 1059.25 | 469.76 | At-Risk | 0 |
| TP02113 | 0.75 | 621.59 | 463.35 | Engaged Family | 1 |

Sum of the top-15 revenue at risk: **INR 8,716.53**. Subscribers among them who actually churned: **12 of 15** (the base rate is about 21%).

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### D1. Reliable client for the chat API (`llm_client.py`)

`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer …` and `Content-Type` headers and the payload (model `openai/gpt-4o-mini`, messages, temperature, max_tokens), calls `mock_llm.post(mock_llm.URL, headers=…, json=…)` by default and returns the text only on status 200. It retries on 429 only, at most 3 retries, waiting `BASE_DELAY x 2**n` seconds before retry number n (n = 0, 1, 2; `BASE_DELAY = 0.05`). It raises a clear `LLMError` without retrying for 400, 401 and 404, and prints a note when `finish_reason` is `"length"`. Every function has a docstring.

**Live-mode switch.** Setting the environment variable `LLM_MODE=live` makes the same function use `requests.post` against the real endpoint (`LLM_URL`, default the OpenRouter URL), with the key read from the environment variable `LLM_API_KEY` (optional model name from `LLM_MODEL`). The key is never in the code; if you use one, keep it in a `.env` file, which is listed in `.gitignore`. No live call is made by any script in this repository.

**Demonstrations** (`mock_llm.reset()` before each):

| Demo | Result |
|---|---|
| (a) request with no Authorization header | 401 |
| (a) request to a wrong URL | 404 |
| (a) extra: empty `messages` list | 400 |
| (b) `max_tokens=3` | reply `'I am'`, `finish_reason` = `length` |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) earlier turn "My name is Asha." plus an assistant reply, then "What is my name?" | "Your name is Asha." |
| (d) 30 simple calls after a reset | 3 rate-limited responses recovered; 33 calls to `post` in total |

The model has no memory: history must be sent in every request.

### D2. Prompt design and few-shot classification (`part_d_classify.py`)

The chain is `ChatPromptTemplate.from_messages(...) | llm_step | StrOutputParser()`, where `llm_step` converts the prompt value with `.to_messages()` (using each message's `.type`), calls `call_llm` and returns the text. It was run on the 146 readable tickets (the four `...` tickets dropped), with `mock_llm.reset()` before each run.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---|---|---|---|
| Weak: `TICKET CLASSIFIER. Classify the ticket.` | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot: marker, role, task, the four allowed labels, "respond with only the label", no new labels | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot: strong prompt plus the 13 examples from `few_shot_examples.csv` in the `Ticket:` / `Label:` format | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt returns a sentence ("This looks like a cancellation ticket because the customer mentions cancel."), never a bare label. `outputs/ticket_classification.csv` has `ticket_id, true_category, zero_shot, few_shot`.

**The four tickets few-shot still gets wrong:**

| Ticket | True | Predicted | Text |
|---|---|---|---|
| T0041 | plan_change | billing | Subscriber ID TP01253. My last recharge went through fine, now I want to move to the Premium plan. |
| T0094 | cancellation | signal | I want to cancel my subscription because the picture keeps freezing. |
| T0110 | signal | cancellation | Subscriber ID TP00447. I do not want to cancel, but there is no signal since last night. |
| T0136 | signal | cancellation | Subscriber ID TP02248. I do not want to cancel, but there is no signal since last night. Please help. |

What they share: each mentions **two intents**, a real one plus a second topic in passing, and the classifier picks the wrong one. Fix: instruct the model to classify by the customer's main request (what they want done), and add few-shot examples of mixed tickets, including negations such as "I do not want to cancel". Chain-of-thought prompting is worth its extra token cost when a task needs several reasoning steps, such as arithmetic or combining several policy rules. It is not needed here because the task is a single choice among four labels, and the remaining errors come from ambiguous tickets rather than from a missing reasoning step.

### D3. Validated structured extraction (`part_d_extract.py`)

`TicketRecord` (Pydantic): `subscriber_id` (optional string), `category` (Literal of billing, signal, plan_change, cancellation, other), `urgency` (integer, `Field(ge=1, le=5)`), `wants_refund` (boolean).

| Hand-made input | Result |
|---|---|
| `urgency="3"` | converted to the integer `3` |
| `urgency=9` | `ValidationError`: field `urgency`, error type `less_than_equal` |
| `category="refund"` | `ValidationError`: field `category`, error type `literal_error` |

**Chain.** `prompt | llm_step | PydanticOutputParser(pydantic_object=TicketRecord)`. The system message starts with `TICKET EXTRACTOR` and embeds `parser.get_format_instructions()` via the prompt's `partial` method; the human message is exactly the ticket text. All 150 tickets are processed in file order after `mock_llm.reset()`.

**Retry rule.** When parsing fails, up to 2 retries: the model's bad reply is appended as an assistant message, followed by a user message starting `VALIDATION ERROR:` plus the error text. A ticket that still fails is recorded as `manual_review` and the run continues, so it never crashes. `outputs/ticket_extractions.jsonl` has one line per ticket: `ticket_id`, `status`, `attempts`, `record`.

| Outcome (150 tickets) | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry (2 attempts) | 28 |
| `manual_review` (3 attempts each) | 4 |

| First-attempt failure kind | Count |
|---|---|
| Not valid JSON: chatty prose around the JSON | 12 |
| Not valid JSON: unreadable ticket (`...`) | 4 |
| Valid JSON, urgency out of range (7) | 6 |
| Valid JSON, category outside the list | 10 |
| **Total first-attempt failures** | **32** |

Rate-limited responses recovered: **23**. Among the 146 valid records, **31** have `wants_refund` true and **75** have a null `subscriber_id`.

**In production**, `manual_review` tickets (here the four unreadable `...` tickets) would go to a human queue with the original text and failure reason attached, never be auto-actioned, and their rate would be monitored (a spike would mean the model or the input has changed).

### D4. Retrieval-augmented policy assistant (`rag.py`, `part_d_rag.py`)

**Chunking.** `chunk_text(text, size=400, overlap=60)`: chunks start every `size − overlap` characters and a start is used only while `start + overlap < len(text)`. Result: **13** chunks.

| Policy file | Chunks |
|---|---|
| cancellation_policy.txt | 2 |
| plan_change_policy.txt | 3 |
| recharge_and_refund_policy.txt | 3 |
| retention_offers_policy.txt | 3 |
| technical_support_policy.txt | 2 |

**Store.** In-memory `chromadb.Client()`; collection with cosine distance (`hnsw:space = cosine`), similarity reported as 1 − distance; embedding function `SentenceTransformerEmbeddingFunction("all-MiniLM-L6-v2")`; unique chunk ids and metadata `{source, chunk}`; 13 chunks stored. `retrieve(query, k=3)` returns source, similarity and text.

**Retrieval evaluation (16 questions of `policy_eval.csv`)**

| Metric | Result |
|---|---|
| Answerable (12): correct file in top 3 | 12 / 12 |
| Answerable (12): top-1 file correct | 12 / 12 |
| Answerable top-1 similarity range | 0.334 to 0.637 (mean 0.514) |
| Unanswerable (4) top-1 similarities | 0.069, −0.047, 0.295, 0.304 |
| Keyword baseline top-1 correct | 9 / 12 |

Meaning-based search beats keyword matching because the questions are paraphrases of the policy sentences ("top-up money was deducted" versus "amount is debited", "cheaper pack" versus "downgrade"), which share few words but are close in embedding space. The unanswerable question closest to being mistaken for an answerable one is "Is international roaming available on the mobile app?" (0.304, versus 0.295 for the student-discount question): it shares everyday service wording with the plan-change policy even though no policy mentions roaming.

**Calibration and grounding.** Rejection threshold = midpoint of the lowest answerable top-1 similarity (0.334) and the highest unanswerable one (0.304) = **0.319**. The margin is thin: the window between the two ranges is only **0.030** wide, so a different embedding build could flip a borderline question (the weakest answerable one is "My picture keeps breaking up and freezing…" at 0.334); on this build nothing flipped. `answer(question)` returns exactly `I don't have enough information to answer that.` without calling the model when the best similarity is below the threshold; otherwise it sends a system message starting `POLICY ASSISTANT` (answer using only the context, say so if it does not have enough information) and a user message of the form `CONTEXT:` + three chunks each preceded by `[file name]` + `QUESTION:` + the question, and returns the answer and sources. Fragments from chunk boundaries may contain stray line breaks, so the expected fact was checked after normalising whitespace and case. Results are in `outputs/rag_eval.csv` (`question, expected_file, top1_source, top1_similarity, hit_at_3, grounded_answer, ungrounded_answer`).

| Check | Result |
|---|---|
| Grounded answers containing the expected fact (12 answerable) | 12 / 12 |
| Unanswerable questions that get the fallback sentence | 4 / 4 |
| Ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) | 1 distinct answer for all 16 questions: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." |

**Chunk size matters** (12 answerable questions):

| Setting | Chunks | Expected fact in top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| size 400, overlap 60 | 13 | 12 / 12 | 12 / 12 |
| size 200, overlap 30 | 25 | 11 / 12 | 8 / 12 |

Smaller chunks cut sentences, and the numbers inside them, across chunk boundaries, so the sentence holding the fact is split and neither half contains it whole. They also carry less surrounding context, so the model is handed fragments instead of complete policy sentences.

### D5. The Retention Copilot (`copilot.py`)

`build_brief(subscriber_id)`, run for the 15 subscribers of `outputs/retention_priority.csv`:

1. Read `tenure_months` and the number of failed recharges from `data/tataplay.db` with SQL, and build the full feature row with `features.build_features` (the same function Part B uses; `n_success_6m`, `n_failed_6m`, `recency_days` computed from recharges as of 2026-03-31; SQLite `None` converted to NaN before scoring).
2. Take `churn_probability` from the priority file and re-score the subscriber with `outputs/churn_model.joblib`; assert the two agree to 4 decimals (largest absolute difference in the run: 0.0). Set `risk_band`: High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low.
3. Read the segment name from `outputs/segments.csv`.
4. Retrieve the top 3 policy chunks with the query "retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges".
5. Call the model with a `RETENTION BRIEF` system message (one JSON object only, use only the policy context) and a user message `FACTS:` (subscriber_id, risk_band, tenure_months, failed_recharges_6m as integers, segment), a blank line, then `POLICY CONTEXT:` with the three `[file name]`-labelled chunks.
6. Validate the reply with the Pydantic `RetentionBrief` model (`subscriber_id`, `risk_band` Literal High/Medium/Low, `recommended_action`, `policy_source`) using the parse-and-retry approach of D3, plus consistency checks: the returned `subscriber_id` and `risk_band` equal those sent, and `policy_source` is a real policy file.

Output: `outputs/retention_briefs.jsonl` (facts plus the validated brief per subscriber).

| subscriber_id | churn_probability | risk_band | tenure_months | failed_recharges_6m | segment | recommended action | attempts |
|---|---|---|---|---|---|---|---|
| TP00798 | 0.818 | High | 13 | 3 | Premium | Auto-renew setup call and 7 day grace extension | 1 |
| TP02346 | 0.727 | High | 52 | 4 | Premium | Auto-renew setup call and 7 day grace extension | 1 |
| TP02228 | 0.583 | High | 22 | 1 | Premium | Loyalty discount of 15 percent | 1 |
| TP00923 | 0.532 | High | 46 | 1 | Premium | Loyalty discount of 15 percent | 1 |
| TP00986 | 0.705 | High | 0 | 0 | At-Risk | Free add-on pack for 2 months | 1 |
| TP00453 | 0.576 | High | 6 | 1 | At-Risk | Free add-on pack for 2 months | 1 |
| TP00061 | 0.689 | High | 0 | 0 | At-Risk | Free add-on pack for 2 months | 1 |
| TP01620 | 0.653 | High | 5 | 1 | At-Risk | Free add-on pack for 2 months | 1 |
| TP00188 | 0.657 | High | 38 | 3 | Engaged Family | Auto-renew setup call and 7 day grace extension | 1 |
| TP02317 | 0.443 | High | 34 | 2 | Premium | Loyalty discount of 15 percent | 1 |
| TP01548 | 0.366 | Medium | 34 | 2 | Premium | No retention offer applies | 1 |
| TP01015 | 0.402 | High | 16 | 2 | Premium | Loyalty discount of 15 percent | 1 |
| TP00834 | 0.651 | High | 10 | 2 | At-Risk | Free add-on pack for 2 months | 1 |
| TP00447 | 0.443 | High | 1 | 0 | At-Risk | Free add-on pack for 2 months | 1 |
| TP02113 | 0.745 | High | 50 | 3 | Engaged Family | Auto-renew setup call and 7 day grace extension | 1 |

**Results.** Valid briefs: **15 / 15** (no retries used; 1 rate-limited response recovered); rule followed: 15 / 15; `policy_source` = `retention_offers_policy.txt` for all 15.

| Risk band | Count |
|---|---|
| High | 14 |
| Medium | 1 |
| Low | 0 |

| Recommended action | Count |
|---|---|
| Offer a free add-on pack for 2 months | 6 |
| Offer an auto-renew setup call and a 7 day grace extension | 4 |
| Offer a loyalty discount of 15 percent on the next three recharges | 4 |
| No retention offer applies; keep monitoring the account | 1 |

**Rule verified from the policy text**

| Condition | Offer | Subscribers in this run |
|---|---|---|
| High and 3 or more failed recharges | Auto-renew setup call and 7 day grace extension | TP00798, TP02346, TP00188, TP02113 |
| High, tenure 12 months or more (fewer than 3 failed) | Loyalty discount of 15 percent on the next three recharges | TP02228, TP00923, TP02317, TP01015 |
| High, tenure below 12 months (fewer than 3 failed) | Free add-on pack for 2 months | TP00986, TP00453, TP00061, TP01620, TP00834, TP00447 |
| Medium or Low | No retention offer | TP01548 |

**TP01015 sits right at the 0.40 cut-off** (probability 0.402), so on another library build it could fall to Medium; the band counts and the loyalty-discount count would then shift with it. What matters is that these counts agree with this repository's own probabilities and the rule.

## Limitations and Next Steps

1. **Synthetic data and a single time window.** All results come from one generator and one observation window (October 2025 to March 2026), with churn measured in one month (April 2026). Real behaviour drifts, so the models need evaluation across several months before any real use.
2. **Random, not time-based, split.** Train, validation and test rows are split at random from the same window, so the test score does not show how the model holds up on a later month. A time-based split would be a harder, more realistic test.
3. **Deterministic mock instead of a real model.** The classifier, extraction, retrieval-answer and brief results depend on the mock's keyword and paraphrase rules, including its scripted failures. A real model would behave differently and needs its own evaluation through the `LLM_MODE=live` switch.
4. **The priority list is built from test-set subscribers.** Their outcomes are already known, so the list illustrates the method and is not a forward-looking evaluation.
5. **Ridge spend model trained on rows that include some Part B test subscribers.** The spend model uses its own 80/20 split of non-churners, so some of its training rows are Part B test subscribers; revenue-at-risk figures may therefore be mildly optimistic.
6. **Thin retrieval-threshold margin.** The gap between the lowest answerable (0.334) and highest unanswerable (0.304) similarity is only 0.030, so the 0.319 rejection threshold could flip a question on a different embedding build. A larger labelled question set or a reranker would give a safer margin.
7. **Assumed costs and a flat cost curve.** The INR 1,200 and INR 300 costs are assumptions from the brief, and the validation cost curves are fairly flat near their minimum, so the chosen thresholds are not precise. The two tuned models also end up close on the test set (INR 54,900 versus 51,000), and the model choice rests on validation evidence.
8. **Offer rule not tested.** The brief's offer rule follows the written policy, but nothing here measures whether the offers actually reduce churn. A next step is an A/B test of offered versus not-offered High-risk subscribers.
