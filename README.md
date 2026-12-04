# Analyzing and Predicting Service Request Closure Times — NYC 311 (2025)

Predict **how long a NYC 311 service request will take to close** using only what is known when the
request is created (who handles it, what the complaint is, where and when it was filed).
The project follows a full data-science workflow: data understanding → cleaning → EDA →
feature engineering → baseline → Ridge regression → LightGBM → neural network → comparison,
error analysis and a prediction script.

**Data:** all 3,655,042 NYC 311 requests created in 2025 (`nyc311_2025_trimmed.csv`, 18 columns).
After cleaning, **3,510,953 closed requests** are used.

### Models

| Model | Role in the project |
|---|---|
| **Descriptor lookup** (baseline) | average closure time of the request's complaint type + descriptor; the bar every model must beat |
| **Ridge Regression** | the linear model; stable on the many redundant one-hot columns |
| **LightGBM** | gradient-boosted trees; learns interactions and handles high-cardinality categories natively. Also the model behind `predict.py` |
| **Neural Network** (PyTorch MLP with embeddings) | learns a vector per category and non-linear interactions |

### Headline results (test set = Nov–Dec 2025, never used for training or tuning)

| Model | R² (log) | RMSE (log) | Median error | Within 2× |
|---|---:|---:|---:|---:|
| Descriptor lookup (baseline) | 0.782 | 1.007 | 5.95 h | 58.7% |
| Ridge Regression | 0.784 | 1.002 | 5.61 h | 58.8% |
| LightGBM | 0.785 | 1.000 | 6.42 h | 61.4% |
| **Neural Network (MLP + embeddings)** — best single model | **0.792** | **0.984** | 5.71 h | 61.2% |
| **LightGBM refit on Jan–Oct** — best overall | **0.809** | **0.943** | **5.46 h** | **64.1%** |

Main takeaways:
1. **What the request is matters far more than anything else.** Complaint type and descriptor alone
   explain ~78% of the variance in (log) closure time; a lookup table already reaches R² 0.78.
2. **Complex models help, but only by a little.** The neural network and LightGBM add
   ~1 point of R² and ~3 points of "within 2×" over the lookup table.
3. **Recent data matters more than model choice.** Retraining the same LightGBM model on data up to
   October (instead of August) lifted test R² from 0.785 to **0.809**, a bigger gain than any change
   of algorithm. Closure behaviour shifts during the year (winter heating season).

---

## Table of contents
1. [Repository structure](#1-repository-structure)
2. [How to run](#2-how-to-run)
   * [Predict closure time for your own requests](#predict-closure-time-for-your-own-requests)
3. [Problem definition](#3-problem-definition)
4. [Step 0 – Column selection (44 → 18 columns)](#4-step-0--column-selection-44--18-columns)
5. [Step 1 – Data understanding & cleaning](#5-step-1--data-understanding--cleaning-notebook-01)
6. [Step 2 – Exploratory data analysis](#6-step-2--exploratory-data-analysis-notebook-02)
7. [Step 3 – Feature engineering & time-based split](#7-step-3--feature-engineering--time-based-split-notebook-03)
8. [Step 4 – Baseline & Ridge regression](#8-step-4--baseline--ridge-regression-notebook-04)
9. [Step 5 – LightGBM](#9-step-5--lightgbm-notebook-05)
10. [Step 6 – Neural network](#10-step-6--neural-network-notebook-06)
11. [Step 7 – Model comparison & error analysis](#11-step-7--model-comparison--error-analysis-notebook-07)
12. [Discussion](#12-discussion)
13. [Limitations & future work](#13-limitations--future-work)
14. [Metric glossary](#14-metric-glossary)
15. [Data science concepts used in this project](#15-data-science-concepts-used-in-this-project)

Likely audience questions with answers: [`questions.txt`](questions.txt).

---

## 1. Repository structure

```
Intro to Data Science/
├── data/
│   └── nyc311_2025_trimmed.csv        <- input data (outside the repo, 758 MB)
└── nyc311-closure-time/               <- this repo
    ├── README.md                      <- you are here
    ├── PROJECT_NOTES.md               <- short status / layout notes
    ├── requirements.txt
    ├── notebooks/
    │   ├── 01_data_understanding_and_cleaning.ipynb
    │   ├── 02_exploratory_data_analysis.ipynb
    │   ├── 03_feature_engineering_and_split.ipynb
    │   ├── 04_baseline_and_ridge_regression.ipynb
    │   ├── 05_lightgbm.ipynb
    │   ├── 06_neural_network.ipynb
    │   ├── 07_model_comparison.ipynb
    │   └── 08_final_model_and_prediction.ipynb   <- saves the final model used by predict.py
    ├── predict.py                     <- predict closure time for new requests (CSV or command line)
    ├── tests/test_predict.py          <- tests for the predictor
    ├── examples/                      <- sample input CSVs for predict.py
    ├── src/utils.py                   <- paths, metrics, plotting style, result saving
    ├── src/predictor.py               <- raw request -> features -> prediction
    ├── scripts/run_all.sh             <- runs all notebooks in order
    ├── data/processed/                <- generated: clean.parquet, train/val/test.parquet, feature_spec.json
    ├── models/final/                  <- final LightGBM models + feature artifacts (included)
    ├── models/                        <- other generated models (not included)
    └── reports/
        ├── figures/                   <- all charts used below
        └── results/                   <- one JSON of metrics per model + comparison CSVs
```

Each notebook reads the previous notebook's output, so they must run **in order** the first time.
All notebooks are committed **with their outputs**, so you can read the results without re-running.

## 2. How to run

```bash
cd "Intro to Data Science/nyc311-closure-time"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_all.sh          # or open the notebooks in Jupyter and run 01 → 07
```

* The notebooks expect the data at `../data/nyc311_2025_trimmed.csv` (path set in `src/utils.py`).
* Runtime on a 2-core CPU with 8 GB RAM: about **20 minutes** in total (the neural network takes
  ~8 min and the tree models ~7 min). A machine with more cores is faster; the neural network
  uses Apple-Silicon `mps` or CUDA automatically if available.
* Notebook 01 loads the full CSV into memory; 8 GB RAM is enough.

### Predict closure time for your own requests

The final model is already saved in `models/final/`, so you can predict **without re-running the
notebooks** (only `pip install -r requirements.txt` is needed).

```bash
# 1. a CSV of requests (same column names as nyc311_2025_trimmed.csv; missing columns/values are OK)
python predict.py examples/sample_requests.csv

# 2. real Nov–Dec 2025 requests with their actual closure time -> compares prediction vs truth
python predict.py examples/test_requests_with_actual.csv

# 3. a single request typed on the command line
python predict.py --created "2025-12-02 08:30:15" --agency HPD --complaint-type "HEAT/HOT WATER" \
                  --descriptor "ENTIRE BUILDING" --borough BRONX --zip 10468

# list the values the model knows for a column (to check spelling)
python predict.py --list complaint_type

# run the tests
python tests/test_predict.py        # or: pytest tests/
```

Example output:

```
       created_date agency complaint_type      descriptor borough predicted          likely_range
2025-12-02 08:30:15    HPD HEAT/HOT WATER ENTIRE BUILDING   BRONX  2.0 days 12.5 hours – 3.6 days
```

* **predicted**: the model's median estimate of closure time.
* **likely_range**: 10th–90th percentile from two extra quantile models. On Nov–Dec 2025 it contains
  the real closure time for 71% of requests (target 80%; winter is more variable than the training
  months).
* Predictions for a CSV are saved next to it as `<name>_predictions.csv`, with `predicted_hours`,
  `likely_low_hours` and `likely_high_hours` columns. If the CSV has an `actual_closure_hours`
  column, the script also reports how many predictions were within 2× of the truth.
* **Input columns:** `created_date` (required), `agency`, `complaint_type`, `descriptor`, `descriptor_2`,
  `location_type`, `incident_zip`, `address_type`, `borough`, `community_board`, `council_district`,
  `police_precinct`, `open_data_channel_type`, `latitude`, `longitude`. Values the model has never seen
  are reported and treated as "Other".
* **Which model:** LightGBM trained on Jan–Oct 2025 (the best model in the comparison, test R² 0.809).
  `src/predictor.py` rebuilds the exact notebook-03 features from raw input; notebook 08 checks
  this (0 difference on all 31 features for the Nov–Dec rows) and that the pipeline reproduces the
  0.809 test score. To use all of 2025 for real predictions, set `TRAIN_THROUGH_MONTH = 12` in
  notebook 08 and re-run it.
* The workload features use the real daily request counts for dates in 2025. For later dates they
  fall back to the average of the last 28 days of the data.

## 3. Problem definition

* **Target:** `closure_hours = closed_date − created_date`. Models predict **`log1p(closure_hours)`**
  (reason in Step 1).
* **Type:** supervised **regression**.
* **Rule against leakage:** only information available *at the moment the request is created* may
  be used. Anything recorded during or after closing (resolution text, resolution date, status
  updates) is excluded.
* **Evaluation:** train on Jan–Aug, tune on Sep–Oct, report final scores on Nov–Dec (Step 3).

## 4. Step 0 – Column selection (44 → 18 columns)

The raw NYC Open Data export has 44 columns. 26 were removed before this repo
(`nyc311_2025_trimmed.csv` has the remaining 18):

| Removed | Why |
|---|---|
| `resolution_description`, `resolution_action_updated_date` | **Leakage**: only written when the request is resolved |
| `agency_name`, `park_borough`, `x/y_coordinate_state_plane`, `location`, `city` | **Duplicates** of `agency`, `borough`, latitude/longitude |
| `facility_type`, `due_date`, `taxi_*`, `bridge_highway_*`, `road_ramp`, `vehicle_type`, `park_facility_name` | **95–99.9% empty** (or "Unspecified") |
| `incident_address`, `street_name`, `cross_street_*`, `intersection_street_*`, `landmark`, `bbl` | **Free-text street details** with up to 570k distinct values; location is already covered by ZIP, precinct, board and coordinates |

Kept: `unique_key, created_date, closed_date, status, agency, complaint_type, descriptor,
descriptor_2, location_type, incident_zip, address_type, borough, community_board,
council_district, police_precinct, latitude, longitude, open_data_channel_type`.

## 5. Step 1 – Data understanding & cleaning (notebook 01)

**What was done and why**

| Step | Rows after | Why |
|---|---:|---|
| Load all of 2025 | 3,655,042 | every column read as text first so ZIP codes keep leading zeros |
| Keep `status = Closed` with a `closed_date` | 3,596,538 | open/in-progress requests have no final closure time (**censored**), so they can't be training labels |
| Remove durations ≤ 0 hours (63,347) | | closed before or at the same second as created: data-entry or automatic artifacts |
| Remove durations > 270 days (22,238, 0.6%) | **3,510,953** | the data was downloaded mid-Oct 2026, so a request from 31 Dec 2025 could show at most ~290 days. Capping **every** month at the same 270-day window keeps the target comparable across the year |
| Duplicates on `unique_key` | 0 removed | none found |

Other cleaning: dates parsed; latitude/longitude made numeric; invalid ZIPs set to missing;
missing categoricals → `"Unknown"`, missing `descriptor_2` → `"None"` (it simply means "no extra
detail", mostly for non-housing requests). In total **96.1%** of rows are kept.

**Why a log target?** Closure time is extremely skewed: median **7.1 h**, 75th percentile 67 h,
99th percentile 3,673 h (~5 months). Predicting `log1p(hours)`:
* stops a few months-long cases from dominating squared-error losses,
* turns multiplicative effects ("HPD takes ~60× longer than NYPD") into additive ones,
* matches how errors matter: 2 hours off is big for a noise complaint and irrelevant for a 2-month
  housing case. An RMSE of 1.0 on the log scale means a typical miss of about a factor of e (≈2.7×).

## 6. Step 2 – Exploratory data analysis (notebook 02)

![target](reports/figures/01_target_distribution.png)

The log target is **multi-modal**: a "same-day" peak (hours) and a "weeks" peak. This suggests
different request types follow different processes.

![agency](reports/figures/02_median_by_agency.png)

**Agency** separates requests by orders of magnitude: NYPD (49% of requests) has a median of
**1.3 h**, HPD (22%) **79 h**, DOB **384 h**, TLC **1,407 h**.

![box](reports/figures/03_box_by_agency.png)

Within one agency, closure times still span 2–3 orders of magnitude, so finer features are needed.

![complaint](reports/figures/04_median_by_complaint_type.png)

![time](reports/figures/06_time_patterns.png)

**Time effects:** requests made at night (mostly NYPD noise) close in ~2 h; requests made 9–11 am
have a median of ~25 h because they include more housing and building cases. Weekend requests close
faster. **Months differ a lot**: medians of 13–16 h in Jan–Feb and Dec versus ~4 h in May–Sep,
because heat/hot-water complaints (slow, HPD) are 16–20% of all requests in winter but ~1% in summer.
This seasonal shift turns out to be central to the results (Section 12).

![r2](reports/figures/08_single_column_r2.png)

**How much does one column explain on its own?** Predicting with the group mean of a single column:
`descriptor` R² = 0.78, `complaint_type` 0.76, `agency` 0.64, `location_type` 0.60; geography
columns (ZIP, precinct, board) only 0.03–0.05. This sets the bar: any model must beat a simple
descriptor lookup.

**Hotspot:** one Bronx location produced **3.3%** of all 2025 requests (almost all residential
noise), which led to the location-frequency feature.

## 7. Step 3 – Feature engineering & time-based split (notebook 03)

**Split by time, not at random**

| Set | Months | Rows | Purpose |
|---|---|---:|---|
| Train | Jan–Aug 2025 | 2,276,698 | fit models |
| Validation | Sep–Oct 2025 | 613,161 | choose hyper-parameters, early stopping |
| Test | Nov–Dec 2025 | 621,094 | final, one-time score |

A random split would let the model "see the future" (e.g. December patterns while predicting
December), which inflates scores. A time split measures what would happen if the model were deployed
on new requests.

**Features (32 in total)**

| Group | Features | Why |
|---|---|---|
| Categorical (12) | agency, complaint_type, descriptor, descriptor_2, location_type, incident_zip, address_type, borough, community_board, council_district, police_precinct, open_data_channel_type | the strongest signals from EDA |
| Time (13) | hour, dow, day_of_month, sin/cos of hour, day-of-week and month, is_weekend, is_business_hours, is_holiday (US federal), created_on_exact_minute | time-of-day/week effects; sin/cos lets models know 23:00 is next to 00:00 and December next to January |
| Workload (2) | agency_volume_prev_day, complaint_volume_prev_7d | busy agencies are slower; **lagged** so they are known at creation time |
| Location (4) | latitude, longitude, latlon_missing, location_freq | spatial effects plus repeat hotspots (`location_freq` counted on training data only) |

Decisions worth noting:
* **Rare categories:** levels seen fewer than 100 times in training → `"Other"` (code 0). Unseen
  levels in val/test also map to `"Other"`. This prevents fitting noise in tiny groups.
* **Missing coordinates** (1.4%) are filled with the borough's median point, with a flag.
* **No raw `month` number.** Val/test months (Sep–Dec) never appear in training, so a model given
  `month` either ignores it (one-hot) or treats December like August (trees). Only `month_sin/cos`
  is kept. *This was a bug found during the project:* with `month` one-hot encoded, linear
  regression shifted every test prediction by a constant.
* **Everything is fitted on training data only** (category lists, location counts, scaling
  statistics, imputation values), so no validation/test information leaks in.

## 8. Step 4 – Baseline & Ridge regression (notebook 04)

| Model | What it is |
|---|---|
| Descriptor lookup | training mean of `log hours` per (complaint_type, descriptor), falling back to complaint type, then the global mean. **Strong baseline** |
| Ridge (L2) | one-hot categoricals (incl. hour and day of week) + standardized numerics: 1,499 columns. α chosen on validation from {1, 100, 1k, 10k, 100k} → **α = 1** |

**Why Ridge and not plain linear regression?** With every level of every categorical one-hot
encoded, many columns are perfectly redundant: the matrix has rank 1,344 out of 1,499 columns,
e.g. community board determines borough. A first attempt with `sklearn.LinearRegression` ran for
8 minutes and gave test R² = **−14,000**: the solver produced huge coefficients that cancel out on
training rows but blow up on new combinations. The ridge penalty makes the solution unique and stable.

**How it is fitted.** There are only ~1,500 columns, so the 1,500×1,500 **Gram matrix XᵀX** is
computed once (in float64; float32 sums over 2.3M rows were not precise enough) and Ridge is solved
exactly from it: `(XᵀX + αI)β = Xᵀy`. Each fit takes seconds on the full training set, so tuning α
is cheap.

**Result:** Ridge reaches R² **0.784**, just above the lookup table (0.782). With one-hot
features a linear model is essentially "add up an effect per category", which is nearly what the
lookup does. Interactions (the same complaint behaving differently at night or in another borough)
need non-linear models.

> Caution when reading the coefficients in the notebook: because complaint type and descriptor are
> nested, the effect of one category can be split between the two, so single coefficients should not
> be over-interpreted.

## 9. Step 5 – LightGBM (notebook 05)

**Why LightGBM?** Gradient-boosted trees learn non-linear effects and interactions automatically and
need no one-hot encoding or scaling. LightGBM in particular:
* splits **natively on categorical columns**, which matters because the key inputs are
  high-cardinality categories (470 descriptors, 129 complaint types);
* trains on 2.3M rows in ~35 s on 2 CPU cores;
* supports a **quantile objective**, used for the likely range in `predict.py`.

A single decision tree overfits, a random forest is slower, and other boosting libraries (XGBoost,
sklearn's HistGradientBoosting) gave the same accuracy or less, so LightGBM is the one tree model kept.

| Setting | Value |
|---|---|
| Categoricals | native categorical splits for all 12 |
| Trees | 255 leaves, min 100 rows per leaf, learning rate 0.08, 80% row/feature sampling, L2 = 1 |
| Number of trees | early stopping on validation → **116 trees** |

![lgb-curve](reports/figures/09_lightgbm_learning_curve.png)

![lgb-imp](reports/figures/10_lightgbm_feature_importance.png)

LightGBM relies mostly on **complaint_type (72% of gain)**, agency (10%) and descriptor (7.5%).
Location (precinct, ZIP) and workload add small amounts; calendar flags add almost nothing beyond
what the categories already explain.

**Observation:** boosting stopped after only ~100 trees, even with a moderate learning rate.
Validation error reached its minimum early because the validation months behave differently from
the training months: more training rounds fit Jan–Aug patterns that don't carry over (see Section 12).

## 10. Step 6 – Neural network (notebook 06)

A PyTorch **multi-layer perceptron with entity embeddings**:

```
12 categorical codes ─► 12 embedding tables (dims 4–32) ─┐
                                                          ├─► concat ─► 512 ─► 256 ─► 128 ─► 1
20 numeric features  ─► standardize ─────────────────────┘   (Linear → BatchNorm → ReLU → Dropout 0.1)
```

* **Why embeddings?** Instead of thousands of sparse one-hot columns, each category level gets a
  small learned vector. Similar complaint types end up close together, so the network can share
  what it learns between related categories.
* **Training:** MSE on `log1p(hours)`, AdamW, one-cycle learning-rate schedule, batch 4,096,
  up to 12 epochs with early stopping (patience 3). Best validation epoch: **5**; stopped after 8.
  ~363k parameters, ~8 min on CPU.

![nn](reports/figures/11_nn_learning_curve.png)

![emb](reports/figures/12_agency_embeddings.png)

The neural network is the **best single model** trained on Jan–Aug: test R² **0.792**, RMSE
**0.984**. It learns interactions between categories, time and location that Ridge can't represent,
and its embeddings generalise slightly better across months than LightGBM's tree splits do.

## 11. Step 7 – Model comparison & error analysis (notebook 07)

One more experiment is added at the start of notebook 07:
* **LightGBM refit on Jan–Oct:** same settings, trained on train + validation with 1.25× the best
  number of trees (145), scored on Nov–Dec. This is what you would do before deploying, and it is
  the model `predict.py` uses.

### Full results (test set, Nov–Dec 2025)

| Model | R² (log) | RMSE (log) | MAE (log) | MAE (hours) | Median AE (hours) | Within 2× | Val RMSE | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (refit Jan–Oct)** | **0.809** | **0.943** | **0.678** | **148.8** | **5.46** | **64.1%** | – | 39 s |
| Neural Network (MLP) | 0.792 | 0.984 | 0.717 | 152.5 | 5.71 | 61.2% | 0.909 | 502 s |
| LightGBM | 0.785 | 1.000 | 0.725 | 151.1 | 6.42 | 61.4% | 0.926 | 37 s |
| Ridge Regression | 0.784 | 1.002 | 0.747 | 154.8 | 5.61 | 58.8% | 0.969 | 14 s |
| Descriptor lookup (baseline) | 0.782 | 1.007 | 0.747 | 155.2 | 5.95 | 58.7% | 0.990 | 0.1 s |

(also saved as `reports/results/model_comparison.csv`)

![comparison](reports/figures/13_model_comparison.png)

![time](reports/figures/14_training_time.png)

### Where is the best single model (neural network) right and wrong?

![pred-vs-actual](reports/figures/15_best_pred_vs_actual.png)

Predictions follow the diagonal with clear clusters: short (≈1 h), ~1 day and weeks-to-months. Residuals
are centered on 0 (no overall bias) with a symmetric spread.

**By true closure time** (`reports/results/best_model_error_by_bucket.csv`):

| True closure time | Share of test | MAE log (NN) | MAE log (lookup) | NN within 2× |
|---|---:|---:|---:|---:|
| < 1 h | 20.4% | 0.66 | 0.76 | 62.5% |
| 1–24 h | 37.6% | 0.67 | 0.65 | 63.1% |
| 1–7 days | 27.3% | 0.63 | 0.64 | 67.8% |
| 1–4 weeks | 7.5% | 0.70 | 0.72 | 62.8% |
| > 4 weeks | 7.2% | **1.46** | 1.68 | **21.0%** |

The model is reliable for the ~93% of requests that close within 4 weeks. **Very long cases
(> 4 weeks) are much harder**: only 21% are predicted within 2×, because nothing in the creation-time
data reveals that a case will get stuck (inspections, legal process, backlogs).

**By agency** (`reports/results/best_model_error_by_agency.csv`): compared with the lookup baseline
the network improves most for DHS (−22% MAE), DPR (−9%), DOT (−7%), HPD (−5%) and DEP (−5%). It is
slightly worse for DSNY (+3.5%) and DOHMH (+1%), where closure is mostly determined by the complaint
type itself.

![agency-improvement](reports/figures/16_improvement_by_agency.png)

![calibration](reports/figures/17_calibration.png)

The calibration plot is close to the diagonal: predictions are not systematically too high or too low
across the range.

## 12. Discussion

**Why do all models land close together (R² 0.78–0.81)?**
Most predictable variation comes from *what kind of request it is*. Once complaint type/descriptor
and agency are known, the remaining variation depends on things not in the data: crew availability,
whether the inspector gets access to the apartment, duplicate merging, legal steps. That is
**irreducible noise** for creation-time features, so every reasonable model reaches a similar ceiling
and the differences between models are small (but consistent).

**Validation vs test — distribution shift.** Every model scores worse on Nov–Dec than on Sep–Oct
(LightGBM and the NN by ~0.075 RMSE, Ridge by ~0.03). The test months are winter:
heat/hot-water complaints rise from ~1% (summer) to 16–20% of requests, and the median closure time
roughly doubles (val median 4.5 h vs test 10.5 h). Flexible models fitted to Jan–Aug lose a bit more
when the request mix changes, which is also why boosting early-stopped after ~100 trees.

**Recency is the biggest lever.** Retraining LightGBM on Jan–Oct improved test RMSE from 1.000 to
**0.943** and within-2× from 61.4% to **64.1%**, more than any algorithm change. In practice this
model should be **retrained regularly** (e.g. monthly on a rolling window).

**Which model to use?**
* **Deployment:** LightGBM retrained on the most recent data. Best accuracy, ~30 s to train,
  fast predictions, feature importances for explanation.
* **Best single model on a fixed training window:** the neural network (R² 0.792), at ~14× the
  training cost of LightGBM.
* **Simple and explainable:** Ridge regression or even the descriptor lookup table are within ~1–2
  R² points and easy to explain to non-technical stakeholders.

## 13. Limitations & future work

* **Censoring:** requests still open at download time (1.6% of 2025) and cases longer than 270 days
  are excluded, so the model is biased towards requests that *do* close. Survival models (Cox,
  accelerated failure time, or LightGBM with a survival objective) handle censoring properly.
* **Single year, tested on winter only:** the test set is two winter months. Rolling-origin
  evaluation (train up to month *m*, test on *m+1*, repeat) would give a more robust estimate.
* **Text not used:** complaint descriptions are short categories. Free text (if available at
  creation) could add signal through text embeddings.
* **External data:** weather (snow/heat waves), agency staffing, building violation history, and
  open-case backlog per agency at creation time could explain some of the "noise".
* **Two-stage model:** first classify fast/slow (same-day vs weeks), then regress within each group.
  The multi-modal target suggests this could help.
* **Hyper-parameter search** was kept small for a 2-core machine; Optuna-style tuning of LightGBM
  and the network would likely add a little.

## 14. Metric glossary

| Metric | Meaning |
|---|---|
| **R² (log)** | share of variance of `log1p(hours)` explained; 1 = perfect, 0 = as good as predicting the mean |
| **RMSE (log)** | root mean squared error on the log scale. The quantity all models optimise. RMSE 1.0 ≈ typical miss by a factor of ~2.7 |
| **MAE (log)** | mean absolute error on the log scale; less sensitive to outliers |
| **MAE (hours)** | mean absolute error in hours; dominated by the few months-long cases |
| **Median AE (hours)** | typical miss in hours for a typical request |
| **Within 2×** | % of requests whose prediction is between half and double the true closure time; the most intuitive accuracy measure here |

## 15. Data science concepts used in this project

A short explanation of every concept the project relies on, with where it appears.

### Problem framing
| Concept | What it means | In this project |
|---|---|---|
| **Supervised learning** | Learn a mapping from inputs (features) to a known answer (label) using past examples | Inputs = request details at creation; label = closure time |
| **Regression vs classification** | Regression predicts a number; classification predicts a category | Originally "closed within 7 days?" (classification); changed to predicting hours (regression) because it keeps more information |
| **Target variable** | The quantity the model predicts | `closure_hours = closed_date − created_date`, modelled as `log1p(closure_hours)` |
| **Data leakage** | Using information during training that would not be available at prediction time, which makes scores unrealistically good | Removed `resolution_description` and `resolution_action_updated_date`; workload features are **lagged** (yesterday / last 7 days only) |
| **Censoring** | The true value isn't known yet for some rows | Open requests have no closure time, so they were excluded; durations are capped at 270 days so every month has the same observation window |

### Data preparation
| Concept | What it means | In this project |
|---|---|---|
| **Data cleaning** | Fix types, remove impossible values and duplicates | Parsed dates, removed ≤ 0 h and > 270-day durations, validated ZIP codes (notebook 01) |
| **Missing-value imputation** | Fill gaps with a sensible value, often with a flag | Missing category → `"Unknown"`; missing coordinates → borough centre + `latlon_missing` flag |
| **Skewed data & log transform** | When a few huge values dominate, `log(1+x)` compresses them | Median 7 h but some requests take months; `log1p` reduced the skew and turned "×10 longer" into "+2.3" |
| **Outliers / hotspots** | Rare extreme points or very frequent points that can distort a model | One Bronx address had 3.3% of all requests → `location_freq` feature |

### Exploratory data analysis (EDA)
| Concept | What it means | In this project |
|---|---|---|
| **Univariate / bivariate analysis** | Look at one variable's distribution, then how it relates to the target | Target histogram; median closure time by agency, complaint type, hour, month |
| **Median vs mean** | The median is robust to outliers; the mean is pulled by extreme values | NYPD: median 1.3 h but mean 3.0 h |
| **η² / variance explained by one column** | R² of predicting the target with each group's mean; a quick, model-free feature ranking | `descriptor` alone explains 78% of the variance |
| **Seasonality** | Patterns that repeat by time of year | Winter heat complaints rise from ~1% to ~20% of requests and slow the median |

### Feature engineering
| Concept | What it means | In this project |
|---|---|---|
| **Feature engineering** | Create informative inputs from raw columns | 32 features: time, workload, location, categories |
| **Categorical encoding** | Turn text categories into numbers a model can use | **One-hot** for Ridge; **integer codes** for LightGBM; **embeddings** for the neural network |
| **High cardinality & rare-level grouping** | Columns with many distinct values; rare levels are merged to avoid fitting noise | Levels seen < 100 times → `"Other"` |
| **Cyclical encoding** | Represent hour/day/month with sin and cos so the end wraps to the start | 23:00 sits next to 00:00, December next to January |
| **Lag features** | Use past values of a time series as inputs | Agency requests yesterday; complaint-type requests in the last 7 days |
| **Standardization** | Rescale numbers to mean 0 and standard deviation 1 | Numeric inputs for Ridge and the neural network |
| **Fit on training data only** | Learn encoders, scalers and counts from training rows only, then apply them to new data | Category lists, scaling, borough centres and location counts all come from Jan–Aug |

### Evaluation design
| Concept | What it means | In this project |
|---|---|---|
| **Train / validation / test split** | Train on one part, tune on a second, report on a third that is never used for decisions | Train Jan–Aug, validation Sep–Oct, test Nov–Dec |
| **Time-based split** | For time-ordered data, train on the past and test on the future instead of splitting at random | Prevents the model from seeing December patterns while predicting December |
| **Baseline** | A simple reference model every real model must beat | Descriptor lookup table (R² 0.782) |
| **Hyper-parameter tuning** | Choose settings (not learned from data) using the validation set | Ridge α; LightGBM number of trees; neural-network epochs |
| **Early stopping** | Stop training when validation error stops improving | LightGBM stopped at 116 trees; the network at epoch 8 (best was epoch 5) |
| **Overfitting vs underfitting** | Overfitting = memorizing training data (training error ≪ validation error); underfitting = too simple to capture the patterns | Learning curves in notebooks 05 and 06 |
| **Distribution shift (concept drift)** | Data at prediction time differs from training data | Every model scored worse on winter test months than on Sep–Oct; retraining on Jan–Oct fixed part of it |
| **Retraining / recency** | Refit on the latest data before deploying | LightGBM refit on Jan–Oct: R² 0.785 → 0.809 |

### Models
| Concept | What it means | In this project |
|---|---|---|
| **Linear regression & Ridge (L2 regularization)** | Prediction = weighted sum of features; Ridge adds a penalty `α·Σβ²` that keeps weights small and stable | Ridge on 1,499 one-hot + numeric columns |
| **Multicollinearity** | Some features are (near-)linear combinations of others, so plain least squares is unstable | 155 of 1,499 columns redundant; plain linear regression gave R² −14,000 before the fix |
| **Normal equations / Gram matrix** | Solve least squares exactly via `(XᵀX + αI)β = Xᵀy` | Ridge solved exactly in seconds on 2.3M rows |
| **Decision trees** | Split data with yes/no questions; each leaf predicts an average | Building block of LightGBM |
| **Gradient boosting** | Add trees one at a time; each new tree corrects the errors of the previous ones | LightGBM, 116 trees with 255 leaves each |
| **Native categorical splits** | A tree splits on groups of category levels directly instead of one-hot columns | LightGBM handles 470 descriptors without one-hot encoding |
| **Quantile regression** | Predict a percentile instead of the average | 10th and 90th percentile LightGBM models give the "likely range" in `predict.py` |
| **Neural network (MLP)** | Layers of weighted sums followed by non-linear activations, trained by gradient descent | 512 → 256 → 128 → 1 with ReLU, BatchNorm and dropout |
| **Entity embeddings** | Each category level gets a small learned vector; similar levels end up close together | 12 embedding tables of size 4–32 |
| **Backpropagation, optimizer, learning-rate schedule** | Gradients flow backward to update weights; AdamW adapts step sizes; one-cycle raises then lowers the learning rate | AdamW + OneCycleLR, batch 4,096 |
| **Regularization** | Techniques that reduce overfitting | Ridge penalty; LightGBM L2, row/feature sampling and min leaf size; NN dropout and weight decay |

### Metrics and interpretation
| Concept | What it means | In this project |
|---|---|---|
| **R², RMSE, MAE, median absolute error** | Variance explained; typical error with big errors penalized (RMSE) or not (MAE) | See the [metric glossary](#14-metric-glossary) |
| **Within-2× accuracy** | Share of predictions between half and double the true value; easy to explain | Best model: 64.1% |
| **Feature importance (gain)** | How much each feature reduced the loss inside the trees | complaint_type 72%, agency 10%, descriptor 7.5% |
| **Residual analysis** | Look at prediction errors to find where the model fails | Errors by closure-time bucket and by agency; > 4-week cases are hard (21% within 2×) |
| **Calibration** | Whether predicted values match actual values on average across the range | Calibration plot close to the diagonal |
| **Prediction intervals & coverage** | A range that should contain the true value a given % of the time; coverage checks it | 10–90% range covers 71% on Nov–Dec (target 80%) |
| **Irreducible error** | Variation the available features can't explain | Why all models land near R² 0.78–0.81 |

### Engineering practice
| Concept | What it means | In this project |
|---|---|---|
| **Reproducibility** | Same data + code → same results | Fixed random seeds; `scripts/run_all.sh`; notebooks saved with outputs |
| **Train/serve consistency** | Features at prediction time must be computed exactly as in training | `src/predictor.py` rebuilds the notebook-03 features; notebook 08 checks 0 difference |
| **Model persistence** | Save trained models and preprocessing artifacts to reuse later | `models/final/`: 3 LightGBM models + lookup tables |
| **Testing** | Automated checks that the code behaves as expected | `tests/test_predict.py`: 6 tests |

