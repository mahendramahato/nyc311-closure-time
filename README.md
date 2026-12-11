# Analyzing and Predicting Service Request Closure Times — NYC 311 (2025)

Predict **how long a NYC 311 service request will take to close** using only what is known when the
request is created (who handles it, what the complaint is, where and when it was filed).
The project follows a full data-science workflow: data understanding → cleaning → EDA →
feature engineering → baselines → linear models → tree models → comparison,
error analysis and a prediction script.

**Data:** all 3,655,042 NYC 311 requests created in 2025 (`nyc311_2025_trimmed.csv`, 18 columns).
After cleaning, **3,510,953 closed requests** are used.

### Models

| Model | Notebook | Role in the project |
|---|---|---|
| **Mean baseline** | 04 | predicts the training average for every request; the "knows nothing" floor |
| **Median baseline** | 04 | predicts the training median for every request; the other floor |
| **Descriptor lookup** (baseline) | 04 | average closure time of the request's complaint type + descriptor; the strong bar every model must beat |
| **Linear Regression** | 04 | ordinary least squares, solved stably (minimum-norm) on the one-hot + interaction columns; the explainable model |
| **Decision Tree** | 05 | one tree, depth tuned on validation; shows overfitting |
| **Random Forest** | 05 | average of 60 deep trees on random samples |
| **LightGBM** | 05 | gradient-boosted trees with native categorical splits; the model behind `predict.py` |
| **XGBoost** | 05 | the other standard gradient-boosting library, as a check on LightGBM |

### Headline results (test set = Nov–Dec 2025, never used for training or tuning)

| Model | R² (log) | RMSE (log) | Median error | Within 2× |
|---|---:|---:|---:|---:|
| Mean baseline | −0.002 | 2.161 | 13.33 h | 15.0% |
| Median baseline | −0.103 | 2.267 | 7.07 h | 15.7% |
| Descriptor lookup (baseline) | 0.782 | 1.007 | 5.95 h | 58.7% |
| Linear Regression | 0.787 | 0.996 | 5.48 h | 59.2% |
| Decision Tree | 0.737 | 1.108 | 7.70 h | 58.7% |
| Random Forest | 0.786 | 0.998 | 6.43 h | 60.8% |
| LightGBM | 0.786 | 0.998 | 6.27 h | 61.3% |
| XGBoost | 0.788 | 0.994 | 6.19 h | 61.1% |
| **LightGBM refit on Jan–Oct** — best overall, used by `predict.py` | **0.809** | **0.944** | **5.49 h** | **64.1%** |

All models except the last are trained on Jan–Aug. The last row is the same LightGBM retrained on
Jan–Oct (Section 10).

Main takeaways:
1. **What the request is matters far more than anything else.** Complaint type and descriptor alone
   explain ~78% of the variance in (log) closure time; a lookup table already reaches R² 0.78.
2. **Complex models help, but only by a little.** The mean and median baselines are useless (R² ≈ 0),
   but the descriptor lookup already reaches 0.782. Trained on the same months, Linear
   Regression, Random Forest, LightGBM and XGBoost are essentially tied (R²
   0.786–0.788) and add about 0.5 points of R² and up to 2.7 points of "within 2×" over the lookup. A
   single Decision Tree is worse than the lookup (0.737): it overfits.
3. **Recent data matters more than model choice.** Retraining the same LightGBM model on data up to
   October (instead of August) lifted test R² from 0.786 to **0.809**, a bigger gain than any change
   of algorithm. Closure behaviour shifts during the year (winter heating season, DOT slowing down).
4. **The EDA changed the models.** It led to a 7-day agency workload feature and interaction columns for
   Linear Regression (both tested on validation first), and showed that most raw geographic and hourly differences
   are really complaint mix. Answers to all research questions are in [Section 11](#11-answers-to-the-research-questions).

---

## Table of contents
1. [Repository structure](#1-repository-structure)
2. [How to run](#2-how-to-run)
   * [Predict closure time for your own requests](#predict-closure-time-for-your-own-requests)
3. [Problem definition](#3-problem-definition)
4. [Step 0 – Column selection (44 → 18 columns)](#4-step-0--column-selection-44--18-columns)
5. [Step 1 – Data cleaning & target creation](#5-step-1--data-cleaning--target-creation-notebook-01)
6. [Step 2 – Exploratory data analysis](#6-step-2--exploratory-data-analysis-notebook-02)
7. [Step 3 – Feature engineering & time-based split](#7-step-3--feature-engineering--time-based-split-notebook-03)
8. [Step 4 – Baselines & linear models](#8-step-4--baselines--linear-models-notebook-04)
9. [Step 5 – Tree-based models](#9-step-5--tree-based-models-notebook-05)
10. [Step 6 – Model comparison & error analysis](#10-step-6--model-comparison--error-analysis-notebook-06)
11. [Answers to the research questions](#11-answers-to-the-research-questions)
12. [Limitations & future work](#12-limitations--future-work)
13. [Metric glossary](#13-metric-glossary)
14. [Data science concepts used in this project](#14-data-science-concepts-used-in-this-project)
    * [Concepts explained with analogies and examples](#concepts-explained-with-analogies-and-examples)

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
    ├── questions.txt                  <- 71 likely audience questions with answers
    ├── requirements.txt
    ├── notebooks/
    │   ├── 01_data_understanding_and_cleaning.ipynb
    │   ├── 02_exploratory_data_analysis.ipynb        <- 28 charts, findings + recommendations
    │   ├── 03_feature_engineering_and_split.ipynb
    │   ├── 04_baselines_and_linear_models.ipynb      <- mean/median/lookup baselines, Linear Regression
    │   ├── 05_tree_based_models.ipynb                <- Decision Tree, Random Forest, LightGBM, XGBoost
    │   ├── 06_model_comparison.ipynb                 <- comparison, ablation, SHAP, per-segment
    │   └── 07_final_model_and_prediction.ipynb   <- saves the final model used by predict.py
    ├── predict.py                     <- predict closure time for new requests (CSV or command line)
    ├── tests/test_predict.py          <- tests for the predictor
    ├── examples/                      <- sample input CSVs for predict.py
    ├── src/utils.py                   <- paths, metrics, plotting style, result saving
    ├── src/predictor.py               <- raw request -> features -> prediction
    ├── scripts/run_all.sh             <- runs all notebooks in order
    ├── scripts/prepare_data.py        <- builds ../data/nyc311_2025_trimmed.csv from raw NYC Open Data
    ├── report/                        <- final report: report.pdf, report.tex, figures/ and make_figures.py
    ├── data/processed/                <- generated: clean.parquet, train/val/test.parquet, feature_spec.json
    ├── models/final/                  <- final LightGBM models + feature artifacts (included)
    ├── models/                        <- other generated models (not included)
    └── reports/
        ├── figures/                   <- all charts (eda_01..28, model_01..02 and model_05..14)
        └── results/                   <- one JSON of metrics per model + comparison CSVs
```

Each notebook reads the previous notebook's output, so they must run **in order** the first time.
All notebooks are committed **with their outputs**, so you can read the results without re-running.

## 2. How to run

**Requirements:** Python 3.10–3.12 and about 8 GB of RAM. On macOS, LightGBM also needs OpenMP:
`brew install libomp`.

### Step 1 – Install

```bash
cd "Intro to Data Science/nyc311-closure-time"
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

### Step 2 – Get the data (only needed to re-run the notebooks)

The notebooks read `../data/nyc311_2025_trimmed.csv` (one folder above the repo; path set in
`src/utils.py`). The data is too large for the repo (758 MB), so build it from NYC Open Data:

1. Download the 2025 requests from the dataset **"311 Service Requests from 2010 to Present"**
   (<https://data.cityofnewyork.us/d/erm2-nwe9>): filter *Created Date* to 1 Jan – 31 Dec 2025 and
   export as CSV (or use monthly Parquet files).
2. Keep the 18 project columns and the 2025 rows:

```bash
python scripts/prepare_data.py path/to/311_export.csv            # one CSV export
python scripts/prepare_data.py ../data/nyc311_all/2025_*.parquet # or monthly Parquet files
# -> writes ../data/nyc311_2025_trimmed.csv
```

The data used here was downloaded in October 2026. Requests keep being updated, so a fresh download
can give slightly different numbers.

### Step 3 – Run the notebooks

```bash
bash scripts/run_all.sh          # or open the notebooks in Jupyter and run 01 → 07 in order
```

* All notebooks are committed **with their outputs**, so you can read every result without running
  anything. To only make predictions, skip Steps 2–3 and see the next section.
* Runtime on a 2-core CPU with 8 GB RAM: about **30 minutes** in total (the model comparison with
  ablation and SHAP ~8 min, the tree models ~6 min, the EDA ~5 min). A machine with more cores is faster.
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
2025-12-02 08:30:15    HPD HEAT/HOT WATER ENTIRE BUILDING   BRONX  2.5 days 8.6 hours – 3.9 days
```

* **predicted**: the model's median estimate of closure time.
* **likely_range**: 10th–90th percentile from two extra quantile models. On Nov–Dec 2025 it contains
  the real closure time for 72% of requests (target 80%; winter is more variable than the training
  months).
* Predictions for a CSV are saved next to it as `<name>_predictions.csv`, with `predicted_hours`,
  `likely_low_hours` and `likely_high_hours` columns. If the CSV has an `actual_closure_hours`
  column, the script also reports how many predictions were within 2× of the truth.
* **Input columns:** `created_date` (required), `agency`, `complaint_type`, `descriptor`, `descriptor_2`,
  `location_type`, `incident_zip`, `address_type`, `borough`, `community_board`, `council_district`,
  `police_precinct`, `open_data_channel_type`, `latitude`, `longitude`. Values the model has never seen
  are reported and treated as "Other".
* **Which model:** LightGBM trained on Jan–Oct 2025 (the best model in the comparison, test R² 0.809, 187 trees).
  `src/predictor.py` rebuilds the exact notebook-03 features from raw input; notebook 07 checks
  this (0 difference on all 32 features for the Nov–Dec rows) and that the pipeline reproduces the
  0.809 test score. To use all of 2025 for real predictions, set `TRAIN_THROUGH_MONTH = 12` in
  notebook 07 and re-run it.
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

## 5. Step 1 – Data cleaning & target creation (notebook 01)

### 5.1 Creating the target variable
The target is **how many hours a request took to close**:

```
closure_hours = (closed_date − created_date) in seconds ÷ 3600
log_hours     = log(1 + closure_hours)          ← what the models predict
```

Real examples from the 2025 data:

| unique_key | agency · complaint | created | closed | closure_hours | log_hours |
|---|---|---|---|---:|---:|
| 63948603 | NYPD · Noise - Residential (Loud Talking) | 2025-01-31 23:51:02 | 2025-02-01 02:24:02 | **2.55** | 1.267 |
| 63943062 | HPD · HEAT/HOT WATER (Apartment only) | 2025-01-31 23:53:58 | 2025-02-02 13:30:25 | **37.61** | 3.653 |

Step by step for the first row: from 23:51:02 to 02:24:02 the next day is 2 h 33 min 0 s = 9,180 seconds
→ 9,180 ÷ 3,600 = **2.55 hours** → log(1 + 2.55) = **1.267**.

**Why the log?** Closure time is extremely skewed: median **7.1 h**, mean **190.6 h**, 99th percentile
**3,673 h** (~5 months). With raw hours, one 3,000-hour case would outweigh hundreds of normal
requests in the training loss. On the log scale 1 h → 0.69, 1 day → 3.22, 1 month → 6.58, so every
"×10 longer" step counts about the same. The skewness drops from 5.6 to 0.72. Predictions are
converted back with `hours = exp(log_hours) − 1`.

### 5.2 Cleaning rules, each with a real example

| # | Rule | Real example | Rows affected | Why |
|---|---|---|---:|---|
| 1 | Read every column as **text** first, then convert types on purpose | ZIP `07030` stays `07030` (as a number it would become `7030`) | all 3,655,042 | prevents silent conversions (leading zeros, mixed types) |
| 2 | Parse `created_date` / `closed_date` as datetimes; latitude/longitude as numbers | `"2025-01-31T23:51:02.000"` → timestamp | all | needed to compute durations and use coordinates |
| 3 | Keep only **`status = Closed` with a `closed_date`** | 63946509 · DSNY · Lot Condition · status *In Progress*, no closed date | **58,504** removed (52,480 not closed + 6,024 "Closed" with no date) | open requests have no final closure time yet (**censored**): they can't be labels |
| 4 | Remove durations **≤ 0 hours** | 63980274 · DOT · Pothole · created 14:05:33, closed **12:25:00 the same day** → **−1.68 h**. 63941551 · DEP · Hydrant Running · created and closed at **22:47:00** → **0 h** | **63,347** removed (DOHMH 25,014, DEP 17,645, DOB 11,444, DOT 8,270, …) | closing before (or at the same second as) opening is a data-entry artifact or an automatic closure. Example: the crew fixed the pothole, and the request was logged afterwards |
| 5 | Remove durations **> 270 days** | 63956197 · DOB · Fence complaint · created 2025-01-31, closed 2026-07-14 → **12,675 h (528 days)** | **22,238** removed, 0.6% (EDC 8,242, DPR 5,505, DOB 4,604, …) | data downloaded mid-Oct 2026: a 31 Dec 2025 request could show at most ~290 days, a January one ~650. Capping **every** month at the same 270 days keeps months comparable (see *censoring*) |
| 6 | Invalid ZIP codes → missing → `"Unknown"` | ZIP `00083`, `90022` (Los Angeles), `07030` (New Jersey) | 60 invalid (plus 29,875 already blank) | NYC ZIPs start with 1 and have 5 digits; anything else is a typo or out of area |
| 7 | Missing categories → `"Unknown"`; missing `descriptor_2` → `"None"` | `descriptor_2` is empty for 62% of rows (e.g. all NYPD noise complaints) | 2.26M (`descriptor_2`), 430k (`location_type`) | an empty `descriptor_2` just means "no extra detail"; keeping it as a category lets the model use "detail given or not" |
| 8 | Missing coordinates stay missing here (filled in notebook 03) | 63947513 · NYPD · Blocked Driveway · no latitude/longitude | 1.4% | notebook 03 fills them with the borough's median point **plus** a `latlon_missing` flag |
| 9 | Check duplicates on `unique_key` | — | 0 | every request ID is unique |

**Result:** 3,655,042 → **3,510,953 rows (96.1% kept)**, saved as `data/processed/clean.parquet` with
the two target columns `closure_hours` and `log_hours`.

```
3,655,042  loaded
−   58,504  not closed / no closed date        (rule 3)
= 3,596,538
−   63,347  closure time ≤ 0 hours             (rule 4)
−   22,238  closure time > 270 days            (rule 5)
= 3,510,953  clean, closed requests with a valid target
```

## 6. Step 2 – Exploratory data analysis (notebook 02)

**Main question: what patterns exist in NYC 311 administrative closure durations?**

The notebook has **28 charts in five parts**. Every chart is followed by three blocks:
**What we found**, **Why this visualization matters** and **Recommended next steps**. Part F
summarises what the EDA changed in feature engineering and what it says about model choice. All charts
are in `reports/figures/` (prefix `eda_`). Below: the main finding of every chart, then the most
important charts.

### 6.1 All EDA charts and their main finding

| # | Chart | Main finding |
|---|---|---|
| **A** | **Understanding closure duration** | |
| A1 | Distribution of closure duration | median 7.1 h, mean 191 h, 99th pct 3,673 h; two humps on the log scale |
| A2 | Cumulative share closed | 23% within 1 h, 62% within 1 day, 84% within 1 week; NYPD 99% within a day, HPD 13% |
| A3 | Median by agency | NYPD 1.3 h → EDC 3,532 h: three orders of magnitude |
| A4 | Box plot by agency | still a 5–63× spread *inside* an agency |
| A5 | Duration bands by agency | DOHMH and DOB each have a fast group and a > 4-week group |
| A6 | Median vs mean by complaint type | noise/parking ~1 h, housing repairs 1–2 weeks; Encampment mean is 53× its median |
| A7 | Monthly closure trend | median 15.5 h in Jan, ~4 h May–Sep, 13 h in Dec; validation months are the fastest |
| A8 | Shape of durations per agency | daily "comb" spikes for DSNY/DOT/DEP/DPR → closures processed in daily batches |
| A9 | Administrative closure time | **DOB stamps 100% of closures at midnight** (date only); agencies close at shift times |
| **B** | **Geographic analysis** | |
| B1 | Spatial median map | slower in the Bronx, upper Manhattan, central Brooklyn, Staten Island |
| B2 | Borough, raw vs complaint-mix adjusted | raw gaps mostly mix; **Bronx is 11% slower** for the same complaints, others within ±5% |
| B3 | ZIP code map | raw 0.4 h to 1,270 h (JFK airport); adjusted ZIPs still −21% to +20% |
| B4 | Top 10 complaint types by borough | Bronx 26% residential noise; same complaint closes at different speeds by borough |
| B5 | Community boards | adjusted −34% (Brooklyn 13) to +63% (Brooklyn 15); Bronx boards consistently slower |
| B6 | Unusually long closures map | Brooklyn CB15 28.5% (3× normal): NYPD parking complaints; Bronx CB12 driven by one building |
| B7 | Submission channel | phone 40 h vs mobile 2 h raw, but only ±5% after adjusting for complaint mix |
| B8 | Hotspots | one Bronx building = 3.3% of all requests; its noise complaints take 2.0 h vs 1.1 h elsewhere |
| **C** | **Temporal analysis** | |
| C1 | Hour, weekday, month | 1.7 h (1 am) to 25.8 h (10 am); weekends ~3 h vs 11–13 h Mon–Thu |
| C2 | Hour within each agency | hour effect is mostly agency mix (NYPD 74% of requests at 2 am, 34% at 10 am) |
| C3 | Day × hour heatmap | weekday business hours 25 h, same hours on weekends 8.6 h, nights 2 h |
| C4 | Month per agency | HPD 66 h (winter) vs 218 h (July) = mix; **DOT slows from 31 h to 91 h** = drift |
| C5 | Season | winter 14.6 h and 15% slower even for the same complaints |
| C6 | Request volume by month | 246k (Feb) to 341k (Jan); HPD volume more than doubles in winter |
| **D** | **Request volume vs closure duration** | |
| D1 | Weekly volume by complaint type | parking varies 1.5×, heat complaints 36× over the year |
| D2 | Weekly volume by borough | the Bronx moves independently of Queens/Staten Island |
| D3 | Closure time vs historical volume | **busier than usual → 8–11% slower**; strongest for heat complaints (ρ = +0.28) |
| D4 | Monthly volume vs monthly median | negative correlation (HPD ρ = −0.77) = **Simpson's paradox** caused by complaint mix |
| **E** | **Feature signal** | |
| E1 | R² of each column alone | descriptor 0.78, complaint 0.76, agency 0.64; ZIP adds +0.032 on top of the complaint |
| E2 | Repeat requests | repeats from the same spot close 7–21% faster |

### 6.2 Key charts

![cumulative](reports/figures/eda_02_cumulative_closed.png)

**How quickly requests close (A2).** 62% of all requests close within a day, but the curves for the
agencies differ by orders of magnitude, so agency and complaint type must be inputs to every model.

![bands](reports/figures/eda_05_duration_bands_by_agency.png)

**Duration bands by agency (A5).** NYPD is almost entirely same-day; DOHMH and DOB are split between a
fast group and a large group over 4 weeks: two different processes inside one agency, separated by
the `descriptor`.

![admin](reports/figures/eda_09_administrative_closure_time.png)

**Closure is an administrative record (A9).** DOB records only the closure *date* (100% of its closures
are stamped 00:00:00), so DOB durations are only accurate to the day. Agencies close requests at their
own shift times (DSNY ~1 pm, DOT mornings, HPD evenings), which produces the daily "comb" pattern in A8.
Part of the variation is administrative timing that no creation-time feature can predict.

![monthly](reports/figures/eda_07_monthly_duration_trend.png)

**Monthly trend (A7).** The typical request is much slower in winter (heating season). The
validation months (Sep–Oct) are the fastest of the year and the test months (Nov–Dec) slower again,
so scores drop from validation to test (Section 11).

![borough](reports/figures/eda_11_borough_raw_vs_adjusted.png)

**Raw vs adjusted (B2).** Raw borough medians range from 4 h (Queens) to 16 h (Staten Island), but
after comparing each request with the same complaint citywide only the **Bronx stands out (+11%)**.
Most raw geographic differences are about *what* is reported, not *where*.

![zip](reports/figures/eda_12_zip_code_duration.png)

**ZIP codes (B3).** Even after the complaint-mix adjustment, ZIPs range from about −21% to +20%
(10th–90th percentile): a real local effect, larger than the borough effect.

![unusual](reports/figures/eda_15_unusually_long_map.png)

**Unusually long closures (B6).** "Unusually long" = slower than 90% of the same complaint type, so 10%
citywide. Southern Brooklyn (Community Board 15) reaches 28.5%: half of its illegal-parking requests
take unusually long (median 7.1 h vs 1.5 h citywide), pointing to a local precinct response issue.

![hour](reports/figures/eda_18_hour_within_agency.png)

**Hour within agencies (C2).** The big hour-of-day effect is mostly *which agency* is being called (the
NYPD share drops from 74% at 2 am to 34% at 10 am). Within agencies the lines are not parallel (e.g. DOT
night requests close in ~8 h vs ~70 h by day), so the hour **interacts** with the agency.

![month-agency](reports/figures/eda_20_month_by_agency.png)

**Month per agency (C4).** HPD's swing (66 h in winter vs 218 h in July) is complaint mix (winter = heat
complaints). DOT, however, **gets steadily slower** (31 h → 91 h), a drift that a model trained on
early months can't foresee, which is why the final model is retrained on recent data.

![volume](reports/figures/eda_25_duration_vs_volume.png)

**Workload (D3).** When a complaint type is busier than its normal level, its requests close **8–11%
slower**. This supports including lagged workload features.

![paradox](reports/figures/eda_26_monthly_volume_vs_median.png)

**Simpson's paradox (D4).** At the month level, busier months look *faster* (HPD ρ = −0.77) because
busy winter months bring fast heat complaints. Comparing like with like (D3) reverses the conclusion.
Monthly agency volume is therefore **not** used as a feature.

![r2](reports/figures/eda_27_single_column_r2.png)

**Single-column signal (E1).** Descriptor alone explains 78% of the variance, which makes the descriptor
lookup the baseline to beat. Geography explains little alone but adds real signal on top of the
complaint (ZIP +0.032 R²).

### 6.3 What the EDA changed in the later steps
Each recommendation was **tested on the validation months (Sep–Oct)** before being adopted, so the test
months stay untouched. LightGBM validation RMSE with the previous features was 0.9258 (lower = better).

| EDA finding | Recommendation | Validation test | Decision |
|---|---|---|---|
| Skewed target (A1) | predict `log1p(hours)` | — | kept (notebook 01) |
| Busier than usual → slower (D1, D3) | keep lagged workload features; add a smoother **7-day agency workload** | without workload 0.9372 (worse); with `agency_volume_prev_7d` **0.9243** | **added** `agency_volume_prev_7d` (notebook 03) |
| Effects differ by agency, hour and borough (B4, C2, C3) | add **interaction columns** for Linear Regression (agency × hour-block, agency × weekend, complaint × borough, complaint × hour-block) | Linear Regression 0.9693 → **0.9593** | **added** (notebook 04) |
| Geography adds signal beyond complaint (B3, E1) | keep ZIP, precinct, board, coordinates | without geography 0.9448 (worse) | kept |
| Hotspots (B8) | location frequency feature | — | kept `location_freq` |
| Repeat requests close faster (E2) | repeat-request counts | 0.9247 (tiny gain) | **not added**: `location_freq` already captures it, and `predict.py` would need the full request history |
| Winter is slower (A7, C5) | NYC heat-season flag (Oct–May) | 0.9312 (worse) | **not added**: `month_sin/cos` already encode the season |
| Monthly volume is confounded (D4) | don't use monthly agency volume | — | not built |
| Drift over the year (C4) | retrain on the latest months | test R² 0.786 → 0.809 | done (notebooks 06–07) |
| DOB dates only (A9) | judge DOB on log / within-2× metrics, not exact hours | — | noted for evaluation |

The changes are marked in the code with an `EDA-DRIVEN CHANGE` comment that gives the reason and the
validation result.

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
| Workload (3) | agency_volume_prev_day, **agency_volume_prev_7d** (added after the EDA), complaint_volume_prev_7d | busier than usual → slower (EDA D3); **lagged** so they are known at creation time |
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

## 8. Step 4 – Baselines & linear models (notebook 04)

| Model | What it is | Test R² | Within 2× |
|---|---|---:|---:|
| Mean baseline | the training **mean** of log hours for every request (≈ 14 hours) | −0.002 | 15.0% |
| Median baseline | the training **median** of log hours for every request (≈ 7 hours) | −0.103 | 15.7% |
| Descriptor lookup | training mean per (complaint_type, descriptor), falling back to complaint type, then the global mean | 0.782 | 58.7% |
| Linear Regression | ordinary least squares on one-hot categoricals (incl. hour and day of week) + EDA interaction columns + standardized numerics: 2,485 columns | 0.787 | 59.2% |

**Why the mean and median baselines?** They use no features at all, so they show what "knowing nothing"
scores. R² ≈ 0 is by definition what predicting one constant gets (the median scores slightly below 0 on
R² because R² rewards the mean; the median has the smaller typical error, 7.1 h vs 13.3 h). Every real
model jumps from ~15% to ~60% of requests within 2×, so the features clearly carry the information.

**Interaction columns (added because of the EDA).** A linear model adds up one effect per column, so
it can't learn that "10 am" means something different for HPD than for NYPD, or that street conditions
close slower in the Bronx. The EDA showed exactly such patterns (sections B4, C2, C3), so Linear
Regression gets combined columns: agency × hour-block, agency × weekend, complaint type × borough and
complaint type × hour-block (combinations seen fewer than 100 times are dropped). Notebook 04 checks
them on the validation months: RMSE improves from 0.9693 without them to **0.9593** with them.

**Making plain Linear Regression work.** With every level of every categorical one-hot encoded, many
columns are perfectly redundant: e.g. community board determines borough. **303 of 2,485 columns** are
linear combinations of others. The first attempt with `sklearn.LinearRegression` ran for 8 minutes and gave
test R² = **−14,000**: the iterative solver produced huge coefficients that cancel out on training rows but
blow up on new combinations. The fix: compute the 2,485×2,485 **Gram matrix XᵀX** once (in float64;
float32 sums over 2.3M rows were not precise enough) and solve exactly:
`(XᵀX) β = Xᵀy` with a least-squares solver that returns the **minimum-norm** solution when columns
are redundant (what the pseudo-inverse gives): of all equally good answers, the one with the smallest
weights. The fit takes about 20 s on the full training set.

**Result:** once solved stably, Linear Regression reaches test R² **0.787**. It has the lowest median
error of the Jan–Aug models
(**5.49 h**), but only 59.2% of requests within 2×, close to the lookup table (58.7%). A linear model is
still mostly "add up an effect per category".

> Caution when reading the coefficients in the notebook: because complaint type and descriptor are
> nested, the effect of one category can be split between the two, so single coefficients should not
> be over-interpreted.

## 9. Step 5 – Tree-based models (notebook 05)

Tree models split the data with yes/no questions ("agency = HPD?", "hour < 8?"), so they learn
non-linear effects and the **interactions the EDA found** (hour × agency, complaint × borough)
automatically, with no one-hot encoding or scaling.

| Model | Setup | Tuning | Val RMSE | Test R² | Within 2× | Train time |
|---|---|---|---:|---:|---:|---:|
| Decision Tree | one tree, `min_samples_leaf=50` | depth from {8, 12, 16, 20, 25} on validation → **16** | 1.004 | 0.737 | 58.7% | 27 s |
| Random Forest | 60 trees, depth 24, 25% of rows per tree, 50% of features per split | fixed (compute budget) | 0.936 | 0.786 | 60.8% | 116 s |
| LightGBM | gradient boosting, 255 leaves, lr 0.08, 80% row/feature sampling, native categoricals | early stopping → **150 trees** | 0.921 | 0.786 | **61.3%** | 44 s |
| XGBoost | gradient boosting, depth 10, lr 0.08, native categoricals | early stopping → **74 trees** | 0.921 | **0.788** | 61.1% | 82 s |

![dt](reports/figures/model_14_decision_tree_depth.png)

**Decision Tree: overfitting in one picture.** As the tree gets deeper, training error keeps falling
(1.10 → 0.84) but validation error is lowest at depth 16 (1.004) and then rises. A single tree is the
only model **worse than the lookup table** (test R² 0.737 vs 0.782): one tree can represent only a
limited set of combinations, and the splits it learns on Jan–Aug are brittle on new months.

**Random Forest: averaging fixes most of it.** Averaging 60 trees, each trained on different rows and
features, cancels much of the single tree's overfitting: test R² jumps from 0.737 to 0.786. It is the
slowest tree model here (2 minutes) and needs a lot of memory for deep trees.

**LightGBM and XGBoost: boosting.** Trees are added one at a time, each fixing the errors left by the
previous ones. Both reach the same validation score (0.921, the best of the tree models). On the test
months XGBoost has a slightly lower RMSE (0.994 vs 0.998) and LightGBM slightly more predictions
within 2× (61.3% vs 61.1%). The difference is tiny; they are effectively tied.

**Why `predict.py` uses LightGBM** and not XGBoost:
* it trains about **2× faster** (44 s vs 82 s), which matters for retraining every month;
* its native categorical splits handle the high-cardinality columns (470 descriptors, 129 complaint
  types) well;
* it supports a **quantile objective**, used for the likely range in `predict.py`;
* after retraining on Jan–Oct it scores R² **0.809** (Section 10).

![lgb-curve](reports/figures/model_01_lightgbm_learning_curve.png)

![lgb-imp](reports/figures/model_02_lightgbm_feature_importance.png)

LightGBM relies mostly on **complaint_type (66% of gain)**, agency (8.4%), location_type (7.5%) and
descriptor (6.3%). Police precinct (2.0%) and ZIP (1.8%) are the strongest geographic inputs; the new
7-day agency workload is the strongest workload input (0.6%).

**Observation:** both boosters stopped early (LightGBM at 150 trees, XGBoost at 74), even with a
moderate learning rate. Validation error reached its minimum early because the validation months
behave differently from the training months: more training rounds fit Jan–Aug patterns that don't
carry over (EDA A7, C4).

## 10. Step 6 – Model comparison & error analysis (notebook 06)

One more model is added at the start of notebook 06:
* **LightGBM refit on Jan–Oct:** same settings, trained on train + validation with 1.25× the best
  number of trees (187), scored on Nov–Dec. This is what you would do before deploying, and it is
  the model `predict.py` uses.

### 10.1 Full results (test set, Nov–Dec 2025)

| Model | R² (log) | RMSE (log) | MAE (log) | MAE (hours) | Median AE (hours) | Within 2× | Val RMSE | Train time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM (refit Jan–Oct)** | **0.809** | **0.944** | **0.679** | **148.4** | 5.49 | **64.1%** | – | 48 s |
| XGBoost | 0.788 | 0.994 | 0.724 | 150.6 | 6.19 | 61.1% | **0.921** | 82 s |
| Linear Regression | 0.787 | 0.996 | 0.741 | 153.8 | **5.48** | 59.2% | 0.959 | 23 s |
| Random Forest | 0.786 | 0.998 | 0.730 | 152.9 | 6.43 | 60.8% | 0.936 | 116 s |
| LightGBM | 0.786 | 0.998 | 0.725 | 151.1 | 6.27 | 61.3% | **0.921** | 44 s |
| Descriptor lookup (baseline) | 0.782 | 1.007 | 0.747 | 155.2 | 5.95 | 58.7% | 0.990 | 0.1 s |
| Decision Tree | 0.737 | 1.108 | 0.798 | 158.5 | 7.70 | 58.7% | 1.004 | 27 s |
| Mean baseline | −0.002 | 2.161 | 1.829 | 200.2 | 13.33 | 15.0% | 2.188 | 0 s |
| Median baseline | −0.103 | 2.267 | 1.834 | 200.2 | 7.07 | 15.7% | 2.224 | 0 s |

(also saved as `reports/results/model_comparison.csv`)

![comparison](reports/figures/model_05_model_comparison.png)

How to read the ranking:
* **Three tiers.** (1) The constant baselines (R² ≈ 0, ~15% within 2×). (2) The descriptor lookup and the
  single Decision Tree (R² 0.74–0.78). (3) Every real model (R² 0.786–0.788), which are within 0.002 of
  each other.
* **Within the top tier, each model wins on a different metric:** XGBoost on RMSE, LightGBM on within 2×,
  Linear Regression on median error, LightGBM and XGBoost (tied) on validation RMSE.
* **The clear winner is the retrained LightGBM** (R² 0.809, 64.1% within 2×). It is the same algorithm,
  only trained on more recent months: a bigger gain than any change of algorithm.

![time](reports/figures/model_06_training_time.png)

### 10.2 Where is the best single model (XGBoost) right and wrong?
Notebook 06 analyses the single model with the lowest test RMSE among those trained on Jan–Aug, now
XGBoost.

![pred-vs-actual](reports/figures/model_07_best_pred_vs_actual.png)

Predictions follow the diagonal with clear clusters: short (≈1 h), ~1 day and weeks-to-months. Residuals
are centered on 0 (no overall bias) with a symmetric spread.

**By true closure time** (`reports/results/best_model_error_by_bucket.csv`):

| True closure time | Share of test | MAE log (XGBoost) | MAE log (lookup) | XGBoost within 2× |
|---|---:|---:|---:|---:|
| < 1 h | 20.4% | 0.75 | 0.76 | 57.9% |
| 1–24 h | 37.6% | 0.68 | 0.65 | 62.9% |
| 1–7 days | 27.3% | 0.61 | 0.64 | 69.9% |
| 1–4 weeks | 7.5% | 0.68 | 0.72 | 63.9% |
| > 4 weeks | 7.2% | **1.36** | 1.68 | **24.1%** |

The model is reliable for the ~93% of requests that close within 4 weeks (58–70% within 2×). **Very
long cases (> 4 weeks) are much harder**: only 24% are predicted within 2×, because nothing in the
creation-time data reveals that a case will get stuck (inspections, legal process, backlogs).

**By agency** (`reports/results/best_model_error_by_agency.csv`): compared with the lookup baseline,
XGBoost improves most for DHS (−31% MAE), DOT (−8%), DCWP (−8%), DEP (−7%), TLC (−7%) and DPR (−7%), and
HPD (−6%). It is slightly worse for NYPD (+2%) and DSNY (+6%), where closure is mostly decided by the
complaint type itself.

![agency-improvement](reports/figures/model_08_improvement_by_agency.png)

![calibration](reports/figures/model_09_calibration.png)

**Calibration:** for short requests (predicted under ~3 hours) and long ones (over ~1 day) the average
prediction matches the average actual time closely. In between, predictions of roughly 4–10 hours are
**too high on average**: many of those requests actually close within 2–4 hours. This is the gap between
the "same-day" and "multi-day" groups the EDA found (A1, A8). A two-stage model (first "same day or
not?", then hours) would target exactly this zone.

### 10.3 Feature-group ablation: does each group of features help?
The same LightGBM retrained **without** one feature group at a time (Jan–Aug training, early stopping
on Sep–Oct, scored on Nov–Dec). `reports/results/ablation_feature_groups.csv`:

| Variant | Features | Val RMSE | Test RMSE | Test within 2× | Test median error |
|---|---:|---:|---:|---:|---:|
| **All features** | 32 | **0.921** | 0.998 | **61.3%** | 6.27 h |
| without workload (historical volume) | 29 | 0.937 | 1.008 | 61.1% | 6.77 h |
| without geography | 23 | 0.942 | 0.992 | 60.0% | 5.48 h |
| without time | 19 | 0.923 | 0.982 | 61.1% | 6.06 h |
| request type only | 7 | 0.970 | 0.997 | 59.5% | 5.80 h |

![ablation](reports/figures/model_10_ablation.png)

* **Workload features help on every check**: removing them makes validation RMSE (+1.8%), test RMSE
  (+1.0%) and the median error (+0.5 h) worse.
* **Geography and time help on validation and on within-2×**, but on the winter test months the model
  *without* them has a slightly lower RMSE. Location and time patterns learned from Jan–Aug carry over
  only partly to Nov–Dec (distribution shift, EDA A7/C4). The variants were **not** re-selected based
  on these test results, because choosing features on the test set would make the test score optimistic.
* The request type alone (7 columns) already reaches test R² 0.787, which again shows that *what* is
  reported is the main driver.

### 10.4 Which features push closure time longer or shorter? (SHAP)
LightGBM splits each prediction into contributions per feature (SHAP values) on the log scale:
+0.69 ≈ "2× longer", −0.69 ≈ "2× shorter". Final model, 20,000 random Nov–Dec requests.

![shap](reports/figures/model_11_shap_importance.png)

![shap-direction](reports/figures/model_12_shap_direction.png)

| Direction | Feature / value | Average effect |
|---|---|---|
| **Shorter** | complaint type: Vendor Enforcement, noise complaints (commercial, street, vehicle, residential), Illegal Parking | ×0.24 to ×0.34 (3–4× faster than average) |
| **Shorter** | agency NYPD | ×0.69 |
| **Shorter** | repeat hotspot location (high `location_freq`) | ×0.82 |
| **Longer** | complaint type: housing repairs (Plumbing, Door/Window, Unsanitary, Water Leak, Appliance, Elevator) | ×8 to ×10 |
| **Longer** | agencies DHS, DOHMH, DOT, TLC, DOB (on top of the complaint type) | ×1.45 to ×1.76 |
| **Longer** | first request from a location (no history) | ×1.08 |
| **Longer** | high recent volume for the complaint type | up to ×1.05 |

Average impact (mean |SHAP|, log hours): complaint_type **1.17**, agency 0.34, location_type 0.15,
descriptor 0.12, police_precinct 0.09, location_freq 0.07, descriptor_2 0.07, agency_volume_prev_7d
0.05, ZIP 0.04, community board 0.04, month (sin/cos) 0.03 each. Once the request type is known,
the hour of day changes the prediction by only about ±2%.

### 10.5 Does performance differ across complaint categories and areas?
Final model vs the lookup baseline on Nov–Dec (`reports/results/final_model_by_*.csv`):

![segments](reports/figures/model_13_performance_by_segment.png)

* **By complaint type: very different** (45 types with ≥ 2,000 test requests). Within 2× ranges from
  **96% (Food Establishment)**, 83–85% (Vendor Enforcement, noise complaints), 80% (Lead) and 75%
  (HEAT/HOT WATER, Illegal Parking) down to **22% (Graffiti)**, 26% (Elevator) and 27% (Water System). Housing repairs (Plumbing, Door/Window, Unsanitary) sit at 35–38%: these are the slow,
  variable cases. The biggest gain over the baseline is **Encampment** (23% → 68% within 2×); the model
  is worse than the baseline for **Snow or Ice** (82% → 74%), a seasonal complaint barely seen in the
  training months. The model also trails the baseline slightly on several housing complaints
  (Water Leak, Appliance, Door/Window: 1–3 points).
* **By borough: moderately different.** Manhattan 66.5%, Queens 65.6%, Brooklyn 65.1%, Staten Island
  64.2%, **Bronx 60.2%**. The Bronx is hardest, consistent with the EDA (more unusually long requests,
  the large noise hotspot).
* **By community board:** 62 boards range from **47% (Brooklyn 15)** to 78% (Brooklyn 02), median 65.5%.
  Brooklyn 15, the board the EDA flagged for unusually slow parking complaints, has the largest gap
  below the lookup baseline (47% vs 53%); four other boards (Bronx 10 and 11, Queens 10, Manhattan 12)
  are 1–4 points below it.

## 11. Answers to the research questions

**1. Can we predict administrative closure duration using information available when a 311 request is
submitted?**
**Yes, to a useful but limited degree.** Using only creation-time information, the final model explains
**81% of the variance of log closure time** (R² 0.809), puts **64%** of Nov–Dec requests within 2× of the
true time, and has a median error of **5.5 hours**. It is reliable for the 93% of requests that close
within 4 weeks (58–70% within 2×) but not for the slowest 7% (24% within 2×): whether a case gets stuck
(inspections, legal steps, backlogs) is not known at submission.
*Example:* a heat complaint for a whole Bronx building filed on 2 Dec at 8:30 am → predicted **2.5
days**, likely range 8.6 hours – 3.9 days.

**2. Which machine learning model performs best?**
**LightGBM retrained on Jan–Oct** (test R² 0.809, RMSE 0.944, 64.1% within 2×, median error 5.49 h).
Of the 8 models trained on the same months (Jan–Aug):

| Tier | Models | Test R² |
|---|---|---:|
| Top, essentially tied | XGBoost 0.788 · Linear Regression 0.787 · Random Forest, LightGBM 0.786 | 0.786–0.788 |
| Middle | Descriptor lookup 0.782 · Decision Tree 0.737 | 0.74–0.78 |
| Floor | Mean baseline −0.002 · Median baseline −0.103 | ≈ 0 |

Inside the top tier the differences are tiny (≤ 0.002 R²), and each model wins on a different metric:
XGBoost on RMSE, LightGBM on within 2× (61.3%), Linear Regression on median error (5.48 h). A single Decision Tree is
worse than the simple lookup because it overfits. The clearest gain came from **retraining on recent
months** (0.786 → 0.809), not from the choice of algorithm. LightGBM is used for predictions because it
is the most accurate after the refit, trains in under a minute (2× faster than XGBoost) and provides prediction ranges.

**3. Does historical request volume improve prediction accuracy?**
**Yes, modestly but consistently.** Removing the three workload features makes LightGBM worse on every
check: validation RMSE 0.921 → 0.937, test RMSE 0.998 → 1.008, median error 6.27 → 6.77 h. The EDA shows
why: when a complaint type is busier than its normal level, its requests close **8–11% slower** (D3),
especially heat complaints. The 7-day agency workload, added because of the EDA, is the most important
workload feature (8th of 32 in SHAP impact). But monthly agency volume is misleading (Simpson's paradox,
D4), so volume only helps **together with** the complaint type.

**4. Does geographic information improve predictions?**
**Somewhat, and it is not stable across seasons.** The EDA shows real local effects beyond complaint
mix: the Bronx is 11% slower for the same complaints, ZIP codes range from −21% to +20%, and Brooklyn
Community Board 15 is slow for parking complaints (B2–B6); ZIP adds +0.032 R² on top of the complaint
(E1). In the models, geography improves validation RMSE (0.942 → 0.921) and the share within 2× on the
test months (60.0% → 61.3%), and police precinct and ZIP are the strongest geographic features. But on
the winter test months the RMSE without geography is slightly lower (0.992 vs 0.998), so location
patterns learned in Jan–Aug carry over only partly. Conclusion: keep it, but expect a small effect, and
retrain regularly.

**5. Which features contribute most to longer or shorter administrative closure durations?**
By far the **complaint type** (mean SHAP impact 1.17, 66% of LightGBM's gain), then **agency** (0.34),
**location type** (0.15) and **descriptor** (0.12); then police precinct, location frequency, the 7-day
agency workload, ZIP and community board.
* **Shorter:** noise complaints, illegal parking and vendor enforcement (3–4× faster than average),
  NYPD as the agency, and repeat hotspot locations (×0.82).
* **Longer:** housing repair complaints (Plumbing, Door/Window, Unsanitary Condition, Water Leak,
  Elevator: 8–10× longer), agencies DHS, DOHMH, DOT, TLC and DOB, first-time locations (×1.08) and busy
  periods for the complaint type (up to ×1.05).
* Time of day matters much less once the request type is known (±2%), even though raw medians range
  from 1.7 h to 25.8 h by hour (EDA C1/C2: that difference is mostly *which agency* is called).

**6. Does model performance differ across complaint categories and geographic areas?**
**Yes, strongly by complaint type and moderately by area** (Section 10.5). Within 2× ranges from 96%
(Food Establishment), 83–85% (noise, vendor enforcement) and 75% (heat complaints, illegal parking) to 22%
(Graffiti) and 26% (Elevator); housing repairs are around 34–38%. By borough it ranges from 60% (Bronx) to 66.5% (Manhattan); by community board from
47% (Brooklyn 15) to 78% (Brooklyn 02). Errors are largest where the EDA found unusual local behaviour
(Bronx, Brooklyn CB15) and for complaint types with long, variable tails.

**7. Why is EDA important; does it help the later steps? How?**
Yes. EDA is where you learn what the data *means* before asking a model to learn it. In this project it
directly shaped every later step:
* **Target and metrics:** the extreme skew (median 7 h, mean 191 h) led to the log target and to
  reporting median error and within-2× instead of only mean errors (A1).
* **Split and retraining:** the strong seasonality and DOT's drift (A7, C4) explained why test scores
  are lower than validation, and led to retraining on recent months, the single biggest improvement
  (R² 0.786 → 0.809).
* **Features:** the EDA justified the workload features (D3) and added the 7-day agency workload, added
  interaction columns to Linear Regression (B4, C2, C3; RMSE 0.9693 → 0.9593), kept geography (B2–B6, E1), led to
  the hotspot feature (B8), and **avoided three traps**: the raw month number, a heat-season flag that
  hurt, and monthly volume, which is confounded (D4).
* **Data quality:** it revealed that DOB records only closure dates (A9) and that agencies close in
  daily batches (A8), so part of the error is administrative timing that no model can remove.
* **Expectations:** the descriptor lookup reaching R² 0.78 (E1) set the bar and explained why all
  models end up close together.
* **Honest interpretation:** the complaint-mix-adjusted views showed that most raw "borough",
  "channel" and "hour" differences are really complaint mix, which prevents wrong conclusions in the
  presentation.

**8. Can we determine from the EDA which models would be better to use?**
**Partly. The EDA narrows the choice and sets expectations, but it can't pick the winner.**
* It showed **non-linear patterns and interactions** (multiple peaks per agency, hour effects that
  differ by agency, complaint × borough effects) → plain linear models would be limited, so tree models were
  worth trying, and Linear Regression needed interaction columns.
* It showed that most signal sits in **high-cardinality categorical columns** → models with native
  categorical handling (LightGBM, XGBoost) are a natural fit.
* It showed a **strong single-column baseline** (R² 0.78) → expect only modest gains from complex
  models, which is what happened (0.786–0.809).
* It showed **seasonality and drift** → model choice matters less than training on recent data.
* What it can't tell: that Linear Regression with interactions, Random Forest, LightGBM and XGBoost
  would end up tied on the Jan–Aug window, or that a single Decision Tree would fall below the
  lookup table, or that LightGBM would win after the refit. That required testing all of them on
  held-out months.

**Which model to use in practice?**
* **Deployment:** LightGBM retrained on the most recent data (monthly), as in `predict.py`. Best
  accuracy, under a minute to train, prediction ranges and feature explanations.
* **Simple and explainable:** Linear Regression with interactions or even the descriptor lookup table are within
  2–3 R² points and easy to explain to non-technical stakeholders.
* **Avoid** a single Decision Tree (overfits, worse than the lookup) and the constant mean/median
  baselines (R² ≈ 0). Random Forest and XGBoost match LightGBM but are slower to train and retrain.

## 12. Limitations & future work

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
  would likely add a little.

## 13. Metric glossary

| Metric | Meaning |
|---|---|
| **R² (log)** | share of variance of `log1p(hours)` explained; 1 = perfect, 0 = as good as predicting the mean |
| **RMSE (log)** | root mean squared error on the log scale. The quantity all models optimise. RMSE 1.0 ≈ typical miss by a factor of ~2.7 |
| **MAE (log)** | mean absolute error on the log scale; less sensitive to outliers |
| **MAE (hours)** | mean absolute error in hours; dominated by the few months-long cases |
| **Median AE (hours)** | typical miss in hours for a typical request |
| **Within 2×** | % of requests whose prediction is between half and double the true closure time; the most intuitive accuracy measure here |

## 14. Data science concepts used in this project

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
| **Confounding & mix adjustment** | A third factor drives both things being compared; compare like with like to remove it | Raw borough/channel/hour differences shrink once each request is compared with the *same complaint* citywide (EDA B2, B7, C2) |
| **Simpson's paradox** | A trend in aggregated data reverses inside the groups | Busier months look *faster* for HPD (ρ = −0.77), but within a complaint type busier = slower (EDA D3, D4) |

### Feature engineering
| Concept | What it means | In this project |
|---|---|---|
| **Feature engineering** | Create informative inputs from raw columns | 32 features: time, workload, location, categories |
| **Categorical encoding** | Turn text categories into numbers a model can use | **One-hot** for Linear Regression; **integer codes** for LightGBM and XGBoost |
| **High cardinality & rare-level grouping** | Columns with many distinct values; rare levels are merged to avoid fitting noise | Levels seen < 100 times → `"Other"` |
| **Cyclical encoding** | Represent hour/day/month with sin and cos so the end wraps to the start | 23:00 sits next to 00:00, December next to January |
| **Lag features** | Use past values of a time series as inputs | Agency requests yesterday and in the last 7 days; complaint-type requests in the last 7 days |
| **Interaction features** | A column that combines two others, so a linear model can learn "A matters differently depending on B" | Linear Regression columns like `HPD × morning`, `Street Condition × BRONX` (RMSE 0.9693 → 0.9593) |
| **Standardization** | Rescale numbers to mean 0 and standard deviation 1 | Numeric inputs for Linear Regression |
| **Fit on training data only** | Learn encoders, scalers and counts from training rows only, then apply them to new data | Category lists, scaling, borough centres and location counts all come from Jan–Aug |

### Evaluation design
| Concept | What it means | In this project |
|---|---|---|
| **Train / validation / test split** | Train on one part, tune on a second, report on a third that is never used for decisions | Train Jan–Aug, validation Sep–Oct, test Nov–Dec |
| **Time-based split** | For time-ordered data, train on the past and test on the future instead of splitting at random | Prevents the model from seeing December patterns while predicting December |
| **Baseline** | A simple reference model every real model must beat | Mean and median baselines (R² ≈ 0) as the floor; descriptor lookup table (R² 0.782) as the strong bar |
| **Hyper-parameter tuning** | Choose settings (not learned from data) using the validation set | Decision Tree depth (16); LightGBM/XGBoost number of trees |
| **Early stopping** | Stop training when validation error stops improving | LightGBM stopped at 150 trees, XGBoost at 74 |
| **Overfitting vs underfitting** | Overfitting = memorizing training data (training error ≪ validation error); underfitting = too simple to capture the patterns | Decision Tree: training error keeps falling with depth while validation error rises after depth 16 (test R² 0.737, below the lookup); learning curves in notebooks 05 and 06 |
| **Distribution shift (concept drift)** | Data at prediction time differs from training data | Every model scored worse on winter test months than on Sep–Oct; retraining on Jan–Oct fixed part of it |
| **Retraining / recency** | Refit on the latest data before deploying | LightGBM refit on Jan–Oct: R² 0.786 → 0.809 |

### Models
| Concept | What it means | In this project |
|---|---|---|
| **Linear regression** | Prediction = weighted sum of features | Linear Regression on 2,485 one-hot, interaction and numeric columns |
| **Multicollinearity** | Some features are (near-)linear combinations of others, so plain least squares is unstable | 303 of 2,485 columns redundant; plain linear regression gave R² −14,000 before the fix |
| **Normal equations / Gram matrix** | Solve least squares exactly via `(XᵀX)β = Xᵀy` (minimum-norm solution) | Linear Regression solved exactly in seconds on 2.3M rows |
| **Decision trees** | Split data with yes/no questions; each leaf predicts an average | Decision Tree model (depth 16, R² 0.737); building block of Random Forest, LightGBM and XGBoost |
| **Bagging / Random Forest** | Train many trees on random samples of rows and features and average them; averaging cancels much of each tree's overfitting | Random Forest of 60 trees: R² 0.786 vs 0.737 for one tree |
| **Gradient boosting** | Add trees one at a time; each new tree corrects the errors of the previous ones | LightGBM (150 trees with 255 leaves each) and XGBoost (74 trees of depth 10) |
| **Native categorical splits** | A tree splits on groups of category levels directly instead of one-hot columns | LightGBM handles 470 descriptors without one-hot encoding |
| **Quantile regression** | Predict a percentile instead of the average | 10th and 90th percentile LightGBM models give the "likely range" in `predict.py` |
| **Regularization** | Techniques that reduce overfitting | Minimum-norm least squares; Decision Tree depth limit and min leaf size; LightGBM/XGBoost L2, row/feature sampling and min leaf size |

### Metrics and interpretation
| Concept | What it means | In this project |
|---|---|---|
| **R², RMSE, MAE, median absolute error** | Variance explained; typical error with big errors penalized (RMSE) or not (MAE) | See the [metric glossary](#13-metric-glossary) |
| **Within-2× accuracy** | Share of predictions between half and double the true value; easy to explain | Best model: 64.1% |
| **Ablation study** | Remove one group of inputs, retrain, and measure how much worse the model gets | Without workload features test RMSE +1.0%; without geography within-2× drops 61.3% → 60.0% (Section 10.3) |
| **SHAP values** | Split each prediction into a contribution per feature, with a direction (+ longer / − shorter) | Housing repairs ×8–10 longer, noise ×0.3 shorter, NYPD ×0.69 (Section 10.4) |
| **Feature importance (gain)** | How much each feature reduced the loss inside the trees | complaint_type 66%, agency 8.4%, location_type 7.5%, descriptor 6.3%; SHAP gives the direction (Section 10.4) |
| **Residual analysis** | Look at prediction errors to find where the model fails | Errors by closure-time bucket and by agency; > 4-week cases are hard (24% within 2×) |
| **Calibration** | Whether predicted values match actual values on average across the range | Calibration plot close to the diagonal |
| **Prediction intervals & coverage** | A range that should contain the true value a given % of the time; coverage checks it | 10–90% range covers 72% on Nov–Dec (target 80%) |
| **Irreducible error** | Variation the available features can't explain | Why all models land near R² 0.78–0.81 |

### Engineering practice
| Concept | What it means | In this project |
|---|---|---|
| **Reproducibility** | Same data + code → same results | Fixed random seeds; `scripts/run_all.sh`; notebooks saved with outputs |
| **Train/serve consistency** | Features at prediction time must be computed exactly as in training | `src/predictor.py` rebuilds the notebook-03 features; notebook 07 checks 0 difference |
| **Model persistence** | Save trained models and preprocessing artifacts to reuse later | `models/final/`: 3 LightGBM models + lookup tables |
| **Testing** | Automated checks that the code behaves as expected | `tests/test_predict.py`: 6 tests |

### Concepts explained with analogies and examples

Each concept follows the same pattern:
* **What it is:** a one-line definition.
* **Analogy:** an everyday situation, and **how it maps** to the concept.
* **In this project:** what we actually did, explained step by step with real numbers.

---

#### 1. Supervised learning
**What it is:** the model learns from past examples where the right answer is already known, then
predicts the answer for new examples.

**Analogy:** a new 311 dispatcher reads 1,000 old tickets. Each ticket shows the complaint and how long
it took to close. After a while she notices "noise complaints close in about an hour, heating problems
take about two days". When a new ticket arrives, she can guess.
**How it maps:** old tickets = training data · how long they took = the label · her rule of thumb =
the model · the guess for a new ticket = the prediction.

**In this project:**
1. Training data: 2,276,698 requests from Jan–Aug 2025, each with its real closure time.
2. The model looks for patterns linking request details (agency, complaint, time, place) to hours.
3. It is then given Nov–Dec requests *without* their closure time and predicts it.
4. We compare those predictions with what really happened to measure accuracy.

---

#### 2. Regression vs classification
**What it is:** classification predicts a category (yes/no, A/B/C); regression predicts a number.

**Analogy:** a weather app can say "Will it rain? Yes" (classification) or "12 mm of rain"
(regression). With "yes" you don't know if you need an umbrella or a boat; "12 mm" tells you.
**How it maps:** "yes/no" = the original "closed within 7 days?" question · "12 mm" = predicting the
exact number of hours.

**In this project:**
* The first plan was classification: "Will this request take more than 7 days?"
* Problem: a request closed in **8 days** and one closed in **8 months** both become "yes"; the
  difference is lost.
* We switched to regression: predict the hours. Example: a Bronx heat complaint → **36.8 hours**;
  a late-night Brooklyn noise complaint → **1.1 hours**.
* If someone still wants the yes/no answer, check whether the predicted hours exceed 168 (7 days).

---

#### 3. Data leakage
**What it is:** accidentally training with information that won't exist when you make a real
prediction. Scores look great in testing but the model fails in real use.

**Analogy:** a student practises with a textbook where the answers are printed next to each
question. He scores 100% on practice. In the real exam the answers aren't there, and he fails.
**How it maps:** the printed answers = a column that already contains the outcome · the practice
score = the inflated test score · the real exam = predicting a brand-new request.

**In this project:**
* The raw data has `resolution_description`, e.g. *"The Police Department responded to the complaint
  and took action to fix the condition."*
* That text is written **when the request is closed**. A new request doesn't have it yet.
* If the model used it, it would "know" the request is closed and look very accurate — but on a new
  request that field is empty, so the model would be useless.
* So it was removed, along with `resolution_action_updated_date`. The workload features also use only
  **yesterday's** counts, never today's.

---

#### 4. Censoring
**What it is:** for some records the final answer isn't known yet when the data is collected.

**Analogy:** you want the average marathon finishing time, but you check the results while the race is
still going. Fast runners have times; slow runners are still running. If you average only the finished
runners, you think the race is faster than it really is.
**How it maps:** finished runners = closed requests · runners still on the course = open requests ·
checking results early = downloading the data in October 2026.

**In this project:**
1. 58,504 requests were still open at download, so their closure time is unknown → excluded.
2. A January request had ~650 days to close before download; a 31 December request only ~290 days.
3. Without a fix, December could look faster just because it had less time.
4. Fix: every request is limited to **270 days** (only 0.6% of rows were above that), so every month
   is measured over the same window.

---

#### 5. Log transform
**What it is:** replace a number x with log(1 + x). It compresses large values so very big and very
small numbers can be compared fairly.

**Analogy:** the Richter scale for earthquakes. Each step up means about 10× more shaking. Without it,
a tiny tremor and a huge quake would be impossible to show on one chart.
**How it maps:** closure times from minutes to months = earthquake sizes · log hours = the Richter
number.

**In this project:**
* Closure times: median **7.1 hours**, but 1% of requests take more than **3,673 hours (~5 months)**.
* With raw hours, one 3,000-hour mistake outweighs hundreds of good guesses, so the model would focus
  on the rare long cases.
* After the log transform: 1 hour → **0.69**, 1 day → **3.22**, 1 month → **6.58**. The gap between
  "1 hour" and "1 day" now counts as much as the gap between "1 day" and "1 month".
* The model predicts the log value; we convert back to hours for the output.

---

#### 6. Median vs mean
**What it is:** the mean is the average; the median is the middle value when everything is sorted.
The median is not pulled around by a few extreme values.

**Analogy:** nine people in a café each earn $50,000. A billionaire walks in. The **mean** income
jumps to over $100 million; the **median** is still $50,000. The median still describes the typical
person in the café.
**How it maps:** the nine people = most requests · the billionaire = the few requests that take months.

**In this project:**
* NYPD requests: **median 1.3 hours**, **mean 3.0 hours**.
* Most NYPD requests close in about an hour; a few take much longer and pull the mean up.
* That's why the EDA charts show medians, and why we report "median absolute error" (5.5 hours for
  the best model) alongside the mean error (149 hours, inflated by long cases).

---

#### 7. Missing-value imputation
**What it is:** filling empty values with a sensible estimate, often with a flag saying "this was
filled in".

**Analogy:** a delivery form has the street number missing but says "Brooklyn". The courier can still
take the parcel to the Brooklyn depot and write "exact address unknown" on it.
**How it maps:** missing street number = missing coordinates · Brooklyn depot = the borough's central
point · the note = the `latlon_missing` flag.

**In this project:**
* 1.4% of requests have no latitude/longitude.
* We fill them with the median coordinates of the request's borough (calculated from training data).
* We add `latlon_missing = 1`, so the model knows the location is approximate and doesn't trust it as
  much.
* Missing categories become `"Unknown"`, because "no location type given" can itself be informative.

---

#### 8. Feature engineering
**What it is:** turning raw data into inputs (features) that make patterns easier for the model to see.

**Analogy:** a doctor doesn't just write "patient came in at 8:30 on Tuesday". She records the useful
facts: temperature, blood pressure, age, symptoms. Same visit, but now there's something to diagnose
with.
**How it maps:** the raw visit = the raw request row · the measurements = the engineered features.

**In this project**, one raw timestamp `2025-12-02 08:30:15` becomes several features:

| Feature | Value | Why it helps |
|---|---|---|
| hour | 8 | early-morning requests behave differently from night ones |
| day of week | Tuesday | weekdays vs weekends |
| business hours | no (starts at 9) | offices may not have opened yet |
| holiday | no | staffing is lower on holidays |
| month (sin/cos) | winter | heating season |
| HPD requests yesterday | e.g. ~4,000 | a busy agency is slower |

---

#### 9. Categorical encoding (one-hot and codes)
**What it is:** models need numbers, so text categories (like "HPD" or "Noise - Residential") have to
be converted.

**Analogy:** two ways to describe someone's home city on a form:
1. **One-hot:** a long checklist of every city with one box ticked.
2. **Codes:** "city #57" from a numbered list.

**How it maps:** each method = one way our models read categories.

**In this project:**
* **Linear Regression** gets the checklist: one 0/1 column per category value (plus interaction columns), 2,485 columns in total. A heat
  complaint has a 1 in the "HEAT/HOT WATER" column and 0 everywhere else.
* **LightGBM** and **XGBoost** get the number (e.g. complaint type #47) and work out by themselves
  which groups of numbers behave alike.

---

#### 10. Rare-level grouping
**What it is:** category values that appear only a few times are merged into one "Other" group.

**Analogy:** in a class election, 3 candidates get most of the votes and 10 others get 1–2 votes each.
The results list "Other: 15 votes" rather than ten tiny entries, because 1 vote says nothing reliable.
**How it maps:** candidates with 1–2 votes = rare categories · "Other" = the merged group.

**In this project:**
* Any category value seen fewer than **100 times** in Jan–Aug becomes `"Other"`.
* Example: if a complaint type appears 12 times, the model would "learn" from just those 12 requests,
  which is mostly noise.
* New values that appear only in Nov–Dec (or typos in `predict.py` input) are also sent to "Other".

---

#### 11. Cyclical (sin/cos) encoding
**What it is:** representing hour, weekday or month as a point on a circle, so the end connects back
to the start.

**Analogy:** a clock face. As plain numbers, 23 and 0 look far apart (23 − 0 = 23). On a clock, 11 pm
and midnight are right next to each other.
**How it maps:** the clock face = the sin/cos pair · position on the dial = the feature value.

**In this project:**
* Hour 23 and hour 0 become nearly the same pair of numbers, so the model knows late-night requests
  behave alike.
* For months, **December sits next to January**. Since we train on Jan–Aug and test on Nov–Dec, this
  lets winter patterns learned in January and February carry over to the winter test months.

---

#### 12. Lag features
**What it is:** using past values (yesterday, last week) as inputs, because those are known when a new
request arrives.

**Analogy:** to guess today's wait at the DMV, you check how long the line was **yesterday**. You can't
use today's final count, because the day isn't over yet.
**How it maps:** yesterday's line = yesterday's request count · today's final count = information from
the future (leakage).

**In this project:**
* `agency_volume_prev_day`: how many requests the same agency received **yesterday**.
* `complaint_volume_prev_7d`: requests of the same complaint type in the **previous 7 days**.
* Example: a heat complaint on 2 Dec uses HPD's count from 1 Dec and heat complaints from 25 Nov–1 Dec.
  A busy week usually means slower closures.

---

#### 13. Train / validation / test split
**What it is:** split data into three parts: one to learn from, one to make choices with, one to
measure the final result.

**Analogy:** school. You learn from **homework**; you take **practice exams** to decide what to study
more; you sit the **final exam** once. If you saw the final beforehand, your grade wouldn't mean much.
**How it maps:** homework = training data · practice exams = validation · final exam = test.

**In this project:**

| Part | Months | Rows | Used for |
|---|---|---:|---|
| Train | Jan–Aug | 2,276,698 | learning patterns |
| Validation | Sep–Oct | 613,161 | choices like the Decision Tree's depth, LightGBM's number of trees |
| Test | Nov–Dec | 621,094 | scored **once** at the end |

---

#### 14. Time-based split
**What it is:** for data that happens over time, train on the past and test on the future (not a
random mix).

**Analogy:** testing a stock-trading strategy. If you build it using prices from all of 2025 and then
"test" it on random 2025 days, you've already seen the future. A fair test uses only days *after* the
ones you built it on.
**How it maps:** building the strategy = training · later days = the test months.

**In this project:**
* A random split would put some December requests in training and others in testing. The model would
  already know December's patterns (e.g. heating season) and score unrealistically well.
* Training only on Jan–Aug and testing on Nov–Dec mimics real use: the model predicts requests that
  happen after everything it learned from.

---

#### 15. Baseline
**What it is:** a very simple method used as a reference. A complex model is only worth it if it
clearly beats the baseline.

**Analogy:** before paying for a fancy GPS, check how well "ask a local" works. If the GPS gets you
there no faster, it isn't worth the money.
**How it maps:** asking a local = the simple lookup table · the GPS = machine-learning models.

**In this project** there are three baselines:
* **Mean / median baseline:** one number for every request (about 14 h / 7 h). They score R² ≈ 0 and
  only ~15% within 2×: the "knows nothing" floor.
* **Descriptor lookup:** "predict the average closure time of past requests with the same complaint
  type and descriptor". Example: past "HEAT/HOT WATER – ENTIRE BUILDING" requests → predict their average.
* It already reaches **R² 0.782** and **58.7% within 2×**.
* The best model reaches **0.809** and **64.1%**: a real but modest gain, which shows how much the
  request type alone determines closure time.

---

#### 16. Overfitting and early stopping
**What it is:** overfitting = the model memorizes training data instead of learning general patterns.
Early stopping = stop training when results on unseen data stop improving.

**Analogy:** a student memorizes last year's exam answers word for word. On last year's exam: 100%.
On this year's (different questions): poor. A good teacher watches the practice-test scores and says
"stop cramming — you're getting worse, not better."
**How it maps:** last year's exam = training data · this year's exam = validation data · the teacher =
early stopping.

**In this project:**
* LightGBM added trees one at a time and checked Sep–Oct after each one. It stopped at **150** trees
  (XGBoost at 74), because more trees fitted Jan–Aug better but Sep–Oct worse.
* The **Decision Tree** shows overfitting most clearly: deeper trees keep lowering the training error
  (1.10 → 0.84), but validation error is best at depth 16 and then rises. Even at its best depth, a
  single tree (R² 0.737) is worse than the simple lookup table.

---

#### 17. Regularization
**What it is:** limits that stop a model from relying too heavily on any single input or growing too
complicated, keeping it simple and stable.

**Analogy:** planning a trip with a budget limit. Without a limit you might spend everything on one
hotel; with a limit the spending stays balanced across the whole trip.
**How it maps:** the budget = the limit on the model · how much you spend on each item = the model's
weight for each feature (or how detailed each tree gets).

**In this project:**
* Plain linear regression had no limit. Because many columns repeated each other (see 18), it gave some
  columns huge positive weights and others huge negative ones that cancelled out on training data.
* On new data they didn't cancel: test **R² = −14,000** (predictions like 10¹⁰⁰ hours).
* The fix was to pick, out of all equally good answers, the one with the **smallest weights** (the
  minimum-norm solution). Same data, test **R² = 0.787**.
* The tree models have their own limits: the Decision Tree's depth and minimum leaf size, and
  LightGBM/XGBoost's minimum rows per leaf, row/feature sampling and L2 penalty.

---

#### 18. Multicollinearity
**What it is:** some inputs carry the same information as others, so the model can't tell which one
deserves the credit.

**Analogy:** two witnesses who always tell exactly the same story. The judge can't tell who actually saw
what — any split of credit between them explains the story equally well.
**How it maps:** the two witnesses = two columns with the same information · the judge = the model
deciding each column's weight.

**In this project:**
* `community_board = "12 BRONX"` already tells you `borough = "BRONX"`.
* With one-hot encoding, **155 of 1,499 columns** were exact combinations of other columns (303 of 2,485
  in the final Linear Regression with interaction columns).
* That's why plain linear regression broke (see 17) and why individual Linear Regression weights shouldn't be read
  too literally.

---

#### 19. Gradient boosting (LightGBM)
**What it is:** build many small decision trees one after another; each new tree corrects the errors
the previous trees still make. The prediction is the sum of all trees.

**Analogy:** an essay goes through a chain of editors. The first fixes the biggest problems. The second
reads the result and fixes what's still wrong. The tenth only touches small details. Together they
produce a polished essay no single editor could.
**How it maps:** each editor = one tree · remaining mistakes = errors left for the next tree.

**In this project:**
1. Tree 1 learns big patterns: "NYPD requests are fast, HPD requests are slow".
2. Later trees fix what's left, e.g. "HPD heat complaints on winter mornings take longer than the
   average HPD request".
3. After **150 trees**, the sum gives the final prediction (187 trees in the final Jan–Oct model).
4. A tree "question" looks like: *agency = HPD?* → *complaint = HEAT/HOT WATER?* → *hour < 9?* →
   predict a value.

---

#### 20. Quantile regression (likely range)
**What it is:** instead of predicting only the typical value, also predict a low and a high value that
should contain most real outcomes.

**Analogy:** a food-delivery app says "arriving between 7:10 and 7:40" instead of just "7:25". The
range is more honest, because traffic is unpredictable.
**How it maps:** "7:25" = the median prediction · "7:10–7:40" = the 10th–90th percentile range.

**In this project:**
* Three LightGBM models: one for the median, one for the **10th percentile** and one for the
  **90th percentile**.
* Example: Bronx heat complaint → **2.5 days**, likely between **8.6 hours and 3.9 days**.
* Meaning: about 10% of similar requests close faster than 8.6 h, and about 10% take longer than
  3.9 days.
* Check: on Nov–Dec, the real time fell inside the range **72%** of the time (target 80%), so the range
  is a bit too narrow for winter.

---

#### 21. Distribution shift (concept drift)
**What it is:** the data the model is used on looks different from the data it learned from, so
accuracy drops.

**Analogy:** a lifeguard trained only on summer beaches takes a job at a ski resort. Their experience
partly transfers, but the conditions are different.
**How it maps:** summer beach = training months · ski resort = winter test months.

**In this project:**
* Heat/hot-water complaints are **~1%** of requests in summer but **~16–20%** in winter, and they are
  slow (HPD).
* Median closure time: **4.5 hours** in Sep–Oct vs **10.5 hours** in Nov–Dec.
* Every model scored worse on Nov–Dec than on Sep–Oct; e.g. LightGBM's error rose from 0.921 to
  0.998.

---

#### 22. Retraining on recent data
**What it is:** refitting the model with the newest data before using it.

**Analogy:** updating your phone's map app so it knows about this month's road closures. An old map
still works for most roads but misses the latest changes.
**How it maps:** the old map = a model trained on Jan–Aug · the update = retraining on Jan–Oct.

**In this project:**
* Same LightGBM, same settings; only the training data changed from Jan–Aug to Jan–Oct.
* Test R²: **0.786 → 0.809**; within 2×: **61.3% → 64.1%**.
* This was a bigger gain than switching to any other algorithm, which is why `predict.py` uses the
  retrained model and why it should be retrained regularly.

---

#### 23. Evaluation metrics (R², RMSE, within 2×)
**What it is:** numbers that summarize how good the predictions are.

**Analogy:** grading a weather forecaster three ways:
* **R²:** how much of the day-to-day change in weather they explained (1 = all of it, 0 = no better
  than always saying "average weather").
* **RMSE:** their typical miss, where one big miss counts extra.
* **Within 2×:** how often they were "close enough".

**In this project:**
* **R² 0.809:** the model explains about 81% of the variation in (log) closure time.
* **RMSE 0.944** on the log scale: a typical miss of about a factor of 2.6.
* **Within 2× = 64.1%:** if a request really took 10 hours, any prediction from 5 to 20 hours counts as
  correct; 64% of requests met that.

---

#### 24. Feature importance
**What it is:** a measure of how much each input contributed to the model's predictions.

**Analogy:** ask a chef what matters most in a curry. The spices and the main ingredient make the dish;
the garnish barely changes it.
**How it maps:** ingredients = features · how much each changes the taste = importance.

**In this project** (LightGBM, share of total gain):
* complaint_type **66%** — the main ingredient
* agency **8.4%**, location type **7.5%**, descriptor **6.3%**
* police precinct 2.0%, ZIP 1.8%, community board 0.9%, 7-day agency workload 0.6%
* weekend, holiday, business-hours flags: under 0.1% — the garnish

Gain says *how much* a feature is used; SHAP values (Section 10.4) also say *in which direction*:
e.g. housing repair complaints push predictions 8–10× longer, noise complaints 3× shorter.

---

#### 25. Residual / error analysis
**What it is:** studying *where* the model is wrong, not just its overall score.

**Analogy:** after an exam you don't just look at "75%". You check which *kinds* of questions you got
wrong, so you know what to study.
**How it maps:** question types = groups of requests (by length, by agency) · wrong answers =
prediction errors.

**In this project:**

| Real closure time | Share of requests | Predicted within 2× |
|---|---:|---:|
| under 1 hour | 20% | 63% |
| 1–24 hours | 38% | 62% |
| 1–7 days | 27% | 67% |
| 1–4 weeks | 8% | 63% |
| over 4 weeks | 7% | **24%** |

The model is solid up to 4 weeks but weak on the longest cases, because nothing at creation time tells
us a case will get stuck (inspections, legal steps, backlogs).

---

#### 26. Calibration
**What it is:** checking whether predictions are right *on average* across the whole range, not
systematically too high or too low.

**Analogy:** a forecaster who says "70% chance of rain" on many days should see rain on about 70% of
those days. If it rains on only 30% of them, the forecasts are badly calibrated.
**How it maps:** "70% chance" days = requests predicted to take about X hours · how often it rained =
how long they actually took.

**In this project:**
* Requests are sorted into 20 groups by predicted time.
* For each group we compare the average prediction with the average real closure time.
* The points lie close to the diagonal (notebook 06), so the model is neither systematically
  optimistic nor pessimistic.

---

#### 27. Irreducible error
**What it is:** the part of the outcome that the available data simply can't explain, no matter how
good the model.

**Analogy:** the best taxi app can't predict that an accident will block the road five minutes from now.
Some of the trip time depends on things the app can't know in advance.
**How it maps:** the accident = events after the request is filed · the app = our model.

**In this project:**
* Whether the inspector gets into the apartment, whether a crew is free that day, whether the case goes
  to court — none of this is in the data when the request is created.
* That's why every model levels off around **R² 0.78–0.81**: the rest is outside what creation-time data
  can tell us.

---

#### 28. Train/serve consistency
**What it is:** data at prediction time must be prepared exactly the same way as during training.

**Analogy:** a cake recipe was tested in grams. If you bake it using cups without converting, the cake
fails — the recipe is fine, the measurements are wrong.
**How it maps:** the recipe = the trained model · grams = the features as built in training · cups =
features built a slightly different way in `predict.py`.

**In this project:**
* `src/predictor.py` turns a raw request into the 32 features exactly as notebook 03 did.
* Notebook 07 checks this on all Nov–Dec requests: the difference is **0** for every feature, and the
  test score is reproduced exactly (R² 0.809).
* So when you run `predict.py`, the model receives inputs in exactly the format it learned from.

---

#### 29. Confounding and complaint-mix adjustment
**What it is:** a hidden third factor makes two things look related when they aren't (or hides a real
relationship). Comparing like with like removes it.

**Analogy:** hospital A has a higher death rate than hospital B. That sounds bad, until you learn that
A is the trauma centre that gets the most serious cases. Compare patients *with the same illness* and A
may be the better hospital.
**How it maps:** hospitals = boroughs · how serious the illness is = which complaint type was reported
· comparing the same illness = comparing each request with the same complaint citywide.

**In this project:**
* Raw medians say Queens is fastest (4.1 h) and Staten Island slowest (15.9 h).
* But Queens files many quick parking complaints. Comparing every request with the **same complaint
  type + descriptor** citywide, four boroughs are within ±5% of normal and only the **Bronx is 11%
  slower** (EDA B2).
* The same happens for channel (phone 40 h vs mobile 2 h raw, only ±5% after adjustment) and hour of day.

---

#### 30. Simpson's paradox
**What it is:** a trend that appears in grouped (aggregated) data reverses or disappears inside each
group.

**Analogy:** a basketball player has a better shooting percentage than a teammate in each of two
seasons, yet a worse percentage over both seasons combined, because he took most of his shots in the
harder season.
**How it maps:** seasons = complaint types · shooting percentage = closure speed · the combined total =
the monthly agency average.

**In this project:**
* Month by month, HPD looks **faster in its busiest months** (ρ = −0.77, EDA D4).
* Reason: busy months are winter, when most HPD requests are heat complaints, which close much faster
  than HPD's summer repair work.
* Comparing the *same complaint type* in busy and quiet weeks (EDA D3) gives the opposite, correct
  answer: **busier than usual → 8–11% slower**. So monthly agency volume was **not** used as a feature.

---

#### 31. Interaction features
**What it is:** a column that combines two features, so a model that adds up effects can learn that one
feature's effect depends on another.

**Analogy:** "rain" and "Saturday" each slow traffic a little, but "rain on a Saturday" near a stadium
on match day is a special case. A sat-nav that only adds up "rain effect + Saturday effect" misses it;
a rule for the *combination* catches it.
**How it maps:** rain / Saturday = agency / hour · the combined rule = an interaction column.

**In this project:**
* The EDA showed DOT requests made at night close in ~8 h versus ~70 h by day, while NYPD barely changes
  with the hour (C2). A street condition takes 59 h in the Bronx versus 23–31 h elsewhere (B4).
* Linear Regression can't learn such combinations by itself, so columns like `DOT × night` and `Street Condition ×
  BRONX` were added (2,485 columns in total).
* Validation RMSE improved from 0.9693 to 0.9593. The tree models learn these combinations
  automatically, so they didn't need them.

---

#### 32. Ablation study
**What it is:** remove one part of a system, rebuild it, and measure what you lost. This tests how much
that part really contributes.

**Analogy:** to find out how much the bass player adds to a band, you listen to the same song played
without bass. If it sounds noticeably worse, the bass mattered.
**How it maps:** band members = feature groups · the song = the model's predictions · how much worse
it sounds = the increase in error.

**In this project** (LightGBM, Section 10.3):
* Without **workload** features: worse everywhere (validation RMSE 0.921 → 0.937, test 0.998 → 1.008,
  median error 6.3 → 6.8 h). Workload matters.
* Without **geography**: worse on validation (0.942) and within 2× (61.3% → 60.0%), but slightly better
  test RMSE (0.992). Its value doesn't fully carry over to the winter months.
* **Request type only** (7 columns): test R² 0.787, almost as good as all 32 features, which shows what
  drives closure time.

---

#### 33. SHAP values
**What it is:** a way to split one prediction into contributions from each feature, each with a sign
(pushes the prediction up or down).

**Analogy:** a restaurant bill split fairly among friends: each person pays for what they ordered, so
you can see who made the total high. SHAP does this for a prediction: each feature "pays" its share of
the difference from the average prediction.
**How it maps:** the bill = one prediction minus the average · each friend's share = each feature's
SHAP value.

**In this project** (final LightGBM, Section 10.4):
* A plumbing complaint: the complaint type alone pushes the prediction about **8× longer** than average.
* A noise complaint: about **3× shorter**. NYPD as the agency: ×0.69.
* A request from a known hotspot: ×0.82; a first request from a new location: ×1.08.
* Averaged over all requests, complaint type has by far the largest impact (1.17 on the log scale),
  about 3.5× more than agency (0.34).

