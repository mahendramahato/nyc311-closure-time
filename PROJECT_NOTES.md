# Project notes (quick context for new sessions)

**Project:** Analyzing and Predicting Service Request Closure Times — NYC 311, 2025 (Intro to Data
Science team project). Regression on `log1p(closure hours)`, creation-time features only.

## Layout
- Input: `../data/nyc311_2025_trimmed.csv` (18 cols, 3,655,042 rows); path in `src/utils.py` (`RAW_CSV`)
- `notebooks/01..07` run in order; each saves to `data/processed/`, `models/`, `reports/`
- `src/utils.py`: paths, `regression_metrics`, `save_results`, plotting style; `src/predictor.py`: raw request → features → prediction
- Results: `reports/results/*.json` (one per model), `model_comparison.csv`, `ablation_feature_groups.csv`,
  `shap_*.csv`, `final_model_by_*.csv`; figures in `reports/figures/` (`eda_01..28`, `model_01..02`, `model_05..14`)
- Run everything: `bash scripts/run_all.sh` (~30 min on 2 CPU cores)
- Predict: `python predict.py examples/sample_requests.csv` (uses models/final/, built by notebook 07)
- Tests: `python tests/test_predict.py` (6 tests)
- Audience Q&A: `questions.txt` (71 questions); README §11 answers the 8 research questions

## How it works
- Cleaning: keep Closed, 0 < hours ≤ 270 days → 3,510,953 rows
- EDA (02): 28 charts, each with What we found / Why it matters / Recommended next steps; Part F = EDA → FE/model decisions
- Split by time: train Jan–Aug, val Sep–Oct (tuning/early stopping/feature tests), test Nov–Dec (final only)
- 12 categoricals (rare < 100 → "Other", code 0) + 20 numeric (time, sin/cos, 3 lagged workload, location) = 32
- EDA-driven changes (marked `EDA-DRIVEN CHANGE` in code): `agency_volume_prev_7d` (03), Linear Regression interaction columns (04; val RMSE 0.9693 → 0.9593)
- Rejected after validation tests: heat-season flag, repeat-request counts, monthly volume
- No raw `month` feature (val/test months unseen in train)
- Linear Regression solved via float64 Gram matrix, minimum-norm lstsq (sklearn LinearRegression blew up on redundant one-hot cols)

## Models (8 trained on Jan–Aug + LightGBM refit)
- 04 Mean / Median / Descriptor-lookup baselines + Linear Regression (+interactions, Gram-matrix solve)
- 05 Decision Tree, Random Forest, LightGBM, XGBoost
- 06 comparison + LightGBM refit Jan–Oct + feature-group ablation + SHAP + per-segment performance · 07 final predictor
- Ridge Regression and the neural network were removed (Dec 2026); no PyTorch dependency

## Status (all notebooks executed, outputs saved)
- Jan–Aug models tied: XGBoost 0.788, Linear 0.787, Random Forest / LightGBM 0.786 (test R²);
  lookup baseline 0.782; Decision Tree 0.737; mean/median baselines ≈ 0
- Best overall: LightGBM refit Jan–Oct, test R² 0.809, within-2× 64.1%, median error 5.49 h
- Ablation: removing workload hurts everywhere; geography/time help on validation but not robustly on winter test
- Final predictor: LightGBM median + q10/q90 quantile models on Jan–Oct; 10–90% range covers 72% on Nov–Dec
- Presentation deck (Slides artifact) and speaker guide (Doc) exist; slide text simplified for audience
- Final report: `report/report.tex` → `report/report.pdf` (4 pages incl. references; figures from `report/make_figures.py`)
- `scripts/prepare_data.py` rebuilds the input CSV from raw NYC Open Data (verified identical on Jan–Feb)

## Open items / ideas
- Calibrate the likely range (conformal) — currently too narrow for winter
- Survival model for censored (open) requests
- Rolling-origin evaluation across months (test set is winter only)
- Repeat-request counts with stored history; per-agency closing-shift timing (EDA A9)
- Two-stage (fast/slow classifier → regressor); external data (weather, backlog)
