# Project notes (quick context for new sessions)

**Project:** Analyzing and Predicting Service Request Closure Times — NYC 311, 2025 (Intro to Data
Science team project). Regression on `log1p(closure hours)`, creation-time features only.

## Layout
- Input: `../data/nyc311_2025_trimmed.csv` (18 cols, 3,655,042 rows); path in `src/utils.py` (`RAW_CSV`)
- `notebooks/01..07` run in order; each saves to `data/processed/`, `models/`, `reports/`
- `src/utils.py`: paths, `regression_metrics`, `save_results`, plotting style
- Results: `reports/results/*.json` (one per model), `model_comparison.csv`; figures in `reports/figures/`
- Run everything: `bash scripts/run_all.sh` (~20 min on 2 CPU cores)
- Predict: `python predict.py examples/sample_requests.csv` (uses models/final/, built by notebook 08; feature code in src/predictor.py)
- Tests: `python tests/test_predict.py` (6 tests)

## How it works
- Cleaning: keep Closed, 0 < hours ≤ 270 days → 3,510,953 rows
- Split by time: train Jan–Aug, val Sep–Oct (tuning/early stopping), test Nov–Dec (final only)
- 12 categoricals (rare < 100 → "Other", code 0) + 20 numeric (time, sin/cos, lagged workload, location)
- No raw `month` feature (val/test months unseen in train)
- Linear models solved via float64 Gram matrix (sklearn LinearRegression blew up on redundant one-hot cols)

## Models (kept on purpose; others were tried and removed as redundant)
- 04 Descriptor lookup baseline + Ridge (Gram-matrix solve) · 05 LightGBM · 06 PyTorch MLP with embeddings · 07 comparison + LightGBM refit Jan–Oct · 08 final predictor

## Status (all notebooks executed, outputs saved)
- Best single model: Neural Network (MLP + embeddings) test R² 0.792
- Best overall: LightGBM refit on Jan–Oct, test R² 0.809, within-2× 64.1%
- Descriptor lookup baseline already R² 0.782

- Final predictor: LightGBM median + q10/q90 quantile models on Jan–Oct; reproduces R² 0.809; 10–90% range covers 71% on Nov–Dec

## Open items / ideas
- Calibrate the likely range (conformal) — currently too narrow for winter
- Survival model for censored (open) requests
- Rolling-origin evaluation across months
- Two-stage (fast/slow classifier → regressor); external data (weather, backlog)
