#!/usr/bin/env bash
# Run every notebook in order and save the outputs inside the notebooks.
# Usage (from the repo root):  bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/../notebooks"
for nb in 01_data_understanding_and_cleaning 02_exploratory_data_analysis 03_feature_engineering_and_split \
          04_baselines_and_linear_models 05_tree_based_models 06_model_comparison \
          07_final_model_and_prediction; do
  echo "=== running $nb ==="
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 "$nb.ipynb"
done
echo "done - see reports/results/model_comparison.csv; try: python predict.py examples/sample_requests.csv"
