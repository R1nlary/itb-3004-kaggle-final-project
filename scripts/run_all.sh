#!/usr/bin/env bash
# Reproduce every result: download data, run tests, execute the notebooks in order.
# Usage (from the repository root, with the environment activated):
#   bash scripts/run_all.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/download_data.py
python -m pytest -q tests
for nb in 01_eda 02_models 03_final_evaluation 04_paper_imbalance; do
  echo "== executing notebooks/${nb}.ipynb"
  jupyter nbconvert --to notebook --execute --inplace "notebooks/${nb}.ipynb"
done
echo "Done. Tables: reports/results/  Figures: reports/figures/"
