#!/usr/bin/env bash
set -euo pipefail

pip install -r bdi-backend/requirements.txt

(
  cd bdi-backend
  python -m scripts.import_data
  python -m scripts.train_risk_model
)

python benchmark_soil_moisture_models_spatial.py --final-only --candidate extra_trees_leaf2
