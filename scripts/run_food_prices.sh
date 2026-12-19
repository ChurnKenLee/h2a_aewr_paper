#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_helpers.sh"
export PATH="$PROJECT_ROOT/.devenv/profile/bin:$PATH"
export POLARS_TEMP_DIR="${POLARS_TEMP_DIR:-/tmp/polars-spill}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/h2a-mpl-cache}"

run_step code/designs/food_prices/01_build_panels.py
run_step code/designs/food_prices/01b_treatment_timing.py
run_step code/designs/food_prices/01c_cost_share_bound.py
run_step code/designs/food_prices/02_estimate_elasticities.R
run_step code/designs/food_prices/02b_simple_designs.R
run_step code/designs/food_prices/03_validate_and_report.py
