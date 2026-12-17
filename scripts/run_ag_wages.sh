#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_helpers.sh"
export PATH="$PROJECT_ROOT/.devenv/profile/bin:$PATH"
export AG_WAGES_WORK="$PIPELINE_TMP/work"

# docs-ground:start ag-wages-runner
run_step code/designs/ag_wages/01_estimate_qcew_2026q2.R
run_step code/designs/ag_wages/02_estimate_cps_morg.R
run_step code/designs/ag_wages/03_estimate_qwi_demographics.R
run_step code/designs/ag_wages/04_estimate_acs_nativity.R
run_step code/designs/ag_wages/05_validate_and_report.R
# docs-ground:end ag-wages-runner
