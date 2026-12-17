#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_helpers.sh"
export PATH="$PROJECT_ROOT/.devenv/profile/bin:$PATH"
export EMPLOYER_COMPLIANCE_WORK="$PIPELINE_TMP/work"

# docs-ground:start employer-compliance-runner
run_step code/designs/employer_compliance/01_hysteresis_and_resets.R
run_step code/designs/employer_compliance/02_bond_thresholds.R
run_step code/designs/employer_compliance/03_rule2023_passthrough_and_scrubbing.R
run_step code/designs/employer_compliance/04_validate_and_report.R
# docs-ground:end employer-compliance-runner
