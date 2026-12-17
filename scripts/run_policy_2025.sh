#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_helpers.sh"
export PATH="$PROJECT_ROOT/.devenv/profile/bin:$PATH"
export POLICY2025_WORK="$PIPELINE_TMP/work"

# docs-ground:start policy-2025-runner
run_step code/designs/policy_2025/00_prepare.py
run_step code/designs/policy_2025/01_build_wages.R "$POLICY2025_WORK" "$POLICY2025_WORK/filer"
run_step code/designs/policy_2025/02_estimate_wages.R
run_step code/designs/policy_2025/11_estimate_quantity.R
run_step code/designs/policy_2025/11b_estimate_mechanisms.R
run_step code/designs/policy_2025/11c_estimate_skill_notch.R
run_step code/designs/policy_2025/07_validate.R
run_step code/designs/policy_2025/08_report.R
run_step code/designs/policy_2025/12_publish.R
# docs-ground:end policy-2025-runner
