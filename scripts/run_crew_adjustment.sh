#!/usr/bin/env bash

source "$(dirname "$0")/pipeline_helpers.sh"
export PATH="$PROJECT_ROOT/.devenv/profile/bin:$PATH"
export CREW_ADJUSTMENT_WORK="$PIPELINE_TMP/work"
export MPLCONFIGDIR="$PIPELINE_TMP/mpl"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"

# docs-ground:start crew-adjustment-runner
run_step code/designs/crew_adjustment/01_build_transitions.py
run_step code/designs/crew_adjustment/02_estimate_crew_adjustment.py
run_step code/designs/crew_adjustment/03_validate_and_publish.py
# docs-ground:end crew-adjustment-runner
