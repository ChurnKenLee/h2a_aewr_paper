# Crew-size adjustment, 15-former-region inference, and distributional CDF-DiD

Standalone, cache-only post-inspection branch outside `scripts/run_all.sh`. Reads canonical cached `data/` Parquets and `outputs/tables/policy_2025/quantity_estimates.csv` without modifying shared panels or any pinned `policy_2025` input.

## Execution

Run from the repository root:

```sh
DRY_RUN=1 ./scripts/run_crew_adjustment.sh
./scripts/run_crew_adjustment.sh
```

To bootstrap pinned reference fixtures after an authorized specification change:

```sh
CA_BOOTSTRAP_FIXTURES=1 ./scripts/run_crew_adjustment.sh
```

`JAX_PLATFORMS` defaults to `cpu` in the runner for deterministic, headless execution; override with `JAX_PLATFORMS=cuda ./scripts/run_crew_adjustment.sh` on a local GPU shell if desired.

## Stage order

1. `01_build_transitions.py` — Verifies SHA-256 invariance of `policy_2025`'s 9 active inputs and 2 reusable filer caches, audits IEEE-754 float dust in `filer_cases.certified_workers` and date-duration outliers in `h2a_disclosure_records.parquet`, and builds clean integer-rounded (`round(0)`) and raw-float employer-state-year transition panels (`R7` FY2010--FY2026; `FEIN9` FY2024--FY2026) in `$CREW_ADJUSTMENT_WORK`.
2. `02_estimate_crew_adjustment.py` — Runs all four `float64` JAX estimation modules:
   - Track 1 county PPML: 46-state vs. 15-former-region `CV3J` ($t(14)$ + Bell--McCaffrey effective df) + 100,000-draw restricted-null stratified $G$-space RI + 5,000-draw exact nonlinear Newton PPML RI.
   - Employer crew-size transitions (`state_rule_2026`, `121,451` transitions): raw-float comparator vs. integer-rounded across equal-employer, direct-growers-only, cap-100 worker-weighted, uncapped $w_0$-weighted, and FEIN FY24--26 samples with 46-state and 15-region `CV3J` + 100k stratified RI.
   - Pre-policy (`FY2011--FY2025`) inaction-spell adjustment hazard $h(d)$ across size bins, Direct vs. H-2ALC, 1-case vs. multi-case, exact small integers `1..5`, employer-clustered slope tests, conditional jump sizes, and FEIN FY24--26 cross-checks.
   - Vectorized `jax.vmap` Kim--Wooldridge nonlinear Logit QMLE CDF-DiD on DHS arc-change $g_{it} \in [-2, +2]$ across 11 cutoffs with warm-started `jax.lax.map` 15-region jackknife and 100k uniform Kolmogorov--Smirnov $\sup_c |t_{\text{JK15}}(c)|$ RI across all 8 exhaustive size/weight/placebo specifications.
3. `03_validate_and_publish.py` — Runs fail-closed validation (9/9 + 2/2 `policy_2025` SHA-256 invariance, `< 1e-10` independent cross-check against `outputs/tables/policy_2025/quantity_estimates.csv` and independent NumPy FWL spot-check, `< 1e-9` Logit QMLE gradient convergence, canonical string FIPS, expected row counts, and `1e-10` parity against `tests/fixtures/*.csv`) before publishing all retained tables, figures, report, and provenance JSON.

## Inputs (read-only)

- `data/processed/county_year_panel.parquet`
- `data/intermediate/h2a_allocated_worksites.parquet`
- `data/intermediate/h2a_disclosure_records.parquet`
- `data/intermediate/aewr_rate_schedule.parquet`
- `data/intermediate/aewr_occupation_skill_rates.parquet`
- `data/intermediate/policy_2025/filer/filer_cases.parquet`
- `data/intermediate/policy_2025/filer/filer_ids.parquet`
- `code/designs/policy_2025/sources/input_vintage.json`
- `outputs/tables/policy_2025/quantity_estimates.csv`

## Published outputs

- `outputs/tables/crew_adjustment/*.csv` (9 validated CSV ledgers)
- `outputs/tables/table_crew_adjustment_track1_region_inference.tex`
- `outputs/tables/table_crew_adjustment_transitions_cdf_did.tex`
- `outputs/tables/table_crew_adjustment_stickiness_hazard.tex`
- `outputs/figures/fig_crew_adjustment_hazard_stickiness.{pdf,png}`
- `outputs/figures/fig_crew_adjustment_kw_cdf_did.{pdf,png}`
- `outputs/reports/crew_adjustment.md`
- `outputs/reports/crew_adjustment_provenance.json`
