# Multi-regime employer lock-in, wage pass-through, and regulatory avoidance (2008--2026)

Standalone, fail-closed branch outside `scripts/run_all.sh` promoting the
2008--2026 multi-regime structural anatomy and compliance-avoidance modules
without altering shared `c01_clean`/`c02_build` panels or `code/designs/policy_2025`.
Read the [canonical design](../../../content/designs/employer-compliance.md) and
[design contract](design.json) before modifying specifications.

## Run

From the repository root in the project devenv/renv environment:

```sh
DRY_RUN=1 ./scripts/run_employer_compliance.sh
./scripts/run_employer_compliance.sh
```

`scripts/run_employer_compliance.sh` sources `scripts/pipeline_helpers.sh`, runs
R with `--vanilla` against an isolated `/tmp` scratch directory
(`EMPLOYER_COMPLIANCE_WORK`), validates every output and fixture at tolerance
`1e-10`, and publishes verified artifacts with SHA-256 provenance.

## Stages and ownership

| Stage | Script | Responsibility |
| --- | --- | --- |
| 1 | `01_hysteresis_and_resets.R` | 2008--2025 employer growth accounting, 2015--2024 tenure retention hazards, 2021--2024 direct vs. H-2ALC tenure split, FY2012--FY2019 6-year entrant survival/scale curve, and cleaned 2015--2024 annual AEWR reset asymmetry (`|dAEWR| >= $0.10`, `+/-$0.01`) |
| 2 | `02_bond_thresholds.R` | November 14, 2022 H-2ALC surety-bond rule threshold bunching (`149/199/249/299` workers), local contrasts, filer/state-clustered intervals, placebos, split-year leads, and total-workers-needed consistency check |
| 3 | `03_rule2023_passthrough_and_scrubbing.R` | March 30, 2023 OEWS occupation-disaggregation upward offered-wage pass-through, 5-week vacatur snap-back, FY2025--FY2026 non-field reversal, paired 46-state CV3J upward-vs-downward comparison, `45-2091` trucking-wording collapse & `7:1` scrubbing-to-unbundling audit, FY2026 non-rebound, and continuous-penalty gradient nulls |
| 4 | `04_validate_and_report.R` | Input SHA-256 verification, conservation & string-FIPS assertions, independent spot-check regressions, `1e-10` fixture validation, publication LaTeX tables (`table_employer_hysteresis.tex`, `table_rule2023_and_notches.tex`), figures (`fig_employer_hysteresis.{pdf,png}`, `fig_three_notches.{pdf,png}`), report (`outputs/reports/employer_compliance.md`), and provenance JSON |

## Inputs and retained products

Consumes only cached local artifacts (`h2a_worksite_exposure_audit.parquet`,
`h2a_disclosure_records.parquet`—including upstream harmonized job-order
requirement fields—`h2a_allocated_worksites.parquet`, `h2a_with_fips.parquet`,
`aewr_rate_schedule.parquet`, `aewr_oews_occupation_rates.parquet`,
`aewr_occupation_skill_rates.parquet`, `state_real_minwages.parquet`,
`county_year_panel.parquet`, `data/intermediate/policy_2025/filer/`,
`data/processed/policy_2025/wage_filer_state_occupation.parquet`, and
`outputs/tables/policy_2025/skill_notch_exp_quarterly.csv`). No network calls or
credentials are used.

Retained artifacts:
- `outputs/tables/employer_compliance/*.csv`
- `outputs/tables/table_employer_hysteresis.tex`, `outputs/tables/table_rule2023_and_notches.tex`
- `outputs/figures/fig_employer_hysteresis.{pdf,png}`, `outputs/figures/fig_three_notches.{pdf,png}`
- `outputs/reports/employer_compliance.md`, `outputs/reports/employer_compliance_provenance.json`

## Validate

```sh
bash -n scripts/run_employer_compliance.sh
DRY_RUN=1 ./scripts/run_employer_compliance.sh
Rscript --vanilla -e 'for (f in list.files("code/designs/employer_compliance", pattern = "\\.R$", full.names = TRUE)) parse(file = f)'
./scripts/run_employer_compliance.sh
```
