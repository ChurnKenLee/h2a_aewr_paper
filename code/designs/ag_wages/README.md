# Agricultural wages empirical branch (2008--2026)

Standalone, cache-only post-inspection empirical branch outside `scripts/run_all.sh`
evaluating H-2A program and AEWR effects on agricultural wages across four
independent public data pillars without modifying any frozen `policy_2025`,
`bite`, `panel_iv`, `welfare`, or shared `county_year_panel.parquet` artifacts.
Read the [canonical design](../../../content/designs/ag-wages.md) and
[design contract](design.json) before modifying specifications.

## Run

From the repository root in the project devenv/renv environment:

```sh
DRY_RUN=1 ./scripts/run_ag_wages.sh
./scripts/run_ag_wages.sh
```

`scripts/run_ag_wages.sh` sources `scripts/pipeline_helpers.sh`, runs R with
`--vanilla` against an isolated external scratch directory (`AG_WAGES_WORK`),
validates every output ledger and independent spot-check OLS/WLS reproduction
at tolerance `1e-10`, confirms that all 9 active `policy_2025` inputs remain
untouched, and publishes verified artifacts with SHA-256 provenance.

## Stages and ownership

| Stage | Script | Responsibility |
| --- | --- | --- |
| 1 | `01_estimate_qcew_2026q2.R` | Full 3-quarter BLS QCEW `2025Q4--2026Q2` earnings window (explicit post-inspection second look updating the Nov 14 interim `2025Q4--2026Q1` look), individual quarters (`2025Q4`, `2026Q1`, `2026Q2`), `NAICS 112/115/1151/115115/10` diagnostics, verified primary-text UI H-2A excluded (10 states) vs. covered (8 states) splits + interaction test, `2016--2024` matched 3-quarter placebos, and `2014--2024` annual QCEW panel UI split |
| 2 | `02_estimate_cps_morg.R` | IPUMS CPS-MORG (`2019-01` to `2026-10`) individual hourly wage DID around the October 2, 2025 AEWR cut (within-region FE and 48-state FE), quarterly event study (`2023Q1--2026Q3`), Oct `2022/2023/2024` placebos, `2019--2025Q3` continuous `ln(AEWR)` pass-through, and non-ag low-wage falsification placebos across U.S.-born, citizen, and settled domestic farmworkers |
| 3 | `03_estimate_qwi_demographics.R` | Expanded Census QWI (`2007--2026Q1`) across `NAICS 111, 112, 115` and 5 demographic slices (`all`, `hispanic`, `non_hispanic`, `less_than_hs`, `high_school`): `2025Q4` `EarnS` and `2025Q4--2026Q1` `EarnBeg` episode regressions with verified UI splits and `2016--2024` placebos, plus `2011--2024` `S_0810 x ln(AEWR)` panel with `2008--2010` joint pre-trends |
| 4 | `04_estimate_acs_nativity.R` | Filtered IPUMS USA ACS 1-year (`2008--2024`, `172,722` farmworkers) hourly wage pass-through split by nativity, citizenship, Hispanic ethnicity, arrival cohort, and group-quarters status (`U.S.-born HH`, `U.S.-citizen HH`, `settled non-citizen HH`, `recent non-citizen / non-institutional GQ`), 17-region and 48-state CV3J jackknife, and `2008--2010` pre-trend checks |
| 5 | `05_validate_and_report.R` | Canonical string-FIPS and key-uniqueness checks, independent `1e-10` spot-check OLS/WLS reproduction across all 4 pillars, active `policy_2025` 9-input hash-invariance audit, publication LaTeX tables (`table_ag_wages_*.tex`), figures (`fig_ag_wages_*.{pdf,png}`), integrated report (`outputs/reports/ag_wages.md`), and SHA-256 provenance JSON |

## Inputs and retained products

Consumes only cached local artifacts (`qcew_county_ag_quarterly_earnings_2026q2.parquet`,
`qwi_county_ag_demographics_earnings.parquet`, `cps_morg_ag_wages.parquet`,
`acs_ag_wages_nativity_micro.parquet`, `county_year_panel.parquet`,
`aewr_rate_schedule.parquet`, `aewr_occupation_skill_rates.parquet`,
`state_real_minwages.parquet`, `code/designs/ag_wages/sources/domestic_wage_exposure_frozen.csv`,
and `code/designs/ag_wages/sources/ui_h2a_statutes_verified.json`). No network
calls or credentials are used during default execution.

Retained artifacts:
- `outputs/tables/ag_wages/*.csv`
- `outputs/tables/table_ag_wages_qcew_2026q2.tex`, `outputs/tables/table_ag_wages_cps_morg.tex`, `outputs/tables/table_ag_wages_qwi_acs.tex`
- `outputs/figures/fig_ag_wages_qcew_quarters.{pdf,png}`, `outputs/figures/fig_ag_wages_cps_event.{pdf,png}`, `outputs/figures/fig_ag_wages_qwi_acs_decomp.{pdf,png}`
- `outputs/reports/ag_wages.md`, `outputs/reports/ag_wages_provenance.json`

## Validate

```sh
bash -n scripts/run_ag_wages.sh
DRY_RUN=1 ./scripts/run_ag_wages.sh
Rscript --vanilla -e 'for (f in list.files("code/designs/ag_wages", pattern = "\\.R$", full.names = TRUE)) parse(file = f)'
./scripts/run_ag_wages.sh
```
