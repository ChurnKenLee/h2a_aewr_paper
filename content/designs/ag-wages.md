+++
title = "Agricultural wage effects and spillovers"
description = "Standalone four-pillar empirical branch (2008--2026) evaluating H-2A and AEWR wage effects across BLS QCEW 2026Q2, IPUMS CPS-MORG, expanded Census QWI demographics, IPUMS USA ACS nativity/GQ microdata, and a primary-text state UI statute audit."

[extra]
scopes = ["code/designs/ag_wages", "scripts/run_ag_wages.sh", "outputs/reports/ag_wages.md", "code/a01_sources/04_05_qcew_2026q2_earnings.py", "code/a01_sources/04_06_qwi_ag_demographics.py", "code/a01_sources/14_cps_morg_ag_wages.py", "code/a01_sources/15_acs_ag_wages_nativity.py"]
+++

`code/designs/ag_wages` is the standalone, cache-only post-inspection empirical
owner of covered agricultural earnings and domestic wage-spillover analyses
outside `scripts/run_all.sh`. Following the December 2, 2026 BLS QCEW `2026Q2`
publication and the December 9, 2026 consolidation
(`code/designs/policy_2025/history/earnings_supersession_2026_12_09.json`), it
supersedes `policy_2025`'s exploratory November 14 interim earnings stages, the
obsolete Q1-only QCEW 2026 archive, retired `04_03_qwi_quarterly_employment.py`
and `04_04_qwi_quarterly_earnings.py`, duplicate `04_02_qcew_quarterly_emp.py`,
and unused `code/b01_derived/05_01_acs_ag_wage.R` while preserving all active
`code/designs/policy_2025` (`9` pinned inputs), `code/designs/bite`,
`code/welfare`, and shared `data/processed/county_year_panel.parquet` artifacts
(and consolidating `code/designs/panel_iv` Stages 03 and 11 onto the unified
`04_06` QWI producer). The frozen 2022--2024 exposure table
`sources/domestic_wage_exposure_frozen.csv` is now owned directly by this branch.

{{ <grounding path="scripts/run_ag_wages.sh" anchor="ag-wages-runner" sha256="a2a95808d1517dfbd452dbe7757010e68b5546ef891d3917024d06322a97a285" /> }}

Run from the repository root:

```sh
DRY_RUN=1 ./scripts/run_ag_wages.sh
./scripts/run_ag_wages.sh
```

## Four-pillar design and core findings

1. **BLS QCEW full three-quarter window (`01_estimate_qcew_2026q2.R`, explicit second-look update):**
   - Updates the November 14, 2026 interim `2025Q4--2026Q1` look (`+0.0163`,
     `-1.94%`, `p = 0.020`) with the December 2, 2026 BLS QCEW release adding
     peak spring quarter `2026Q2` (`1,419` complete-pair counties, `47` states).
   - Adding `2026Q2` (`+0.0025`, `SE = 0.0131`, `p = 0.851`, `-0.30%` in common
     sample) attenuates the three-quarter `NAICS 111` estimate to `+0.0119`
     (`SE = 0.0061`, `p = 0.056`, `-1.42%`, 80% MDE `2.07%`; employment-weighted
     `+0.0058`, `SE = 0.0086`, `p = 0.502`, `-0.70%`). Virtually all of the
     three-quarter signal originates in `2025Q4` (`+0.0299`, `p = 0.052`) while
     both `2026Q1` (`+0.0034`, `p = 0.813`) and `2026Q2` (`+0.0025`, `p = 0.851`)
     are null; `0/9` matched `2016--2024` three-quarter placebos reach `p < 0.05`.
   - A verbatim `.gov` primary-text audit of state UI statutes
     (`sources/ui_h2a_statutes_verified.json`) explicitly flags expired
     1980/1993 sunset clauses (`DE`, `GA`, `OR`, `SC` reclassified as covered),
     expanding verified UI-excluded states from `3` to `10` (`FL, LA, ME, MI,
     MN, NC, NV, NY, TX, VA`) and verified UI-covered states from `2` to `8`
     (`AZ, CA, DE, GA, MD, OR, SC, WA`). This cuts the `NAICS 111` UI-excluded
     80% MDE from `99.4%` to `3.07%`: verified UI-excluded crop earnings show
     `+0.0090` (`SE = 0.0082`, `p = 0.301`, `-1.08%`; employment-weighted
     `+0.0039`, `p = 0.779`, `-0.47%`; `2026Q1` and `2026Q2` negative/zero),
     ruling out large domestic-payroll spillovers.
   - `NAICS 112` (`-0.0163`, `p = 0.30`), `NAICS 115` (`+0.0190`, `p = 0.18`),
     `NAICS 1151` (`-0.0059`, `p = 0.86`, `~81%` suppressed), `NAICS 115115`
     (`-0.0190`, `p = 0.94`, `~90%` suppressed), and `NAICS 10` (`+0.0024`,
     `p = 0.36`) are all null over the full three-quarter QCEW window.
2. **IPUMS CPS-MORG direct hourly wages (`02_estimate_cps_morg.R`, `2019-01`--`2026-10`):**
   - Uses 93 non-ASEC Basic Monthly ORG samples (`103,588` workers: `5,943`
     AEWR-aligned ag, `9,788` any-ag, `93,800` non-ag low-wage placebos) with
     `YRIMMIG` decoded from the official IPUMS Extract #4 DDI interval codebook.
   - Around the October 2, 2025 AEWR cut (`2022Q1--2026Q3`), the non-ag
     low-wage placebo is cleanly null (`+0.062 [0.175]` within-region; `+0.093
     [0.078]` 48-state FE), and every agricultural estimate is statistically
     null with wide 80% MDEs (`1.34--2.17` within-region; `0.81--1.03` 48-state
     FE) reflecting small monthly CPS farmworker cell sizes (`~150` workers/qtr).
   - Over `2019Q1--2025Q3`, continuous `ln(AEWR)` elasticity is `-0.115 [0.343]`
     for U.S.-born farmworkers versus `+0.381 [0.196]` (`p = 0.058`) for
     settled domestic farmworkers (including settled non-citizens) and `+0.051
     [0.095]` for non-ag low-wage placebos.
3. **Expanded Census QWI demographics and industry (`03_estimate_qwi_demographics.R`, `2007--2026Q1`):**
   - `2,941,280` county-quarter-industry-slice rows across `NAICS 111, 112, 115`
     and 5 demographic slices (`all`, `hispanic`, `non_hispanic`, `less_than_hs`,
     `high_school`), providing both `2025Q4` stable earnings (`EarnS`, 45--48
     states) and `2025Q4--2026Q1` beginning-of-quarter earnings (`EarnBeg`, 45--48
     states).
   - Direct crop production (`NAICS 111`) is cleanly null in both `2025Q4 EarnS`
     (`+0.0038 [0.0215]`, `p = 0.86`) and `2025Q4--2026Q1 EarnBeg` (`+0.0018
     [0.0157]`, `p = 0.91`), as is `NAICS 112`.
   - In `NAICS 115` (agricultural support services / farm labor contractors),
     equal-weighted county earnings drop sharply among Hispanic workers
     (`2025Q4 EarnS`: `+0.0796 [0.0163]`, `p = 0.000026`, `-9.11%`; `0/9`
     historical `2016--2024` placebos at `p < 0.05`, prior lead `-0.0249`,
     `p = 0.36`; LOO range `+0.0715` to `+0.0864`), less-than-HS workers
     (`2025Q4--2026Q1 EarnBeg`: `+0.0746 [0.0241]`, `p = 0.0038`, `-8.57%`;
     `0/9` placebos), and high-school workers (`+0.0345 [0.0102]`, `p = 0.0017`,
     `-4.06%`), including inside verified UI-excluded states (`-9.07%` to
     `-12.24%`, `p = 0.012--0.039`). Critically, employment-weighted `NAICS 115`
     attenuates by roughly half and loses significance (`-5.34%`, `p = 0.29`
     Hispanic; `-3.46%`, `p = 0.58` `<HS`), indicating concentration in smaller
     and mid-sized high-H-2A counties outside California's mega-counties; QWI
     `2026Q2` is not yet released to test persistence past `2026Q1`.
   - In the `2011--2024` county panel (`S_0810 x ln(AEWR)`, County + Region ×
     Year FE, 17-region CV3J, `n = 26,101`), `NAICS 111` all-worker slope is
     `+0.024 [0.013]` (`p = 0.093`), Hispanic `+0.012 [0.030]`, less-than-HS
     `-0.004 [0.018]`, and verified UI-excluded `+0.016 [0.042]`, tightly
     bounding county-wide 10% AEWR pass-through near zero (`-0.01%` to `+0.16%`
     at `S_0810 = 0.30`).
4. **IPUMS USA ACS 1-year nativity and group-quarters microdata (`04_estimate_acs_nativity.R`, `2008--2024`):**
   - `172,722` farmworkers verified against the retired
     `acs_state_ag_wage.parquet` to `2.84e-14` across all 859 state-years
     (`2008--2024`) prior to retiring `code/b01_derived/05_01_acs_ag_wage.R`.
   - Under `State + Year FE` with 17-region CV3J (`2011--2024`), `ln(AEWR)`
     co-movement separates sharply by citizenship/nativity: U.S.-born household
     workers (`-0.130 [0.173]`, `n = 75,810`), non-Hispanic U.S.-born (`-0.158
     [0.227]`), Hispanic U.S.-born (`-0.021 [0.270]`), and all U.S. citizens
     (`-0.056 [0.149]`, `n = 83,453`) are dead zero, while positive point
     estimates concentrate among settled non-citizen household workers (`+0.472
     [0.295]`, `p = 0.130`, `n = 37,388`), Hispanic settled household workers
     (`+0.404 [0.226]`, `p = 0.093`), and recent non-citizen / non-institutional
     group-quarters workers (`+0.574 [0.667]`, `n = 8,203`). Because `State +
     Year FE` `ln(AEWR)` combines floor pass-through with regional FLS wage
     co-movement, these cross-group contrasts are interpreted alongside the
     exogenous October 2025 episode rather than as standalone causal pass-through.

## Validation and published products

Stage `05_validate_and_report.R` enforces `20` fail-closed validation checks:
canonical string FIPS keys, ledger uniqueness, independent `1e-10` OLS/WLS
reproductions across all four empirical pillars (max diffs `1.08e-16` to
`1.14e-13`), and bit-for-bit SHA-256 verification of all `9/9` active
`policy_2025` source inputs before publishing `28` byte-verified artifacts under
`outputs/tables/ag_wages/`, `outputs/tables/table_ag_wages_*.tex`,
`outputs/figures/fig_ag_wages_*.{pdf,png}`, `outputs/reports/ag_wages.md`, and
`outputs/reports/ag_wages_provenance.json`.
