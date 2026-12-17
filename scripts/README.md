# Pipeline runners

All runners execute from the repository root. Set `DRY_RUN=1` to print their
steps without running them.

R steps run with `Rscript --vanilla`. The shared runner helper selects the
project-local `renv` library matching the active R major/minor version and
platform, so stale libraries from an earlier R version are ignored. If no
matching library exists after an R upgrade, run `r-renv-restore` inside the
Devenv shell before rerunning the pipeline.

| Runner | Responsibility |
| --- | --- |
| `run_sources.sh` | Required A-stage source acquisition and normalization |
| `run_optional_sources.sh` | Optional source refreshes |
| `run_derived.sh` | Supported B-stage transformations |
| `run_shared_panel.sh` | C01 normalization/merge followed by C02 shared build |
| `run_descriptives.sh` | Certified workers, county wage-gap map, and maps of regional AEWRs and October 2025 state rate changes |
| `run_did.sh` | DiD panel, four-column results, summary table, one coefficient plot |
| `run_bite.sh` | Standalone full-panel FE-PPML bite panel, CV3J jackknife main/diagnostic tables, event-study figure, report, provenance, and validation |
| `run_panel_iv.sh` | Original moving-wage panel-IV construction, estimation, reports and validation through stage 09, then the stage 10--11 instrument diagnostics, all in R |
| `run_border_discontinuity.sh` | Standalone bounded border redesign: retained v5 audit, all-member local screen, four new comparisons, dependence/size/power evidence, report and validation |
| `run_border_data_inputs.sh` | Cached wage/Census corrections, audited allocation/calendar, geocoding preparation, affected shared/design rebuilds, denominator comparisons, public-data plan/DOL archival draft and validation |
| `run_wage_reforms.sh` | Standalone local-data investigation of the 2009–2010 reversal and herder phase-in: source/cohort panels, response and support diagnostics, report and validation |
| `run_policy_2025.sh` | Standalone 2025 policy shift: wage offers, complete FY2026 Q4 Track 1 county quantities, five-panel mechanism heterogeneity, skill-notch pass-through decomposition, publication tables/figures, validation, and report from cached inputs |
| `run_employer_compliance.sh` | Standalone multi-regime employer lock-in, 2022 surety-bond bunching, and 2023 occupation-rule pass-through / trucking-wording scrubbing branch from cached inputs |
| `run_ag_wages.sh` | Standalone four-pillar agricultural wages branch (BLS QCEW `2026Q2` second look, IPUMS CPS-MORG, expanded Census QWI demographics, IPUMS USA ACS nativity/GQ microdata, verified state UI statute audit) from cached inputs |
| `run_crew_adjustment.sh` | Standalone JAX `x64` branch for 15-former-region `CV3J` + 100k stratified $G$-space RI on Track 1 PPML and integer-rounded employer crew-size transitions, pre-policy spell-duration stickiness hazards $h(d)$, and Kim–Wooldridge Logit QMLE CDF-DiD from cached inputs |
| `run_food_prices.sh` | Standalone 100%-public-data downstream food/specialty-crop price pass-through branch (AMS FOB/Terminal/Movement/FVWRETAIL + BLS PPI/AP/CPI-U through Nov. 2026): six zero-shift-share designs (`S1`–`S6`), continuous shift-share ladder, nonparametric 4-bin audit, 4 figures, 2 LaTeX tables, report, Claude handoff, and provenance |
| `run_mundlak_chamberlain.sh` | Version-4 Wooldridge–Mundlak–Chamberlain continuous-dose registry: DuckDB/Polars panel, full-history and one-lag OLS, constructed estimands, HC3/cluster inference, experimental scalar CCV comparator, and validation |
| `run_welfare.sh` | Standalone narrow certification-space producer-incidence envelope bounds grid (`01_narrow_welfare.py` + `02_validate_welfare.py`); fails closed on contract/hash drift |
| `run_all.sh` | Sources, derived data, shared panel, descriptives, DiD, panel IV, Mundlak–Chamberlain |

Examples:

```sh
DRY_RUN=1 ./scripts/run_all.sh
./scripts/run_shared_panel.sh
./scripts/run_did.sh
./scripts/run_bite.sh
./scripts/run_panel_iv.sh
./scripts/run_border_discontinuity.sh
./scripts/run_border_data_inputs.sh
./scripts/run_wage_reforms.sh
./scripts/run_policy_2025.sh
./scripts/run_ag_wages.sh
./scripts/run_crew_adjustment.sh
./scripts/run_food_prices.sh
./scripts/run_mundlak_chamberlain.sh
./scripts/run_welfare.sh
```

`run_border_discontinuity.sh` is an experimental design branch and remains
outside `run_all.sh` and the manuscript workflow. `run_bite.sh` is likewise a
standalone full-panel FE-PPML bite runner (`01`, `02`, `03` under
`code/designs/bite/`) outside `run_all.sh`; it consumes
`data/processed/county_year_panel.parquet` directly without modifying DiD or
shared C01/C02 stages. `run_welfare.sh` remains outside `run_all.sh`; it exports and runs two Marimo
stages (`code/welfare/01_narrow_welfare.py` and
`code/welfare/02_validate_welfare.py`) against the SHA-256-pinned v2
scenario-bounds contract (`code/welfare/elasticity_contract.toml`).
The historical wage-reform runner also remains outside `run_all.sh`. It reads
cached H-2A source and reviewed linkage artifacts, exports four Marimo stages
to the runner's temporary directory, and performs no source refresh.
The 2025 policy-shift runner is likewise standalone and performs no acquisition.
It runs stages `00,01,02,11,11b,11c,07,08,12` under `code/designs/policy_2025`.
Publication follows validation and retains its own panels, result ledgers (`564`
validated rows across wage offers, Track 1 quantity, mechanism heterogeneity,
and skill-notch decomposition), publication tables and figures, report, and
provenance. Covered agricultural earnings (BLS QCEW `2026Q2`, Census QWI
demographics, IPUMS CPS-MORG, IPUMS USA ACS nativity, and the primary-text
state UI statute audit) were superseded into the standalone runner
`run_ag_wages.sh` (`code/designs/ag_wages`). See the branch READMEs for cache
and source-vintage guards.

Panel IV runs its stages 01--11 entirely with `Rscript --vanilla`.
Stages03/04 construct the frame and deterministic weights; stage09 validates
sources, weights, instruments and retained results. The experimental extensions
and simulated calibration draws have been retired. The border runner orders `01,02,03,04,05,07,08,06`; its final validator
checks both the preserved benchmark and new power/report evidence.

The standalone input-upgrade runner orders cached A01 wage/Census preparation,
B01 allocation and `01b` monthly exposure, A01 point-geocoding preparation,
shared panel, descriptives, DiD, panel IV, bounded MC, ordinary border, and
border09--11. It does not call source acquisition or optional refresh runners.
`H2A_RUN_PUBLIC_GEOCODER=1` explicitly enables public Census requests; the
default only prepares/reads caches. The public-data plan excludes non-public
NASS access/tabulations; no institutional application details are required.
The separate DOL archival draft is not submitted by any runner.
The normal derived runner now includes `01b` immediately after `01`, so the
new calendar retains a single producer in the dependency chain.

The source runner's H-2A worksite-business step always materializes its seeded
review sample. Unless `data/raw/h2a/employer_linkage_review_labels.csv`
completely labels all 200 pairs, it publishes the v2 crosswalk with review
status `pending` while `ALLOW_PENDING_REVIEW` is on, and stops otherwise. No live source refresh is needed to rerun that linkage step against the
cached with-FIPS inputs.
