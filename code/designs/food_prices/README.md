# Downstream food and specialty-crop price pass-through branch (2004--2026)

Standalone, 100%-public-data empirical branch outside `scripts/run_all.sh`
estimating the elasticity of specialty-crop and food prices (plus physical
shipment quantities and import substitution) with respect to the H-2A Adverse
Effect Wage Rate (AEWR) across four supply-chain tiers: Farm Gate (`AMS FOB`,
`BLS PPI`), Wholesale (`AMS Terminal` 10 Balanced Core Hubs), Physical Volume
(`AMS Movement`), and Retail Grocery (`AMS FVWRETAIL`, `BLS Average Price`,
`BLS CPI-U`). Never mutates shared panels (`c01_clean`, `c02_build`,
`county_year_panel.parquet`) or other design branches.

## Run

From the repository root in the project devenv/renv environment:

```sh
DRY_RUN=1 ./scripts/run_food_prices.sh
./scripts/run_food_prices.sh
```

## Stages and ownership

| Stage | Script | Responsibility |
| --- | --- | --- |
| 1 | `01_build_panels.py` | Build predetermined `2019--2024` seasonal origin-share exposure matrices (national crop-month, 10 Terminal hubs, 5 contiguous `FVWRETAIL` regions, 4 BLS Census regions, `2004--2026` monthly time-varying FLS floors, and `crop_h2a_cost_shares.parquet` from FY2019--2024 certified H-2A payroll / farm value) and 8 harmonized monthly panels under `data/processed/food_prices/` |
| 1b | `01b_treatment_timing.py` | Measure how fast the October 2, 2025 rule reached H-2A employment: by state and month (October 2025 to November 2026), the share of active certified workers on job orders received on or after 2025-10-02 (`treated_share_state_k.parquet`). Orders received earlier kept their old wage |
| 1c | `01c_cost_share_bound.py` | Compute the price change under full pass-through of the wage savings: statutory cut x `0.6229` x labor share of sales (2022 Census of Agriculture, vegetable and fruit farm types) x H-2A share of labor, by origin state and sector and as a sales-weighted average under four H-2A-share measures (`cost_shares_state_sector.parquet`, `crop_sector_map.parquet`, `full_pass_through_bound.json`) |
| 2a | `02_estimate_elasticities.R` | Estimate nested 3-column continuous shift-share FE elasticity ladders (`Col 1` national, `Col 2` within-crop seasonal `+ Crop x Year` FE, `Col 3` subnational destination sourcing `+ Crop x YM + Dest x YM` FE, plus intensive-margin `post x us_share` controls), seasonally matched quarterly event studies (`2022Q1--2026Q4`, baseline year `2024Q4--2025Q3`), biological-lag and `2010--2026` Rockets & Feathers regressions, balanced Movement quantity responses, `2016--2023` historical October-2 placebos, and crop H-2A cost-share heterogeneity + 5-part referee audit |
| 2b | `02b_simple_designs.R` | Estimate six transparent, zero-shift-share identification designs (`S1` Same-Hub Origin-Pair DiD, `S2` Binary Deep-US vs. Import Placebos, `S3` Binary East-vs.-West x Regional-Summer-Crop DDD, `S4` Binary Within-Crop Season-Switching DiD, `S5` Pure BLS CPI-U 4-Region/9-Division/23-MSA DDD, `S6` Cross-Crop Comparisons: Pure U.S.-State Cut, High- vs. Low-H-2A Produce, Hand vs. Mechanized, BLS PPI Produce vs. Grains/Non-Produce Farm), annual pre-trend event studies (`2019--2026`), and nonparametric 4-bin / pure-US (`>=75%`) quartile dose-response audits reconciling linear `Col 3` |
| 3 | `03_validate_and_report.py` | Fail-closed structural, canonical string-FIPS, key-uniqueness, non-collinearity, and independent Python FWL-OLS spot-check validation (`1e-8` tolerance, including 3-way FE spot-check on 23-MSA BLS CPI-U DDD); compute what the estimates can and cannot show from the full-pass-through bound, the treatment-timing path, the designs' standard errors and the placebo rejection counts; generate 4 publication figures, 2 LaTeX tables (`table_food_prices_simple.tex`, `table_food_prices_main.tex`), integrated Markdown report, Claude manuscript handoff (`outputs/reports/food_prices_claude_handoff.md`), and SHA-256 provenance JSON |

## Elasticity definition and sign convention

For each US state $o$, the October 2, 2025 Interim Final Rule statutory effective
wage-floor shock is
$$\Delta \ln W_o^{\mathrm{eff}} = \ln\!\big(\max(\text{AEWR}_{o,\text{Oct25}}, \text{MinWage}_{o,2026})\big) - \ln\!\big(\max(\text{AEWR}_{o,2025}, \text{MinWage}_{o,2025})\big) < 0,$$
with foreign imports assigned $0$. Crop-month (and destination-crop-month) doses
aggregate $\Delta \ln W_o^{\mathrm{eff}}$ using predetermined `2019--2024`
seasonal origin shares. Regressing log price on $\mathbf{1}[t \ge \text{2025-10}] \times \Delta \ln W^{\mathrm{eff}}$ yields a **positive** coefficient $\hat{\beta} > 0$
when an AEWR cut lowers prices, directly measuring the reduced-form statutory
elasticity $\partial \ln P / \partial \ln W^{\mathrm{eff}}$ for a 100%-domestic
crop. The offered-wage Wald column scales $\hat{\beta}$ by $\pi = 0.6229$
(`policy_2025` R7 continuing filers). All panels are harmonized through
November 2026 (14 complete post-IFR months).

## What the estimates can show

Stages 1b and 1c were added on December 18, 2026, after the price results
were known. The report states the bound and the designs' precision side by
side: full pass-through of the wage savings is well under one percent of the
average farm-gate price, smaller than any design's standard error, so the
branch rules out large price changes but cannot distinguish zero from full
pass-through. Estimation still treats every month from October 2025 as fully
post-rule; `treated_share_state_k.parquet` shows that the rule phased in over
the following nine months. Exploratory designs that use the phased-in timing
are under `explorations/price_effects/`.

## Panel span and estimation windows

`01_build_panels.py` builds every panel and wage-floor grid from
`panel_start_year = 2004`, the first year held by the cached AMS and BLS
intermediates (`FVWRETAIL` begins 2007-09). Until December 18, 2026 the build
discarded 2004--2007. Calendar 2009 keeps its prices and quantities but has a
null wage floor because the canonical 2009 AEWR is null. Extending the panels
did not change any estimation window: the IFR designs still use 2022--2026 or
2024--2026, annual event studies start in 2019 or 2022, the October-2 placebos use
2016--2023 pseudo-events with pre-windows from 2013, and the FLS-era
regressions still start in 2010. Using 2004--2008 in an estimate is a
specification change to `02_estimate_elasticities.R`.

## Inputs and retained products

Consumes only cached local intermediate and processed artifacts:
- `data/intermediate/ams_{shipping_point_daily,terminal_market_sku_weekly,movement_daily,movement_origin_monthly,retail_specialty_crops_weekly}.parquet`
- `data/intermediate/bls_{ppi,ap,cpi}_food_prices.parquet`
- `data/intermediate/{aewr,aewr_occupation_skill_rates,state_real_minwages,h2a_disclosure_records}.parquet`
- `data/raw/quickstats/qs.economics_*.txt.gz` (2022 Census of Agriculture labor expense and sales by farm type; latest cached vintage)
- `data/processed/county_year_panel.parquet` (read-only predetermined `2019--2024` H-2A intensity)
- `code/designs/food_prices/sources/crop_crosswalk.csv`

Retained outputs:
- `data/processed/food_prices/*.parquet` and `build_manifest.json`
  (including the predetermined `2019--2024` origin-share weights behind every
  exposure: `origin_shares_crop_month.parquet`,
  `origin_shares_hub_crop_month.parquet`,
  `origin_shares_retail_region_crop_month.parquet`, and
  `origin_shares_bls_region_crop_month.parquet`; one row per origin state, with
  all foreign origins as one null-state row)
- `outputs/tables/food_prices/{main_elasticities,event_study_quarters,mechanisms_and_asymmetry,movement_quantities,placebo_october_tests,cost_share_heterogeneity,high_h2a_audit,high_h2a_event_study,high_h2a_placebos,simple_designs_estimates,simple_designs_event_studies,simple_designs_binscatter}.csv`
- `outputs/tables/table_food_prices_simple.tex`, `outputs/tables/table_food_prices_main.tex`
- `outputs/figures/fig_food_prices_{elasticity_ladder,event_study,h2a_heterogeneity_and_2025,simple_designs}.{pdf,png}`
- `outputs/reports/food_prices.md`, `outputs/reports/food_prices_claude_handoff.md`, `outputs/reports/food_prices_provenance.json`

## Validate

```sh
bash -n scripts/run_food_prices.sh
DRY_RUN=1 ./scripts/run_food_prices.sh
UV_CACHE_DIR=/tmp/h2a-uv-cache uv run --no-sync ruff check code/designs/food_prices/*.py
Rscript --vanilla -e 'for (f in list.files("code/designs/food_prices", pattern = "\\.R$", full.names = TRUE)) parse(file = f)'
./scripts/run_food_prices.sh
```
