# Price-effect search (exploratory, post-inspection)

A search for any price effect of the October 2, 2025 AEWR cut, run after the
`code/designs/food_prices` results were known. Nothing here is frozen, retained
for the manuscript, or part of `scripts/run_all.sh`. Results are in `REPORT.md`
(generated) and `ledger.json` (every candidate, including nulls and failures).

## Run

From the repository root, in the project devenv/renv environment. Python
scripts are Marimo apps: export each to a temporary file before running it.
R scripts need the project renv library (`configure_r_library` in
`scripts/pipeline_helpers.sh`).

| Order | Script | What it does |
| --- | --- | --- |
| 1 | `./scripts/run_food_prices.sh` | Builds the inputs this folder reads from the food-price branch: origin shares, `treated_share_state_k.parquet` (`01b_treatment_timing.py`) and the cost shares and bound (`01c_cost_share_bound.py`). The last two scripts began here and were moved into the branch on 2026-12-18 |
| 2 | `02_exposure.py` | Exposures for crop, hub-by-crop, region-by-crop and origin cells, by event month; farm share of the wholesale price |
| 3 | `10_power_screen.R` | Harness checks, then the power screen on placebo years only |
| 4 | `20_route_a.R` | Direct price estimates; reversal split; synthetic controls; stacked historical AEWR revisions |
| 5 | `21_route_b.R` | Origin shipment responses and the implied pass-through rate |
| 6 | `22_route_c.R` | Cost-share bound |
| 7 | `30_synthesis.R` | Writes `REPORT.md` from the ledger |

`harness.R` and `candidates.R` are sourced by the numbered R scripts.
`ledger.json` is rewritten entry by entry; delete it before a full rerun.

## Inputs (read only)

- `data/processed/food_prices/panel_*.parquet`, `origin_shares_*.parquet`,
  `state_oct25_shocks.parquet`, `state_monthly_floors.parquet`,
  `treated_share_state_k.parquet`, `cost_shares_state_sector.parquet`,
  `crop_sector_map.parquet`, `full_pass_through_bound.json`
- `data/intermediate/{ams_terminal_market_sku_weekly,ams_shipping_point_daily,ams_movement_daily,ams_retail_specialty_crops_weekly,h2a_disclosure_records}.parquet`
- `outputs/tables/food_prices/main_elasticities.csv` (reference value for the harness check)
- `code/designs/food_prices/sources/crop_crosswalk.csv`

## Outputs

- `data/intermediate/price_effects/*.parquet` and `*.json` (exposures and input summaries; ignored by git)
- `explorations/price_effects/out/*` (CSV and RDS working files; ignored by git)
- `explorations/price_effects/ledger.json`, `REPORT.md`

## Conventions

- The estimand in every price design is a pass-through rate: the coefficient on
  the predicted full-pass-through farm-gate price change. Full dollar
  pass-through is 1 at the farm gate, the farm share of the price downstream.
- Inference uses pseudo-events in October of 2007-2023 (later starts where a
  series begins later). A design is powered when full pass-through is at least
  two placebo root-mean-squares from zero.
- The implied pass-through in Route B uses `e_S / (e_S + |e_D|)` with a grid of
  demand elasticities. The plan had described it as quantity change over demand
  elasticity; with crop-by-month effects the shipment coefficient is a supply
  elasticity, so the incidence formula is the right conversion. No published
  demand elasticity has been verified.
- Leave-one-state-out is run only for origin-level designs; market-level
  designs use leave-one-crop-out.
- The retail farm share (0.30) is the food-price branch's assumption, not a
  measured value.
- The synthetic-control weights in `20_route_a.R` come from a numerical
  optimizer; reruns differ in the third or fourth significant digit. Every
  other ledger number reproduces to at least five digits.
