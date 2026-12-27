# Pre-2025 research screens

Read [the bite study](BITE.md) and [its estimates](BITE_TABLES.md) for
the five exposure measures. See [the earlier validation](VALIDATION.md)
and [research note](FINDINGS.md) for the other designs and sources.
These are exploratory analyses after inspection.
They run independently from the repository root, outside the retained
designs and manuscript. No downloads, API calls or panel rebuilds are needed
with the existing local cache.

```sh
source scripts/pipeline_helpers.sh
configure_r_library
(
  set -e
  for file in explorations/pre2025/[0-9]*.R; do
    Rscript --vanilla "$file"
  done
)
```

All paths below are relative to `data/intermediate` unless specified. Each
script writes its own aggregate CSVs here. These are local results
ignored by the repository's CSV rule. Stage 15 also writes the review
tables in Markdown.

| Script | Cached inputs | Output files |
| --- | --- | --- |
| 01_processing.R | downstream/case_cohorts.parquet | receipt_windows.csv, prior_calendar.csv, june_starts.csv, processing_changes.csv |
| 02_price_timing.R | [price search](../price_effects/README.md) exposures, tier factors and processed food_prices panels, floors, cost and origin shares | price_timing.csv |
| 03_delayed_report.R | downstream/case_cohorts.parquet, aewr_rate_schedule.parquet, h2a_disclosure_records.parquet | february_offers.csv, february_calendar.csv, february_repeats.csv, february_versions.csv, february_decisions.csv, february_bands.csv, february_contrasts.csv, february_noncertification.csv |
| 04_seasonal_earnings.R | downstream/h2a_county_month_active.parquet, outcomes/qwi_crop_industries_county_quarter.parquet, cps_morg_ag_wages.parquet, aewr_rate_schedule.parquet, processed county_year_panel, ag_wages UI audit | seasonal_earnings.csv, citizen_pairs.csv, qwi_stability.csv, citizen_wages.csv |
| 05_cherries.R | downstream/case_cohorts.parquet, outcomes/oflc_addendum_a.parquet, AMS movement, shipping point and terminal Parquets | cherry_orders.csv, cherry_coverage.csv, cherry_windows.csv, cherry_sensitivity.csv |
| 06_recruitment.R | downstream/case_cohorts.parquet | recruitment.csv, recruitment_changes.csv |
| 07_outage.R | downstream case_cohorts and qcew_county_month_4digit, h2a_disclosure_records, AMS files as in 05, raw epinoaa_nclimgrid May–July 2004–24 | outage_support.csv, outage_windows.csv, outage_checks.csv |
| 08_price_changes.R | same price inputs as 02 including regional retail ads, aewr_rate_schedule.parquet in place of monthly floors | price_changes.csv |
| 09_approvals.R | downstream/case_cohorts.parquet, downstream/uscis_h2a_hub_fy18_26.parquet, aewr_rate_schedule.parquet, processed county_year_panel | approval_coverage.csv, approval_linkage.csv, approval_changes.csv |

## Reproduce only the bite comparisons

```sh
source scripts/pipeline_helpers.sh
configure_r_library
(
  set -e
  for file in explorations/pre2025/1*.R; do
    Rscript --vanilla "$file"
  done
)
```

Stages 10–14 are independent. [bite_helpers.R](bite_helpers.R) supplies
local shared functions. Stage 15 reads their results, checks the two
county panels and independently estimates the continuing-job wage slopes
with ordinary least squares. The [retained bite](../../code/designs/bite/README.md)
and [food prices](../../code/designs/food_prices/README.md) branches own
their existing processed inputs.

| Script | Cached inputs | Output files |
| --- | --- | --- |
| 10_offer_bite.R | processed bite_county_year_panel, retained bite helpers | bite_offer_quartiles.csv, bite_offer_support.csv, bite_offer_prediction.csv, bite_offer_ppml.csv, bite_offer_trends.csv |
| 10b_oews_checks.R | processed bite_county_year_panel, retained bite helpers | bite_oews_followup.csv |
| 11_county_cost.R | processed county_year_panel, downstream/acreage_fsa_county_crop_year.parquet (downstream stage 36) | bite_cost_support.csv, bite_cost_concentration.csv, bite_cost_changes.csv |
| 12_cost_markets.R | processed county_year_panel and food_prices monthly movement state-crop, FOB SKU, terminal hub SKU and retail SKU region panels, aewr_rate_schedule.parquet | bite_market_support.csv, bite_market_changes.csv |
| 13_domestic_bite.R | processed county_year_panel, acs_ag_wages_nativity_micro.parquet | bite_domestic_support.csv, bite_domestic_changes.csv |
| 14_occupation_bite.R | processed county_year_panel, downstream/case_cohorts.parquet, policy_2025/filer/filer_ids.parquet, aewr_oews_occupation_rates.parquet | bite_occupation_support.csv, bite_occupation_changes.csv, bite_occupation_paired.csv, bite_occupation_tracking.csv |
| 15_bite_audit.R | Stage 10–14 results, both processed county panels, case cohorts and occupation rates | BITE_TABLES.md |

The downstream exploration (`explorations/downstream/`) and its inputs are
local to this workspace. Its stages 10 and 21 produce the cases and active
positions. Stage 70 stacks the USCIS files. The
[outcomes exploration](../outcomes/README.md) owns Addendum A
and the industry QWI cache. No changes to those explorations are required.
Case totals use their existing primary-row and cross-year deduplication
rules. The R7 identifier follows filing entities and can use later linkage
evidence. Only observations through December 2024 enter these outcomes.
This is a retrospective exercise with the current files.
