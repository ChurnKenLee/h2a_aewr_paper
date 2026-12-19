# B01: Derived data

These scripts turn A-stage source artifacts into aggregates, proxy measures,
and prediction inputs. Geographic identifiers are normalized by their owning
producer; run only the artifact family you need from the repository root.

## Manual execution

Run R scripts with `Rscript --vanilla` in the project library:

```sh
bash -c 'source scripts/pipeline_helpers.sh; run_step code/b01_derived/01_h2a_aggregation_nodupes.R'
```

The Python files are Marimo applications:

```sh
uv run marimo edit code/b01_derived/02_price_index_nass_synthetic_cdl.py
uv run marimo edit code/b01_derived/07_h2a_prediction_elastic_net.py
uv run marimo edit code/b01_derived/08_h2a_prediction_from_estimated_weights.py
```

Old root-level B paths map here by dropping the leading `b` from the filename;
the remaining family and substep numbers are unchanged.

## Script contracts

| Script | Responsibility | Primary output |
| --- | --- | --- |
| `01_h2a_aggregation_nodupes.R` | Aggregate worksite records without duplicating case totals and count positive-certified linked worksite businesses | `h2a_aggregated.parquet` |
| `01b_h2a_worksite_exposure.py` | Audit case allocation and expand labeled worksite intervals to months | `h2a_worksite_months/` and `h2a_worksite_county_year_exposure.parquet` |
| `02_price_index_nass_synthetic_cdl.py` | Construct county-year chained Fisher crop price and quantity indexes | `price_index_fisher_county_year.parquet` |
| `03_01_acs_extract.R` | Request, cache, and convert ACS extracts | One-year wage and five-year imputation extracts |
| `03_02_acs_immigrant_imputation.R` | Impute and aggregate immigrant agricultural labor | `acs_immigrant_imputed.parquet` |
| `03_03_acs_cz_wage_quantile.R` | Estimate weighted commuting-zone wage quantiles | `acs_czone_wage_quantiles.parquet` |
| `04_acs_qcew_crop_animal_employment_ratio.R` | Combine ACS and QCEW crop/animal employment shares | `acs_qcew.parquet` |
| `05_02_oews_farm_wages.R` | Map source-published OEWS agricultural occupation employment and wages to counties while retaining reporting areas | `oews_county_area_year_occupation.parquet` |
| `05_03_qcew_ag_wages.R` | Aggregate separate all-ownership NAICS 111, NAICS 112, and all-sector employment and nominal wage bills to 2010-vintage county-years | `qcew_county_year.parquet` |
| `06_nawspad_work_hours.R` | Derive regional work hours and seasonality | `nawspad.parquet` |
| `07_h2a_prediction_elastic_net.py` | Fit cutoff-specific H-2A PPML models from climate normals, static soil features, and fixed 2011 employment | Stamped model Parquet and diagnostics |
| `08_h2a_prediction_from_estimated_weights.py` | Score every completed compatible PPML model once per county | `h2a_prediction_using_elastic_net_by_cutoff.parquet` keyed by cutoff and county |
| `09_ams_harmonize.py` | Harmonize cached USDA AMS MyMarketNews reports (`2004--2026`, excluding ornamentals) across Shipping Point FOB, Terminal Market (weekly within-SKU), Movement (Truck/Air/Boat + National Rail in physical pounds), and `FVWRETAIL` (`3324`) with import-first canonical string `state_fips` mapping and balanced core-hub flags. Shipping Point rows keep the reporter's appearance, quality and condition descriptors (`appearance_norm`, `quality_norm`, `condition_norm`) and supply, demand and market tone (`supply_tone`, `demand_tone`, `market_tone`); Terminal weekly SKU rows keep quote counts by descriptor class (`n_appearance_fine`, `n_appearance_below`, `n_quality_above`, `n_quality_below`, `n_condition_below`, `n_holdovers`; "below" is Fair/Ordinary/Poor, "above" is Good/Fine/Premium). Descriptors never enter `sku_key`, so prices and keys are unchanged | `ams_shipping_point_daily.parquet`, `ams_terminal_market_sku_weekly.parquet`, `ams_movement_daily.parquet`, `ams_movement_origin_monthly.parquet`, `ams_retail_specialty_crops_weekly.parquet`, `ams_origin_geo_audit.parquet`, `ams_harmonization_audit.json` |

## Dependencies

- `01` consumes the final A02 H-2A location outputs and the reviewed A02 v2
  worksite-business membership artifact (FY2008--2026 Q4, review pending).
  The FY2026 release is the complete fiscal year; start-year 2025 totals can still be
  revised by FY2027 decisions. Rebuild both `01` and `01b` after refreshing these source records. The employer columns keep their
  historical names but now count positive-certified linked worksite businesses;
  all non-employer allocation formulas are unchanged. Extending the source
  vintage can revise historical imputed hours (pooled mean) and business counts
  (full-vintage identity evidence), even when certified positions are unchanged.
- `02` consumes A06 CDL acres and synthetic price/yield outputs.
- Run `03_01` before `03_02`, `03_03`, and `04` (unused `05_01_acs_ag_wage.R` was retired after `code/a01_sources/15_acs_ag_wages_nativity.py` superseded ACS agricultural wage extraction).
- `04` also requires A04 annual QCEW. `05_02` requires both A05 OEWS artifacts;
  it repeats each reporting area's source measures for its mapped counties,
  retains separate county-area-occupation rows, and leaves occupation pooling,
  wage-bill construction, and other derived statistics to downstream consumers.
- `05_03` requires A04 annual QCEW and the A00 2010 county-adjacency artifact.
  It retains separate crop-sector, animal-sector, and all-sector source totals
  plus disclosure flags; it constructs no average wage. QCEW disclosure-coded
  cells remain missing, and nonallocatable source geographies are excluded
  rather than repaired downstream. The NAICS 112 fields are
  `qcew_animal_sector_annual_avg_emplvl`,
  `qcew_animal_sector_total_annual_wages`, and
  `qcew_animal_sector_disclosed`.
- `07` requires `01` plus the A08 BEA and A09 climate/soil artifacts.
- `08` consumes the cutoff-specific model Parquets from `07` plus the same BEA,
  climate, and soil artifacts.
- The cutoff, model-specification, scoring, and downstream panel invariants are
  documented in the grounded
  [H-2A prediction contract](../../content/contracts/prediction-model.md).
- `03_01` requires `IPUMS_API_KEY`. Other B scripts use local artifacts only.

`01` additionally owns `h2a_case_allocation_source.parquet` (including cases
outside the positive-certified branch) and `h2a_allocated_worksites.parquet`.
The latter preserves raw date/staffing evidence, the source-selected employment
period and its basis, and allocation before date exclusions, hours imputation
and county splits. The county aggregate uses that employment period without
case-modal or manual date repairs. Start-only records contribute positions and
business counts; complete intervals are required for duration measures.
Application/status counts share the source-selected intended-start cohort.
Requested-position and requested-hour totals retain missingness if any
contributing allocation is unknown; only calendars with no allocated records
receive zero. Rebuild `01`, C01 `05` and `13`, then C02 `01` to propagate this
distinction. Certified counts and their allocation are unchanged.

`01` also reads the A01 AEWR producer's annual reference, 2023-rule occupation
rates and 2025-rule skill-tier rates to classify hourly wage offers
(`cert_hours_with_hourly_wage_and_aewr_start_year` and
`cert_hours_at_aewr_start_year`). The annual start-year-or-prior-year rule
applies in every year; from 2023-03-30 a dated occupation or U.S.-worker
skill-tier rate in force for the job in the year ending on the contract start
date counts as well. Run the A01 AEWR producer first, then `01`, C01 `05` and
`13`, and C02 `01`. The rule is stated in the
[AEWR input contract](../../content/contracts/aewr-inputs.md).

Run `01b` after `01` and the A01 AEWR producer. It reads the allocated-worksite
artifact and dated FLS references and owns the fiscal-year monthly partitions,
county-year exposure, `h2a_worksite_exposure_audit.parquet`,
`h2a_case_allocation_audit.parquet`, `h2a_worksite_exposure_coverage.parquet`, and
`h2a_worksite_exposure_manifest.json`. See the
[worksite exposure contract](../../content/contracts/h2a-worksite-exposure.md).
It does not replace the historical certification counts or refit the prediction.

```sh
bash -c 'source scripts/pipeline_helpers.sh; run_step code/b01_derived/01b_h2a_worksite_exposure.py'
```
