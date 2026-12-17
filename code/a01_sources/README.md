# A01: Source data

These scripts acquire or normalize one external source at a time. Run them
individually from the repository root; the numbering groups related scripts
but is not a command that runs the whole folder.

## Manual execution

Most files are Marimo applications:

```sh
uv run --no-sync marimo edit code/a01_sources/01_aewr_extract_tables.py
```

The ordinary Python source programs can be run directly:

```sh
uv run --no-sync python code/a01_sources/04_02_qcew_quarterly_employment.py
```

Old root-level A paths map here by dropping the leading `a` from the filename.
The sole numbering normalization is `a04_qcew_create_binaries.py`, now
`04_01_qcew_create_binaries.py`.

## Script contracts

| Script | Responsibility | Primary output |
| --- | --- | --- |
| `00_crosswalk_harmonization.py` | Normalize the Census county adjacency source | `county_adjacency2010.parquet` |
| `01_aewr_extract_tables.py` | Assemble historical AEWR tables | `aewr.parquet` |
| `02_01_h2a_match_locations.py` | Parse FY2008--2026 Q4 disclosure and Addendum B files (including FLAG-era FY2020--2026 job-order requirement fields `work_experience_months`, `driver_requirements`, and `additional_job_requirements`, harmonizing FY2021 `SPECIAL_REQUIREMENTS`) and match worksite locations locally. City fields listing several places are split into pieces, attachment notes are stripped and placeholders (VARIOUS, SEE ADDENDUM) are blanked. Three- and four-digit ZIPs in states whose ZIPs begin with zero (CT, MA, ME, NH, NJ, RI, VT, PR, VI) are left-padded to five digits, because some releases drop leading zeros. Matching order per piece is ZIP, county name, exact normalized Census place name, whole-string ratio fuzzy matching that must beat any other county by 5 points (queries under 4 characters and ambiguous names stay unmatched), then exact unique-county names in Census 2010 county subdivisions and USGS GNIS populated places. Reference lists are sorted so results are reproducible. FY2025 Addendum B reports worksite county; FY2026 Q3 omits it and uses the older schema | `h2a_disclosure_records.parquet`, `h2a_addendum_b_records.parquet`, `h2a_location_pieces.parquet` |
| `02_02_h2a_resolve_locations_with_apis.py` | Queue unmatched pieces that carry a city or county name; Gemini suggests a cleaned name and Places looks up both names; a county is accepted only when both share it. Cache-only by default | `h2a_location_api_counties.parquet`; appends to Gemini/Places caches only when networking is enabled |
| `02_03_h2a_assign_worksite_counties.py` | Union piece counties per location (local match, else API answer), attach them to records, then apply record-level fallbacks labeled in `county_fips_fallback_method`: Addendum B coordinates in the address (2010 county polygons, same state only), "within X County" address text, or the case's main-file county in the same state; main-file rows use the case's located Addendum B counties in the same state | `h2a_with_fips.parquet`, `h2a_addendum_b_with_fips.parquet` |
| `02_04_h2a_match_employers.py` | Build conservative, balanced, and high-recall FY2008--2026 Q4 worksite-business identifiers and linkage audits | `h2a_employer_crosswalk.parquet` plus membership, edge, cluster, vintage, and review artifacts |
| `02_05_h2a_geocode_worksites.py` | Prepare actual worksite address batches and parse public Census geocodes with quality/provenance flags | `h2a_worksite_geocodes.parquet` and request/record/address artifacts |
| `03_01_nass_extract_quickstats.py` | Partition raw QuickStats census and survey extracts | `qs_census_*.parquet`, `qs_survey_*.parquet` |
| `03_02_nass_select_quickstats_obs.py` | Select and harmonize downstream NASS observations | Selected census and survey Parquet files |
| `03_03_nass_census_worker_duration.py` | Derive county hired-worker duration shares and hired-labor payroll | `census_ag_hired_worker_duration_county.parquet` |
| `04_01_qcew_create_binaries.py` | Combine annual QCEW archives | `qcew.parquet` |
| `04_02_qcew_quarterly_employment.py` | Aggregate all-ownership NAICS 111/112 reference-month employment by county, year, quarter, and industry | `qcew_county_ag_quarterly_employment.parquet` |
| `04_05_qcew_2026q2_earnings.py` | Download/cache the December 2, 2026 BLS QCEW `2026_qtrly_singlefile.zip` into canonical `data/raw/qcew_episode_2025_2026/` (superseding the November 14 Q1-only archive) and extract private county-quarter earnings (`2014--2026Q2`) across `NAICS 111, 112, 115, 1151, 115115, 10` (`H2A_ACQUIRE_QCEW_2026Q2=1` for live download) | `qcew_county_ag_quarterly_earnings_2026q2.parquet` |
| `04_06_qwi_ag_demographics.py` | Unified Census QWI private county-quarter employment and earnings (`2007--2026Q1`) across `NAICS 111, 112, 115` and 5 demographic slices (`all`, `hispanic`, `non_hispanic`, `less_than_hs`, `high_school`; supersedes retired `04_03_qwi_quarterly_employment.py` and `04_04_qwi_quarterly_earnings.py`; `H2A_ACQUIRE_QWI_DEMO=1` for live Census API pulls) | `qwi_county_ag_demographics_earnings.parquet` |
| `05_01_oews_geographic_crosswalk.py` | Harmonize OEWS reporting areas to counties | `oews_area_definitions.parquet` |
| `05_02_oews_binaries.py` | Combine historical OEWS releases | `oews.parquet` |
| `06_01_croplandcros_cdl_aggregate_using_exactextract.py` | Aggregate CDL rasters to county crop counts | County crop-pixel counts |
| `06_02_croplandcros_cdl_extract_crop_name.py` | Convert county crop counts to labeled acres | `croplandcros_county_crop_acres.parquet` |
| `06_03_croplandcros_cdl_nass_quickstats_crop_crosswalk.py` | Generate candidate NASS-to-CDL mappings | `nass_to_cdl_mappings.jsonl` |
| `06_04_croplandcros_cdl_calculate_synthetic_price_and_yield.py` | Review mappings and construct synthetic crop series | NASS-CDL crosswalk and synthetic price/yield files |
| `06_05_croplandcros_cdl_crop_type.py` | Classify CDL crops for analysis | `cdl_crop_type.parquet` |
| `07_state_minimum_wages.py` | Fetch FRED release 387 (`FRED_API_KEY`) onto a complete 51-state/DC × federal-year grid (`state_min_wage`, `federal_min_wage`, `prevailing_min_wage`; no ag coverage coding) | `state_year_min_wage.parquet` |
| `08_bea_farm_nonfarm_emp.py` | Extract archived county employment and farm-income tables (CAEMP25N and CAINC45, discontinued after 2022), the continuing CAINC5N farm-earnings lines, and map BEA combined areas to canonical counties | Trimmed BEA files and farm employment |
| `09_01_h2a_prediction_pull_noaa.py` | Build annual county climate predictors | Climate basis Parquet |
| `09_02_h2a_prediction_pull_gnatsgo.py` | Build county soil predictors | gNATSGO soil-cell Parquet |
| `10_mymarketnews_get_reports.py` | Download USDA AMS MyMarketNews (MARS API v1.2, `2004--2026`) reports across `terminal`, `shipping`, `movement`, `retail_sc` (`FVWRETAIL` national + `Report by Region`), and optional `retail_dairy`/`retail_lpe` families (cache-only dry plan unless `H2A_ACQUIRE_MYMARKETNEWS=1`; supports `H2A_MYMARKETNEWS_FAMILIES`, `H2A_MYMARKETNEWS_START_YEAR`/`END_YEAR`, `H2A_MYMARKETNEWS_REFRESH_MANIFEST=1`, `H2A_MYMARKETNEWS_REFRESH_YEARS`) | Manifest, headers, `no_reports` cache, and partitioned raw report Parquets |
| `11_risk_management_agency_summary_of_business_binaries.py` | Convert RMA Summary of Business archives | Coverage and type-practice-unit Parquet files |
| `12_risk_management_agency_actuarial_data_master_binaries.py` | Inspect ADM price records and layouts | No persistent artifact yet |
| `13_farm_labor_survey.py` | Parse annual FLS wages and pair quarterly regional worker/wage tables from the same release | `fls_region.parquet`, `fls_region_quarterly_workers.parquet`, `fls_region_quarterly_wages.parquet`, and auxiliary files |
| `14_cps_morg_ag_wages.py` | Acquire/normalize IPUMS CPS Basic Monthly Outgoing Rotation Group (`2019-01`--`2026-10`, 93 non-ASEC samples, `ELIGORG == 1`) direct hourly wages, agricultural/placebo flags, and DDI-decoded nativity/settlement indicators (`H2A_ACQUIRE_CPS=1` for live IPUMS API extract) | `cps_morg_ag_wages.parquet` |
| `15_acs_ag_wages_nativity.py` | Acquire/normalize filtered IPUMS USA ACS 1-year (`2008--2024`, `OCC2010` in `6040, 6050, 9640`) agricultural hourly wages with `CITIZEN`, `BPL`, `YRIMMIG`, `GQ`, `HISPAN`, and `EDUC` (leaving frozen `acs_1year_for_wages.parquet` untouched; `H2A_ACQUIRE_ACS_NATIVITY=1` for live IPUMS API extract) | `acs_ag_wages_nativity_micro.parquet` |
| `16_bls_food_prices.py` | Download/cache comprehensive BLS food and agricultural monthly price series (`2004--2026`) directly via the official BLS Public Data API v2 (`BLS_API_KEY` in `.env`, cache-only dry plan unless `H2A_ACQUIRE_BLS_FOOD_PRICES=1`): `ap` Average Price Food (`U.S. + 4 Census regions`), `cu` complete CPI-U Food & Beverage hierarchy (`U.S. SA/NSA + 4 regions + 9 Census divisions + 23 MSAs`), and `wp` PPI Farm Products & Processed Foods (`WPU01*` individual crops + `WPU02*`) | `data/raw/bls_food_prices/manifest.json`, `bls_ap_food_prices.parquet`, `bls_cpi_food_prices.parquet`, `bls_ppi_food_prices.parquet` |

## Ordering and credentials

- H-2A location matching runs `02_01`, `02_02`, then `02_03`, once each.
  `02_02` makes no network calls unless its notebook switch is turned on in
  `marimo edit` (or `H2A_RUN_LOCATION_APIS=1` is set, which turns the switch on
  by default and is how runner/exported runs enable it); otherwise every answer
  comes from the caches in `data/intermediate/cache` and the script prints how
  many Gemini requests (`GEMINI_MODEL`, low thinking, 20 locations each, one
  batch job per source; cached answers from other models are ignored but kept),
  Places text searches (at most 600 per minute) and Places details
  requests (at most 9 per second) a live run needs. There is no automatic
  retry; caches are appended or rewritten in place every 50 requests, and a
  pending Gemini batch job is resumed from its job-ID file on the next run
  (`H2A_GEMINI_MAX_WAIT_SECONDS`, default 3600, bounds the wait). Run `02_04`
  after `02_03`; it reads both with-FIPS files without rewriting them,
  classifies source roles without outcomes, and retains raw identity and role
  fields as membership keys. It always writes the seeded 200-pair review
  sample. With `ALLOW_PENDING_REVIEW = True` (the current setting, for the
  FY2026 Q4 extension) incomplete labels publish v2 with review status `pending`;
  with `False` it stops without promoting until
  `data/raw/h2a/employer_linkage_review_labels.csv` contains one valid label
  for every pair. See the grounded
  [worksite-business linkage contract](../../content/contracts/employer-linkage.md).
- Within the NASS family, run `03_01` before `03_02`, and `03_02` before
  `03_03`.
- Quarterly QCEW uses ownership components 1, 2, 3, and 5 for both NAICS 111
  and 112. A county-industry-quarter is disclosed only when every reported
  ownership component is disclosed; suppressed totals remain null. The key is
  `county_fips, year, qtr, industry_code`, with disclosure component counts and
  `qcew_reference_month_emplvl` retained as source diagnostics.
- FLS quarterly worker and wage rows are selected as a release pair. The
  selected annual-report release is preferred; otherwise the latest paired
  release no later than it is used. The supported 2010--2023 keys are complete.
  USDA did not conduct the April 2011 survey, so those 17 region rows carry an
  explicit `survey_not_conducted` value status rather than fabricated values.
  The wage artifact retains `fls_field_hourly_wage`,
  `fls_livestock_hourly_wage`, `fls_field_livestock_hourly_wage`, and
  `fls_all_hired_hourly_wage` plus paired release and source-table metadata.
- Within the CDL family, run `06_01` through `06_05` in numeric order.
- Rebuild each county-bearing producer after changing the geographic contract;
  downstream scripts do not rename or repair stale artifact schemas.
- `GOOGLE_GEMINI_API_KEY` is used by `02_02`, `03_02`, `06_03`, and `06_04`;
  `GOOGLE_PLACES_API_KEY` by `02_02` (both only with `H2A_RUN_LOCATION_APIS=1`); `FRED_API_KEY` by `07`; `BLS_API_KEY` by `16` (only with `H2A_ACQUIRE_BLS_FOOD_PRICES=1`); and
  `USDA_MYMARKETNEWS_API_KEY` by `10` (only with `H2A_ACQUIRE_MYMARKETNEWS=1`). `04_06` uses `CENSUS_API_KEY` (only with
  `H2A_ACQUIRE_QWI_DEMO=1`) and caches each state-industry-slice API response
  for resumable downloads.

## Audited wage and historical labor inputs

`02_01` also owns employment-period harmonization in its local
`disclosure_date_helpers` cell. It retains certification, requested, employment,
and job-order source dates separately and publishes `period_begin_date`,
`period_end_date`, `period_date_basis`, `application_begin_date`, and
`application_date_basis`. B01 and source-level designs consume these fields
directly. See the [date mapping](../../content/contracts/h2a-worksite-exposure.md).
After changing this mapping, rerun `02_01`, cached `02_02`, `02_03`, B01/01 and
B01/01b. If start-year certified positions changed within the prediction's
training window, refit B01/07 and rescore B01/08 before rebuilding shared/design
panels. Archive the old training checkpoint and log first: the optimizer's
resume check does not detect changed training outcomes. Identity keys are
unchanged; employer linkage needs rebuilding only if its source identity inputs
changed.

`01_aewr_extract_tables.py` uses only cached files. Its tracked
`aewr_rate_schedule_manifest.csv` supplies reviewed source/effective dates;
`aewr_policy_events.csv` supplies policy events and confounders. It owns
`aewr.parquet` (1990--2025 annual references), `aewr_rate_schedule.parquet`,
`aewr_occupation_skill_rates.parquet` (cached 2025--2027 lookup vintages),
`aewr_oews_occupation_rates.parquet` (2023-rule rates for occupations outside
the common field-and-livestock group, 2023-03-30 to 2025-08-28, read from the
cached workbooks in `data/raw/aewr_2023_oews_occupation/flag`),
`aewr_policy_events.parquet`, `aewr_reference_rate_source_audit.parquet`,
`aewr_2009_nonstatutory_wages.parquet`, and `aewr_source_manifest.json`.
The canonical 2009 rate is null. See the
[AEWR input contract](../../content/contracts/aewr-inputs.md).

The tracked, hand-maintained `state_ag_minwage_coverage.csv` dates each
state's minimum-wage coverage of hired farmworkers from 2008 on. Each spell
has an `applicable_floor` (`state_minimum`, `federal_minimum`, or
`ag_specific_rate` with a numeric `ag_min_wage`), a citation, a source URL,
and a confidence level. The research notes are in
`state_ag_minwage_coverage_notes.md`. `code/c01_clean/04_state_minimum_wages.R`
reads both `state_year_min_wage.parquet` (produced by `07_state_minimum_wages.py`
from FRED release 387 using `FRED_API_KEY`, superseding the retired
`code/utilities/pull_fred_minimum_wages.R` utility) and
`state_ag_minwage_coverage.csv` directly. Edit the coverage table only with a
cited source, and rerun the c01 script and the shared panel afterwards.

The Census hired-labor normalizer retains available 1997 and 2002 history
alongside 2007--2022, with missing/suppressed totals left missing.
It is a Marimo application. To export and execute either changed source app,
use the existing helper, for example:

```sh
bash -c 'source scripts/pipeline_helpers.sh; run_step code/a01_sources/03_03_nass_census_worker_duration.py'
```

H-2A location matching reads two manually placed public gazetteers, retrieved
2026-10-19 and never refreshed silently:

| File | Provider and URL | SHA-256 |
| --- | --- | --- |
| `data/raw/geographic_crosswalks/census/national_cousub.txt` | Census Bureau 2010 ANSI county subdivision codes, <https://www2.census.gov/geo/docs/reference/codes/files/national_cousub.txt> | `cb22b6b41fdf2fd5c10d0cbe55d92cb730e822162b1bd3ad58f18fb4359cec79` |
| `data/raw/geographic_crosswalks/usgs_gnis/DomesticNames_National_Text.zip` | USGS GNIS Domestic Names, national text file (public domain; provider revision of 2026-09-29), <https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_National_Text.zip> | `180651b9fba01e65fc65182fb61de5be73bf6f42082a1b9b82cca2f74d3c16e9` |

Only GNIS `Populated Place` features without `(historical)` are used. GNIS
county codes are current: Connecticut planning-region rows are dropped (its
towns are county subdivisions), Alaska 02158/02063/02066 map to 2010 codes
02270/02261/02261, and codes outside the 2010 county list are dropped. A name
found in more than one county within a state is ignored. No credentials are
needed; replacing either file is a declared source revision.

`02_05_h2a_geocode_worksites.py` owns point-geocoding records, addresses,
request batches, geocodes and manifest under the `h2a_worksite_geocode*` names.
It reads actual Addendum B worksite streets and the separate main disclosure
`WORKSITE_ADDRESS` fields for FY2020--2024. Main records retain an unresolved
case/worksite linkage flag; employer mailing addresses are never substituted.
Default execution prepares requests and reads caches without networking.
With `H2A_RUN_PUBLIC_GEOCODER=1`, the public Census geography batch endpoint
receives at most 10,000 addresses per request and 50 batches per run. Timeout
is 10 seconds to connect/120 seconds to read, with no automatic retry; the
first failure stops further requests. Successful complete responses are cached
immutably by request hash in `data/raw/h2a/census_geocoder`. Subsequent runs
resume missing batches. The current benchmark/vintage, request/response hashes
and retrieval time are retained; the moving provider vintage is not represented
as 2010 geometry. No API key is needed. Address-range matches still require
coordinate-quality, boundary-vintage and outcome-linkage review before spatial RD.

## Shared baseline through 2025

The main and Addendum B filename registries in `02_01` include the cached
`H-2A_Disclosure_Data_FY2026_Q4.xlsx` and
`H-2A_Addendum_B_Employment_FY2026_Q4.xlsx`. FY2026 Q4 completes the fiscal year and
supplies later decisions on 2025 starts; it does not establish a complete 2026 calendar.
Run `02_01` through `02_04`, B01 `01` and `01b`, then the shared-panel runner
after changing this vintage. FY2026 Addendum B has no reported county column.
The existing location-cache and pending-review policies continue to apply.

`data/raw/fred/WPU01.csv` includes twelve months for 2025. The public
[FRED WPU01 table](https://fred.stlouisfed.org/data/WPU01) was retrieved on
2026-10-26; `WPU01_2025_refresh_source.txt` and
`WPU01_2025_refresh_manifest.json` in the same raw directory retain the
source snapshot, hashes and revisions. The refresh replaced only 2025 rows.
C01 `03` rejects partial required years before computing annual averages.
