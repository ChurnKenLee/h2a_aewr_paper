# Outcome data inventory

Generated 2026-12-19 11:41 UTC by `99_inventory.py`.

## Raw downloads (`data/raw/outcomes/`)

| Source folder | Files in manifest | Bytes | Earliest retrieval | Latest retrieval |
| --- | --- | --- | --- | --- |
| `banxico_remittances` | 4 | 711,010 | 2026-12-19T10:18:04Z | 2026-12-19T10:18:05Z |
| `fsa_crop_acreage` | 16 | 314,196,004 | 2026-12-19T10:07:24Z | 2026-12-19T10:07:37Z |
| `oflc_addenda` | 19 | 37,627,994 | 2026-12-19T10:05:45Z | 2026-12-19T10:06:01Z |
| `quickstats_2026` | 6 | 48,576,077 | 2026-12-19T10:18:31Z | 2026-12-19T10:18:31Z |
| `qwi_crop_industries` | 2550 | 1,185,948,337 | 2026-12-19T10:31:50Z | 2026-12-19T10:31:50Z |
| `rma_sob` | 4 | 24,317,425 | 2026-12-19T10:05:55Z | 2026-12-19T10:06:02Z |
| `uscis_h2a_hub` | 9 | 9,205,893 | 2026-12-19T10:05:50Z | 2026-12-19T10:05:52Z |

## Parsed tables (`data/intermediate/outcomes/`)

| Table | Rows | Columns | Key | Key unique | Coverage | Geographic check | SHA-256 (first 12) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `oflc_addendum_a.parquet` | 396,669 | 13 | none declared | n/a | fiscal_year 2020 to 2026 | no canonical geography | `2d4581ae0116` |
| `oflc_addendum_b_housing.parquet` | 165,210 | 29 | none declared | n/a | fiscal_year 2020 to 2026 | no canonical geography | `d76cfdcff65b` |
| `job_order_terms.parquet` | 141,772 | 72 | fiscal_year, source_row | yes | fiscal_year 2020 to 2026 | no canonical geography | `ef7f9ef042e9` |
| `two_tier_case.parquet` | 92,287 | 29 | fiscal_year, case_number | yes | fiscal_year 2023 to 2026 | no canonical geography | `534854de162c` |
| `uscis_h2a_employer_hub.parquet` | 91,889 | 17 | none declared | n/a | file_fiscal_year 2015 to 2023 | no canonical geography | `35bb9a99b2e4` |
| `rma_sob_cov_2025_2026.parquet` | 331,942 | 29 | none declared | n/a | commodity_year 2025 to 2026 | no canonical geography | `cedc29c7b76b` |
| `rma_sob_tpu_2025_2026.parquet` | 1,100,445 | 28 | none declared | n/a | commodity_year 2025 to 2026 | no canonical geography | `c86a261bc085` |
| `fsa_crop_acreage_county.parquet` | 2,802,695 | 19 | none declared | n/a | crop_year 2009 to 2024 | passed: county_fips, state_fips | `19082f945857` |
| `qwi_crop_industries_county_quarter.parquet` | 5,630,415 | 34 | county_fips, year, qtr, industry_code, slice_type, slice_value | yes | year 2010 to 2026 | passed: county_fips, state_fips | `a22e45ffc799` |
| `quickstats_2026_pull.parquet` | 45,743 | 43 | none declared | n/a | year 2025 to 2026 | no canonical geography | `0f194586ad2e` |
| `banxico_remittances_by_us_state.parquet` | 2,970 | 7 | series_id, date_text | yes | date 2013-01-01 to 2026-07-01 | no canonical geography | `701e1776954a` |

## Problems

None found by these checks.
