# Food-price pass-through branch instructions

- This standalone design branch stays outside `scripts/run_all.sh` and never
  mutates `code/a01_sources`, `code/b01_derived`, `code/c01_clean`,
  `code/c02_build`, or shared panels.
- Treatment construction, seasonal origin-exposure weights, and crop-class
  definitions live here, never in `b01_derived` or `c01_clean`/`c02_build`.
- All geographic keys use canonical string FIPS (`state_fips` two digits)
  validated via `h2a.geography`.
- Keep all price and quantity outcomes reproducible from local cached AMS
  (`ams_*.parquet`) and pure BLS (`bls_*_food_prices.parquet`) artifacts.
