# Employer compliance and multi-regime anatomy instructions

- Read `README.md`, `design.json`, and `content/designs/employer-compliance.md`
  before editing. All analyses here are post-inspection; do not describe them
  as preregistrations.
- Keep this branch standalone outside `scripts/run_all.sh` and strictly read-only
  on shared `c01_clean`/`c02_build`/`b01_derived` artifacts and `policy_2025`
  outputs.
- Geographic identifiers must remain canonical strings via
  `code/c00_shared/geography.R`; never coerce FIPS codes to numeric storage.
- Preserve every honest null (continuous state penalty gradients, FY2026
  non-rebound of `45-2091` trucking wording, formal 46-state CV3J upward vs.
  downward pass-through contrast, bond split-year/placebo caveats, and the SD
  `FIPS 46` LOO diagnostic in 2022--2023 `State + SOC FE`).
- Never relax `1e-10` fixture validation in `04_validate_and_report.R` or
  hand-edit generated LaTeX tables, figures, or reports.
