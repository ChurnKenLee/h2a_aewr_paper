# Agricultural wages branch instructions

- Read `README.md`, `design.json`, and `content/designs/ag-wages.md` before
  changing specifications.
- All analyses in this branch are post-inspection; Stage 01 (`QCEW 2025Q4-2026Q2`)
  must remain explicitly labeled as a second look / update following the
  November 14, 2026 interim `2025Q4-2026Q1` look in `code/designs/policy_2025`.
- Never modify active frozen `code/designs/policy_2025` inputs (`9` active
  H-2A/panel/schedule/CDL inputs verified in Stage 05), hashes, or fixtures,
  nor overwrite the shared `data/processed/county_year_panel.parquet`.
- State UI H-2A classifications in `sources/ui_h2a_statutes_verified.json`
  require verbatim primary statutory/agency text with explicit audit of expired
  1980/1993 sunset clauses; keep unverified or conflicting states `ambiguous`.
- Preserve honest nulls, cluster-deletion failures, placebo distributions, and
  80% MDEs across all four empirical pillars.
- Default execution via `scripts/run_ag_wages.sh` consumes only cached local
  inputs and must not make network calls or read `.env` credentials.
