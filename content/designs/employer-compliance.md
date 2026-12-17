+++
title = "Multi-regime employer lock-in and regulatory avoidance"
description = "Standalone 2008--2026 branch for sunk-cost employer retention hazards, 6-year entrant cohort survival, cleaned annual AEWR resets, 2022 surety-bond bunching, and 2023 occupation-rule pass-through and trucking-wording scrubbing."

[extra]
scopes = ["code/designs/employer_compliance", "scripts/run_employer_compliance.sh", "outputs/reports/employer_compliance.md"]
+++

`code/designs/employer_compliance` is a standalone, fail-closed post-inspection
branch outside `scripts/run_all.sh` that promotes the 2008--2026 multi-regime
structural anatomy and regulatory-avoidance findings without modifying shared
`code/c01_clean/`, `code/c02_build/`, or `code/designs/policy_2025/` inputs.

{{ <grounding path="scripts/run_employer_compliance.sh" anchor="employer-compliance-runner" sha256="f6ac2b98ebdc8291abfb801d68f49e163d1d0f913c783dc362a743ba17f13ba0" /> }}

Run from the repository root:

```sh
DRY_RUN=1 ./scripts/run_employer_compliance.sh
./scripts/run_employer_compliance.sh
```

## Scope and core empirical findings

1. **2008--2025 employer lock-in and annual AEWR resets (`01_hysteresis_and_resets.R`)**:
   - Across reconciled non-association R7 filers (`FY2015--FY2024`), next-year
     retention rises monotonically from `76.0%` (`67.2%` position-weighted;
     median `3` positions) for Year-1 entrants to `92.8%` (`96.3%`
     position-weighted) at Years 6--9 and `94.3%` (`98.0%` position-weighted;
     mean `51.4` positions) at Years 10+.
   - Across `8,580` post-washout entrant cohorts first certified in
     `FY2012--FY2019`, `48.7%` remain active six years later, surviving entrants
     nearly double in mean scale (`21.4` to `39.6`), and total cohort volume
     including exits remains at `90.1%` of entry-year certifications.
   - In non-MW-binding annual FLS updates of at least `$0.10/hr` (`FY2015--FY2024`,
     `+/-$0.01` tolerance), `97.2%` of upward-reset filings (`34,252` cases,
     `402` state-updates) snap to the new AEWR versus `83.8%` on downward resets
     (`1,382` cases, `24` state-updates; `7.9%` at the old floor, `14.2%`
     strictly above the new floor).
2. **November 14, 2022 H-2ALC surety-bond rule (`02_bond_thresholds.R`)**:
   - Promotes `explorations/historical_usage/policy/bond_thresholds.R`:
     exact-one-worker-below (`149/199/249/299`) H-2ALC applications jump
     `+31.6 pp` relative to non-contractor individual employers
     (filer-clustered 95% CI `[+19.4, +43.7]`, `N = 487`; quiet early-window
     split-year placebo `-2.7 pp`, `[-16.9, +11.4]`), while retaining broader
     five-size and non-step caveats explicitly.
3. **March 30, 2023 occupation-disaggregation rule (`03_rule2023_passthrough_and_scrubbing.R`)**:
   - Continuing R7 `filer x state x SOC` cells (`2022 -> 2023`, `State FE`,
     `N = 8,285`, 47 states) pass through **`$0.885`** per statutory dollar of
     non-field OEWS wedge (`CV3J SE 0.057`, 95% CI `[0.771, 0.999]`;
     equal-weighted `0.868 [0.026]`; within-employer `Filer + State FE`
     `0.816 [0.043]`; 2-year `2022 -> 2024 State + SOC FE` `0.902 [0.142]`;
     `2021 -> 2022` placebo `-0.032 [0.019]`). One South Dakota construction
     cell (`FIPS 46`) drives the noisy single-year `State + SOC FE` (`0.454
     [0.429]` vs. `0.848 [0.192]` dropping SD).
   - Non-field hourly offers jumped from `$15.31` (`74.2%` at FLS) to `$22.16`
     (`71.6%` at OEWS), snapped back to `$18.41` (`70.1%` at FLS) during the
     5-week August 29--October 1, 2025 vacatur, and re-anchored to IFR Skill I
     (`51.9%`) and Skill II (`32.0%`). A paired 46-state CV3J test of 2023
     upward minus 2025 baseline downward pass-through yields `+0.206 [0.149]`
     (`p = 0.174`), not distinguishable from zero.
   - Explicit trucking wording in recurring `45-2091` equipment-operator cells
     collapsed from `30.2%` to `2.9%` (`-27.2 pp`, `N = 2,219`; placebo `0.000`).
     Among `959` pre-rule `45-2091` filer--states mentioning trucking, `66.2%`
     scrubbed the wording and filed zero `53-3032` orders versus `9.2%`
     switching/unbundling (`7:1` ratio). Trucking wording stayed flat in FY2026
     (`3.1%` recurring) because the 2025 IFR retained separate `53-3032` OEWS
     floors (`+$6.80/hr` median Skill-I penalty), and cross-state continuous
     `53-3032` penalty gradients are null (`-0.019 [0.024]`, corner response).

## Validation and published products

Stage `04_validate_and_report.R` enforces `182` structural, conservation, and
`1e-10` fixture-parity checks across five pinned reference CSVs before
publishing `27` byte-verified artifacts (`outputs/tables/employer_compliance/*.csv`,
`table_employer_hysteresis.tex`, `table_rule2023_and_notches.tex`,
`fig_employer_hysteresis.{pdf,png}`, `fig_three_notches.{pdf,png}`,
`outputs/reports/employer_compliance.md`, and
`outputs/reports/employer_compliance_provenance.json`).
