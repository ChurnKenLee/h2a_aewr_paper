+++
title = "Crew-size adjustment, 15-region inference, and distributional CDF-DiD"
description = "Standalone 2010--2026 JAX x64 branch providing 15-former-region CV3J dyad-corrected inference and 100k stratified G-space RI on Track 1 county PPML and employer crew-size transitions, integer-rounded worker-count hygiene, pre-policy spell-duration stickiness hazards h(d), and Kim--Wooldridge Logit QMLE CDF-DiD on DHS arc-changes."

[extra]
scopes = ["code/designs/crew_adjustment", "scripts/run_crew_adjustment.sh", "outputs/reports/crew_adjustment.md"]
+++

`code/designs/crew_adjustment` is a standalone, cache-only post-inspection
empirical branch outside `scripts/run_all.sh` that upgrades finite-sample
inference on Track 1 county H-2A quantities and formalizes employer crew-size
transitions, stickiness decomposition, and distributional CDF-DiD without
modifying shared `code/c01_clean/`, `code/c02_build/`, or frozen
`code/designs/policy_2025/` artifacts.

{{ <grounding path="scripts/run_crew_adjustment.sh" anchor="crew-adjustment-runner" sha256="432ee3d68c6ab8db93ee8ea76e3b83bef9db73dac1b47dad8daa492c6f74213f" /> }}

Run from the repository root:

```sh
DRY_RUN=1 ./scripts/run_crew_adjustment.sh
./scripts/run_crew_adjustment.sh
```

## Four-pillar design and core findings

1. **Track 1 county PPML — 15-former-region `CV3J` and 100k stratified $G$-space RI (`02_estimate_crew_adjustment.py`):**
   - Algebraically reproduces all six `policy_2025` Track 1 PPML specifications
     (`B_primary_hours`, `B_primary_cert`, `B_primary_log_rate_hours`,
     `B_primary_log_rate_cert`, and FY2024--FY2025 placebos across `2,921`
     counties, `46` states, `15` multi-state former AEWR regions) to `< 1e-10`.
   - Under `Former-Region x FY` fixed effects, five regions are two-state dyads
     (`AZ--NM`, `OR--WA`, `NC--VA`, `OK--TX`, `IA--MO`; `37.8%` of sample
     hours). Deleting either state in a dyad drops the identical pairwise
     contrast twice, mechanically inflating 46-state jackknife variance by more
     than `2x` on dyads. Switching to design-consistent **15-former-region
     `CV3J`** ($t(14)$) shrinks SEs by `27.2%--35.7%`, tightening primary hours
     95% CI from `[-0.60, +0.44]` (`MDE = 0.72`) to **`[-0.45, +0.29]`**
     (`MDE = 0.48`, `p_RI,100k = 0.603`, 5k exact Newton PPML RI `0.733`) and
     log-rate hours to **`[-0.33, +0.20]`** (`MDE = 0.35`). `AZ--NM` still
     carries `80.3%` of 15-region variance (Bell--McCaffrey effective df
     `= 1.29`, `p_BM = 0.715`).
2. **Integer-rounded employer crew-size transitions (`01_build_transitions.py`, `02_estimate_crew_adjustment.py`):**
   - Audits IEEE-754 allocation dust ($\le 3.64 \times 10^{-11}$) present in
     `14.4%--16.9%` of FY2022--FY2026 `filer_cases.certified_workers` rows,
     which understates FY2026 returning exact-keep rates by `2.2--6.2 pp`
     across size bins. Canonical transitions round worker counts (`round(0)`)
     before differencing while retaining the raw-float comparator explicitly.
   - Across `121,451` `state_rule_2026` transitions (46 states, 15 regions),
     the main `net` (`+1.45 pp` per 10% cut, `p_JK15 = 0.478`,
     `p_RI,100k = 0.534`, AR region `86.9%` of variance), `keep` (`-0.95 pp`,
     `p_RI,100k = 0.408`), `down_returning`, and `exit` outcomes are null.
     Nominal equal-employer `up` (`+1.20 pp`, `p_JK15 = 0.0003`,
     `p_RI,100k = 0.0054`) reverses sign under worker weights (`cap100`
     `-1.53 pp`, `w0_full` `-1.96 pp`).
3. **Pre-policy inaction-spell hazard $h(d)$ stickiness decomposition (`FY2011--FY2025`):**
   - Non-left-censored returning adjustment hazards $h(d)$ fall steeply and
     monotonically across $d = 1 \to 5$ in all five baseline size bins (`1--4`:
     `43.7% -> 21.2%`, $t = -33.8$; `100+`: `92.8% -> 25.0%`, $t = -16.6$,
     $p = 1.3 \times 10^{-54}$) and within both direct growers and H-2ALCs (all
     15 employer-clustered slopes negative, $p \le 4.2 \times 10^{-5}$).
     Conditional adjustment jump sizes $\mathbb{E}[|\Delta\ln w| \mid \Delta w \neq 0, d]$
     also decline with duration, corroborated by FY2024--FY2026 FEIN
     cross-checks (`100+`: `92.2%` vs. `58.0%`). This falsifies homogeneous
     fixed-cost $(S,s)$ adjustment bands in favor of permanent employer
     stability heterogeneity and small-integer discreteness.
4. **Kim--Wooldridge nonlinear Logit QMLE CDF-DiD on DHS arc-changes $g_{it}$ (`jax.vmap` / `jax.lax.map`):**
   - Fits weighted Binomial Logit QMLE across an 11-point DHS cutoff grid
     $c \in [-2, +1]$ with warm-started 15-region jackknife and 100k
     restricted-null stratified $G$-space score RI (pointwise and uniform
     Kolmogorov--Smirnov $\sup_c |t_{\text{JK15}}(c)|$) across all eight
     exhaustive size, weighting, and placebo specifications.
   - Crucially, the **FY2024--FY2025 pre-policy placebo on small `1--4` farms**
     (`N = 47,194`) already exhibits `+1.34 pp` at $g > 0$ (`p_JK15 = 0.015`,
     `p_RI = 0.072`) and `+1.40 pp` at $g > +0.25$ (`p_JK15 = 0.048`,
     `p_RI = 0.173`), accounting for roughly three-quarters of the nominal
     FY2026 small-farm expansion (`+1.70 / +1.92 pp`). Medium `5--24`
     (`KS p = 0.457`), large `25+` (`KS p = 0.771`), and cap-100
     worker-weighted (`KS p = 0.488`) distributions are flat null; the uncapped
     $w_0$-weighted left-tail exit shift (`+0.87 pp`, `KS p = 0.030`) reflects
     a handful of idiosyncratic large firm exits (e.g., Hamilton Growers
     `1,072 -> 0` in GA).

## Validation and published products

Stage `03_validate_and_publish.py` enforces fail-closed validation across bit-for-bit
SHA-256 invariance of `policy_2025`'s `9/9` active inputs and `2/2` reusable
filer caches, canonical string FIPS and unique transition keys, `< 1e-9` Logit
QMLE convergence, `< 1e-10` independent cross-checks against
`outputs/tables/policy_2025/quantity_estimates.csv` and direct NumPy FWL
least-squares, and `1e-10` parity against all 9 pinned reference fixtures under
`code/designs/crew_adjustment/tests/fixtures/` before publishing 18 byte-verified
artifacts (`outputs/tables/crew_adjustment/*.csv`,
`outputs/tables/table_crew_adjustment_{track1_region_inference,transitions_cdf_did,stickiness_hazard}.tex`,
`outputs/figures/fig_crew_adjustment_{hazard_stickiness,kw_cdf_did}.{pdf,png}`,
`outputs/reports/crew_adjustment.md`, and
`outputs/reports/crew_adjustment_provenance.json`).
