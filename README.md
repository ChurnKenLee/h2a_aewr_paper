# H-2A Paper

The supported workflow separates source preparation, a design-neutral
county-year panel, and multiple empirical designs. Each entry point is standalone,
uses repository-root paths from `code/paths.R`, and writes a declared artifact.

## Dependency graph

```text
code/a01_sources ──> code/b01_derived ──> code/c01_clean
                                              │
                                              v
                                       county_year_merged
                                              │
                                              v
                                       code/c02_build
                                              │
                                              v
                                       county_year_panel
                     /      |      |       |        |        |         \
                    v       v      v       v        v        v          v
          descriptives    DiD    bite  panel IV  MC dose  border ring  welfare
```

| Branch | Owner | Principal artifact or output |
| --- | --- | --- |
| Source data | [`code/a01_sources`](code/a01_sources/) | Normalized source Parquets |
| Derived data | [`code/b01_derived`](code/b01_derived/) | Reusable upstream measures |
| Shared clean | [`code/c01_clean`](code/c01_clean/) | `data/intermediate/county_year_merged.parquet` |
| Shared build | [`code/c02_build`](code/c02_build/) | `data/processed/county_year_panel.parquet` |
| Descriptives | [`code/descriptives`](code/descriptives/) | Certified workers, county wage-gap map, and maps of regional AEWRs and October 2025 state rate changes |
| DiD | [`code/designs/did`](code/designs/did/) | `data/processed/did_county_year_panel.parquet` and manuscript tables |
| Full-panel bite | [`code/designs/bite`](code/designs/bite/) | `data/processed/bite_county_year_panel.parquet`, FE-PPML bite tables/figures, CV3J diagnostics, standalone domestic-floor margin, and `outputs/reports/bite_design.md` |
| Panel IV | [`code/designs/panel_iv`](code/designs/panel_iv/) | Original moving-wage IV, deterministic R calibration, retained estimates and diagnostics |
| Wooldridge–Mundlak–Chamberlain | [`code/designs/mundlak_chamberlain`](code/designs/mundlak_chamberlain/) | DuckDB/Polars linear-history OLS registry, constructed estimands, and analytic inference diagnostics |
| AEWR-border ring | [`code/designs/border_discontinuity`](code/designs/border_discontinuity/) | Standalone bounded local redesign, preserved ring benchmarks, dependence/power audit and report |
| Historical wage reforms | [`code/designs/wage_reforms`](code/designs/wage_reforms/) | Reversal and herder wage, participation, assignment-support and linkage diagnostics |
| 2025 policy shift | [`code/designs/policy_2025`](code/designs/policy_2025/) | Offered-wage, complete FY2026 Q4 Track 1 county quantity, five-panel mechanism heterogeneity, and skill-notch pass-through estimates, publication tables/figures, and integrated report |
| Employer compliance | [`code/designs/employer_compliance`](code/designs/employer_compliance/) | Multi-regime employer lock-in, 2022 bond bunching, and 2023 occupation-rule pass-through / scrubbing tables, figures, and report |
| Agricultural wages | [`code/designs/ag_wages`](code/designs/ag_wages/) | Four-pillar wage-effect analysis (QCEW `2026Q2` second look, CPS-MORG, QWI demographics, ACS nativity/GQ, verified state UI audit), publication tables/figures, and `outputs/reports/ag_wages.md` |
| Crew-size adjustment | [`code/designs/crew_adjustment`](code/designs/crew_adjustment/) | 15-region `CV3J` + 100k stratified RI for Track 1 PPML and integer-rounded employer transitions, pre-policy hazard $h(d)$ stickiness decomposition, Kim–Wooldridge CDF-DiD tables/figures, and `outputs/reports/crew_adjustment.md` |
| Food prices | [`code/designs/food_prices`](code/designs/food_prices/) | Standalone public AMS + BLS specialty-crop price pass-through and physical shipment branch (`S1`–`S6` zero-shift-share designs, continuous ladder, 4-bin audit), publication tables/figures, `outputs/reports/food_prices.md`, and `outputs/reports/food_prices_claude_handoff.md` |
| Narrow welfare | [`code/welfare`](code/welfare/) | Track-1-anchored certification-space producer-incidence envelope bounds grid, tables, report, and provenance manifest |

The shared panel owns normalized source measures, reusable outcomes and
controls, 2011 farm employment, current and lagged AEWR-p25 wage gaps, the
BEA employment and farm wage-bill totals, separate QCEW NAICS 111/112 and
all-sector employment/wage-bill totals with disclosure flags, nominal OEWS
Big-Six hourly- and annual-wage proxies and their support fields, cropland
eligibility, border-CZ status, and stable geographic identifiers. It does not
own treatment classifications, post indicators, fixed-effect factors, year
dummies, target-cluster assignments, or instruments.

## Commands

Run the complete dependency chain:

```sh
./scripts/run_all.sh
```

Run only a supported C-side branch:

```sh
./scripts/run_shared_panel.sh
./scripts/run_descriptives.sh
./scripts/run_did.sh
./scripts/run_bite.sh
./scripts/run_panel_iv.sh
./scripts/run_border_discontinuity.sh
./scripts/run_wage_reforms.sh
./scripts/run_policy_2025.sh
./scripts/run_ag_wages.sh
./scripts/run_crew_adjustment.sh
./scripts/run_food_prices.sh
./scripts/run_mundlak_chamberlain.sh
./scripts/run_welfare.sh
```

The AEWR-border runner is a standalone bounded investigation and is not called by
`run_all.sh` or the manuscript workflow. The full-panel FE-PPML bite runner
(`scripts/run_bite.sh`) is likewise standalone, reads the unified shared panel
directly without modifying `code/designs/did/` or C01/C02, and writes
`outputs/reports/bite_design.md` and `outputs/reports/bite_provenance.json`. The welfare runner (`scripts/run_welfare.sh`) is also standalone, evaluates the
v2 Track-1-anchored certification-space envelope bounds grid (`01_narrow_welfare.py`
and `02_validate_welfare.py`), and fails closed if any pinned SHA-256 hash or
`policy_2025` source row in `code/welfare/elasticity_contract.toml` drifts.
`./scripts/run_border_data_inputs.sh` separately reproduces the cached input
corrections and affected consumer rebuilds, including the input-comparison
report `outputs/reports/border_data_inputs.md`, a public-data plan and an unsent
DOL archival draft. Non-public NASS access/custom tabulations are unavailable.
See the [border README](code/designs/border_discontinuity/README.md) for scope
and the explicit public-geocoding option.
The historical wage-reform runner is standalone and consumes cached source
microdata; it writes `outputs/reports/wage_reforms.md` with explicit causal
identification and data-recovery limits.
The separate 2025 policy-shift runner consumes cached inputs and writes
`outputs/reports/policy_2025.md`, `outputs/tables/table_policy_2025_{wages,quantity,mechanisms,skill_notch}.tex`,
and `outputs/figures/fig_policy_2025_{wages,mechanisms,skill_notch}.{pdf,png}`. It runs the
inspected wage-offer, complete FY2026 Q4 Track 1 county quantity, five-panel
mechanism-heterogeneity, and skill-notch decomposition specifications,
validates all 564 active ledger rows, and does not run the 2013 shutdown analysis.
Covered agricultural earnings were superseded into the standalone agricultural-wages
runner (`./scripts/run_ag_wages.sh`), which writes `outputs/reports/ag_wages.md`,
`outputs/tables/table_ag_wages_{qcew_2026q2,cps_morg,qwi_acs}.tex`, and
`outputs/figures/fig_ag_wages_{qcew_quarters,cps_event,qwi_acs_decomp}.{pdf,png}`.
Both remain outside `run_all.sh`.
The panel-IV runner executes stages 01--11 in R and retains the original
moving-wage estimator with deterministic calibration; stages 10--11 are a
diagnostic Kitagawa decomposition of its instrument and its sensitivity to
county-level QWI donor wages.

Set `DRY_RUN=1` before a command to print its execution order without running
it. See [`scripts/README.md`](scripts/README.md) for source/derived runners and
expected outputs.

For the separate [pre-2025 bite comparisons](explorations/pre2025/BITE.md),
follow the [exploratory replication instructions](explorations/pre2025/README.md#reproduce-only-the-bite-comparisons).
These scripts use cached inputs and run outside the supported pipeline.

## Conventions

- `data/raw` contains source files and hand-maintained crosswalks.
- `data/intermediate` contains exchange artifacts owned by one producer.
- `data/processed` contains analysis-ready panels.
- `outputs/figures` and `outputs/tables` contain retained empirical products.
- `outputs/reports/border_redesign.md` is a generated methodological report;
  its findings do not automatically enter the manuscript or welfare.
- Geographic identifiers follow
  [`content/contracts/geographic-codes.md`](content/contracts/geographic-codes.md).
- The common county-year baseline covers 2008--2025; each design retains its
  own declared estimation sample. The border baseline uses 2011--2025.
- H-2A employer IDs and counts follow the FY2008--2026 Q4 (review pending)
  [worksite-business linkage contract](content/contracts/employer-linkage.md).
- Old local Parquets may remain on disk, but only the artifacts documented
  above are supported.

## Grounded agent documentation

Cross-cutting contracts and empirical-design explanations live under
[`content`](content/). They are optimized as working context for coding agents
and remain ordinary readable Markdown for researchers. Before changing a
scope, inspect its active instructions and canonical pages:

```sh
python scripts/agent_docs.py snapshot --scope code/designs/panel_iv
```

The pages are rendered with Zola and checked against named source regions.
Inside the Devenv shell, use:

```sh
agent-docs-check
agent-docs-serve
```

Directory READMEs remain operational entry points. The Zola pages are the
canonical references for pipeline architecture, artifact semantics, and
research-design claims. `static/llms.txt` and
`static/grounding-manifest.json` are generated LLM entry points; do not edit
them directly.
