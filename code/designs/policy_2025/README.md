# 2025 H-2A policy shift

Standalone design for H-2A wage offers, Track 1 county quantities, mechanism
heterogeneity, and skill-notch pass-through around the October 2, 2025 policy
change. Read the [canonical design](../../../content/designs/policy-2025.md)
and [design registry](design.json) before changing behavior.

The branch began as the November 16, 2026 migration of the inspected wage and
earnings analyses from `explorations/chapter_directions`; that code, its
registries and reports remain historical records. Since the user's instruction
of November 21, 2026 the baseline is the complete FY2026 H-2A disclosure (Q4
release): wage offers use decisions over the full fiscal year (October 1
through September 30) instead of October through June, and the H-2A exposure
table is rebuilt from the same vintage with an unchanged definition. Earlier
specifications are not preserved; `history/vintage_update_2026_11_21.json`
records the change. On November 25, 2026 a unified minimum-wage vintage update
(`history/vintage_update_2026_11_25.json`) adopted the rebuilt
`state_real_minwages.parquet` (from unified A01 FRED producer
`code/a01_sources/07_state_minimum_wages.py`) and `county_year_panel.parquet`,
restoring `$7.25` federal-floor agricultural minimum wages for GA/WY
(2024–2026) and AL/LA/MS/SC/TN (2026), adding an explicit `!anyNA(r$ag_min)`
guard in `01_build_wages.R`, and re-baselining only the 48
`schedule_envelope_*` rows in `tests/fixtures/wage_estimates.csv` while keeping
all other ledgers unchanged. On November 26, 2026 (`history/quantity_amendment_2026_11_26.json`)
an additive Track 1 county quantity stage (`11_estimate_quantity.R`, 79 rows)
extended the frozen 2026-11-02 Track 1 quantity design to the complete FY2026 Q4
disclosure (`2,921` multi-state counties, `46` states, `15` former regions)
without altering existing wage fixtures. A second November 26, 2026 additive amendment
(`history/mechanisms_amendment_2026_11_26.json`) added stage
`11b_estimate_mechanisms.R` (`96` rows across 5 mechanism panels, with
Holm-adjusted `p`-values across 12 primary FY2025–FY2026 hypotheses) plus
code-generated manuscript LaTeX tables and figures, pinning 2 additional cached
local inputs (`croplandcros_county_crop_type_acres.parquet` and
`h2a_with_fips.parquet`). A third November 27, 2026 additive amendment
(`history/skill_notch_amendment_2026_11_27.json`) added stage
`11c_estimate_skill_notch.R` (`42` rows across 4 panels, with Holm-adjusted
`p`-values across 6 primary FY2026 hypotheses) plus
`table_policy_2025_skill_notch.tex` and
`fig_policy_2025_skill_notch.{pdf,png}`. On November 29, 2026
(`history/upstream_disclosure_integration_2026_11_29.json`), the three job-order
requirement fields were integrated directly into upstream
`code/a01_sources/02_01_h2a_match_locations.py` and
`02_03_h2a_assign_worksite_counties.py`, retiring standalone
`h2a_case_requirements.parquet`. On December 9, 2026
(`history/earnings_supersession_2026_12_09.json`), the interim `2025Q4--2026Q1`
and pre-policy QCEW earnings stages (`05_extract_earnings.py`,
`06_estimate_earnings.R`, `09_extract_interim.py`, `10_estimate_interim.R`,
`interim_helpers.R`, `tests/check_interim.R`, `tests/test_earnings.py`,
`sources/ui_classification_review.json`, and `table_policy_2025_earnings.tex`)
were retired after being superseded by the standalone four-pillar agricultural
wages branch [`code/designs/ag_wages/`](../ag_wages/README.md) (full `2025Q4--2026Q2`
QCEW release, verified 18-state statutory UI audit, Census QWI demographics,
IPUMS CPS-MORG, and IPUMS USA ACS nativity microdata), narrowing
`sources/input_vintage.json` to `9` active pinned source inputs (`+ 2` reusable
filer caches) while keeping all `564` active wage, Track 1 quantity, mechanism,
and skill-notch rows invariant at `1e-10`. Outcomes had been inspected before it.
It does not run the 2013 shutdown analysis or import another design's numerical
settings. Historical county decomposition/utilization and state-border power
exercises remain separately documented references.

## Run

From the repository root, in the existing devenv/renv environment:

```sh
DRY_RUN=1 ./scripts/run_policy_2025.sh
./scripts/run_policy_2025.sh
```

The standalone runner uses only cached public inputs. It is outside
`run_all.sh`, manuscript and welfare runners. It uses the shared pipeline
helper, exports Marimo applications into temporary `/tmp` storage, runs R
with `--vanilla`, validates results, publishes artifacts and cleans temporary
files. A dry run does not read data, import R/Python, or access the network.

On the initial migration, `POLICY2025_LEGACY_SCRATCH` may point to the earlier
chapter scratch directory to reuse the two hash-verified filer Parquets. It does
not import estimates or administrative artifacts. Subsequent runs use the
retained design dependencies. If caches are absent, the design rebuilds them
from local inputs. `sources/input_vintage.json` checks all 9 active source
files; drift stops the run and requires a documented vintage/specification
update.

## Order and ownership

The original stage numbers are retained to make the migration inspectable
(retired QCEW earnings stages `05`, `06`, `09`, `10` live in `code/designs/ag_wages/`).

| Stage | Responsibility |
| --- | --- |
| `00_prepare.py` | Verify registry, exposure/source vintage (9 active inputs) and reusable filer caches; rebuild filer inputs through `inputs/01_filer_records.py` and `inputs/02_rule_harness.py` when needed |
| `01_build_wages.R` | Build filer–state–occupation and certification panels, state dose, allocation and floor audits |
| `02_estimate_wages.R` | All 347 wage-offer fits, state deletions, composition, selection, heterogeneity and distribution checks |
| `11_estimate_quantity.R` | Complete FY2026 Q4 Track 1 county quantity response (79 fits), Q1–Q3 benchmark, Aug 3/Aug 26 cutoffs, placebos, S1–S5 sensitivities, and `epsilon_cost` conversion |
| `11b_estimate_mechanisms.R` | Post-inspection FY2026 Q4 mechanism heterogeneity across 5 panels (96 fits, 12 Holm-adjusted primary hypotheses), `table_policy_2025_mechanisms.tex`, and `fig_policy_2025_mechanisms.{pdf,png}` |
| `11c_estimate_skill_notch.R` | Post-inspection Amendment 3 FY2026 3-month Skill-I/Skill-II experience notch, tier-conditional pass-through waterfall, and within-state H-2ALC gap (42 fits, 6 Holm-adjusted primary hypotheses), `table_policy_2025_skill_notch.tex`, and `fig_policy_2025_skill_notch.{pdf,png}` |
| `07_validate.R` | Geography/conservation checks, independent OLS/WLS/PPML, full-ledger equivalence across all 564 active rows |
| `08_report.R` | Generated current report, complete specification appendix, `table_policy_2025_wages.tex`, and `fig_policy_2025_wages.{pdf,png}` |
| `12_publish.R` | Retain validated products, record input/code/output hashes and verify published bytes |

`inputs/` owns this design's unchanged R5/R7/R8 filer reconstruction. It uses
shared name normalizers without changing the canonical worksite-business
crosswalk. Frozen declarations under `history/` retain their original dates and
paths as historical evidence, not runtime imports or new preregistrations.
`registry.sha256` pins declarations, input vintage, and
migration comparison ledgers (`domestic_wage_exposure_frozen.csv` moved
byte-identically to `code/designs/ag_wages/sources/`). Runtime implementation hashes are recorded in
the generated provenance. Do not automatically refresh frozen hashes.

## Inputs and retained products

The branch consumes the shared county panel, allocated worksites, disclosure
records, membership records, AEWR schedules, agricultural minimum wages, and
CroplandCROS crop-type shares. Filer reconstruction also uses the local raw
disclosure workbooks. No source acquisition or credentials are part of the
default run. Covered agricultural earnings (BLS QCEW `2026Q2`, Census QWI
demographics, IPUMS CPS-MORG, IPUMS USA ACS nativity, and the primary-text
state UI statute audit) are owned by [`code/designs/ag_wages`](../ag_wages/README.md).

| Location | Contents |
| --- | --- |
| `data/intermediate/policy_2025/filer/` | `filer_cases.parquet`, `filer_ids.parquet` |
| `data/processed/policy_2025/` | Wage occupation/certification panels; Track 1 county-FY quantity and mechanism panels |
| `outputs/tables/policy_2025/` | Wage, Track 1 quantity, mechanism, and skill-notch coefficient ledgers, state deletions, cutoff audits, cost conversions, mechanism descriptives, distributions, coverage, floor, allocation, and validation audits |
| `outputs/tables/table_policy_2025_*.tex` | Booktabs summary tables for offered wages, Track 1 quantity, mechanism heterogeneity, and skill-notch decomposition |
| `outputs/figures/fig_policy_2025_*.{pdf,png}` | Publication figures for offered-wage pass-through (`fig_policy_2025_wages`), mechanism heterogeneity (`fig_policy_2025_mechanisms`), and skill-tier notch/pass-through decomposition (`fig_policy_2025_skill_notch`) |
| `outputs/reports/policy_2025.md` | Current integrated findings |
| `outputs/reports/policy_2025_specifications.md` | Every active wage, Track 1 quantity, mechanism, and skill-notch coefficient row |
| `outputs/reports/policy_2025/` | Input/vintage metadata, validation JSON and `provenance.json` |

Apart from the FY2026 Q4 wage/quantity window, regressions keep their nominal
units, sample rules, weights and inference. The completed four-pillar
replacement for the retired QCEW earnings workflow lives in
[`code/designs/ag_wages`](../ag_wages/README.md).

## Validate

The runner validates all 564 active coefficient rows (347 wage, 79 Track 1
quantity, 96 mechanism heterogeneity, and 42 skill-notch / pass-through
decomposition) against the reference ledgers recorded for the current vintage
at absolute tolerance `1e-10`, including sample sizes, statuses, formulas,
weights, standard errors and intervals. It also runs `h2a_data_year.parquet`
FY2012–FY2025 parity, mechanism and experience-histogram conservation checks,
independent quantity and mechanism PPML, and independent wage WLS (`309/309`
checks, `45` published artifacts). Source-vintage changes must preserve earlier
results and declare new comparison expectations explicitly.

```sh
UV_CACHE_DIR=/tmp/h2a-uv-cache uv run --no-sync ruff check code/designs/policy_2025
bash -n scripts/run_policy_2025.sh
python scripts/agent_docs.py verify
python scripts/test_agent_docs.py
zola check --skip-external-links
zola build
```

Validation demonstrates computational consistency; it does not establish causal
identification or applicable legal wage floors.
