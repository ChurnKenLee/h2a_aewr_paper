# What the 2025 episode evidence supports

Generated 2026-12-19 11:41 UTC by `50_claims_table.py`. Every value is read from the file named beside it.
Intervals are 95%, from the delete-one-state (or delete-one-region) jackknife of the source design.
The dose is the change in the statutory rate in dollars and is negative, so a positive wage coefficient means wages fell with the cut.
Rows from `explorations/outcomes/` are exploratory and post-inspection; rows from `outputs/` are retained designs.
This is a working aid for drafting, not manuscript text.

## Offered wages

| Quantity | Value | Source |
| --- | --- | --- |
| Offered wage, dollars per statutory dollar, FY2025 to FY2026 | 0.623 [0.422, 0.824]; 13463 cells, 46 states | `outputs/tables/policy_2025/wage_estimates.csv: occupation_dw, tau 2026, R7, h0` |
| Same estimate in the two placebo years | 0.079 [-0.123, 0.281] and 0.026 [-0.017, 0.069] | `outputs/tables/policy_2025/wage_estimates.csv: occupation_dw, tau 2025 and 2024, R7, h0` |
| Per dollar of the tier the order used: Skill I, then Skill II | 0.850 [0.749, 0.951] and 1.005 [0.638, 1.372] | `outputs/tables/policy_2025/skill_notch_estimates.csv: P1_clean_no_mw_exp1_le2_on_sk1 and P4_clean_no_mw_exp1_ge3_on_sk2, h0` |
| Same filer and state with the occupation mix held fixed | 0.620 [0.418, 0.822] | `outputs/tables/policy_2025/wage_estimates.csv: filer_state_fixed_composition, tau 2026, R7, h0` |
| Staying in the program, and having any certification, per statutory dollar | -0.0018 [-0.0091, 0.0055] and -0.0022 [-0.0095, 0.0051] | `outputs/tables/policy_2025/wage_estimates.csv: selection_stay and selection_any_cert, tau 2026, R7, h0` |

## Offered pay per position

| Quantity | Value | Source |
| --- | --- | --- |
| Log offered wage per statutory dollar | 0.0490 [0.0309, 0.0670] | `explorations/outcomes/ledger_job_order_terms.csv: ln_wage, tau 2026, h0` |
| Log weekly hours per statutory dollar | -0.0005 [-0.0044, 0.0035] | `explorations/outcomes/ledger_job_order_terms.csv: ln_hours_week, tau 2026, h0` |
| Log contract weeks per statutory dollar | -0.0025 [-0.0278, 0.0227] | `explorations/outcomes/ledger_job_order_terms.csv: ln_weeks, tau 2026, h0` |
| Log offered pay per position (wage x weekly hours x weeks) per statutory dollar | 0.0457 [0.0188, 0.0727] | `explorations/outcomes/ledger_job_order_terms.csv: ln_pay_position, tau 2026, h0` |
| Log offered pay per position in the placebo year | 0.0089 [-0.0246, 0.0423] | `explorations/outcomes/ledger_job_order_terms.csv: ln_pay_position, tau 2025, h0` |

## Margins employers used

| Quantity | Value | Source |
| --- | --- | --- |
| Orders requiring two months of experience, FY2025 then FY2026 | 2.69% then 27.14% | `outputs/tables/policy_2025/skill_notch_exp_histogram.csv: m_bin 2_mo` |
| Direct employers' three-month orders that dropped to two months or fewer, episode then placebo | 41.9% then 4.6% | `outputs/tables/policy_2025/skill_notch_transitions.csv: contractor 0` |
| Orders with a labeled H-2A wage below the main-form wage: FY2023 to FY2025, then post-rule orders | 0.0%, 0.0%, 0.0%; then 13.2% of orders and 19.5% of workers | `explorations/outcomes/two_tier_summary.csv` |
| Median gap on those orders, and the median statutory gap in their states | $1.52 and $1.69 | `explorations/outcomes/two_tier_summary.csv: FY2026 by receipt` |
| Workers on orders with a labeled line or a text mention; labeled lines equal to a published H-2A rate | 22.3%; 62.8% | `explorations/outcomes/two_tier_checks.csv` |
| Mean change in the main-form wage and in the H-2A wage net of the labeled shortfall | -$2.39 and -$2.72 | `explorations/outcomes/ledger_job_order_terms.csv: wage and wage_h2a, tau 2026, h0, mean_change` |
| Per-unit piece rates cut, same filer, state and crop label: 2024, 2025, 2026; unchanged in 2026 | 2.2%, 2.1%, 11.1%; 83.6% unchanged (2,024 cells in 2026) | `explorations/outcomes/piece_rate_change_shares.csv: kind per_unit` |

## H-2A quantity

| Quantity | Value | Source |
| --- | --- | --- |
| Elasticity of certified positions to the statutory rate, county PPML; placebo year after the semicolon | 0.06 [-0.31, 0.44]; -0.02 [-0.20, 0.16] | `outputs/tables/policy_2025/quantity_estimates.csv: full_fy, B_primary and placebo_fy2024_fy2025, cert, PPML` |
| Elasticity of certified hours to the statutory rate, county PPML; placebo year after the semicolon | -0.08 [-0.60, 0.44]; -0.03 [-0.29, 0.23] | `outputs/tables/policy_2025/quantity_estimates.csv: full_fy, B_primary and placebo_fy2024_fy2025, hours, PPML` |

## Prices

| Quantity | Value | Source |
| --- | --- | --- |
| Farm-gate price change under full pass-through: main measure, range of H-2A share measures, all hired labor repriced | -0.50%; -0.30% to -0.64%; -3.25% | `data/processed/food_prices/full_pass_through_bound.json: aggregate_full_pass_through_pct` |
| Retail price change under full pass-through, main measure | -0.15% | `data/processed/food_prices/full_pass_through_bound.json: aggregate_full_pass_through_retail_pct` |
| Annual wage savings to employers at the offered-wage pass-through, FY2025 payroll | $908 million | `data/processed/food_prices/full_pass_through_bound.json: annual_wage_savings_fy2025_usd` |

## Domestic workers on the same orders

| Quantity | Value | Source |
| --- | --- | --- |
| Post-rule field jobs by where the main-form wage sits: U.S. rates, H-2A rates, state minimum binding | 55.3%, 1.7%, 26.5% of workers | `explorations/outcomes/main_wage_position.csv` |

## Not supported: spillover to non-citizens

| Quantity | Value | Source |
| --- | --- | --- |
| QWI crop-support Hispanic stable earnings, 2025Q4; range over the seven pre-rule quarters | 0.0796 [0.0465, 0.1127]; -0.0249 to 0.0164 | `explorations/outcomes/ledger_verify_wage_spillover.csv: A0_harness and A1_quarter_path` |
| Same specification in nine placebo years (range, standard deviation); employment-weighted 2025Q4 estimate | -0.0470 to 0.0389, SD 0.0265; 0.0457 (p = 0.29) | `outputs/tables/ag_wages/qwi_demographics_estimates.csv: naics115_hispanic placebo_Q4_EarnS and empw` |
| H-2A worker-months on post-rule orders: 2025Q4, then 2026Q1 | 1.65% then 60.0% | `data/processed/food_prices/treated_share_state_k.parquet` |
| ACS 2011-2024, settled non-citizen minus citizen wage response to log AEWR | 0.528 [-0.167, 1.222] (p = 0.13, 17 region clusters) | `explorations/outcomes/ledger_verify_wage_spillover.csv: B1_gap, ln_aewr:noncit` |

## Limits

- One season, under a rule that was challenged in court throughout and held unlawful in August 2026.
- No design identifies an average AEWR effect for 2008-2024.
- The two-tier shares are lower bounds: they count only orders that say so in a labeled line or in text.
- Piece-rate cells are matched on free-text labels; a change of unit under an unchanged label would read as a rate change.
