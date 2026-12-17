# The 2025 H-2A policy shift

Generated 2026-12-10 06:07:31.375554. This standalone design uses the complete FY2026 H-2A disclosure (Q4 release) as its baseline since the November 21, 2026 update, with the November 25, 2026 unified minimum-wage vintage update (`history/vintage_update_2026_11_25.json`) restoring federal-floor agricultural minimum wages for GA/WY (2024-2026) and AL/LA/MS/SC/TN (2026) in the 48 reference-schedule envelope rows while leaving all other wage-offer and earnings specifications unchanged. Outcomes had already been inspected; this is not a new preregistration. The 2013 shutdown is a separate historical exploration.

## Offered wages

| specification | weights | n | states | estimate | low | high |
| --- | --- | --- | --- | --- | --- | --- |
| occupation_dw | h0 |  13463 |     46 | 0.62289 | 0.42222 | 0.82356 |
| occupation_dw | equal |  13463 |     46 | 0.59961 | 0.26623 | 0.93299 |
| filer_state_fixed_composition | h0 |  12540 |     46 | 0.62014 | 0.41801 | 0.82228 |
| filer_state_fixed_composition | equal |  12540 |     46 | 0.62474 | 0.29961 | 0.94986 |
| within_filer_across_state | h0 |   2024 |     46 | 0.44169 | 0.20486 | 0.67852 |
| within_filer_across_state | equal |   2024 |     46 | 0.18296 | 0.092449 | 0.27347 |

The continuing filer–state–occupation estimate is 0.623 dollars per statutory dollar, with a 95% interval [0.422, 0.824]. A larger statutory cut is associated with a larger offer reduction.

Offers are nominal hourly dollars. The main contrast is FY2025–FY2026, using decisions over the full fiscal year (October 1 through September 30) and baseline certified-hours weights. FY2026 cases received on or after August 3, 2026 fall under the second statewide schedule; the dose and reference rates remain those of October 2, 2025. Former AEWR-region effects absorb regional differences; state deletion jackknife intervals use t(G−1). R7 identifies filers, not worksite businesses or individual farms. Composition checks condition on occupations surviving in both periods.

Effective job-level legal floors remain unresolved. The reference-schedule envelope cannot establish worker category, skill, job-order submission timing, prevailing wage or a market wage. The result does not by itself identify realized pay, employment, monopsony or welfare.

### Linkage and pre-policy comparisons

| tier | tau | status | n | states | estimate | low | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R7 |   2024 | estimated |  10411 |     46 | 0.02632 | -0.016617 | 0.069257 |
| R7 |   2025 | estimated |  12442 |     46 | 0.078721 | -0.12316 | 0.2806 |
| R7 |   2026 | estimated |  13463 |     46 | 0.62289 | 0.42222 | 0.82356 |
| R5 |   2024 | estimated |  10310 |     46 | 0.027965 | -0.015868 | 0.071798 |
| R5 |   2025 | estimated |  12333 |     46 | 0.079794 | -0.12369 | 0.28328 |
| R5 |   2026 | estimated |  13374 |     46 | 0.62274 | 0.41843 | 0.82704 |
| R8 |   2024 | estimated |  10519 |     46 | 0.027793 | -0.018315 | 0.0739 |
| R8 |   2025 | estimated |  12594 |     46 | 0.077841 | -0.1247 | 0.28038 |
| R8 |   2026 | estimated |  13563 |     46 | 0.6205 | 0.42051 | 0.8205 |
| FEIN |   2024 | insufficient_support | 0 | 0 | — | — | — |
| FEIN |   2025 | estimated |  12691 |     46 | 0.076812 | -0.12127 | 0.2749 |
| FEIN |   2026 | estimated |  13601 |     46 | 0.62433 | 0.42525 | 0.82341 |

### Composition, selection and applicability

| tier | tau | continuing_cells | unrestricted_filer_states | common_occupation_filer_states | baseline_hours_coverage | current_hours_coverage | mean_unrestricted | mean_fixed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R7 |   2024 |  10411 |  11414 |   9894 | 0.92545 | 0.91514 |  1.129 | 1.0448 |
| R7 |   2025 |  12442 |  12302 |  11577 |  0.956 | 0.95091 | 0.63237 | 0.68666 |
| R7 |   2026 |  13463 |  13182 |  12540 | 0.95922 | 0.96082 | -2.3949 | -2.3803 |
| R5 |   2024 |  10310 |  11314 |   9806 | 0.92528 | 0.91488 | 1.1284 | 1.0438 |
| R5 |   2025 |  12333 |  12204 |  11480 | 0.95594 | 0.95053 | 0.63053 | 0.68533 |
| R5 |   2026 |  13374 |  13105 |  12466 | 0.95909 | 0.96111 | -2.3959 | -2.3824 |
| R8 |   2024 |  10519 |  11523 |   9992 | 0.92356 | 0.91113 | 1.1327 |   1.04 |
| R8 |   2025 |  12594 |  12428 |  11702 | 0.95631 | 0.9524 | 0.63931 | 0.68891 |
| R8 |   2026 |  13563 |  13273 |  12628 | 0.95969 | 0.96095 | -2.3993 | -2.3836 |
| FEIN |   2024 | 0 | 0 | 0 | — | — | — | — |
| FEIN |   2025 |  12691 |  12523 |  11799 | 0.95616 | 0.95288 | 0.64755 | 0.69063 |
| FEIN |   2026 |  13601 |  13323 |  12672 | 0.95979 | 0.95914 | -2.3985 | -2.3891 |

| fiscal_year | hours | case_SOC_known_share | row_SOC_missing_share | candidate_coverage | near_any_candidate | baseline_minimum_exceeds_AEWR |
| --- | --- | --- | --- | --- | --- | --- |
|   2023 | 291571260 |      1 | 0.56689 | 0.86872 | 0.72373 | 0 |
|   2024 | 301450995 |      1 | 0.56303 | 0.8563 | 0.73211 | 0 |
|   2025 | 315226304 |      1 | 0.5752 | 0.85458 | 0.77183 | 0 |
|   2026 | 363341244 |      1 | 0.58316 | 0.85832 | 0.8313 | 0.1761 |

| specification | weights | term | status | estimate | low | high | p_holm | low_simultaneous | high_simultaneous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| selection_stay | h0 | dose | estimated | -0.0018129 | -0.0090848 | 0.0054591 | — | — | — |
| selection_any_cert | h0 | dose | estimated | -0.0022012 | -0.009548 | 0.0051455 | — | — | — |
| selection_stay | equal | dose | estimated | -0.005179 | -0.019223 | 0.0088655 | — | — | — |
| selection_any_cert | equal | dose | estimated | -0.0062876 | -0.021839 | 0.0092641 | — | — | — |
| selection_baseline_premium | equal | stay | estimated | -0.50946 | -1.1415 | 0.12257 | — | — | — |
| selection_baseline_premium | equal | dose:stay | estimated | -0.050413 | -0.19132 | 0.090492 | — | — | — |
| selection_prechange | equal | stay | estimated | 0.36644 | -0.08255 | 0.81544 | — | — | — |
| selection_prechange | equal | dose:stay | estimated | 0.06222 | -0.034382 | 0.15882 | — | — | — |
| heterogeneity_highpremium | h0 | dose:highpremium | estimated | -0.23221 | -1.0705 | 0.60604 |      1 | -1.2672 | 0.80277 |
| heterogeneity_contractor | h0 | dose:contractor | estimated | 0.25822 | -0.0035085 | 0.51996 | 0.15906 | -0.064933 | 0.58138 |
| heterogeneity_large | h0 | dose:large | estimated | 0.019968 | -0.20346 | 0.2434 |      1 | -0.2559 | 0.29583 |

## County H-2A quantity response (Track 1, FY2025–FY2026)

Added on November 26, 2026 (`history/quantity_amendment_2026_11_26.json`) after prior FY2026 Q1–Q3 and Q4 outcomes had been inspected. Estimates cover all 2,921 positive-2011-farm-employment counties in the 15 multi-state former AEWR regions (46 states) with County and Former-Region × FY fixed effects and exact delete-one-state jackknife (CV3J, t(45)) inference. The national level shift is absorbed; only within-former-region dispersion in the October 2, 2025 statewide rate identifies the slope.

| specification | outcome | estimator | states | estimate | se_jackknife | p_jackknife | elasticity | elasticity_low_jk | elasticity_high_jk | mde_elasticity_jk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B_primary | hours | PPML |     46 | -0.0050697 | 0.016835 | 0.7647 | -0.077841 | -0.59847 | 0.44279 | 0.72378 |
| B_primary | cert | PPML |     46 | 0.0041397 | 0.012157 | 0.73504 | 0.063563 | -0.31238 | 0.43951 | 0.52264 |
| B_primary | y_hours | OLS |     46 | 2.9283 | 5.4708 | 0.59511 | 0.26128 | -0.72189 | 1.2445 | 1.3668 |
| B_primary | y_cert | OLS |     46 | 0.0059559 | 0.0068758 | 0.39097 | 0.54371 | -0.72052 |  1.808 | 1.7575 |
| B_primary_log_rate | hours | PPML |     46 | -0.062019 | 0.19364 | 0.75023 | -0.062019 | -0.45202 | 0.32799 | 0.54218 |
| B_primary_log_rate | cert | PPML |     46 | 0.05665 | 0.1351 | 0.67697 | 0.05665 | -0.21545 | 0.32875 | 0.37828 |
| B_primary_first_stage | y_wage | OLS |     46 | 0.67138 | 0.098798 | 0.000000020497 | — | — | — | — |

On the complete FY2026 Q4 disclosure (full fiscal year October 1–September 30), the size-weighted PPML certified-hours statutory elasticity is -0.078 with a 95% state-jackknife interval [-0.598, 0.443] (MDE 0.72). This provides a credible one-season lower bound on elastic demand rather than a tightly pinned point estimate.

### Cutoffs, Q1–Q3 benchmark, and pre-policy placebos (PPML certified hours)

| window | contrast | specification | states | estimate | se_jackknife | elasticity | elasticity_low_jk | elasticity_high_jk | mde_elasticity_jk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_fy | fy2025_2026 | B_primary |     46 | -0.0050697 | 0.016835 | -0.077841 | -0.59847 | 0.44279 | 0.72378 |
| full_fy | placebo_fy2024_2025 | placebo_fy2024_fy2025 |     46 | -0.0021655 | 0.0086276 | -0.032505 | -0.29334 | 0.22833 | 0.36261 |
| q1_q3 | fy2025_2026 | B_primary |     46 | -0.012873 | 0.026082 | -0.19768 | -1.0044 | 0.60902 | 1.1215 |
| q1_q3 | placebo_fy2024_2025 | placebo_fy2024_fy2025 |     46 | -0.0052837 | 0.017402 | -0.079304 | -0.60537 | 0.44676 | 0.73134 |
| pre_aug03_decision | fy2025_2026 | B_primary |     46 | -0.010904 | 0.021126 | -0.16741 | -0.82071 | 0.48589 | 0.90822 |
| pre_aug03_receipt | fy2025_2026 | B_primary |     46 | -0.011727 | 0.020877 | -0.18006 | -0.82572 | 0.46559 | 0.89759 |
| pre_aug26_decision | fy2025_2026 | B_primary |     46 | -0.011588 | 0.019753 | -0.17793 | -0.78877 | 0.43292 | 0.84919 |
| pre_aug26_receipt | fy2025_2026 | B_primary |     46 | -0.0073713 |  0.014 | -0.11318 | -0.54615 | 0.31978 | 0.60191 |

### FY2024–FY2026 window and legal-cutoff coverage audit

| fiscal_year | cases_full_fy | positions_all_fy | hours_all_fy | positions_full_fy | hours_full_fy | positions_q1_q3 | hours_q1_q3 | q4_positions_share | q4_hours_share | pre_2025_10_02_hours_share | ge_aug03_decision_hours_share | ge_aug03_receipt_hours_share | ge_aug26_decision_hours_share | ge_aug26_receipt_hours_share | ge_sep02_decision_hours_share | ge_sep02_receipt_hours_share | missing_weekly_hours_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   2024 |  20069 | 297002 | 309018129 | 297002 | 309018129 | 246497 | 273221019 | 0.17005 | 0.11584 | — | 0.055538 | 0.030197 | 0.033827 | 0.012076 | 0.029297 | 0.0044579 | 0.008593 |
|   2025 |  21241 | 303579 | 321566454 | 303497 | 321443050 | 250730 | 281128274 | 0.17386 | 0.12542 | — | 0.066748 | 0.043933 | 0.040742 | 0.025432 | 0.03775 | 0.019381 | 0.0089418 |
|   2026 |  21546 | 330670 | 370224904 | 330670 | 370224904 | 280515 | 327631588 | 0.15168 | 0.11505 | 0.016197 | 0.070135 | 0.043077 | 0.044946 | 0.019265 | 0.036737 | 0.013623 | 0.0075998 |

### Post-hoc cost-elasticity conversion (central ratio 1.2401)

| window | outcome | pass_through_source | pi_pass_through | w_bar_offered | eps_statutory | eps_cost | eps_cost_low_jk | eps_cost_high_jk | mde_eps_cost_jk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_fy | hours | policy_2025_R7_occupation_dw_h0_fixed_pi | 0.62289 | 16.051 | -0.077841 | -0.162 | -1.2455 | 0.92151 | 1.5063 |
| full_fy | hours | track1_county_first_stage_fixed_pi | 0.67138 | 16.051 | -0.077841 | -0.1503 | -1.1556 | 0.85495 | 1.3975 |
| full_fy | hours | track1_county_first_stage_paired_state_jk | 0.67138 | 16.051 | -0.077841 | -0.1503 | -1.1485 | 0.84792 | 1.3877 |
| full_fy | cert | policy_2025_R7_occupation_dw_h0_fixed_pi | 0.62289 | 16.051 | 0.063563 | 0.13228 | -0.65012 | 0.91469 | 1.0877 |
| full_fy | cert | track1_county_first_stage_fixed_pi | 0.67138 | 16.051 | 0.063563 | 0.12273 | -0.60316 | 0.84862 | 1.0091 |
| full_fy | cert | track1_county_first_stage_paired_state_jk | 0.67138 | 16.051 | 0.063563 | 0.12273 | -0.59961 | 0.84507 | 1.0042 |
| q1_q3 | hours | policy_2025_R7_occupation_dw_h0_fixed_pi | 0.62289 | 16.065 | -0.19768 | -0.41172 | -2.0919 | 1.2684 | 2.3357 |
| q1_q3 | hours | track1_county_first_stage_fixed_pi | 0.66339 | 16.065 | -0.19768 | -0.38658 | -1.9641 |  1.191 | 2.1931 |
| q1_q3 | hours | track1_county_first_stage_paired_state_jk | 0.66339 | 16.065 | -0.19768 | -0.38658 | -1.9392 |  1.166 | 2.1584 |

## Mechanism heterogeneity (FY2025–FY2026)

Added on November 26, 2026 (`history/mechanisms_amendment_2026_11_26.json`) as a post-inspection mechanism audit on cached local inputs (not a preregistration). Estimates decompose the Track 1 county quantity response across five mechanism panels on the same 2,921-county, 46-state, 15-former-region frame with County and Former-Region × FY fixed effects, exact delete-one-state jackknife (CV3J) inference, paired 46-state jackknife subgroup contrasts, and Holm step-down multiplicity correction across the 12 declared primary FY2025–FY2026 hypotheses.

### Primary 12-hypothesis mechanism family (Holm-adjusted)

| panel | specification | estimator | states | estimate | se_jackknife | elasticity | elasticity_low_jk | elasticity_high_jk | mde_elasticity_jk | p_jackknife | p_holm_family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1_pipeline | pipeline_requested_hours | PPML |     46 | 0.0037954 | 0.021526 | 0.05827 | -0.60736 | 0.7239 | 0.92536 | 0.86084 |      1 |
| P1_pipeline | pipeline_requested_positions | PPML |     46 | 0.010549 | 0.015846 | 0.16196 | -0.32805 | 0.65196 | 0.6812 |  0.509 |      1 |
| P1_pipeline | pipeline_approval_rate | OLS |     46 | -0.0062402 | 0.0082385 | — | — | — | — | 0.45273 |      1 |
| P2_incumbent_entry | wb_1yr_incumbent_hours | PPML |     46 | -0.005626 | 0.025219 | -0.0864 | -0.86644 | 0.69364 | 1.0844 | 0.82448 |      1 |
| P2_incumbent_entry | wb_1yr_entrant_hours | PPML |     46 | -0.013852 | 0.13112 | -0.21308 | -4.2752 | 3.8491 | 5.6472 | 0.91633 |      1 |
| P2_incumbent_entry | wb_1yr_diff_entrant_minus_incumbent_hours | PPML_DIFF_JK |     46 | -0.0082262 | 0.1541 | -0.12668 | -4.8998 | 4.6465 | 6.6356 | 0.95761 |      1 |
| P3_h2alc_direct | contractor_h2alc_hours | PPML |     46 | -0.006683 | 0.07424 | -0.10338 | -2.4165 | 2.2098 | 3.2157 | 0.92867 |      1 |
| P3_h2alc_direct | contractor_direct_hours | PPML |     46 | -0.0043163 | 0.012088 | -0.066273 | -0.44009 | 0.30754 | 0.51968 | 0.72271 |      1 |
| P3_h2alc_direct | contractor_diff_h2alc_minus_direct_hours | PPML_DIFF_JK |     46 | -0.0023667 | 0.069158 | -0.037111 | -2.1929 | 2.1187 |  2.997 | 0.97249 |      1 |
| P4_leadtime_crops | leadtime_late_start_hours | PPML |     46 | -0.043892 | 0.024358 | -0.67556 | -1.4307 | 0.079532 | 1.0497 | 0.078252 | 0.93903 |
| P4_leadtime_crops | leadtime_diff_late_minus_early_start_hours | PPML_DIFF_JK |     46 | -0.04747 | 0.05338 | -0.7305 | -2.3828 | 0.92184 | 2.2971 | 0.37797 |      1 |
| P4_leadtime_crops | cdl_perennial_continuous_interaction | PPML |     46 | 0.00075407 | 0.026033 | 0.011578 | -0.79348 | 0.81664 | 1.1192 | 0.97702 |      1 |

### Mechanism subgroup shares and CDL thresholds (FY2024–FY2026)

| year | hours_full_fy | requested_hours | pipeline_approval_ratio | worksite_bus_hours_share | incumbent_1yr_hours_share | h2alc_hours_share | late_start_hours_share | perennial_high_hours_share | perennial_p75_cutoff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|   2024 | 309018129 | 314249111 | 0.98248 | 0.84615 | 0.79555 | 0.23994 | 0.43722 | — | 0.004003 |
|   2025 | 321443050 | 335124865 | 0.96412 | 0.84405 | 0.83703 | 0.25085 | 0.42549 | — | 0.004003 |
|   2026 | 370224904 | 379524059 | 0.97506 | 0.84977 | 0.86188 | 0.25319 | 0.36852 | — | 0.004003 |

## Skill-tier experience notch and pass-through decomposition (FY2025–FY2026)

Added on November 27, 2026 (`history/skill_notch_amendment_2026_11_27.json`) and integrated directly into upstream `h2a_disclosure_records.parquet` on November 29, 2026 (`history/upstream_disclosure_integration_2026_11_29.json`) as a post-inspection Amendment 3 audit (not a preregistration). Requiring 3+ months of stated agricultural work experience triggers a sharp Skill-I to Skill-II wage cliff under the October 2, 2025 IFR ($13.28/hr at 2 mo vs. $17.32/hr at 3 mo, +$4.04/hr); field orders specifying 2 months jumped roughly tenfold in FY2026 (2.69% to 27.13%), and conditioning on actual FY2026 skill tier raises offered-wage pass-through from 0.623 to 0.850 (0.904 at FY2025 AEWR) for Skill I and 1.005 for Skill II. Within states and SOCs, H-2ALC contractors exhibit both higher experience shaving and higher hours-weighted wage pass-through, whereas equal-weighted contractor pass-through, firm size, 2008–2024 program tenure, cross-state notch slopes, and multi-state pay-compression spillovers are cleanly null.

### Primary 6-hypothesis skill-notch & decomposition family (Holm-adjusted)

| panel | specification | weights | n | states | estimate | se_jackknife | ci95_low_jk | ci95_high_jk | p_jackknife | p_holm_family |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P1_waterfall_and_skill_tiers | P1_clean_no_mw_exp1_le2_on_sk1 | h0 |   6163 |     39 | 0.85006 | 0.049905 | 0.74904 | 0.95109 | 0.00000000000000000022131 | 0.0000000000000000011066 |
| P1_waterfall_and_skill_tiers | P2_clean_no_mw_exp1_le2_at_aewr0_on_sk1 | h0 |   4372 |     39 | 0.90437 | 0.041576 | 0.8202 | 0.98854 | 0.000000000000000000000047684 | 0.00000000000000000000028611 |
| P1_waterfall_and_skill_tiers | P4_clean_no_mw_exp1_ge3_on_sk2 | h0 |   3678 |     39 | 1.0049 | 0.18147 | 0.63757 | 1.3723 | 0.0000024511 | 0.0000098044 |
| P2_contractor_intermediation | C2_contractor_gap_state_socFE | h0 |   9575 |     39 | 0.34377 | 0.16442 | 0.010916 | 0.67663 | 0.043288 | 0.086577 |
| P3_experience_notch_shaving | N5_pre3_shave_notch_eff_regFE | equal |   7572 |     45 | -0.044852 | 0.052444 | -0.15055 | 0.060842 | 0.39706 | 0.39706 |
| P3_experience_notch_shaving | N8_pre3_shave_contractor_state_socFE | equal |   7572 |     45 | 0.11569 | 0.023908 | 0.067509 | 0.16388 | 0.000016379 | 0.000049137 |

### Continuing `exp0 == 3` field cell transition rates (Direct vs. H-2ALC)

| contractor | contrast | n | stay_3 | drop_to_2 | drop_to_1 | drop_to_0 | drop_to_le2 | pos_wt_drop_le2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | fy2025_2026 |   6687 | 0.56513 | 0.35786 | 0.021684 | 0.033498 | 0.41887 | 0.63258 |
|      1 | fy2025_2026 |    475 | 0.42316 | 0.45053 | 0.033684 | 0.048421 | 0.54316 | 0.79353 |
| 0 | placebo_fy2024_2025 |   6381 | 0.94875 | 0.0017239 | 0.0018806 | 0.039962 | 0.045761 | 0.024987 |
|      1 | placebo_fy2024_2025 |    430 | 0.90465 | 0.0046512 | 0.0046512 | 0.076744 | 0.086047 | 0.031748 |

## Covered agricultural earnings (superseded by `code/designs/ag_wages`)

Following the December 2, 2026 BLS QCEW `2026Q2` publication and the user's December 9, 2026 consolidation instruction (`history/earnings_supersession_2026_12_09.json`), the exploratory November 14, 2026 interim `2025Q4--2026Q1` covered-earnings stages and stale 5-state UI review were retired from this branch. Full three-quarter `2025Q4--2026Q2` QCEW covered earnings, the 18-state primary-text UI audit, expanded Census QWI demographics, IPUMS CPS-MORG direct hourly wages, and IPUMS USA ACS nativity/GQ microdata now live under the standalone `code/designs/ag_wages/` branch (`outputs/reports/ag_wages.md`, `outputs/tables/table_ag_wages_qcew_2026q2.tex`).

## Reproduction and evidence

```sh
./scripts/run_policy_2025.sh
```

The runner reads cached inputs only. Its source-vintage guard stops on drift. [Design and commands](../../code/designs/policy_2025/README.md), [complete coefficient ledger](policy_2025_specifications.md), [provenance](policy_2025/provenance.json), and [artifact validation](policy_2025/validation.json) accompany this report. State deletions, coverage, floor and allocation audits are retained under `outputs/tables/policy_2025/`. Earlier exploration reports remain historical records.

All 347 wage, 79 Track 1 quantity, 96 mechanism-heterogeneity, and 42 skill-notch/decomposition coefficient rows (564 total) were compared with the reference ledgers recorded for this vintage, including sample sizes, statuses and inference, at absolute tolerance 1e−10. Independent wage WLS, quantity PPML, mechanism PPML, and skill-notch checks also passed. Passing validation establishes computational consistency, not causal identification.

