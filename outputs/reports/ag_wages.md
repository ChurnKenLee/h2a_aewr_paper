# H-2A Program Effects on Agricultural Wages: Four-Pillar Empirical Evidence (2008--2026)

Generated 2026-12-10 06:02:52.551781. Standalone post-inspection branch (`code/designs/ag_wages/`). All 20 structural, independent `1e-10` OLS/WLS spot-check, and 9-file active `policy_2025` hash-invariance checks passed.

> **Second-look disclosure:** Pillar 1 updates the November 14, 2026 interim `2025Q4--2026Q1` QCEW earnings window 
> in `code/designs/policy_2025` to the complete three-quarter `2025Q4--2026Q2` release (published December 2, 2026) 
> without modifying any frozen `policy_2025` source file, hash, or fixture.

## 1. Pillar 1 — BLS QCEW Full Three-Quarter Window (2025Q4--2026Q2) & Verified UI Audit

| window | specification | term | n | clusters | estimate | se_jackknife | p | pct_at_S03_cut_m4 | mde_pct_at_S03_cut_m4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_3q_2025Q4_2026Q2 | crop_111_primary | D | 1419 | 47 |  0.0119 | 0.0061 | 0.0563 | -1.4220 |  2.0721 |
| full_3q_2025Q4_2026Q2 | crop_111_employment_weighted | D | 1419 | 47 |  0.0058 | 0.0086 | 0.5018 | -0.6967 |  2.9125 |
| full_3q_2025Q4_2026Q2 | crop_111_UI_verified_excluded | D |  444 | 10 |  0.0090 | 0.0082 | 0.3014 | -1.0793 |  3.0656 |
| full_3q_2025Q4_2026Q2 | crop_111_UI_verified_covered | D |  212 |  8 |  0.0254 | 0.0729 | 0.7377 | -3.0024 | 24.8094 |
| full_3q_2025Q4_2026Q2 | crop_111_UI_verified_excluded_no_tx | D |  347 |  9 |  0.0073 | 0.0093 | 0.4558 | -0.8751 |  3.5200 |
| full_3q_2025Q4_2026Q2 | crop_111_UI_verified_interaction | D |  656 | 18 |  0.0090 | 0.0085 | 0.2995 | -1.0793 |  2.9698 |
| full_3q_2025Q4_2026Q2 | crop_111_UI_verified_interaction | D_x_cov |  656 | 18 |  0.0164 | 0.0790 | 0.8383 | NA | NA |
| full_3q_2025Q4_2026Q2 | animal_112_primary | D | 1179 | 45 | -0.0163 | 0.0154 | 0.2960 |  1.9717 |  5.1521 |
| full_3q_2025Q4_2026Q2 | ag_support_115_primary | D |  593 | 43 |  0.0190 | 0.0139 | 0.1770 | -2.2573 |  4.6577 |
| full_3q_2025Q4_2026Q2 | crop_support_1151_primary | D |  235 | 29 | -0.0059 | 0.0338 | 0.8620 |  0.7151 | 11.1221 |
| full_3q_2025Q4_2026Q2 | flc_115115_primary | D |   58 |  6 | -0.0190 | 0.2259 | 0.9362 |  2.3067 | 61.1797 |
| full_3q_2025Q4_2026Q2 | all_private_10_primary | D | 3010 | 47 |  0.0024 | 0.0026 | 0.3635 | -0.2819 |  0.8766 |
| interim_2q_2025Q4_2026Q1 | crop_111_primary | D | 1451 | 47 |  0.0163 | 0.0068 | 0.0200 | -1.9356 |  2.2938 |
| interim_2q_2025Q4_2026Q1 | crop_111_employment_weighted | D | 1451 | 47 |  0.0050 | 0.0103 | 0.6274 | -0.5998 |  3.4628 |
| interim_2q_2025Q4_2026Q1 | crop_111_UI_verified_excluded | D |  455 | 10 |  0.0148 | 0.0087 | 0.1218 | -1.7607 |  3.2180 |
| interim_2q_2025Q4_2026Q1 | crop_111_UI_verified_covered | D |  214 |  8 |  0.0201 | 0.0791 | 0.8070 | -2.3785 | 26.6066 |
| interim_2q_2025Q4_2026Q1 | crop_111_UI_verified_excluded_no_tx | D |  356 |  9 |  0.0120 | 0.0180 | 0.5226 | -1.4309 |  6.6552 |
| interim_2q_2025Q4_2026Q1 | crop_111_UI_verified_interaction | D |  669 | 18 |  0.0148 | 0.0089 | 0.1153 | -1.7607 |  3.1316 |
| interim_2q_2025Q4_2026Q1 | crop_111_UI_verified_interaction | D_x_cov |  669 | 18 |  0.0053 | 0.0855 | 0.9517 | NA | NA |
| interim_2q_2025Q4_2026Q1 | animal_112_primary | D | 1215 | 45 | -0.0042 | 0.0199 | 0.8318 |  0.5109 |  6.6039 |
| interim_2q_2025Q4_2026Q1 | ag_support_115_primary | D |  615 | 43 |  0.0200 | 0.0144 | 0.1724 | -2.3704 |  4.8363 |
| interim_2q_2025Q4_2026Q1 | crop_support_1151_primary | D |  242 | 30 |  0.0026 | 0.0286 | 0.9292 | -0.3077 |  9.4834 |
| interim_2q_2025Q4_2026Q1 | flc_115115_primary | D |   60 |  6 | -0.0021 | 0.2751 | 0.9942 |  0.2532 | 68.4018 |
| interim_2q_2025Q4_2026Q1 | all_private_10_primary | D | 3011 | 47 |  0.0029 | 0.0025 | 0.2390 | -0.3522 |  0.8428 |
| quarter_2025Q4_common_3q | crop_111_primary | D | 1419 | 47 |  0.0299 | 0.0150 | 0.0516 | -3.5257 |  5.0104 |
| quarter_2025Q4_common_3q | crop_111_UI_verified_excluded | D |  444 | 10 |  0.0518 | 0.0406 | 0.2340 | -6.0240 | 14.2051 |
| quarter_2025Q4_common_3q | crop_111_UI_verified_covered | D |  212 |  8 |  0.0086 | 0.0270 | 0.7583 | -1.0304 | 10.0158 |
| quarter_2025Q4_common_3q | crop_111_UI_verified_excluded_no_tx | D |  347 |  9 |  0.0484 | 0.0555 | 0.4081 | -5.6465 | 19.1627 |
| quarter_2025Q4_common_3q | crop_111_UI_verified_interaction | D |  656 | 18 |  0.0518 | 0.0419 | 0.2331 | -6.0240 | 13.8775 |
| quarter_2025Q4_common_3q | crop_111_UI_verified_interaction | D_x_cov |  656 | 18 | -0.0431 | 0.0502 | 0.4017 | NA | NA |
| quarter_2026Q1_common_3q | crop_111_primary | D | 1419 | 47 |  0.0034 | 0.0144 | 0.8132 | -0.4091 |  4.8174 |
| quarter_2026Q1_common_3q | crop_111_UI_verified_excluded | D |  444 | 10 | -0.0196 | 0.0364 | 0.6025 |  2.3838 | 12.8313 |
| quarter_2026Q1_common_3q | crop_111_UI_verified_covered | D |  212 |  8 |  0.0376 | 0.1373 | 0.7918 | -4.4168 | 41.5530 |
| quarter_2026Q1_common_3q | crop_111_UI_verified_excluded_no_tx | D |  347 |  9 | -0.0216 | 0.0305 | 0.4997 |  2.6207 | 11.0343 |
| quarter_2026Q1_common_3q | crop_111_UI_verified_interaction | D |  656 | 18 | -0.0196 | 0.0375 | 0.6069 |  2.3838 | 12.5077 |
| quarter_2026Q1_common_3q | crop_111_UI_verified_interaction | D_x_cov |  656 | 18 |  0.0573 | 0.1537 | 0.7140 | NA | NA |
| quarter_2026Q2_common_3q | crop_111_primary | D | 1419 | 47 |  0.0025 | 0.0131 | 0.8511 | -0.2970 |  4.4111 |
| quarter_2026Q2_common_3q | crop_111_UI_verified_excluded | D |  444 | 10 | -0.0050 | 0.0179 | 0.7854 |  0.6036 |  6.5237 |
| quarter_2026Q2_common_3q | crop_111_UI_verified_covered | D |  212 |  8 |  0.0299 | 0.0551 | 0.6040 | -3.5283 | 19.4019 |
| quarter_2026Q2_common_3q | crop_111_UI_verified_excluded_no_tx | D |  347 |  9 | -0.0049 | 0.0184 | 0.7966 |  0.5903 |  6.8118 |
| quarter_2026Q2_common_3q | crop_111_UI_verified_interaction | D |  656 | 18 | -0.0050 | 0.0183 | 0.7878 |  0.6036 |  6.3340 |
| quarter_2026Q2_common_3q | crop_111_UI_verified_interaction | D_x_cov |  656 | 18 |  0.0349 | 0.0626 | 0.5837 | NA | NA |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_primary | D | 1421 | 47 | -0.0150 | 0.0112 | 0.1854 |  1.8193 |  3.7658 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_employment_weighted | D | 1421 | 47 |  0.0027 | 0.0179 | 0.8800 | -0.3262 |  5.9726 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_UI_verified_excluded | D |  446 | 10 | -0.0187 | 0.0088 | 0.0616 |  2.2745 |  3.2598 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_UI_verified_covered | D |  220 |  8 |  0.0259 | 0.0516 | 0.6314 | -3.0585 | 18.2867 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_UI_verified_excluded_no_tx | D |  352 |  9 | -0.0196 | 0.0099 | 0.0836 |  2.3817 |  3.7353 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_UI_verified_interaction | D |  666 | 18 | -0.0187 | 0.0090 | 0.0529 |  2.2745 |  3.1630 |
| prior_3q_lead_2024Q4_2025Q2 | crop_111_UI_verified_interaction | D_x_cov |  666 | 18 |  0.0446 | 0.0563 | 0.4388 | NA | NA |
| prior_3q_lead_2024Q4_2025Q2 | ag_support_115_primary | D |  576 | 42 |  0.0028 | 0.0195 | 0.8874 | -0.3323 |  6.4865 |

## 2. Pillar 2 — IPUMS CPS-MORG Direct Individual Hourly Wages (2019--2026M10)

| window | specification | n | clusters | estimate | se_jackknife | p | low | high | mde_80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2022Q1_2026Q3 | ag_aewr_all_log_elasticity_regionFE_wt |  2440 | 46 |  0.5496 | 0.6929 | 0.4319 | -0.8461 | 1.9452 | 1.9844 |
| 2022Q1_2026Q3 | ag_aewr_all_log_elasticity_stateYQ_48st_wt |  3096 | 48 |  0.3465 | 0.2713 | 0.2078 | -0.1993 | 0.8923 | 0.7762 |
| 2022Q1_2026Q3 | ag_aewr_us_born_log_elasticity_regionFE_wt |  1548 | 46 |  0.9830 | 0.6554 | 0.1406 | -0.3371 | 2.3031 | 1.8769 |
| 2022Q1_2026Q3 | ag_aewr_us_born_log_elasticity_stateYQ_48st_wt |  1747 | 48 |  0.3757 | 0.3605 | 0.3027 | -0.3495 | 1.1008 | 1.0313 |
| 2022Q1_2026Q3 | ag_aewr_us_citizen_log_elasticity_regionFE_wt |  1682 | 46 |  0.8228 | 0.5757 | 0.1598 | -0.3366 | 1.9823 | 1.6486 |
| 2022Q1_2026Q3 | ag_aewr_us_citizen_log_elasticity_stateYQ_48st_wt |  1976 | 48 |  0.6054 | 0.3196 | 0.0644 | -0.0376 | 1.2484 | 0.9144 |
| 2022Q1_2026Q3 | ag_aewr_settled_log_elasticity_regionFE_wt |  2274 | 46 |  0.4773 | 0.5693 | 0.4062 | -0.6694 | 1.6240 | 1.6304 |
| 2022Q1_2026Q3 | ag_aewr_settled_log_elasticity_stateYQ_48st_wt |  2908 | 48 |  0.2165 | 0.2823 | 0.4469 | -0.3513 | 0.7843 | 0.8075 |
| 2022Q1_2026Q3 | ag_aewr_paidhour_log_elasticity_regionFE_wt |  1749 | 46 |  0.2311 | 0.4679 | 0.6237 | -0.7112 | 1.1734 | 1.3398 |
| 2022Q1_2026Q3 | ag_aewr_paidhour_log_elasticity_stateYQ_48st_wt |  2318 | 48 |  0.4102 | 0.2371 | 0.0902 | -0.0669 | 0.8873 | 0.6785 |
| 2022Q1_2026Q3 | ag_aewr_all_classwkr_log_elasticity_regionFE_wt |  2482 | 46 |  0.5945 | 0.5867 | 0.3163 | -0.5871 | 1.7760 | 1.6800 |
| 2022Q1_2026Q3 | ag_aewr_all_classwkr_log_elasticity_stateYQ_48st_wt |  3141 | 48 |  0.3699 | 0.2649 | 0.1691 | -0.1629 | 0.9028 | 0.7578 |
| 2022Q1_2026Q3 | ag_any_all_log_elasticity_regionFE_wt |  4340 | 46 |  0.3397 | 0.6082 | 0.5792 | -0.8853 | 1.5648 | 1.7418 |
| 2022Q1_2026Q3 | ag_any_all_log_elasticity_stateYQ_48st_wt |  5276 | 48 |  0.1796 | 0.2860 | 0.5331 | -0.3958 | 0.7550 | 0.8183 |
| 2022Q1_2026Q3 | ag_any_us_born_log_elasticity_regionFE_wt |  3147 | 46 |  0.6268 | 0.8453 | 0.4623 | -1.0758 | 2.3294 | 2.4209 |
| 2022Q1_2026Q3 | ag_any_us_born_log_elasticity_stateYQ_48st_wt |  3493 | 48 |  0.2374 | 0.3904 | 0.5461 | -0.5481 | 1.0228 | 1.1170 |
| 2022Q1_2026Q3 | ag_any_settled_log_elasticity_regionFE_wt |  4136 | 46 |  0.2635 | 0.6343 | 0.6798 | -1.0140 | 1.5409 | 1.8164 |
| 2022Q1_2026Q3 | ag_any_settled_log_elasticity_stateYQ_48st_wt |  5046 | 48 |  0.0727 | 0.3072 | 0.8141 | -0.5453 | 0.6906 | 0.8789 |
| 2022Q1_2026Q3 | ag_crop_settled_log_elasticity_regionFE_wt |  2120 | 46 |  0.0808 | 0.7585 | 0.9157 | -1.4470 | 1.6085 | 2.1723 |
| 2022Q1_2026Q3 | ag_crop_settled_log_elasticity_stateYQ_48st_wt |  2815 | 48 | -0.2884 | 0.3328 | 0.3906 | -0.9579 | 0.3812 | 0.9522 |
| 2022Q1_2026Q3 | ag_animal_settled_log_elasticity_regionFE_wt |  1431 | 46 |  0.7800 | 1.2278 | 0.5284 | -1.6928 | 3.2529 | 3.5160 |
| 2022Q1_2026Q3 | ag_animal_settled_log_elasticity_stateYQ_48st_wt |  1587 | 48 |  1.2239 | 0.5316 | 0.0258 |  0.1545 | 2.2932 | 1.5208 |
| 2022Q1_2026Q3 | nonag_lowwage_placebo_log_elasticity_regionFE_wt | 40005 | 46 |  0.0622 | 0.1749 | 0.7238 | -0.2901 | 0.4145 | 0.5010 |
| 2022Q1_2026Q3 | nonag_lowwage_placebo_log_elasticity_stateYQ_48st_wt | 47119 | 48 |  0.0928 | 0.0780 | 0.2401 | -0.0641 | 0.2497 | 0.2231 |
| 2019Q1_2025Q3 | ag_aewr_all_continuous_2019_2025Q3_ln_aewr |  5208 | 48 |  0.3608 | 0.1971 | 0.0735 | -0.0357 | 0.7573 | 0.5639 |
| 2019Q1_2025Q3 | ag_aewr_us_born_continuous_2019_2025Q3_ln_aewr |  3030 | 48 | -0.1152 | 0.3428 | 0.7383 | -0.8049 | 0.5745 | 0.9809 |
| 2019Q1_2025Q3 | ag_aewr_settled_continuous_2019_2025Q3_ln_aewr |  4959 | 48 |  0.3807 | 0.1955 | 0.0575 | -0.0127 | 0.7740 | 0.5594 |
| 2019Q1_2025Q3 | ag_any_settled_continuous_2019_2025Q3_ln_aewr |  8077 | 48 |  0.1200 | 0.2465 | 0.6286 | -0.3759 | 0.6160 | 0.7053 |
| 2019Q1_2025Q3 | nonag_lowwage_placebo_continuous_2019_2025Q3_ln_aewr | 73765 | 48 |  0.0515 | 0.0948 | 0.5895 | -0.1392 | 0.2422 | 0.2712 |

## 3. Pillar 3 — Expanded Census QWI Demographics & Industry (2007--2026Q1)

Matched 2016--2024 historical placebos for `NAICS 115 Hispanic (Q4 EarnS)`: 0/9 at $p<0.05$ (range -0.0470 to 0.0389). For `NAICS 115 Less-than-HS (2Q EarnBeg)`: 0/9 at $p<0.05$ (range -0.0385 to 0.0311). Verified UI split for `NAICS 115 Hispanic (2025Q4 EarnS)`: UI-excluded = 0.0767 (SE 0.0742, p=0.3484, n=118, 6 st.) vs. UI-covered = 0.0269 (SE 0.0965, p=0.7917, n=117, 6 st.).

| pillar | window | specification | n | clusters | estimate | se_jackknife | p | pct_at_S03_cut_m4 | mde_80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwi_episode | qwi_2025Q4_EarnS | naics111_all_primary |  1926 | 45 |  0.0038 | 0.0215 | 0.8601 |  -0.4554 | 0.0615 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_all_UI_verified_excluded |   516 |  9 |  0.0350 | 0.0207 | 0.1290 |  -4.1124 | 0.0661 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_all_UI_verified_covered |   252 |  7 |  0.0243 | 0.0568 | 0.6845 |  -2.8683 | 0.1906 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_hispanic_primary |   669 | 41 |  0.0131 | 0.0135 | 0.3368 |  -1.5647 | 0.0388 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_hispanic_UI_verified_excluded |   253 |  9 |  0.0070 | 0.0176 | 0.7014 |  -0.8341 | 0.0561 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_hispanic_UI_verified_covered |   153 |  7 |  0.0759 | 0.1772 | 0.6834 |  -8.7027 | 0.5940 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_non_hispanic_primary |  1878 | 45 |  0.0083 | 0.0202 | 0.6815 |  -0.9963 | 0.0579 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_non_hispanic_UI_verified_excluded |   493 |  9 |  0.0379 | 0.0270 | 0.1986 |  -4.4410 | 0.0863 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_non_hispanic_UI_verified_covered |   248 |  7 |  0.0132 | 0.0798 | 0.8740 |  -1.5725 | 0.2676 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_less_than_hs_primary |   812 | 44 |  0.0085 | 0.0124 | 0.4968 |  -1.0177 | 0.0357 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_less_than_hs_UI_verified_excluded |   270 |  9 |  0.0130 | 0.0147 | 0.4019 |  -1.5522 | 0.0471 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_less_than_hs_UI_verified_covered |   169 |  7 |  0.0350 | 0.1039 | 0.7475 |  -4.1159 | 0.3484 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_high_school_primary |  1279 | 45 |  0.0220 | 0.0136 | 0.1131 |  -2.6024 | 0.0389 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_high_school_UI_verified_excluded |   351 |  9 |  0.0365 | 0.0144 | 0.0347 |  -4.2855 | 0.0459 |
| qwi_episode | qwi_2025Q4_EarnS | naics111_high_school_UI_verified_covered |   197 |  7 |  0.0552 | 0.0704 | 0.4626 |  -6.4124 | 0.2360 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_all_primary |  1183 | 44 |  0.0323 | 0.0235 | 0.1771 |  -3.7970 | 0.0674 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_all_UI_verified_excluded |   344 |  9 |  0.0971 | 0.0414 | 0.0468 | -10.9993 | 0.1321 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_all_UI_verified_covered |   201 |  7 |  0.0976 | 0.0985 | 0.3603 | -11.0506 | 0.3304 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_hispanic_primary |   365 | 34 |  0.0796 | 0.0163 | 0.0000 |  -9.1066 | 0.0470 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_hispanic_UI_verified_excluded |   118 |  6 |  0.0767 | 0.0742 | 0.3484 |  -8.7945 | 0.2588 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_hispanic_UI_verified_covered |   117 |  6 |  0.0269 | 0.0965 | 0.7917 |  -3.1756 | 0.3369 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_non_hispanic_primary |  1135 | 44 |  0.0342 | 0.0194 | 0.0847 |  -4.0200 | 0.0555 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_non_hispanic_UI_verified_excluded |   326 |  9 |  0.0881 | 0.0466 | 0.0953 | -10.0340 | 0.1489 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_non_hispanic_UI_verified_covered |   196 |  7 |  0.1528 | 0.1529 | 0.3562 | -16.7488 | 0.5125 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_less_than_hs_primary |   362 | 35 |  0.0422 | 0.0301 | 0.1703 |  -4.9405 | 0.0869 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_less_than_hs_UI_verified_excluded |   107 |  7 |  0.0084 | 0.0344 | 0.8150 |  -1.0056 | 0.1155 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_less_than_hs_UI_verified_covered |   112 |  6 |  0.1104 | 0.0811 | 0.2316 | -12.4043 | 0.2830 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_high_school_primary |   570 | 38 |  0.0257 | 0.0154 | 0.1025 |  -3.0407 | 0.0442 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_high_school_UI_verified_excluded |   149 |  8 |  0.0616 | 0.0505 | 0.2621 |  -7.1252 | 0.1647 |
| qwi_episode | qwi_2025Q4_EarnS | naics115_high_school_UI_verified_covered |   134 |  6 |  0.1109 | 0.0150 | 0.0007 | -12.4648 | 0.0522 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_all_primary |  1919 | 45 |  0.0018 | 0.0157 | 0.9076 |  -0.2190 | 0.0448 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_all_UI_verified_excluded |   516 |  9 |  0.0232 | 0.0150 | 0.1614 |  -2.7475 | 0.0481 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_all_UI_verified_covered |   249 |  7 |  0.0739 | 0.0795 | 0.3882 |  -8.4890 | 0.2665 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_hispanic_primary |   693 | 41 | -0.0088 | 0.0146 | 0.5508 |   1.0591 | 0.0419 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_hispanic_UI_verified_excluded |   261 |  9 |  0.0046 | 0.0202 | 0.8272 |  -0.5453 | 0.0645 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_hispanic_UI_verified_covered |   159 |  7 |  0.0338 | 0.0650 | 0.6215 |  -3.9789 | 0.2180 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_non_hispanic_primary |  1882 | 45 | -0.0011 | 0.0143 | 0.9389 |   0.1324 | 0.0410 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_non_hispanic_UI_verified_excluded |   498 |  9 |  0.0177 | 0.0159 | 0.2986 |  -2.1018 | 0.0509 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_non_hispanic_UI_verified_covered |   246 |  7 |  0.0825 | 0.1298 | 0.5484 |  -9.4303 | 0.4353 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_less_than_hs_primary |   838 | 44 |  0.0038 | 0.0148 | 0.7996 |  -0.4513 | 0.0423 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_less_than_hs_UI_verified_excluded |   277 |  9 |  0.0013 | 0.0200 | 0.9480 |  -0.1615 | 0.0640 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_less_than_hs_UI_verified_covered |   171 |  7 |  0.0570 | 0.0746 | 0.4743 |  -6.6064 | 0.2502 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_high_school_primary |  1316 | 45 |  0.0125 | 0.0101 | 0.2205 |  -1.4942 | 0.0289 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_high_school_UI_verified_excluded |   358 |  9 |  0.0291 | 0.0099 | 0.0188 |  -3.4360 | 0.0317 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics111_high_school_UI_verified_covered |   198 |  7 |  0.0451 | 0.0546 | 0.4408 |  -5.2657 | 0.1831 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_all_primary |  1175 | 44 |  0.0306 | 0.0181 | 0.0993 |  -3.6020 | 0.0520 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_all_UI_verified_excluded |   345 |  9 |  0.1197 | 0.0391 | 0.0155 | -13.3753 | 0.1249 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_all_UI_verified_covered |   202 |  7 | -0.0071 | 0.0429 | 0.8733 |   0.8603 | 0.1439 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_hispanic_primary |   372 | 33 |  0.1006 | 0.0561 | 0.0821 | -11.3743 | 0.1620 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_hispanic_UI_verified_excluded |   124 |  6 |  0.1088 | 0.0390 | 0.0386 | -12.2410 | 0.1363 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_hispanic_UI_verified_covered |   119 |  6 | -0.1267 | 0.0601 | 0.0889 |  16.4204 | 0.2098 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_non_hispanic_primary |  1135 | 44 |  0.0279 | 0.0184 | 0.1381 |  -3.2869 | 0.0528 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_non_hispanic_UI_verified_excluded |   328 |  9 |  0.1070 | 0.0343 | 0.0141 | -12.0492 | 0.1094 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_non_hispanic_UI_verified_covered |   198 |  7 |  0.0378 | 0.0652 | 0.5830 |  -4.4400 | 0.2187 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_less_than_hs_primary |   376 | 35 |  0.0746 | 0.0241 | 0.0038 |  -8.5680 | 0.0694 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_less_than_hs_UI_verified_excluded |   113 |  7 |  0.0793 | 0.0221 | 0.0116 |  -9.0729 | 0.0741 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_less_than_hs_UI_verified_covered |   118 |  6 | -0.0382 | 0.0578 | 0.5377 |   4.6919 | 0.2017 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_high_school_primary |   578 | 39 |  0.0345 | 0.0102 | 0.0017 |  -4.0603 | 0.0294 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_high_school_UI_verified_excluded |   158 |  9 |  0.1070 | 0.0529 | 0.0778 | -12.0539 | 0.1691 |
| qwi_episode | qwi_2025Q4_2026Q1_EarnBeg | naics115_high_school_UI_verified_covered |   138 |  6 | -0.0544 | 0.0890 | 0.5679 |   6.7468 | 0.3108 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_all_panel_regionFE | 26101 | 17 |  0.0236 | 0.0132 | 0.0929 | NA | 0.0394 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_all_panel_UI_verified_excluded |  7598 | 10 |  0.0157 | 0.0421 | 0.7187 | NA | 0.1324 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_all_panel_UI_verified_covered |  3607 |  8 | -0.0069 | 0.0358 | 0.8518 | NA | 0.1168 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_hispanic_panel_regionFE |  9506 | 17 |  0.0116 | 0.0303 | 0.7061 | NA | 0.0903 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_hispanic_panel_UI_verified_excluded |  3745 | 10 |  0.0165 | 0.0501 | 0.7496 | NA | 0.1577 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_hispanic_panel_UI_verified_covered |  2260 |  8 | -0.0016 | 0.0999 | 0.9874 | NA | 0.3257 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_non_hispanic_panel_regionFE | 25568 | 17 |  0.0272 | 0.0159 | 0.1064 | NA | 0.0474 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_non_hispanic_panel_UI_verified_excluded |  7258 | 10 |  0.0106 | 0.0396 | 0.7953 | NA | 0.1247 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_non_hispanic_panel_UI_verified_covered |  3553 |  8 | -0.0002 | 0.0287 | 0.9936 | NA | 0.0937 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_less_than_hs_panel_regionFE | 11806 | 17 | -0.0042 | 0.0178 | 0.8186 | NA | 0.0531 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_less_than_hs_panel_UI_verified_excluded |  4281 | 10 |  0.0021 | 0.0349 | 0.9540 | NA | 0.1099 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_less_than_hs_panel_UI_verified_covered |  2587 |  8 |  0.0106 | 0.0553 | 0.8530 | NA | 0.1802 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_high_school_panel_regionFE | 17802 | 17 |  0.0022 | 0.0201 | 0.9144 | NA | 0.0599 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_high_school_panel_UI_verified_excluded |  5273 | 10 | -0.0253 | 0.0343 | 0.4797 | NA | 0.1078 |
| qwi_panel_2011_2024 | annual_2011_2024 | naics111_high_school_panel_UI_verified_covered |  2930 |  8 |  0.0262 | 0.0184 | 0.1990 | NA | 0.0602 |

## 4. Pillar 4 — IPUMS USA ACS 1-Year Nativity & Group-Quarters Microdata (2008--2024)

| specification | term | n | clusters | estimate | se_jackknife | p | low | high | mde_80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_noninst_ln_aewr_stateYearFE_regCV3J | ln_aewr | 133323 | 17 |  0.1657 | 0.1428 | 0.2629 | -0.1370 | 0.4683 | 0.4261 |
| us_born_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  75810 | 17 | -0.1297 | 0.1729 | 0.4641 | -0.4962 | 0.2369 | 0.5160 |
| us_citizen_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  83453 | 17 | -0.0560 | 0.1495 | 0.7129 | -0.3728 | 0.2608 | 0.4461 |
| settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  37388 | 17 |  0.4715 | 0.2955 | 0.1301 | -0.1549 | 1.0979 | 0.8819 |
| settled_domestic_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr | 120841 | 17 |  0.1491 | 0.1241 | 0.2470 | -0.1139 | 0.4121 | 0.3703 |
| recent_noncitizen_or_noninst_gq_ln_aewr_stateYearFE_regCV3J | ln_aewr |   8203 | 17 |  0.5743 | 0.6674 | 0.4022 | -0.8406 | 1.9892 | 1.9919 |
| hispanic_usborn_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  11409 | 17 | -0.0206 | 0.2703 | 0.9402 | -0.5936 | 0.5524 | 0.8067 |
| hispanic_settled_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  54191 | 17 |  0.4039 | 0.2260 | 0.0928 | -0.0752 | 0.8831 | 0.6745 |
| nonhisp_usborn_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  64399 | 17 | -0.1583 | 0.2271 | 0.4958 | -0.6396 | 0.3231 | 0.6777 |
| crop_settled_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  70965 | 17 |  0.1355 | 0.1605 | 0.4112 | -0.2048 | 0.4757 | 0.4791 |
| animal_settled_hh_ln_aewr_stateYearFE_regCV3J | ln_aewr |  32331 | 17 |  0.1026 | 0.1765 | 0.5694 | -0.2717 | 0.4768 | 0.5269 |
| all_untrimmed_parity_ln_aewr_stateYearFE_regCV3J | ln_aewr | 139161 | 17 |  0.0719 | 0.1965 | 0.7191 | -0.3447 | 0.4885 | 0.5865 |
| pooled_recent_vs_settled_interaction | ln_aewr | 129044 | 17 |  0.1495 | 0.1241 | 0.2460 | -0.1136 | 0.4126 | 0.3704 |
| pooled_recent_vs_settled_interaction | ln_aewr_x_recent | 129044 | 17 |  0.4488 | 0.6944 | 0.5272 | -1.0231 | 1.9208 | 2.0724 |

## 5. Primary-Text Verified State UI H-2A Coverage Audit

| state_fips | ui_verified | ui_contractor | ui_policy_2025_frozen | statute | sunset_clause |
| --- | --- | --- | --- | --- | --- |
| 04 | covered | ambiguous | ambiguous | A.R.S. § 23-617(1) | none |
| 06 | covered | covered | covered | Cal. Unemp. Ins. Code § 611 | none |
| 10 | covered | ambiguous | ambiguous | 19 Del. C. § 3302(15)(A)(vii)(II) | expired_1980_01_01 |
| 12 | excluded | excluded | excluded | Fla. Stat. § 443.1216(4)(a)2 | none_permanent_exclusion |
| 13 | covered | ambiguous | ambiguous | O.C.G.A. § 34-8-33(a)(3)(B); § 34-8-35; GDOL Rule 300-2-3-.16 | expired_1993_01_01 |
| 22 | excluded | ambiguous | ambiguous | La. R.S. 23:1472(12)(F)(V)(a)(iii) | none_permanent_exclusion |
| 23 | excluded | excluded | ambiguous | 26 M.R.S. § 1043(11)(F)(5) | none_permanent_exclusion |
| 24 | covered | covered | ambiguous | Md. Lab. & Empl. § 8-207(b)-(d) | none |
| 26 | excluded | excluded | ambiguous | MCL 421.43(a)(i); MCL 421.42(6) | none_permanent_exclusion |
| 27 | excluded | excluded | excluded | Minn. Stat. § 268.035, subd. 20(11) | none_permanent_exclusion |
| 32 | excluded | ambiguous | ambiguous | NRS 612.090(4) | none_permanent_exclusion |
| 36 | excluded | excluded | excluded | N.Y. Lab. Law § 511(6)(a) | none_permanent_exclusion |
| 37 | excluded | excluded | ambiguous | N.C.G.S. § 96-1(b)(12) | none_permanent_exclusion |
| 41 | covered | ambiguous | ambiguous | ORS 657.045(2) | expired_1993_01_01 |
| 45 | covered | covered | ambiguous | S.C. Code § 41-27-230(5)(b)-(d) | expired_1980_01_01 |
| 48 | excluded | ambiguous | ambiguous | Tex. Lab. Code § 201.078 | none_permanent_exclusion_cite_quirk |
| 51 | excluded | excluded | ambiguous | Va. Code § 60.2-214(A)(2) | none_permanent_exclusion |
| 53 | covered | covered | covered | RCW 50.04.150 | none |
