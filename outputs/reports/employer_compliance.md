# Multi-Regime Employer Lock-In, Wage Pass-Through, and Regulatory Avoidance (2008--2026)

Generated 2026-11-30 01:47:09.060983. Standalone post-inspection production branch (`code/designs/employer_compliance/`). All 182 structural and `1e-10` fixture validation checks passed.

## 1. 2008--2025 Employer Lock-In & Annual AEWR Resets

| tenure_bin | filer_years | share_of_filers | share_of_positions | return_rate_t_plus_1 | pos_weighted_return_rate | mean_pos | median_pos | mean_cases |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_Year_1_entrant |  16379 | 0.18632 | 0.1019 | 0.75963 | 0.67199 | 17.002 |      3 | 1.2184 |
| 2_Year_2 |  12396 | 0.14101 | 0.092581 | 0.85221 | 0.84383 | 20.409 |      4 | 1.4031 |
| 3_Year_3 |   9929 | 0.11295 | 0.087229 | 0.88529 | 0.90155 | 24.007 |      5 | 1.5103 |
| 4_Years_4_5 |  14658 | 0.16674 | 0.16433 | 0.89978 | 0.91337 | 30.635 |      6 |  1.654 |
| 5_Years_6_9 |  19775 | 0.22495 | 0.2763 | 0.92779 | 0.9633 | 38.181 |      7 | 1.7454 |
| 6_Years_10_plus |  14770 | 0.16802 | 0.27766 | 0.94286 | 0.97954 |  51.37 |      8 | 1.9227 |

| horizon | cohorts_n | active_rate | pos_ratio_all_incl_zeros | mean_pos_conditional_active | median_pos_conditional_active | mean_cases_conditional_active |
| --- | --- | --- | --- | --- | --- | --- |
| 0 |   8580 |      1 |      1 | 21.387 |      4 |  1.233 |
|      1 |   8580 | 0.71538 | 0.84353 | 25.218 |      5 | 1.4594 |
|      2 |   8580 | 0.63648 | 0.80882 | 27.178 |      5 | 1.5409 |
|      3 |   8580 | 0.58368 | 0.91902 | 33.675 |      6 | 1.6693 |
|      4 |   8580 | 0.54464 | 0.91211 | 35.817 |      6 | 1.7539 |
|      5 |   8580 | 0.5169 | 0.92797 | 38.395 |      7 | 1.8663 |
|      6 |   8580 | 0.48671 | 0.90109 | 39.595 |      7 | 1.7761 |

| direction | cases | state_updates | mean_d_aewr | hit_new_1ct | hit_old_1ct | strictly_above_new | mean_prem_over_new |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fall |   1382 |     24 | -0.2702 | 0.83792 | 0.078871 | 0.14182 | 0.034711 |
| rise |  34252 |    402 | 0.73728 | 0.97174 | 0.0050216 | 0.016671 | 0.0045253 |

## 2. 2022 H-2ALC Surety-Bond Threshold Bunching

| estimand | group | window_or_width | cases | filers | states | estimate | filer_ci_lo | filer_ci_hi | state_ci_lo | state_ci_hi | state_del_min | state_del_max | filer_del_min | filer_del_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| local_below_cutoff | new_step | pm1 |    338 |    194 |     27 | 0.35052 | 0.17548 | 0.52555 |  0.183 | 0.51804 | 0.31037 | 0.39731 | 0.32394 | 0.39022 |
| local_below_cutoff | new_step | pm3 |    397 |    218 |     28 | 0.2581 | 0.051789 | 0.46441 | 0.066021 | 0.45018 | 0.20599 | 0.30985 | 0.22618 | 0.31027 |
| local_below_cutoff | new_step | pm5 |    487 |    249 |     31 | 0.2664 | 0.055084 | 0.47772 | 0.047854 | 0.48495 | 0.20734 | 0.33082 | 0.24052 | 0.30569 |
| local_below_cutoff | existing_step | pm1 |   2311 |   1023 |     47 | 0.0042702 | -0.096213 | 0.10475 | -0.10028 | 0.10882 | -0.030459 | 0.026291 | -0.0075463 | 0.017834 |
| local_below_cutoff | existing_step | pm3 |   3970 |   1533 |     48 | -0.033975 | -0.11217 | 0.044216 | -0.11567 | 0.047717 | -0.064944 | -0.018375 | -0.048028 | -0.025731 |
| local_below_cutoff | existing_step | pm5 |   6722 |   2136 |     49 | -0.037592 | -0.096998 | 0.021814 | -0.10347 | 0.028288 | -0.061878 | -0.019726 | -0.049564 | -0.033128 |
| local_below_cutoff | placebo_high | pm1 |    161 |     97 |     20 | -0.33822 | -0.61519 | -0.061254 | -0.6247 | -0.051744 | -0.40247 | -0.26227 | -0.39558 | -0.27892 |
| local_below_cutoff | placebo_high | pm3 |    257 |    139 |     25 | -0.0031744 | -0.26932 | 0.26297 | -0.31145 | 0.3051 | -0.092024 | 0.050812 | -0.051786 | 0.031746 |
| local_below_cutoff | placebo_high | pm5 |    497 |    242 |     29 | -0.012719 | -0.20935 | 0.18391 | -0.18871 | 0.16327 | -0.06402 | 0.024844 | -0.041198 | 0.01032 |
| local_below_cutoff | placebo_low | pm1 |   1149 |    612 |     43 | -0.063052 | -0.17217 | 0.046067 | -0.17933 | 0.053229 | -0.084006 | -0.030855 | -0.073959 | -0.053424 |
| local_below_cutoff | placebo_low | pm3 |   2179 |    953 |     45 | -0.039993 | -0.1373 | 0.057317 | -0.14829 | 0.068304 | -0.069884 | -0.0093603 | -0.047101 | -0.017417 |
| local_below_cutoff | placebo_low | pm5 |   3976 |   1382 |     46 | -0.052516 | -0.1197 | 0.014672 | -0.12048 | 0.015443 | -0.06972 | -0.029282 | -0.057145 | -0.043903 |
| exact_one_below | new_step | both_windows |    487 |    249 |     31 | 0.31579 | 0.19428 | 0.43731 | 0.16524 | 0.46635 | 0.26512 | 0.35035 | 0.29973 | 0.33953 |
| exact_one_below | new_step | split_early_placebo |    194 |    127 |     26 | -0.027256 | -0.1686 | 0.11409 | -0.16585 | 0.11133 | -0.061647 | 0.021368 | -0.062288 | -0.0022556 |
| exact_one_below | new_step | split_late_stability |    293 |    175 |     27 | 0.1122 | -0.061829 | 0.28623 | -0.084214 | 0.30862 | 0.055391 | 0.15584 | 0.086002 | 0.13912 |
| exact_one_below | placebo_high | both_windows |    497 |    242 |     29 | -0.12715 | -0.22136 | -0.032935 | -0.24176 | -0.012539 | -0.15959 | -0.10129 | -0.1394 | -0.1038 |
| exact_one_below | placebo_high | split_early_placebo |    199 |    123 |     23 | 0.030702 | -0.069064 | 0.13047 | -0.074918 | 0.13632 | -0.0026316 | 0.065735 | -0.0032489 | 0.056306 |
| exact_one_below | placebo_high | split_late_stability |    298 |    169 |     26 | 0.044814 | -0.074633 | 0.16426 | -0.052922 | 0.14255 | 0.0092017 | 0.068243 | 0.018807 | 0.065508 |
| exact_one_below | all_large_100_349 | both_windows |   2471 |    645 |     38 | 0.094635 | 0.059733 | 0.12954 | 0.04037 | 0.1489 | 0.076342 | 0.11298 | 0.089112 | 0.09872 |
| exact_one_below | all_large_100_349 | split_early_placebo |   1060 |    388 |     38 | -0.0059384 | -0.030508 | 0.018631 | -0.030786 | 0.018909 | -0.011572 | 0.0029312 | -0.011429 | -0.0013506 |
| exact_one_below | all_large_100_349 | split_late_stability |   1411 |    490 |     36 | 0.031406 | -0.015181 | 0.077994 | -0.014375 | 0.077188 | 0.014767 | 0.041136 | 0.020929 | 0.036002 |

## 3. 2023 Occupation-Disaggregation Upward Pass-Through & 45-2091 Scrubbing

| regime | cases | states | hours_M | mean_offer | median_offer | share_at_fls | share_at_oews_receipt | share_at_ifr_sk1 | share_at_ifr_sk2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1_pre_rule_2020_2023Q2 |   2034 |     44 | 26.208 | 15.313 |  15.54 | 0.74177 | --- | 0.0015576 | 0 |
| 2_rule2023_active |   3560 |     46 |  36.47 | 22.161 |  22.76 | 0.14179 | 0.71642 | 0.0002338 | 0.063143 |
| 3_vacatur_5wks |    117 |     29 | 0.78402 |  18.41 |  18.32 | 0.70103 | --- | 0.0073805 | 0.21136 |
| 4_ifr2025_schedule1 |   1265 |     46 | 13.512 | 20.458 |   20.2 | 0.034524 | --- | 0.51912 | 0.32009 |
| 5_ifr2026_schedule2 |    125 |     29 | 0.87459 | 22.041 |  19.88 | 0.014789 | --- | 0.063802 | 0.10682 |

| spec_id | weights | formula | term | status | n | states | estimate | se_cv3j | ci_low | ci_high | p_cv3j | se_crv1 | p_crv1 | loo_min | loo_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r23_22to23_all_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   8285 |     47 | 0.88537 | 0.05659 | 0.77146 | 0.99928 | 0.000000000000000000048454 | 0.044728 | 0.0000000000000000000000038421 | 0.84115 | 0.90561 |
| r23_22to23_all_stateFE_eq | equal | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   8285 |     47 | 0.86806 | 0.026115 | 0.81549 | 0.92062 | 0.00000000000000000000000000000000082469 | 0.025125 | 0.00000000000000000000000000000000014917 | 0.85704 | 0.87745 |
| r23_22to23_all_rawWedge_stateFE_h0 | h0 | dw ~ nf_wedge_raw \| state_fips | nf_wedge_raw | estimated |   8285 |     47 | 0.87513 | 0.059843 | 0.75467 | 0.99559 | 0.00000000000000000065055 | 0.04728 | 0.000000000000000000000060131 | 0.82715 | 0.89293 |
| r23_22to23_singleSt_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   7829 |     47 | 0.89453 | 0.060946 | 0.77185 | 1.0172 | 0.00000000000000000056601 | 0.047201 | 0.000000000000000000000022967 | 0.84807 | 0.91859 |
| r23_22to23_singleSt_stateFE_eq | equal | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   7829 |     47 | 0.88506 | 0.031049 | 0.82256 | 0.94756 | 0.00000000000000000000000000000070252 | 0.03009 | 0.00000000000000000000000000000017851 | 0.87256 | 0.90037 |
| r23_22to23_all_state_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |   8271 |     47 | 0.45374 | 0.42946 | -0.41071 | 1.3182 | 0.29624 | 0.25123 | 0.077454 | 0.37225 | 0.84793 |
| r23_22to23_all_state_socFE_dropSD46_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |   8047 |     46 | 0.84793 | 0.19207 | 0.46108 | 1.2348 | 0.000062702 | 0.16349 | 0.0000049347 | 0.75679 | 0.96161 |
| r23_22to23_all_state_socFE_eq | equal | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |   8271 |     47 | 0.81273 | 0.12536 | 0.56038 | 1.0651 | 0.000000054501 | 0.10441 | 0.0000000006168 | 0.75368 | 0.87635 |
| r23_22to23_nonfieldOnly_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| soc | nf_wedge_pmax | estimated |    145 |     37 | 0.42256 | 0.46914 | -0.5289 |  1.374 | 0.37373 | 0.27724 | 0.13621 | 0.32576 | 0.8486 |
| r23_22to23_nonfieldOnly_socFE_eq | equal | dw ~ nf_wedge_pmax \| soc | nf_wedge_pmax | estimated |    145 |     37 | 0.81403 | 0.12151 | 0.5676 | 1.0605 | 0.000000081657 | 0.10499 | 0.0000000034603 | 0.75147 | 0.87043 |
| r23_22to23_nonfieldOnly_state_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |    135 |     27 | 0.58819 | 0.29809 | -0.024553 | 1.2009 | 0.059196 | 0.12933 | 0.00011086 | 0.51087 | 0.81882 |
| r23_22to23_nonfieldOnly_state_socFE_eq | equal | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |    135 |     27 | 0.8422 | 0.2144 | 0.40149 | 1.2829 | 0.00056375 | 0.1425 | 0.0000031058 | 0.77284 | 0.99189 |
| r23_22to23_withinFiler_h0 | h0 | dw ~ nf_wedge_pmax \| filer + state_fips | nf_wedge_pmax | estimated |    888 |     43 | 0.81603 | 0.043473 | 0.72829 | 0.90376 | 0.00000000000000000000048523 | 0.054208 | 0.0000000000000000015827 | 0.79833 | 0.84524 |
| r23_22to23_withinFiler_eq | equal | dw ~ nf_wedge_pmax \| filer + state_fips | nf_wedge_pmax | estimated |    888 |     43 | 0.84604 | 0.034098 | 0.77723 | 0.91486 | 0.000000000000000000000000010274 | 0.038823 | 0.0000000000000000000000016283 | 0.83294 | 0.85975 |
| r23_22to23_R5_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   8207 |     47 | 0.88561 | 0.05712 | 0.77063 | 1.0006 | 0.000000000000000000068907 | 0.045084 | 0.0000000000000000000000052729 | 0.84093 | 0.90606 |
| r23_22to24_all_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   7552 |     47 | 0.90122 | 0.04781 | 0.80499 | 0.99746 | 0.000000000000000000000028616 | 0.033168 | 0.0000000000000000000000000000056388 | 0.85816 | 0.91912 |
| r23_22to24_all_state_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |   7541 |     47 | 0.9022 | 0.14246 | 0.61544 |  1.189 | 0.000000091619 | 0.098909 | 0.0000000000069674 | 0.84405 | 1.0062 |
| r23_22to24_dropLA_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   6810 |     46 | 0.90122 | 0.047798 | 0.80495 | 0.9975 | 0.000000000000000000000054501 | 0.033176 | 0.000000000000000000000000000014917 | 0.85816 | 0.91912 |
| r23_placebo_21to22_all_stateFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   7799 |     47 | -0.032226 | 0.019349 | -0.071174 | 0.0067209 | 0.1026 | 0.015679 | 0.045545 | -0.04372 | -0.018919 |
| r23_placebo_21to22_all_stateFE_eq | equal | dw ~ nf_wedge_pmax \| state_fips | nf_wedge_pmax | estimated |   7799 |     47 | -0.027787 | 0.01009 | -0.048098 | -0.0074758 | 0.0084078 | 0.0088705 | 0.0030126 | -0.035862 | -0.025142 |
| r23_placebo_21to22_all_state_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| state_fips + soc | nf_wedge_pmax | estimated |   7788 |     47 | -0.11827 | 0.047182 | -0.21325 | -0.0233 | 0.015782 | 0.037283 | 0.002694 | -0.13254 | -0.087815 |
| r23_placebo_21to22_nonfieldOnly_socFE_h0 | h0 | dw ~ nf_wedge_pmax \| soc | nf_wedge_pmax | estimated |    167 |     34 | -0.10579 | 0.0706 | -0.24942 | 0.03785 | 0.14354 | 0.052795 | 0.053365 | -0.1457 | -0.052681 |
| r25_ifr_nonfieldOnly_sk1_regFE_h0 | h0 | dw ~ dose_sk1 \| aewr_region_id | dose_sk1 | estimated |    600 |     45 | 0.4113 | 0.11252 | 0.18452 | 0.63808 | 0.00068163 | 0.091853 | 0.000052919 | 0.3662 | 0.47935 |
| r25_ifr_nonfieldOnly_sk1_regFE_eq | equal | dw ~ dose_sk1 \| aewr_region_id | dose_sk1 | estimated |    600 |     45 | 0.38739 | 0.10744 | 0.17085 | 0.60393 | 0.00079044 | 0.096002 | 0.00021429 | 0.33968 | 0.46065 |
| r25_ifr_nonfieldOnly_sk1_socFE_h0 | h0 | dw ~ dose_sk1 \| soc | dose_sk1 | estimated |    585 |     45 | 0.2702 | 0.38493 | -0.50558 |  1.046 | 0.48642 | 0.31326 | 0.39307 | 0.094582 | 0.56206 |
| r25_ifr_nonfieldOnly_sk1_stateFE_h0 | h0 | dw ~ dose_sk1 \| state_fips | dose_sk1 | estimated |    599 |     44 | 0.44708 | 0.10815 | 0.22898 | 0.66517 | 0.00016194 | 0.098605 | 0.000045814 | 0.40174 | 0.52148 |
| r25_ifr_nonfieldOnly_sk2_stateFE_h0 | h0 | dw ~ dose_sk2 \| state_fips | dose_sk2 | estimated |    599 |     44 | 0.086654 | 0.27307 | -0.46405 | 0.63736 | 0.75253 | 0.24426 | 0.7245 | -0.04537 | 0.21573 |

| comparison | states | beta_up | beta_down | diff_up_minus_down | se_cv3j | ci_low | ci_high | p_cv3j |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2023_up_vs_2025_all_baseline |     46 | 0.82872 | 0.62289 | 0.20583 | 0.14916 | -0.094596 | 0.50626 | 0.17443 |
| 2023_up_vs_2025_cleanCore |     46 | 0.82872 | 0.71586 | 0.11286 | 0.1279 | -0.14474 | 0.37046 | 0.38224 |
| 2023_up_vs_2025_directGrowerClean |     46 | 0.82872 | 0.68837 | 0.14035 | 0.1281 | -0.11766 | 0.39836 | 0.27908 |
| 2023_up_vs_2025_h2alcClean |     40 |   0.83 | 0.9431 | -0.1131 | 0.23459 | -0.58759 | 0.3614 | 0.63243 |

| outcome_class | filer_states | share | pre_pos | post_total_pos | post_53_pos |
| --- | --- | --- | --- | --- | --- |
| 1_exited_state_window |    119 | 0.12409 |    965 | 0 | 0 |
| 2_full_switch_to_53_3032 |     51 | 0.05318 |    566 |   1184 |    616 |
| 3_unbundled_kept_45_2091_plus_new_53_3032 |     37 | 0.038582 |    796 |   1078 |    618 |
| 4_kept_45_2091_with_truck_text |     73 | 0.076121 |    661 |   1545 | 0 |
| 5_scrubbed_truck_text_no_53_3032 |    635 | 0.66215 |   2872 |   3577 | 0 |
| 6_shifted_other_soc |     44 | 0.045881 |    321 |    661 | 0 |

