# Downstream Food and Specialty-Crop Price Pass-Through of the H-2A AEWR (2004–2026)

Generated: `2026-12-19 06:26:13 UTC`  
Branch: `code/designs/food_prices/` (100% public USDA AMS MyMarketNews + BLS Public Data API v2).

## Executive Summary

1. **Primary Finding — Six Zero-Shift-Share Designs (`S1`–`S6`) Detect No Short-Run Price Change and Cannot Distinguish Zero From Full Pass-Through**:
   - Full pass-through of the wage savings would lower the average farm-gate price of vegetables and fruit by `0.50%` (`0.30%` to `0.64%` across H-2A-share measures; `3.25%` if every hired and contract worker were repriced) and the retail price by about `0.15%` at an assumed 30% farm share (`full_pass_through_bound.json`). Standard errors of the designs in the table below run from `0.98%` to `6.98%`, each larger than the full-pass-through effect, so none of these designs can distinguish zero from full pass-through. The estimates rule out large price changes; they do not establish that pass-through is zero.
   - The rule did not bind in October 2025: job orders received before October 2 kept their old wage. The share of active certified H-2A workers on post-rule orders was `0.00` in October 2025, `0.30` in January 2026, `0.75` in March and `0.95` in June (`treated_share_state_k.parquet`). It averages `0.67` over the 14 months (October 2025–November 2026) that every design below treats as fully post-rule, which biases the estimates toward zero.
   - Clustered standard errors understate the noise in the national and within-crop specifications: pseudo-events on October 2 of 2016–2023 reject at the 5% level in `21` of `56` specification-years (placebo table below). A placebo-based power screen and further exploratory designs are in `explorations/price_effects/REPORT.md`.
   - **S1 — Exact Same-Hub, Same-Crop, Same-Month Origin-Pair DiD (`AMS Terminal`, `119,032` U.S. obs, zero shift-share)**: Comparing crates from Deep-Cut U.S. states (`<= -18%`: GA, SC, NC, TX, MI, PA, NJ, VA, etc.) vs. Censored U.S. states (CA, WA, OR, FL, AZ, NY) arriving in the exact same wholesale hub in the exact same month gives **`-0.23%`** (SE `1.38%`, p=`0.869`, first-stage cut `-12.6%`, implied elasticity `+0.02`); High-H-2A US-only gives **`-0.51%`** (SE `2.52%`, p=`0.841`); continuous US-only gives **`+0.021`** (SE `0.062`, p=`0.735`; exact-SKU match **`+0.046`**, SE `0.072`). *(Event study shows a `+3.17%` pre-IFR spike in 2024 vs. 2025 Jan–Sep, while 2026 Jan–Nov is **`+0.79%`**, SE `0.98%`, p=`0.424`.)* This design tests whether one price holds for the same item in the same hub. It is expected to be zero under any pass-through rate, because a cost change at one origin cannot appear as an origin-specific price in an integrated market. It does not measure pass-through.
   - **S2 — Binary 2×2 DiD (14 Deep-Cut U.S. Crops vs. 7 Pure Import Placebos)**: No detectable effect across every tier (`AMS FOB +3.17%`, p=`0.328`; `AMS Terminal +0.06%`, p=`0.984`; `AMS FVWRETAIL Nat` `-2.71%` in 2022–26 [p=`0.206`] and **`-0.65%`** in 2024–26 [SE `1.99%`, p=`0.747`]).
   - **S3 — Binary East-vs.-West × Regional-Summer-Crop Triple-Diff (`DDD`, zero shift-share)**: Comparing Eastern/SE/Midwest hubs/regions vs. West across 14 regionally grown Eastern summer crops vs. 13 national CA/import control crops gives **`-1.19%`** in Terminal summer (SE `2.90%`, p=`0.685`; High-H-2A regional summer **`-1.60%`**, p=`0.643`) and **`+1.33%`** in Retail summer (SE `3.08%`, p=`0.669`; SE vs. SW/NW **`+0.01%`**, p=`0.998`).
   - **S4 — Binary Within-Crop Season-Switching DiD (14 Hand-Harvested Crops, U.S. `>=65%` vs. Import `<=35%`, `+ Crop × Year` FE)**: `AMS FOB -7.49%` (p=`0.303`), `AMS Terminal -2.03%` (p=`0.669`). While `AMS Retail Nat` yields `-5.07%` (p=`0.019`) over 2022–2026, the annual event study reveals a 2022–2023 pre-period spike (`2022 +5.0%`, `2023 +5.9%`, `2026 -0.87%`, p=`0.670`), and the tight 2024–2026 window is **`-1.62%`** (SE `2.03%`, p=`0.439`).
   - **S5 — Pure Official BLS CPI-U Regional & 23-MSA Triple-Diff (`SAF113` Produce vs. Non-Produce Food-at-Home, zero AMS)**: Across **23 official BLS CPI-U MSAs**, the 2022–2025 event-study coefficients are small and the post-IFR estimate is **`-0.17%`** (SE `1.63%`, p=`0.916`; South/MW vs. West `+0.15%`, p=`0.937`; 2024–2026 **`-0.01%`**, SE `1.32%`, p=`0.996`; 2026 event-study point **`-0.63%`**, SE `1.08%`). By contrast, the apparent `-5.44%` (`p < 0.001`) in 4 Census Regions (and `-4.07%` in 9 Divisions) is a **7-year monotone West-Coast produce inflation trend** (`2019 +4.4%` declining smoothly to `2026 -3.5%`, driven by LA/SF/Seattle/Hawaii produce CPI). The regions barely differ in exposure: the quote-weighted statutory cut embodied in produce sourcing is `-9.9%` in the West and `-10.2%` to `-11.5%` in the other three Census regions (`exposure_bls_region_crop_month.parquet`), so this comparison would show little even under full pass-through.
2. **Crucial Methodological Reconciliation — Why Continuous Linear `Col. 3` Yielded `+0.362***` on High-H-2A Terminal Crops**:
   - In continuous linear shift-share regressions (`Col. 3`, absorbing `Unit × Month + Crop × YM + Dest × YM` FE), splitting the 43 hand-harvested crops at the median FY2019–2024 direct H-2A payroll cost share yields **`+0.362`** (SE `0.118`, p=`0.0058`) in Wholesale Terminal and **`+0.285`** (SE `0.094`, p=`0.0065`) in Retail `FVWRETAIL` (vs. `-0.011` / `-0.236` in Low-H-2A crops), passing linear LOO and Terminal placebos (rank 1/9).
   - **However, the nonparametric 4-bin dose-response audit (`simple_designs_binscatter.csv`, Fig. 4C–D) exposes why the linear Terminal slope is misleading**: relative to `Bin 0` (96%-imported hub-crop-months, `0% to -3%` dose), Terminal prices fall immediately at `Bin 1` (`40% US`, `-6.9%` cut: **`-4.30%`**, p=`0.0023`) and then stay **completely flat** across `Bin 2` (`79% US`, `-13.5%` cut: **`-4.81%`**, p=`0.0360`) and `Bin 3` (`95% US`, `-19.5%` cut: **`-4.21%`**, p=`0.0686`). A simple binary split at `-15%` yields **`-0.13%`** (SE `1.30%`, p=`0.921`), and restricting strictly to pure U.S.-sourced observations (`US >= 75%`) produces **flat/wrong-signed quartiles** (`Q1: 0.00%`, `Q2: +1.99%`, `Q3: +3.26%`, `Q4: +1.55%`, p=`0.530`), while the linear `US >= 75%` slope (`+0.693`) is halved to `+0.345` (p=`0.093`) simply by dropping `Sweet_Potatoes` (`-38%` cut leverage).
   - **Economic interpretation**: A flat `+4.5%` relative price jump concentrated exclusively in `96%`-imported hub-crop-months (`Bin 0`) with zero gradient across U.S. wage-cut intensity (`-7%` to `-20%`) matches **2025–2026 U.S. import trade shocks** (notably the 17.09% Mexican fresh-tomato antidumping duty reimposed July 2025 and tariff disruptions) rather than an AEWR wage-cut pass-through. In Retail `FVWRETAIL` High-H-2A `Col. 3`, the 4-bin profile is smoother (`Bin 1: -2.55%`, `Bin 2: -3.66%`, `Bin 3: -5.29%`, p=`0.044`), but pure `US >= 75%` quartiles are flat through `Q3` (`+1.38%`, `+0.64%`, `Q4: -3.93%` [p=`0.112`]), dropping `Sweet_Potatoes` renders linear `US >= 75%` insignificant (`+0.197`, p=`0.359`), and 5-region retail placebos have `3/8` significant historical draws (rank `3/9`).
3. **Full Continuous Shift-Share Ladder (`main_elasticities.csv`, All 50 Hand-Harvested + Import Crops)**:
   - **Wholesale Terminal 10 Hubs (`Col. 3`)**: `+0.154` (SE `0.107`, p=`0.155`, 95% CI `[-0.055, +0.363]`; `+ dest_us_share` `+0.254`; `2024–2026` `+0.165`; H-2A Skill-I `all_crops` `+0.151`, p=`0.032`).
   - **Retail `FVWRETAIL` (`Col. 3` 5 Regions / `Col. 2` Nat.)**: Col. 3 `+0.107` (SE `0.107`, p=`0.323`; `+ dest_us_share` `+0.157`, p=`0.149`; `2024–2026` `+0.043`); Col. 2 Nat. `+0.061` (SE `0.065`).
   - **Farm Gate & Official BLS Benchmarks**: `AMS FOB` Col. 1 `+0.024` (SE `0.320`), `AMS FOB Origin-State US-only` `-0.045` (SE `0.116`), `BLS PPI` `-0.093` (SE `0.480`), `BLS Average Price` `+0.180` (SE `0.361`), `BLS CPI-U` Col. 1 `+0.059` (SE `0.286`).
4. **Aggregate 2025–2026 Context & Economic Takeaway**:
   - In aggregate, produce prices did not fall after October 2, 2025 (`fig_food_prices_h2a_heterogeneity_and_2025.pdf`, Panel A). That is not evidence against pass-through. Estimated annual wage savings are `$0.91B` at FY2025 H-2A payroll and `π = 0.6229`, against `$62.4B` of vegetable and fruit farm sales in the 2022 Census of Agriculture; H-2A labor is `4.1%` of the average farm-gate dollar, and full pass-through is the `0.50%` average farm-gate change above. An effect of that size cannot be read from aggregate price levels. Incidence between farms and consumers is not identified by this branch; the fixed-output-price benchmark in `welfare_bounds.md` is a maintained assumption.
5. **Three Additional Empirical Pitfalls Diagnosed and Eliminated**:
   - *2022–2023 Idaho Potato Drought Spike*: Including `mechanized` crops (`Potatoes`, `Carrots`, `Onions_Dry`) in 2022–2026 Col. 1 creates a spurious `+1.03` FOB / `+2.78` mechanized slope from Idaho potatoes crashing -40% in 2024 (before the IFR); restricting to `2024–2026` gives `+0.005` (`p = 0.996`).
   - *Secular US-vs-Import Price Drift (2010–2025Q3 FLS Era)*: An apparent monotonic pass-through ladder (`FOB +0.271` -> `Terminal +0.128` -> `Retail +0.081`) vanishes (`FOB -0.433`, `Terminal -0.146`, `Retail -0.116`, all `p >= 0.30`) once `i(year, us_share_19_24)` absorbs aggregate US-vs-Mexico relative price drift.
   - *2025 AMS Movement Reporting Discontinuations*: USDA AMS stopped reporting domestic truck movement for Citrus (`Oranges`, `Lemons`, `Tangerines`, `Grapefruit`), `Carrots`, `Kiwifruit`, and National Rail (`slug 3282`) in Apr–Sep 2025. Filtering to balanced truck/air/boat reporters with `post × us_share` eliminates the artificial domestic-share drop (`domestic_share` `-0.225`, SE `0.198`, p=`0.263`; origin-state share of US volume `+0.044`, SE `0.128`).

## Simple Zero-Shift-Share Designs Summary (`simple_designs_estimates.csv`)

| Design | Tier | Window | Direct Effect (%) | SE (%) | $p$-val | 1st-Stage Cut | Implied $\hat{\beta}$ | Obs. |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S1: Same-Hub Origin Pair (Deep-Cut vs Censored US) | `ams_terminal_origin` | `2022_2026` | -0.23% | 1.38% | 0.869 | -12.6% | +0.02 | 119,032 |
| S1: Same-Hub Origin Pair (Deep-Cut vs Censored, High-H2A US) | `ams_terminal_origin` | `2022_2026` | -0.51% | 2.52% | 0.841 | -12.9% | +0.04 | 50,674 |
| S2: Binary 2x2 Deep-US vs Imports (AMS FOB, 2022-26) | `ams_fob` | `2022_2026` | +3.17% | 3.16% | 0.328 | -14.5% | -0.22 | 21,532 |
| S2: Binary 2x2 Deep-US vs Imports (AMS Terminal, 2022-26) | `ams_terminal` | `2022_2026` | +0.06% | 3.16% | 0.984 | -15.1% | -0.00 | 98,337 |
| S2: Binary 2x2 Deep-US vs Imports (AMS Retail Nat, 2024-26) | `ams_retail_price` | `2024_2026` | -0.65% | 1.99% | 0.747 | -15.0% | +0.04 | 5,491 |
| S3: Binary DDD East vs LA x RegCrop (Terminal, Summer) | `ams_terminal` | `2022_2026` | -1.19% | 2.90% | 0.685 | -5.2% | +0.23 | 62,359 |
| S3: Binary DDD East vs LA x High-H2A RegCrop (Summer) | `ams_terminal` | `2022_2026` | -1.60% | 3.41% | 0.643 | -6.4% | +0.25 | 44,227 |
| S3: Binary DDD East vs West x RegCrop (Retail, Summer) | `ams_retail_price_reg` | `2022_2026` | +1.33% | 3.08% | 0.669 | -6.7% | -0.20 | 20,035 |
| S4: Binary Season-Switching DiD (AMS FOB, 2022-26) | `ams_fob` | `2022_2026` | -7.49% | 6.98% | 0.303 | -13.0% | +0.57 | 5,529 |
| S4: Binary Season-Switching DiD (AMS Terminal, 2022-26) | `ams_terminal` | `2022_2026` | -2.03% | 4.64% | 0.669 | -12.5% | +0.16 | 29,713 |
| S4: Binary Season-Switching DiD (AMS Retail Nat, 2024-26) | `ams_retail_price` | `2024_2026` | -1.62% | 2.03% | 0.439 | -13.1% | +0.12 | 1,966 |
| S5: BLS CPI-U 23-MSA DDD (NonWest vs West x Produce, 2022-26) | `bls_cpi_23msa` | `2022_2026` | -0.17% | 1.63% | 0.916 | --- | --- | 7,622 |
| S5: BLS CPI-U 23-MSA DDD (NonWest vs West x Produce, 2024-26) | `bls_cpi_23msa` | `2024_2026` | -0.01% | 1.32% | 0.996 | --- | --- | 4,601 |
| S5: BLS CPI-U 4-Region DDD (NonWest vs West x Produce, 2022-26) | `bls_cpi_4reg` | `2022_2026` | -5.44% | 0.98% | 0.000 | --- | --- | 1,392 |
| S6: Binary Deep-Cut-State vs CA/WA Crops (AMS FOB) | `ams_fob` | `2022_2026` | +0.68% | 4.54% | 0.883 | -6.5% | -0.10 | 15,450 |
| S6: Binary Deep-Cut-State vs CA/WA Crops (AMS Terminal) | `ams_terminal` | `2022_2026` | +0.21% | 5.34% | 0.969 | -6.9% | -0.03 | 82,929 |
| S6: Binary Deep-Cut-State vs CA/WA Crops (AMS Retail Nat) | `ams_retail_price` | `2022_2026` | -0.44% | 2.37% | 0.854 | -6.3% | +0.07 | 9,396 |
| S6: High vs Low H-2A Filing Share Produce (AMS Retail Nat, 24-26) | `ams_retail_price` | `2024_2026` | -0.31% | 2.22% | 0.889 | --- | --- | 10,265 |
| S6: High vs Low H-2A Produce, US>=50% Crops (AMS Retail Nat) | `ams_retail_price` | `2022_2026` | -0.98% | 1.30% | 0.458 | --- | --- | 9,647 |
| S6: Hand-Harvested (43) vs Mechanized (3) (AMS Retail Nat, 24-26) | `ams_retail_price` | `2024_2026` | +0.13% | 1.01% | 0.901 | --- | --- | 12,189 |
| S6: BLS PPI Farm Gate Produce (011) vs All Non-Produce Farm [24-26] | `bls_ppi_farm` | `2024_2026` | +1.18% | 4.89% | 0.810 | --- | --- | 2,600 |

## Historical October-2 Placebo Audit (2016–2023, `hand_plus_placebo`)

| Tier | Specification | Placebo Years | Mean $\hat{\beta}$ | SD $\hat{\beta}$ | Range | Sig. ($p<0.05$) |
| --- | --- | ---: | ---: | ---: | --- | ---: |
| `ams_fob` | `col1_national` | 8 | +0.081 | 0.690 | [-0.911, +1.508] | 2/8 |
| `ams_fob` | `col2_within_crop_seasonal` | 8 | -0.022 | 0.910 | [-1.251, +1.641] | 4/8 |
| `ams_retail_price` | `col1_national` | 8 | -0.176 | 0.209 | [-0.478, +0.187] | 4/8 |
| `ams_retail_price` | `col2_within_crop_seasonal` | 8 | -0.087 | 0.210 | [-0.390, +0.246] | 4/8 |
| `ams_retail_price_reg` | `col3_subnational` | 8 | +0.021 | 0.154 | [-0.270, +0.178] | 1/8 |
| `ams_terminal` | `col1_national` | 8 | +0.007 | 0.392 | [-0.443, +0.878] | 2/8 |
| `ams_terminal` | `col2_within_crop_seasonal` | 8 | -0.048 | 0.467 | [-0.592, +0.814] | 3/8 |
| `ams_terminal` | `col3_subnational` | 8 | +0.006 | 0.056 | [-0.069, +0.106] | 0/8 |
| `bls_ppi` | `col1_national` | 8 | -0.117 | 0.414 | [-0.659, +0.719] | 2/8 |

## Event-Study Pre-Trend Wald Tests (`2023Q4–2024Q3` vs. `2024Q4–2025Q3` Baseline Year)

| Tier | Specification | Joint Pre-Trend Wald $p$ | Observations |
| --- | --- | ---: | ---: |
| `ams_fob` | `col1_national` | 0.008 | 35,983 |
| `ams_movement_dom_share` | `col1_national` | 0.758 | 2,645 |
| `ams_retail_ads` | `col1_national` | 0.281 | 18,454 |
| `ams_retail_price` | `col1_national` | 0.474 | 18,454 |
| `ams_retail_price_reg` | `col3_subnational` | 0.024 | 58,062 |
| `ams_terminal` | `col1_national` | 0.092 | 179,258 |
| `ams_terminal` | `col3_subnational` | 0.458 | 179,253 |
| `bls_ap_nat` | `col1_national` | 0.037 | 414 |
| `bls_ppi` | `col1_national` | 0.023 | 1,987 |

## Validation Summary

- All **99** automated structural, canonical string-FIPS, uniqueness, non-collinearity, and independent Python OLS spot-check assertions passed.
- Artifacts generated: `outputs/tables/table_food_prices_simple.tex`, `outputs/tables/table_food_prices_main.tex`, `outputs/figures/fig_food_prices_elasticity_ladder.pdf`, `outputs/figures/fig_food_prices_event_study.pdf`, `outputs/figures/fig_food_prices_h2a_heterogeneity_and_2025.pdf`, `outputs/figures/fig_food_prices_simple_designs.pdf`, and CSV ledgers under `outputs/tables/food_prices/`.
