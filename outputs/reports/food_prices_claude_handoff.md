# Food-Prices & Consumer-Incidence Manuscript Handoff (For Claude)

Generated programmatically by `code/designs/food_prices/03_validate_and_report.py` on `2026-12-19 06:26:13 UTC`.
Estimates in Section 2 are read from `outputs/tables/food_prices/*.csv`; the bound and timing figures are read from `data/processed/food_prices/full_pass_through_bound.json` and `treated_share_state_k.parquet`. Numbers quoted from other reports (`policy_2025`, `welfare_bounds`) and from the literature are typed in this script, not computed, and the literature citations have not been verified. Regenerate via `./scripts/run_food_prices.sh`.

---

## 1. Core Thesis & Positioning Against the 2022–2026 Minimum Wage Literature

### What the Evidence Supports
This branch bounds, but does not estimate, the consumer side of the AEWR paper (`AEWR -> Offered Wages -> Program Usage -> Consumer Food Prices -> Welfare`):

1. **First stage bites (`policy_2025`):** Following the October 2, 2025 Interim Final Rule (IFR), continuing H-2A filers reduce offered wages by **`0.623`** per statutory dollar (95% CI `[0.422, 0.824]`, `p = 1.3e-7`, flat `2024`/`2025` pre-trends). *(Guardrail: `0.623` reflects the U.S. Skill-I statutory dose and does not separate Skill-I vs. Skill-II classification or the H-2A housing ACA deduction; see `outputs/reports/policy_2025.md`.)*
2. **Short-run quantities show no detectable change, with wide intervals:** Certified H-2A hours (`policy_2025` Track 1 PPML elasticity `-0.078`, 95% CI `[-0.598, +0.443]`) and balanced domestic produce shipments (`AMS Movement` origin-state share of U.S. volume `+0.044`, SE `0.128`, `p = 0.731`; national domestic share `-0.225`, SE `0.198`, `p = 0.263`) show no detectable expansion through November 2026; the intervals do not rule out sizable responses.
3. **No price change is detected, and none could be:** full pass-through of the wage savings is `0.50%` at the farm gate (`0.30%` to `0.64%` across H-2A-share measures; `3.25%` if every hired and contract worker were repriced) and about `0.15%` at retail, while standard errors of the six designs run from `0.98%` to `6.98%`. The designs rule out large price changes. They cannot distinguish zero from full pass-through.
4. **Welfare implication:** incidence between farm profits and consumers is not identified. Consumers' share of the wage savings (`$0.91B/yr` at FY2025 H-2A payroll and `π = 0.6229`) could be anywhere from none to all. The fixed-output-price benchmark in `welfare_bounds.md` (`dΠ/da = -X(a)`, `ΔCS = 0`) is a maintained assumption that the price evidence neither supports nor rejects. What the bound does establish is that the consumer stake is small: at most `0.50%` of farm-gate value on the main cost-share measure.

### Positioning Against the 2022–2026 Literature
- **Non-tradable services vs. tradable agriculture (`Rao & Risch 2026 QJE`; `Clemens, Edwards & Strain / Meer 2025/2026 NBER`; `Ashenfelter & Jurajda 2022 JOLE`; `Renkin, Montialoux & Siegenthaler 2022 REStat`; `Leung 2021 REStat`; `Pérez Pérez 2026`):**
  - In non-tradable local services (fast food, local retail), independent businesses absorb minimum wages with ~0 profit loss and ~0 layoffs by passing costs into local output prices (`Rao & Risch 2026 QJE`; CA `$20` fast-food AB 1228 shock in `Clemens et al. 2025/2026`). Even in `Renkin et al. (2022 REStat)`, full pass-through of local grocery-store wages implies a headline retail elasticity of only `~0.036` (`0.36%` per `10%` MW hike) due to modest labor cost shares; `Pérez Pérez (2026)`'s meta-analysis places typical price elasticities at `0.03–0.11` (`0.3–1.1%` per `10%` hike), lowest in tradable/broad goods.
  - **Possible contribution:** The Oct. 2, 2025 AEWR cut is a wage-floor change in a tradable, import-competing sector (`Dube & Lindner 2024 Handbook of Labor Economics Vol. 5` / NBER WP 32878 is cited for tradability as a fault line; unverified). H-2A labor is `4.1%` of the average vegetable and fruit farm-gate dollar (`full_pass_through_bound.json`), so even full pass-through is small. `S1` shows that one price holds within a hub, which means an origin-specific cost change cannot appear as an origin-specific price; it does not show that the market price is unaffected. Whether farms pass AEWR changes on to buyers is not established here.
- **Pure redistribution vs. efficiency (`Berger, Herkenhoff & Mongey 2025 Econometrica`):**
  - `Berger et al. (2025)` show theoretically that even under employer oligopsony, wage-floor welfare effects are overwhelmingly **redistribution rather than efficiency gains**. The evidence here is consistent with that view but does not confirm it: the wage move is measured (`0.623`), while the quantity and price responses are too imprecise to separate redistribution from pass-through.
- **Contrast with `Wang, Adjemian & Kostandini` (UGA working paper, 2006–2024 Nielsen scanner data):**
  - Their LP-DiD regresses *local county* grocery prices (`2006–2024`, pre-IFR) on `2002 county migrant share × regional AEWR`, which assumes local farm shocks transmit into *local* county grocery aisles rather than tracking interstate origin-to-destination shipping flows and can absorb local demand (`Leung 2021`) or regional CPI trends (like our exposed 7-year West-Coast CPI trend in `S5`). Our 100%-public AMS + BLS branch explicitly maps origin-to-destination produce flows and evaluates the October 2, 2025 IFR through November 2026.
- **Why diesel/fertilizer shocks visibly move produce prices while an AEWR change of this size would not (figures in this list are typed, not computed, and unverified unless marked):**
  1. Global `100%` coverage (hits U.S. H-2A, non-H-2A, Mexico/Peru/Chile simultaneously) vs. `~10–15%` domestic-only H-2A subset;
  2. Diesel hits downstream freight, cold storage, and petroleum packaging (`~70%` of the retail dollar) for 100% of domestic + imported produce;
  3. A much larger aggregate cost shock (2021–2022 diesel `+70–100%`, fertilizer `+100–200%`) than the Oct. 2025 AEWR cut, whose full pass-through is `0.50%` of vegetable and fruit farm-gate value (computed);
  4. Short-run harvest-capacity kink (upward input spikes cut fertilizer yields / marginal acres immediately; downward harvest-wage cuts cannot put extra fruit on existing perennial trees in Year 1).
- **Short-run vs. long-run distinction (do NOT claim farms can absorb arbitrary AEWR hikes forever):**
  - In BEA `CAINC45` (`2018–2022` 5-year avg, before unpaid operator labor), the **Top 30 H-2A counties** earn strong aggregate cash margins (`21.3%`, ex-gov `19.6%`, H-2A payroll = `19.5%` of net income), explaining why mega-scale coastal growers (Monterey, Yakima, Yuma) can absorb moderate short-run swings. However, across **243 H-2A-intensive counties (`>=25%` of labor from H-2A)**, ex-gov margin is `12.5%`, `33.7%` of counties earn `<10%`, and **H-2A payroll equals `29.6%` of net farm income** (`46.7%` in the 129 extreme `>=50%` counties). Over a 5–10 year horizon, large permanent AEWR hikes hit the `Π < 0` exit wall and push production toward imports, mechanization, or consolidation (`Dustmann et al. 2022 QJE`; `Rao & Risch 2026 QJE`), rather than raising grocery prices.

---

## 2. Verified Empirical Ledger (All Numbers Programmatically Traced)

### A. Six Clean Zero-Shift-Share Designs (`outputs/tables/food_prices/simple_designs_estimates.csv`; Table `tab:food_prices_simple`, Fig. `fig_food_prices_simple_designs.pdf`)
*(Direct % effect = post-IFR log-price change × 100; negative = treated fell after Oct. 2, 2025. Implied elasticity = direct effect / exact 2SLS first-stage statutory cut; positive = cut lowered prices.)*

| Design | Tier & Sample | Direct Effect (SE) | $p$ | 1st-Stage Cut | Implied $\hat{\beta}$ | Obs. | Audit Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **S1: Same-Hub Origin Pair** (`Deep-Cut <= -18%` vs. `Censored` U.S.) | AMS Terminal, U.S.-only (`22–26`) | `-0.23%` (`1.38%`) | `0.869` | `-12.6%` | `+0.02` | `119,032` | No detectable effect (`2026` vs. `25pre`: `+0.79%`, `p=0.42`); Law of One Price |
| **S1: Same-Hub Origin Pair** (High-H-2A U.S.) | AMS Terminal, 22 crops (`22–26`) | `-0.51%` (`2.52%`) | `0.841` | `-12.9%` | `+0.04` | `50,674` | No detectable effect; exact-SKU cont. `+0.046` (`SE 0.072`) |
| **S2: $2\times 2$ Deep-US (14) vs. Imports (7)** | AMS FOB (`22–26`) | `+3.17%` (`3.16%`) | `0.328` | `-14.5%` | `-0.22` | `21,532` | No detectable effect |
| **S2: $2\times 2$ Deep-US vs. Imports** | AMS Terminal (`22–26`) | `+0.06%` (`3.16%`) | `0.984` | `-15.1%` | `0.00` | `98,337` | No detectable effect |
| **S2: $2\times 2$ Deep-US vs. Imports** | AMS Retail Nat (`24–26`) | `-0.65%` (`1.99%`) | `0.747` | `-15.0%` | `+0.04` | `5,491` | No detectable effect (`22–26`: `-2.71%`, `p=0.21`) |
| **S3: East vs. LA $\times$ Regional Crops** | AMS Terminal, Summer | `-1.19%` (`2.90%`) | `0.685` | `-5.2%` | `+0.23` | `62,359` | No detectable effect (High-H-2A: `-1.60%`, `p=0.64`) |
| **S3: East vs. West $\times$ Regional Crops** | AMS Retail, Summer | `+1.33%` (`3.08%`) | `0.669` | `-6.7%` | `-0.20` | `20,035` | No detectable effect (SE vs. SW/NW: `+0.01%`, `p=0.998`) |
| **S4: Season-Switching (`+ Crop × Yr`)** | AMS Terminal (`22–26`) | `-2.03%` (`4.64%`) | `0.669` | `-12.5%` | `+0.16` | `29,713` | No detectable effect (`FOB`: `-7.49%`, `p=0.30`) |
| **S4: Season-Switching (`+ Crop × Yr`)** | AMS Retail Nat (`24–26`) | `-1.62%` (`2.03%`) | `0.439` | `-13.1%` | `+0.12` | `1,966` | No detectable effect (`22–26` `-5.07%` driven by `2022–23` spike; `2026` is `-0.87%`) |
| **S5: Official BLS CPI-U 23-MSA DDD** | 23 MSAs, Produce vs. Non-Prod (`22–26`) | `-0.17%` (`1.63%`) | `0.916` | --- | --- | `7,622` | No detectable effect; little exposure contrast across regions; `24–26` `-0.01%`; `2026` `-0.63%` |
| **S5: BLS CPI-U 4-Region DDD [DIAGNOSTIC]** | 4 Census Regions (`22–26`) | `-5.44%` (`0.98%`) | `<0.001` | --- | --- | `1,392` | **CONFOUNDED:** 7-year West-Coast produce trend (`2019 +4.4%` to `2026 -3.5%`) |
| **S6: Cross-Crop Deep-US-State vs. CA/WA** | AMS Retail Nat (`22–26`, no imports) | `-0.44%` (`2.37%`) | `0.854` | `-6.3%` | `+0.07` | `9,396` | No detectable effect (`FOB`: `+0.68%`, `Terminal`: `+0.21%`; cont. Retail `-0.377`) |
| **S6: Cross-Crop High vs. Low H-2A (`US>=50%`)** | AMS Retail Nat (`22–26`) | `-0.98%` (`1.30%`) | `0.458` | --- | --- | `9,647` | No detectable effect (`24–26` all 43 hand: Retail `-0.31%`, Terminal `-2.48%`) |
| **S6: Cross-Crop Hand vs. Mechanized (3)** | AMS Retail Nat (`24–26`) | `+0.13%` (`1.01%`) | `0.901` | --- | --- | `12,189` | Null at Retail (`FOB` `+19.81%` positive: hand produce rose) |
| **S6: BLS PPI Produce vs. Non-Produce Farm** | BLS PPI Farm Gate (`24–26`) | `+1.18%` (`4.89%`) | `0.810` | --- | --- | `2,600` | No detectable effect (`vs. Grains`: `+10.15%`, `p=0.101`) |

### B. Nonparametric 4-Bin Audit of Continuous `Col. 3` (`simple_designs_binscatter.csv`)
- **Why linear shift-share (`Col. 3`) must be paired with binscatters:** Across our 43 hand-harvested crops, `88.3%` (`r = -0.940`) of cross-crop shift-share variance is **U.S. share vs. Import share**, because CA/WA/AZ/FL dominate U.S. production with similar min-wage-bounded cuts (`-14%` to `-17%`, pure U.S.-state SD = `2.97%`).
- In continuous linear `Col. 3`, High-H-2A Terminal crops yield `+0.362` (`SE 0.118`, `p=0.0058`), passing linear LOO and 2016–2023 placebos (rank 1/9). **However**, the 4-bin decomposition reveals:
  - **Terminal High-H-2A (`75,941` obs):** `Bin 0 (96% Import, 0% to -3%)` = `0.00%` $\to$ **`Bin 1 (-6.9% cut, 40% US) = -4.30%`** (`p=0.0023`) $\to$ **`Bin 2 (-13.5% cut, 79% US) = -4.81%`** (`p=0.0360`) $\to$ **`Bin 3 (-19.5% cut, 95% US) = -4.21%`** (`p=0.0686`). **100% of the move is a flat step off `Bin 0` (96%-import cells), with ZERO gradient across U.S. wage-cut intensity (`-4.3% -> -4.8% -> -4.2%`)**—matching the **17.09% Mexican fresh-tomato antidumping duty** reimposed July 2025 and 2025–2026 tariff shocks!
  - **Terminal Pure U.S. (`US >= 75%`, `30,859` obs):** Quartiles are flat/wrong-signed (`Q1: 0.00%`, `Q2: +1.99%`, `Q3: +3.26%`, `Q4: +1.55%`, `p=0.530`); linear `US >= 75%` (`+0.693`) drops in half to `+0.345` (`p=0.093`) when `Sweet_Potatoes` (`-38%` cut leverage) is dropped; binary split at `-15%` gives `-0.13%` (`p=0.921`).
  - **Retail High-H-2A (`26,472` obs):** 4-bin profile is smoother (`Bin 1: -2.55%`, `Bin 2: -3.66%`, `Bin 3: -5.29%`, `p=0.044`), but pure `US >= 75%` quartiles are flat through `Q3` (`+1.38%`, `+0.64%`, `Q4: -3.93%`, `p=0.112`), dropping `Sweet_Potatoes` sends linear `US >= 75%` to `+0.197` (`p=0.359`), and 5-region retail placebos have `3/8` significant historical draws (rank `3/9`).

### C. Full Continuous Shift-Share Ladder (`main_elasticities.csv`, Table `tab:food_prices_main`, All 50 Hand + Import Crops)
- Farm Gate: `AMS FOB Col. 1` `+0.024` (`SE 0.320`), `AMS FOB Origin-State US-only` `-0.045` (`SE 0.116`), `BLS PPI` `-0.093` (`SE 0.480`).
- Wholesale Terminal: `Col. 1` `+0.052` (`SE 0.224`), `Col. 3 (10 Hubs)` `+0.154` (`SE 0.107`, `p=0.155`, 95% CI `[-0.06, +0.36]`, passes 8/8 Oct-2 placebos). 
- Retail: `FVWRETAIL Col. 2` `+0.061` (`SE 0.065`), `FVWRETAIL Col. 3 (5 Reg.)` `+0.107` (`SE 0.107`, `p=0.323`), `BLS AP` `+0.180` (`SE 0.361`), `BLS CPI-U` `+0.059` (`SE 0.286`).
- Historical `2010–2025Q3` FLS era (`mechanisms_and_asymmetry.csv`): naive `Col. 2` ladder (`FOB +0.271`, `Terminal +0.128`, `Retail +0.081`) vanishes (`-0.433`, `-0.146`, `-0.116`, all `p >= 0.30`) once `i(year, us_share_19_24)` controls for secular U.S.-vs.-Mexico relative price drift.

---

## 3. Strict Guardrails for Claude (DO NOT Make These Eight Mistakes)

1. **DO NOT claim `+0.362***` (Terminal High-H-2A `Col. 3`) as clean AEWR pass-through.** Always present the 4-bin audit (`Fig. 4C–D`) showing it is a flat step off `Bin 0` (96%-import cells, consistent with 2025–2026 tomato antidumping/tariff shocks) with zero cross-state U.S. wage-cut gradient.
2. **DO NOT cite `S5` 4-Region BLS CPI-U (`-5.44%***`) or `S4` Retail `2022–2026` (`-5.07%**`) as causal drops.** Both fail pre-trend audits (`S5` 4-Region is a 7-year West-Coast CPI trend; `S4` Retail is a 2022–2023 spike; `2026` is `-0.87%` and `23-MSA CPI-U` is `-0.17%`). Use them ONLY as diagnostic examples of why pre-trend event studies matter.
3. **DO NOT treat `crop_h2a_cost_shares.parquet` as true crop labor intensity.** H-2A job-order crop strings are noisy (FLCs and multi-crop filers list generic/aspirational crops that need not match realized harvest hours). Treat it strictly as a coarse filing-based sensitivity split, never a structural labor-share parameter.
4. **DO NOT interpret `policy_2025`'s `0.623` offered-wage slope as pure market wage stickiness.** Explicitly note that `0.623` is estimated on the U.S. Skill-I schedule and does not separate Skill-I vs. Skill-II classification or the H-2A housing ACA deduction.
5. **DO NOT include `mechanized` crops (`Potatoes`, `Carrots`, `Onions_Dry`) in 2022–2026 national Col. 1 price regressions** without noting the 2022–2023 Idaho potato drought spike (`2024–2026` mechanized FOB = `+0.005`, `p = 0.996`), and **DO NOT use unfiltered AMS Movement** (6 crops—Citrus, Carrots, Kiwifruit—and National Rail stopped reporting domestic truck movement in Apr–Sep 2025; use balanced `truck_air_boat` reporters).
6. **DO NOT claim farms can absorb arbitrarily large permanent AEWR hikes forever.** Distinguish clearly between **14-month short-run incidence** (fixed orchards/acreage; price pass-through not identified, bounded by the cost share) and **long-run open-economy adjustment** (exit, consolidation, mechanization, import offshoring when large permanent hikes hit thin-margin H-2A-intensive growers).
7. **DO NOT claim zero price pass-through or `ΔCS ≈ 0` as a finding.** No design here can detect full pass-through. Report the bound (`full_pass_through_bound.json`) and the precision of the designs instead.
8. **DO NOT treat October 2025 as the start of treatment.** Job orders received before October 2 kept their old wage; use `treated_share_state_k.parquet` for timing.

---

## 4. Manuscript Integration Blueprint & Asset Pointers

Recommended 4-subsection layout for the Downstream Food Prices & Consumer Incidence section:

1. **Data & Supply-Chain Architecture (`AMS + BLS`, 100% Public through Nov. 2026):** Describe the 4-tier architecture (Farm Gate FOB/PPI $\to$ Wholesale 10 Balanced Terminal Hubs $\to$ Physical `AMS Movement` Volumes $\to$ Retail `FVWRETAIL`, BLS AP, BLS 23-MSA CPI-U) and the harmonized `END_YM = 202611` cutoff (14 complete post-IFR months).
2. **Main Results — Six Simple Zero-Shift-Share Designs (`Table tab:food_prices_simple`, `Fig. fig_food_prices_simple_designs.pdf`):** Lead with `S1` (Same-Hub Origin Pair = Law of One Price), `S5` (23-MSA BLS CPI-U DDD; little exposure contrast across regions), `S3` (East-vs.-West Summer DDD), `S2`/`S4`/`S6` (national & cross-crop checks), and the economic logic linking them: `S1` shows one price within a hub, `S3`/`S5` look for regional differences, national prices (`S2`/`S4`/`S6`/`Col. 1–2`) capture national equilibrium effects, and within-crop origin-state physical quantities (`AMS Movement`) show no detectable supply expansion. None of these can distinguish zero from full pass-through; present them together with the bound.
3. **Continuous Shift-Share Ladder & Nonparametric Reconciliation (`Table tab:food_prices_main`, `Fig. fig_food_prices_elasticity_ladder.pdf`, `Fig. fig_food_prices_event_study.pdf`, `Fig. fig_food_prices_simple_designs.pdf` Panels C–D):** Present the nested 3-column continuous ladder, 2016–2023 Oct-2 placebos, and the 4-bin nonparametric decomposition exposing the `Bin 0` import-tariff step (Mexican tomato duty) and `Sweet_Potatoes` leverage, plus the 2010–2025Q3 FLS secular drift check (`i(year, us_share)`).
4. **Economic Synthesis — Tradable Minimum-Wage Incidence & Welfare Closure (`Fig. fig_food_prices_h2a_heterogeneity_and_2025.pdf` Panel A, `outputs/reports/welfare_bounds.md`):** Contrast with `Rao & Risch (2026 QJE)`, `Clemens et al. (2025/2026)`, `Berger et al. (2025 Econometrica)`, `Dube & Lindner (2024 Handbook)`, and `Pérez Pérez (2026)`; explain why an H-2A cost change of this size is too small to see in prices; and state the incidence benchmark (`dΠ/da = -X(a)`) as a maintained assumption bounded by the cost share.

### Retained Files for Manuscript Compilation
- LaTeX Tables: `outputs/tables/table_food_prices_simple.tex` (`\label{tab:food_prices_simple}`), `outputs/tables/table_food_prices_main.tex` (`\label{tab:food_prices_main}`)
- Figures (PDF/PNG): `outputs/figures/fig_food_prices_simple_designs.pdf`, `outputs/figures/fig_food_prices_elasticity_ladder.pdf`, `outputs/figures/fig_food_prices_event_study.pdf`, `outputs/figures/fig_food_prices_h2a_heterogeneity_and_2025.pdf`
- Full technical report & provenance: `outputs/reports/food_prices.md`, `outputs/reports/food_prices_provenance.json`
- Reproducible runner: `./scripts/run_food_prices.sh` (runs `01_build_panels.py`, `02_estimate_elasticities.R`, `02b_simple_designs.R`, `03_validate_and_report.py` from cached local parquets; zero live network pulls).
