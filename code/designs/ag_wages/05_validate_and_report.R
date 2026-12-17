# Purpose: Stage 5 — Fail-closed validation (canonical string keys, independent
# 1e-10 OLS/WLS spot-check reproductions across all 4 pillars, active policy_2025
# 9-input SHA-256 invariance audit), publication LaTeX tables, multi-panel
# figures, integrated Markdown report, and byte-verified SHA-256 provenance.

source("code/designs/ag_wages/helpers.R")
suppressPackageStartupMessages({
  library(ggplot2)
  library(grid)
  library(digest)
})

out <- agw_work_dir()
contract <- jsonlite::read_json(file.path(AGW_DIR, "design.json"), simplifyVector = TRUE)
tol <- contract$equivalence_tolerance

sha256_file <- function(p) digest::digest(file = p, algo = "sha256")
fmt_n <- function(x, d = 3L) ifelse(is.finite(x), formatC(x, format = "f", digits = d), "---")
fmt_p <- function(x, d = 1L) ifelse(is.finite(x), paste0(formatC(x, format = "f", digits = d), "\\%"), "---")
fmt_i <- function(x) ifelse(is.finite(x), formatC(round(x), format = "d", big.mark = ","), "---")
stars <- function(p) ifelse(!is.finite(p), "", ifelse(p < 0.01, "$^{***}$", ifelse(p < 0.05, "$^{**}$", ifelse(p < 0.10, "$^{*}$", ""))))

# ==============================================================================
# 1. Load Stage 01-04 Ledgers & Run Fail-Closed Structural + Spot-Check Validation
# ==============================================================================
read_w <- function(nm) read_csv(file.path(out, nm), show_col_types = FALSE)

qcew_est <- read_w("qcew_2026q2_estimates.csv")
qcew_cov <- read_w("qcew_2026q2_coverage.csv")
qcew_sup <- read_w("qcew_2026q2_suppression_audit.csv")
ui_tbl <- read_csv(file.path(out, "ui_h2a_statutes_verified.csv"), col_types = cols(.default = "c"))

cps_est <- read_w("cps_morg_estimates.csv")
cps_aud <- read_w("cps_morg_sample_audit.csv")
cps_es <- read_w("cps_morg_event_study.csv")

qwi_est <- read_w("qwi_demographics_estimates.csv")
qwi_cov <- read_w("qwi_demographics_coverage.csv")
qwi_pre <- read_w("qwi_demographics_pretrends.csv")

acs_est <- read_w("acs_nativity_estimates.csv")
acs_aud <- read_w("acs_nativity_sample_audit.csv")
acs_pre <- read_w("acs_nativity_pretrends.csv")

checks <- list()
check <- function(name, ok, detail = "") {
  if (!isTRUE(ok)) stop("ag_wages validation FAILED [", name, "]: ", detail, call. = FALSE)
  checks[[length(checks) + 1L]] <<- tibble(check = name, status = "passed", detail = as.character(detail))
}

# Canonical string FIPS and key uniqueness
check("ui_table_string_fips", is.character(ui_tbl$state_fips) && identical(ui_tbl$state_fips, state_fips(ui_tbl$state_fips)))
check("ui_verified_counts", sum(ui_tbl$ui_verified == "excluded") == 10L && sum(ui_tbl$ui_verified == "covered") == 8L)
check("qcew_ledger_unique", !anyDuplicated(qcew_est[c("pillar", "window", "tau", "specification", "weights", "term")]))
check("cps_ledger_unique", !anyDuplicated(cps_est[c("pillar", "window", "tau", "specification", "weights", "term")]))
check("qwi_ledger_unique", !anyDuplicated(qwi_est[c("pillar", "window", "tau", "specification", "weights", "term")]))
check("acs_ledger_unique", !anyDuplicated(acs_est[c("pillar", "window", "tau", "specification", "weights", "term")]))

# Verify all 9 active frozen policy_2025 inputs remain bit-for-bit untouched
p25_vint_path <- path_code("designs", "policy_2025", "sources", "input_vintage.json")
p25_vint <- jsonlite::read_json(p25_vint_path, simplifyVector = TRUE)
p25_files <- p25_vint$inputs
stopifnot(is.data.frame(p25_files), nrow(p25_files) == 9L)
n_p25_ok <- 0L
for (i in seq_len(nrow(p25_files))) {
  fp <- path_root(p25_files$path[i])
  expected_h <- p25_files$sha256[i]
  actual_h <- sha256_file(fp)
  check(paste0("policy2025_frozen_", i), identical(actual_h, expected_h), p25_files$path[i])
  n_p25_ok <- n_p25_ok + 1L
}
check("policy2025_all_9_inputs_intact", n_p25_ok == nrow(p25_files), paste0(n_p25_ok, " files"))

# Independent 1e-10 OLS/WLS spot-check reproductions across all 4 empirical pillars
# Spot check 1: Pillar 1 QCEW full 3-quarter crop_111_primary
q_raw <- read_parquet(path_int("qcew_county_ag_quarterly_earnings_2026q2.parquet")) %>%
  filter(industry_code == "111", disclosed, is.finite(emp), emp >= 10, is.finite(avg_wkly_wage), avg_wkly_wage > 0) %>%
  mutate(county_fips = county_fips(county_fips), lw = log(avg_wkly_wage))
expo <- read_csv(path_code("designs", "ag_wages", "sources", "domestic_wage_exposure_frozen.csv"),
                 col_types = cols(county_fips = "c", state_fips = "c", cz_id = "c", .default = "d"))
q_cur <- q_raw %>% filter((year == 2025L & qtr == 4L) | (year == 2026L & qtr %in% 1:2))
q_lag <- q_raw %>% filter((year == 2024L & qtr == 4L) | (year == 2025L & qtr %in% 1:2)) %>%
  transmute(county_fips, year = year + 1L, qtr, lw_l = lw)
d_sp1 <- q_cur %>% inner_join(q_lag, by = c("county_fips", "year", "qtr")) %>%
  group_by(county_fips) %>% summarise(nq = n(), change = mean(lw - lw_l), .groups = "drop") %>%
  filter(nq == 3L) %>% inner_join(expo, by = "county_fips") %>%
  group_by(state_fips) %>% filter(n() >= 2L) %>% ungroup() %>%
  mutate(D = S_winsorized * cut_us)
m_sp1 <- lm(change ~ D + S_winsorized + factor(state_fips), data = d_sp1)
r_sp1 <- qcew_est %>% filter(window == "full_3q_2025Q4_2026Q2", specification == "crop_111_primary", term == "D")
diff_sp1 <- abs(unname(coef(m_sp1)["D"]) - r_sp1$estimate)
check("spotcheck_pillar1_qcew_ols", diff_sp1 <= tol && nrow(d_sp1) == r_sp1$n, sprintf("diff=%.3e", diff_sp1))

# Spot check 2: Pillar 2 CPS-MORG ag_aewr_settled (2022Q1-2026Q3, State + Region x YQ FE, EARNWT)
st_f <- agw_state_frame()
mw_s <- read_parquet(path_int("state_real_minwages.parquet")) %>%
  mutate(state_fips = state_fips(state_fips), year = as.integer(year), ln_ag_min = log(prevailing_ag_min_wage)) %>%
  select(state_fips, year, ln_ag_min)
d_sp2 <- read_parquet(path_int("cps_morg_ag_wages.parquet")) %>%
  mutate(state_fips = state_fips(state_fips), year = as.integer(year), month = as.integer(month),
         qtr = as.integer(qtr), year_qtr = sprintf("%dQ%d", year, qtr),
         ln_wage = log(hourly_wage), age_sq = age^2, female = as.integer(sex == 2L),
         hisp = as.integer(is_hispanic), lt_hs = as.integer(less_than_hs),
         post_oct2025 = as.integer((year == 2025L & month >= 10L) | year >= 2026L)) %>%
  inner_join(st_f, by = "state_fips") %>% left_join(mw_s, by = c("state_fips", "year")) %>%
  filter((year >= 2022L & year <= 2025L) | (year == 2026L & month <= 9L),
         multi_state_region, is_aewr_ag_occ, is_private_wage, settled_domestic,
         is.finite(ln_wage), is.finite(ln_ag_min), earnwt > 0) %>%
  mutate(treat_log = post_oct2025 * ln_cut_us, reg_yq = paste0(aewr_region_id, "_", year_qtr))
m_sp2 <- lm(ln_wage ~ treat_log + age + age_sq + female + hisp + lt_hs + ln_ag_min + factor(state_fips) + factor(reg_yq),
            data = d_sp2, weights = earnwt)
r_sp2 <- cps_est %>% filter(window == "2022Q1_2026Q3", specification == "ag_aewr_settled_log_elasticity_regionFE_wt", term == "treat_log")
diff_sp2 <- abs(unname(coef(m_sp2)["treat_log"]) - r_sp2$estimate)
check("spotcheck_pillar2_cps_wls", diff_sp2 <= tol && nrow(d_sp2) >= r_sp2$n, sprintf("diff=%.3e", diff_sp2))

# Spot check 3: Pillar 3 QWI 2025Q4 EarnS naics115_hispanic_primary
qwi_sp <- read_parquet(path_int("qwi_county_ag_demographics_earnings.parquet")) %>%
  filter(industry_code == "115", slice_value == "hispanic", year %in% c(2024L, 2025L), qtr == 4L,
         qwi_stable_monthly_earnings_status == 1L, is.finite(qwi_stable_employment), qwi_stable_employment >= 10,
         is.finite(qwi_stable_monthly_earnings), qwi_stable_monthly_earnings > 0) %>%
  transmute(county_fips = county_fips(county_fips), year = as.integer(year), lw = log(qwi_stable_monthly_earnings))
d_sp3 <- qwi_sp %>% filter(year == 2025L) %>%
  inner_join(qwi_sp %>% filter(year == 2024L) %>% transmute(county_fips, lw_l = lw), by = "county_fips") %>%
  mutate(change = lw - lw_l) %>% inner_join(expo, by = "county_fips") %>%
  group_by(state_fips) %>% filter(n() >= 2L) %>% ungroup() %>%
  mutate(D = S_winsorized * cut_us)
m_sp3 <- lm(change ~ D + S_winsorized + factor(state_fips), data = d_sp3)
r_sp3 <- qwi_est %>% filter(window == "qwi_2025Q4_EarnS", specification == "naics115_hispanic_primary", term == "D")
diff_sp3 <- abs(unname(coef(m_sp3)["D"]) - r_sp3$estimate)
check("spotcheck_pillar3_qwi_ols", diff_sp3 <= tol && nrow(d_sp3) == r_sp3$n, sprintf("diff=%.3e", diff_sp3))

# Spot check 4: Pillar 4 ACS 2011-2024 us_born_hh_ln_aewr_stateYearFE_regCV3J
panel_st <- read_parquet(path_processed("county_year_panel.parquet")) %>%
  filter(year >= 2011L, year <= 2024L) %>%
  mutate(state_fips = state_fips(state_fips)) %>%
  group_by(state_fips, year) %>%
  summarise(ln_aewr = log(unique(aewr)), ln_ag_min = log(unique(prevailing_ag_min_wage)), .groups = "drop")
d_sp4 <- read_parquet(path_int("acs_ag_wages_nativity_micro.parquet")) %>%
  mutate(state_fips = state_fips(state_fips), year = as.integer(year),
         ln_wage = log(hourly_wage), age_sq = age^2, female = as.integer(sex == 2L),
         hisp = as.integer(is_hispanic), lt_hs = as.integer(less_than_hs)) %>%
  filter(year >= 2011L, year <= 2024L, us_born, in_household, hourly_wage >= 2.0, hourly_wage <= 150.0, perwt > 0) %>%
  inner_join(panel_st, by = c("state_fips", "year"))
m_sp4 <- lm(ln_wage ~ ln_aewr + age + age_sq + female + hisp + lt_hs + ln_ag_min + factor(state_fips) + factor(year),
            data = d_sp4, weights = perwt)
r_sp4 <- acs_est %>% filter(specification == "us_born_hh_ln_aewr_stateYearFE_regCV3J", term == "ln_aewr")
diff_sp4 <- abs(unname(coef(m_sp4)["ln_aewr"]) - r_sp4$estimate)
check("spotcheck_pillar4_acs_wls", diff_sp4 <= tol && nrow(d_sp4) == r_sp4$n, sprintf("diff=%.3e", diff_sp4))

cat(sprintf("Independent 1e-10 spot-checks PASSED: QCEW=%.2e, CPS=%.2e, QWI=%.2e, ACS=%.2e\n",
            diff_sp1, diff_sp2, diff_sp3, diff_sp4))

# ==============================================================================
# 2. Publication LaTeX Table 1: table_ag_wages_qcew_2026q2.tex
# ==============================================================================
pick_q <- function(win, spec, trm = "D") {
  r <- qcew_est %>% filter(window == !!win, specification == !!spec, term == !!trm)
  stopifnot(nrow(r) == 1L)
  r[1L, ]
}
fmt_q_row <- function(r, label) {
  paste0(
    label, " & ", fmt_i(r$n), " & ", fmt_i(r$clusters), " & ",
    fmt_n(r$estimate, 4L), stars(r$p), " & [", fmt_n(r$se_jackknife, 4L), "] & ",
    fmt_n(r$pct_at_S03_cut_m4, 2L), "\\% & ", fmt_n(r$mde_pct_at_S03_cut_m4, 2L), "\\% \\\\"
  )
}

p3q_placebos <- qcew_est %>% filter(window == "matched_3q_placebo", specification == "crop_111_primary", term == "D")
n_pl_sig <- sum(p3q_placebos$p < 0.05, na.rm = TRUE)

tex_qcew <- c(
  "\\begin{table}[!htbp]",
  "\\centering",
  "\\caption{BLS QCEW Full Three-Quarter Window (2025Q4--2026Q2), Quarterly Progression, and Verified Statutory UI Coverage Splits}",
  "\\label{tab:ag_wages_qcew_2026q2}",
  "\\small",
  "\\begin{tabular}{lcccccc}",
  "\\toprule",
  "Specification / Sample & Counties & States & $\\hat{\\beta}$ & CV3J SE & Effect ($S{=}0.30, -\\$4$) & 80\\% MDE \\\\",
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel A: NAICS 111 (Crop Production) — Second-Look Update from 2025Q4--2026Q1 Interim to Full 2025Q4--2026Q2}} \\\\",
  fmt_q_row(pick_q("interim_2q_2025Q4_2026Q1", "crop_111_primary"), "Nov 14 interim benchmark (2025Q4--2026Q1, equal wt.)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_primary"), "Full 3-quarter window (2025Q4--2026Q2, equal wt.)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_employment_weighted"), "Full 3-quarter window (employment-weighted)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_cash_dose", "D_h2a"), "Full 3-quarter window (H-2A cash dose)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_commuting_zone", "D_cz"), "Full 3-quarter window (commuting-zone exposure)"),
  fmt_q_row(pick_q("quarter_2025Q4_common_3q", "crop_111_primary"), "Common-sample quarter: 2025Q4"),
  fmt_q_row(pick_q("quarter_2026Q1_common_3q", "crop_111_primary"), "Common-sample quarter: 2026Q1"),
  fmt_q_row(pick_q("quarter_2026Q2_common_3q", "crop_111_primary"), "Common-sample quarter: 2026Q2 (newly released peak)"),
  fmt_q_row(pick_q("prior_3q_lead_2024Q4_2025Q2", "crop_111_primary"), "Prior-window lead (2024Q4--2025Q2)"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel B: Verified Primary-Text State UI H-2A Coverage Splits (NAICS 111, 2025Q4--2026Q2) \\& Industry Cross-Checks}} \\\\",
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_excluded"), "Verified UI-excluded (10 st.: FL,LA,ME,MI,MN,NC,NV,NY,TX,VA)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_excluded_empw"), "Verified UI-excluded (10 states, employment-weighted)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_excluded_no_tx"), "Verified UI-excluded excl.\\ TX (9 states)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_covered"), "Verified UI-covered (8 st.: AZ,CA,DE,GA,MD,OR,SC,WA)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_covered_empw"), "Verified UI-covered (8 states, employment-weighted)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_verified_ambiguous"), "Unverified / ambiguous UI status (29 states)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_111_UI_frozen5_excluded"), "Frozen policy\\_2025 3-state UI-excluded (FL,MN,NY)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "animal_112_primary"), "Industry check: NAICS 112 (Animal Production)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "ag_support_115_primary"), "Industry check: NAICS 115 (Ag.\\ Support Services)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "crop_support_1151_primary"), "Industry check: NAICS 1151 (Crop Support; $\\approx$81\\% supp.)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "flc_115115_primary"), "Industry check: NAICS 115115 (FLCs; $\\approx$90\\% supp.)"),
  fmt_q_row(pick_q("full_3q_2025Q4_2026Q2", "all_private_10_primary"), "Placebo: NAICS 10 (All Private Industries)"),
  "\\bottomrule",
  "\\end{tabular}",
  "\\begin{minipage}{0.96\\linewidth}",
  "\\vspace{0.4em}\\footnotesize",
  paste0(
    "\\textit{Notes:} Post-inspection second-look update using the December 2, 2026 BLS QCEW release (complete 2025Q4--2026Q2 window) without altering any frozen ",
    "\\texttt{policy\\_2025} artifacts. Each row regresses complete-pair YoY log weekly earnings change on $D = S_{\\text{winsorized}} \\times \\Delta\\text{AEWR}_{\\text{US}}$ ",
    "plus $S_{\\text{winsorized}}$ and State FE, with exact leave-one-state-out CV3J jackknife SEs ($t(G-1)$) in brackets and 80\\% MDE evaluated at $S=0.30, \\Delta\\text{AEWR}=-\\$4$/hr ($D=-1.2$). ",
    "Across 9 matched historical 3-quarter placebos (2016--2024) on NAICS 111, ", n_pl_sig, "/9 achieve $p<0.05$ (range ",
    fmt_n(min(p3q_placebos$estimate), 4L), " to ", fmt_n(max(p3q_placebos$estimate), 4L), "). ",
    "Primary-text statutory UI audit explicitly checks expired 1980/1993 sunset clauses (reclassifying DE, GA, OR, SC as covered). ",
    "$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$."
  ),
  "\\end{minipage}",
  "\\end{table}"
)
writeLines(tex_qcew, file.path(out, "table_ag_wages_qcew_2026q2.tex"))

# ==============================================================================
# 3. Publication LaTeX Table 2: table_ag_wages_cps_morg.tex
# ==============================================================================
pick_c <- function(win, spec, trm = "treat_log") {
  r <- cps_est %>% filter(window == !!win, specification == !!spec, term == !!trm)
  stopifnot(nrow(r) == 1L)
  r[1L, ]
}
fmt_c_row <- function(r, label) {
  paste0(
    label, " & ", fmt_i(r$n), " & ", fmt_i(r$clusters), " & ",
    fmt_n(r$estimate, 3L), stars(r$p), " & [", fmt_n(r$se_jackknife, 3L), "] & [",
    fmt_n(r$low, 3L), ", ", fmt_n(r$high, 3L), "] & ", fmt_n(r$mde_80, 3L), " \\\\"
  )
}

tex_cps <- c(
  "\\begin{table}[!htbp]",
  "\\centering",
  "\\caption{IPUMS CPS-MORG (2019--2026M10) Direct Individual Hourly Wage Regressions Around the October 2, 2025 AEWR Cut}",
  "\\label{tab:ag_wages_cps_morg}",
  "\\small",
  "\\begin{tabular}{lcccccc}",
  "\\toprule",
  "Worker Sample / Specification & $N$ & States & Elasticity $\\hat{\\beta}$ & CV3J SE & 95\\% CI & 80\\% MDE \\\\",
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel A: Oct 2, 2025 AEWR Cut DID (2022Q1--2026Q3; State + Former-Region $\\times$ Year-Qtr FE, EARNWT)}} \\\\",
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_all_log_elasticity_regionFE_wt"), "AEWR-occ ag workers (all private wage)"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_us_born_log_elasticity_regionFE_wt"), "AEWR-occ ag workers: U.S.-born citizens"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_us_citizen_log_elasticity_regionFE_wt"), "AEWR-occ ag workers: All U.S. citizens"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_settled_log_elasticity_regionFE_wt"), "AEWR-occ ag workers: Settled domestic ($\\ge 3$ yrs)"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_paidhour_log_elasticity_regionFE_wt"), "AEWR-occ ag workers: Paid strictly hourly"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_any_settled_log_elasticity_regionFE_wt"), "Any ag occ/ind: Settled domestic"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_crop_settled_log_elasticity_regionFE_wt"), "Crop production (IND 0170): Settled domestic"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "nonag_lowwage_placebo_log_elasticity_regionFE_wt"), "Falsification placebo: Non-ag low-wage workers"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel B: Higher-Precision 48-State FE (2022Q1--2026Q3) \\& Pre-Rule Continuous $\\ln(\\text{AEWR})$ (2019Q1--2025Q3)}} \\\\",
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_settled_log_elasticity_stateYQ_48st_wt"), "Oct 2025 DID (48-state + Year-Qtr FE): Settled AEWR-occ"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_aewr_us_born_log_elasticity_stateYQ_48st_wt"), "Oct 2025 DID (48-state + Year-Qtr FE): U.S.-born AEWR-occ"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "ag_crop_settled_log_elasticity_stateYQ_48st_wt"), "Oct 2025 DID (48-state + Year-Qtr FE): Crop settled"),
  fmt_c_row(pick_c("2022Q1_2026Q3", "nonag_lowwage_placebo_log_elasticity_stateYQ_48st_wt"), "Oct 2025 DID (48-state + Year-Qtr FE): Non-ag placebo"),
  fmt_c_row(pick_c("2019Q1_2025Q3", "ag_aewr_all_continuous_2019_2025Q3_ln_aewr", "ln_aewr"), "Continuous 2019--2025Q3 $\\ln(\\text{AEWR})$: All AEWR-occ"),
  fmt_c_row(pick_c("2019Q1_2025Q3", "ag_aewr_us_born_continuous_2019_2025Q3_ln_aewr", "ln_aewr"), "Continuous 2019--2025Q3 $\\ln(\\text{AEWR})$: U.S.-born"),
  fmt_c_row(pick_c("2019Q1_2025Q3", "ag_aewr_settled_continuous_2019_2025Q3_ln_aewr", "ln_aewr"), "Continuous 2019--2025Q3 $\\ln(\\text{AEWR})$: Settled domestic"),
  fmt_c_row(pick_c("2019Q1_2025Q3", "nonag_lowwage_placebo_continuous_2019_2025Q3_ln_aewr", "ln_aewr"), "Continuous 2019--2025Q3 $\\ln(\\text{AEWR})$: Non-ag placebo"),
  "\\bottomrule",
  "\\end{tabular}",
  "\\begin{minipage}{0.96\\linewidth}",
  "\\vspace{0.4em}\\footnotesize",
  paste0(
    "\\textit{Notes:} IPUMS CPS Basic Monthly Outgoing Rotation Group (93 non-ASEC samples, January 2019--October 2026). ",
    "Outcome is $\\ln(\\text{hourly wage})$ harmonized across \\texttt{HOURWAGE}/\\texttt{HOURWAGE2} and \\texttt{EARNWEEK}/\\texttt{EARNWEEK2}; ",
    "controls include age, age$^2$, sex, Hispanic indicator, less-than-HS indicator, and $\\ln(\\text{prevailing ag minimum wage})$. ",
    "\\texttt{YRIMMIG} is decoded using the official IPUMS CPS Extract \\#4 DDI interval codebook. ",
    "All SEs are exact delete-one-state CV3J jackknife ($t(G-1)$). Wide agricultural MDEs in Panel A reflect small monthly CPS farmworker cell sizes; ",
    "Oct 2022, Oct 2023, and Oct 2024 placebos are all null ($p \\ge 0.10$). $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$."
  ),
  "\\end{minipage}",
  "\\end{table}"
)
writeLines(tex_cps, file.path(out, "table_ag_wages_cps_morg.tex"))

# ==============================================================================
# 4. Publication LaTeX Table 3: table_ag_wages_qwi_acs.tex
# ==============================================================================
pick_qwi <- function(pil, win, spec, trm = NULL) {
  r <- qwi_est %>% filter(pillar == !!pil, window == !!win, specification == !!spec)
  if (!is.null(trm)) r <- r %>% filter(term == !!trm)
  stopifnot(nrow(r) == 1L)
  r[1L, ]
}
pick_acs <- function(spec, trm = "ln_aewr") {
  r <- acs_est %>% filter(specification == !!spec, term == !!trm)
  stopifnot(nrow(r) == 1L)
  r[1L, ]
}
fmt_qwi_ep <- function(r, label) {
  paste0(
    label, " & ", fmt_i(r$n), " & ", fmt_i(r$clusters), " & ",
    fmt_n(r$estimate, 4L), stars(r$p), " & [", fmt_n(r$se_jackknife, 4L), "] & ",
    fmt_n(r$pct_at_S03_cut_m4, 2L), "\\% & ", fmt_n(r$mde_pct_at_S03_cut_m4, 2L), "\\% \\\\"
  )
}
fmt_panel_row <- function(r, label, extra_col) {
  paste0(
    label, " & ", fmt_i(r$n), " & ", fmt_i(r$clusters), " & ",
    fmt_n(r$estimate, 3L), stars(r$p), " & [", fmt_n(r$se_jackknife, 3L), "] & [",
    fmt_n(r$low, 3L), ", ", fmt_n(r$high, 3L), "] & ", extra_col, " \\\\"
  )
}

pre_qwi_p <- function(ind, sl) {
  v <- qwi_pre %>% filter(industry_code == !!ind, slice_value == !!sl) %>% pull(wald_p)
  if (length(v) == 1L && is.finite(v)) paste0("Pre $p{=}$", fmt_n(v, 2L)) else "---"
}

tex_qwi_acs <- c(
  "\\begin{table}[!htbp]",
  "\\centering",
  "\\caption{Census QWI Demographic/Industry Decompositions (2007--2026Q1) and IPUMS USA ACS 1-Year Nativity Splits (2011--2024)}",
  "\\label{tab:ag_wages_qwi_acs}",
  "\\small",
  "\\begin{tabular}{lcccccc}",
  "\\toprule",
  "Dataset / Industry / Worker Group & $N$ & Clust. & Estimate & CV3J SE & 95\\% CI / Effect & MDE / Pre-trend \\\\",
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel A: Census QWI October 2025 Episode — NAICS 111 (Crop) vs.\\ NAICS 115 (Ag.\\ Support / Contractors)}} \\\\",
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics111_all_primary", "D"), "QWI NAICS 111 (All): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics111_all_primary", "D"), "QWI NAICS 111 (All): 2025Q4--2026Q1 EarnBeg"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics111_hispanic_primary", "D"), "QWI NAICS 111 (Hispanic): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics111_non_hispanic_primary", "D"), "QWI NAICS 111 (Non-Hispanic): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics115_all_primary", "D"), "QWI NAICS 115 (All): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics115_hispanic_primary", "D"), "QWI NAICS 115 (Hispanic): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics115_hispanic_empw", "D"), "QWI NAICS 115 (Hispanic, emp.-weighted): 2025Q4 EarnS"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics115_hispanic_UI_verified_excluded", "D"), "QWI NAICS 115 (Hispanic, UI-excluded): 2025Q4--2026Q1 EarnBeg"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics115_less_than_hs_primary", "D"), "QWI NAICS 115 (Less than HS): 2025Q4--2026Q1 EarnBeg"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics115_less_than_hs_UI_verified_excluded", "D"), "QWI NAICS 115 (Less than HS, UI-excluded): 2025Q4--2026Q1 EarnBeg"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics115_less_than_hs_empw", "D"), "QWI NAICS 115 (Less than HS, emp.-weighted): 2025Q4--2026Q1 EarnBeg"),
  fmt_qwi_ep(pick_qwi("qwi_episode", "qwi_2025Q4_2026Q1_EarnBeg", "naics115_high_school_primary", "D"), "QWI NAICS 115 (High School): 2025Q4--2026Q1 EarnBeg"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel B: Census QWI 2011--2024 Panel ($S_{08\\text{--}10} \\times \\ln(\\text{AEWR})$, County + Region $\\times$ Year FE, 17-Region CV3J)}} \\\\",
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_all_panel_regionFE", "S_ln_aewr"), "QWI NAICS 111: All workers", pre_qwi_p("111", "all")),
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_hispanic_panel_regionFE", "S_ln_aewr"), "QWI NAICS 111: Hispanic", pre_qwi_p("111", "hispanic")),
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_non_hispanic_panel_regionFE", "S_ln_aewr"), "QWI NAICS 111: Non-Hispanic", pre_qwi_p("111", "non_hispanic")),
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_less_than_hs_panel_regionFE", "S_ln_aewr"), "QWI NAICS 111: Less than HS", pre_qwi_p("111", "less_than_hs")),
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_all_panel_UI_verified_excluded", "S_ln_aewr"), "QWI NAICS 111 (All): Verified UI-excluded (10 st.)", "---"),
  fmt_panel_row(pick_qwi("qwi_panel_2011_2024", "annual_2011_2024", "naics111_all_panel_UI_verified_covered", "S_ln_aewr"), "QWI NAICS 111 (All): Verified UI-covered (8 st.)", "---"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel C: IPUMS USA ACS 1-Year Microdata (2011--2024; $\\ln(\\text{hourly wage})$ on $\\ln(\\text{AEWR})$, State + Year FE, 17-Region CV3J)}} \\\\",
  fmt_panel_row(pick_acs("all_noninst_ln_aewr_stateYearFE_regCV3J"), "ACS All non-institutional ag workers", paste0("MDE ", fmt_n(pick_acs("all_noninst_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("us_born_hh_ln_aewr_stateYearFE_regCV3J"), "ACS U.S.-born household workers", paste0("MDE ", fmt_n(pick_acs("us_born_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("nonhisp_usborn_hh_ln_aewr_stateYearFE_regCV3J"), "ACS Non-Hispanic U.S.-born HH workers", paste0("MDE ", fmt_n(pick_acs("nonhisp_usborn_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("hispanic_usborn_hh_ln_aewr_stateYearFE_regCV3J"), "ACS Hispanic U.S.-born HH workers", paste0("MDE ", fmt_n(pick_acs("hispanic_usborn_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("us_citizen_hh_ln_aewr_stateYearFE_regCV3J"), "ACS All U.S. citizens (household)", paste0("MDE ", fmt_n(pick_acs("us_citizen_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J"), "ACS Settled non-citizen HH ($\\ge 3$ yrs)", paste0("MDE ", fmt_n(pick_acs("settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("hispanic_settled_hh_ln_aewr_stateYearFE_regCV3J"), "ACS Hispanic settled HH workers", paste0("MDE ", fmt_n(pick_acs("hispanic_settled_hh_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  fmt_panel_row(pick_acs("recent_noncitizen_or_noninst_gq_ln_aewr_stateYearFE_regCV3J"), "ACS Recent non-citizen / non-inst.\\ GQ (H-2A-exposed)", paste0("MDE ", fmt_n(pick_acs("recent_noncitizen_or_noninst_gq_ln_aewr_stateYearFE_regCV3J")$mde_80, 2L))),
  "\\bottomrule",
  "\\end{tabular}",
  "\\begin{minipage}{0.96\\linewidth}",
  "\\vspace{0.4em}\\footnotesize",
  paste0(
    "\\textit{Notes:} Panel A reports October 2025 episode YoY log earnings regressions in Census QWI (stable earnings \\texttt{EarnS} for 2025Q4; beginning-of-quarter ",
    "earnings \\texttt{EarnBeg} for 2025Q4--2026Q1) with State FE and delete-one-state CV3J SEs; Effect column evaluates $S=0.30, \\Delta\\text{AEWR}=-\\$4$/hr ($D=-1.2$). ",
    "Panel B estimates 2011--2024 annual QWI \\texttt{EarnS} on $S_{08\\text{--}10} \\times \\ln(\\text{AEWR})$ with County + Region $\\times$ Year FE and 17-region CV3J SEs ",
    "(pre-trend column shows 2008--2010 joint Wald $p$-value). Panel C estimates 2011--2024 IPUMS USA ACS 1-year individual $\\ln(\\text{hourly wage})$ on $\\ln(\\text{AEWR})$ ",
    "controlling for age, age$^2$, sex, ethnicity, education, $\\ln(\\text{prevailing ag minimum wage})$, State FE, and Year FE (weighted by \\texttt{PERWT}, 17-region CV3J; ",
    "note that State+Year FE $\\ln(\\text{AEWR})$ reflects both floor pass-through and regional FLS wage co-movement). $^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$."
  ),
  "\\end{minipage}",
  "\\end{table}"
)
writeLines(tex_qwi_acs, file.path(out, "table_ag_wages_qwi_acs.tex"))

# ==============================================================================
# 5. Publication Figure 1: fig_ag_wages_qcew_quarters.{pdf,png}
# ==============================================================================
q_plot_specs <- tibble(
  window = c(
    "interim_2q_2025Q4_2026Q1", "full_3q_2025Q4_2026Q2", "full_3q_2025Q4_2026Q2",
    "quarter_2025Q4_common_3q", "quarter_2026Q1_common_3q", "quarter_2026Q2_common_3q",
    "full_3q_2025Q4_2026Q2", "full_3q_2025Q4_2026Q2", "prior_3q_lead_2024Q4_2025Q2"
  ),
  specification = c(
    "crop_111_primary", "crop_111_primary", "crop_111_employment_weighted",
    "crop_111_primary", "crop_111_primary", "crop_111_primary",
    "crop_111_UI_verified_excluded", "crop_111_UI_verified_covered", "crop_111_primary"
  ),
  label = c(
    "Interim 2Q (25Q4-26Q1)", "Full 3Q (25Q4-26Q2)", "Full 3Q (Emp-weighted)",
    "Common: 2025Q4", "Common: 2026Q1", "Common: 2026Q2 (New)",
    "3Q: UI-Excluded (10 st.)", "3Q: UI-Covered (8 st.)", "Prior Lead (24Q4-25Q2)"
  ),
  group = c(
    "Pooled", "Pooled", "Pooled",
    "Quarter", "Quarter", "Quarter",
    "UI Split", "UI Split", "Lead"
  )
) %>%
  left_join(qcew_est %>% filter(term == "D"), by = c("window", "specification")) %>%
  mutate(label = factor(label, levels = rev(label)))

p_q1 <- ggplot(q_plot_specs, aes(x = pct_at_S03_cut_m4, y = label, color = group)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(xmin = pmax(pct_low, -12), xmax = pmin(pct_high, 12)), orientation = "y", width = 0.22, linewidth = 0.75) +
  geom_point(size = 2.6) +
  scale_color_manual(values = c("Pooled" = "#1B4F72", "Quarter" = "#006B78", "UI Split" = "#C0392B", "Lead" = "#7F8C8D")) +
  coord_cartesian(xlim = c(-12, 8)) +
  labs(
    title = "A. QCEW NAICS 111: 2025Q4-2026Q2 Progression & UI Split",
    x = "% earnings change at S = 0.30, -$4/hr cut (95% CV3J CI)",
    y = NULL, color = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), legend.position = "bottom", panel.grid.minor = element_blank())

pl_df <- bind_rows(
  p3q_placebos %>% mutate(kind = "Placebo (2016-2024)", lbl = as.character(tau)),
  pick_q("prior_3q_lead_2024Q4_2025Q2", "crop_111_primary") %>% mutate(kind = "Prior Lead (2025)", lbl = "2025"),
  pick_q("full_3q_2025Q4_2026Q2", "crop_111_primary") %>% mutate(kind = "Post-Rule (2026)", lbl = "2026")
) %>%
  mutate(lbl = factor(lbl, levels = as.character(2016:2026)))

p_q2 <- ggplot(pl_df, aes(x = lbl, y = pct_at_S03_cut_m4, color = kind)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(ymin = pct_low, ymax = pct_high), width = 0.22, linewidth = 0.75) +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("Placebo (2016-2024)" = "#6C7A89", "Prior Lead (2025)" = "#D68910", "Post-Rule (2026)" = "#C0392B")) +
  labs(
    title = "B. Matched 3-Quarter Placebos (2016-2025) vs. 2026",
    x = "Target ending year (Q4 of t-1 through Q2 of t)",
    y = "% earnings change at S = 0.30, -$4/hr",
    color = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), axis.text.x = element_text(angle = 35, hjust = 1), legend.position = "bottom", panel.grid.minor = element_blank())

save_fig_2p <- function(p1, p2, note_txt, stem, w = 11.6, h = 5.4) {
  for (ext in c("pdf", "png")) {
    fp <- file.path(out, paste0(stem, ".", ext))
    if (ext == "pdf") pdf(fp, width = w, height = h) else png(fp, width = w, height = h, units = "in", res = 300)
    grid.newpage()
    pushViewport(viewport(layout = grid.layout(2, 2, heights = unit(c(0.84, 0.16), "npc"))))
    print(p1, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
    print(p2, vp = viewport(layout.pos.row = 1, layout.pos.col = 2))
    grid.text(note_txt, x = 0.015, y = 0.5, just = "left", gp = gpar(fontsize = 7.6, col = "#4A5568"),
              vp = viewport(layout.pos.row = 2, layout.pos.col = 1:2))
    dev.off()
  }
}

save_fig_2p(
  p_q1, p_q2,
  paste0(
    "Notes: BLS QCEW private NAICS 111 complete-pair YoY log weekly earnings changes evaluated at S = 0.30 and -$4/hr cut (D = -1.2), with delete-one-state CV3J 95% CIs.\n",
    "Panel A shows that adding newly released 2026Q2 (dead zero, -0.30%) attenuates the interim 2025Q4-2026Q1 estimate (-1.94% to -1.42%, p = 0.056; emp-weighted -0.70%, p = 0.50).\n",
    "Verified 10-state UI-excluded CI is tight (-1.08%, MDE 3.07%) while 8-state UI-covered CI is wide (clipped at +/-12%). Panel B shows 0/9 matched 2016-2024 placebos at p < 0.05."
  ),
  "fig_ag_wages_qcew_quarters"
)

# ==============================================================================
# 6. Publication Figure 2: fig_ag_wages_cps_event.{pdf,png}
# ==============================================================================
es_p <- cps_es %>%
  filter(sample_label %in% c("ag_aewr_settled", "nonag_lowwage_placebo")) %>%
  bind_rows(tibble(
    sample_label = c("ag_aewr_settled", "nonag_lowwage_placebo"),
    rel_qtr = c(0L, 0L),
    calendar_qtr = c("2025Q3", "2025Q3"),
    estimate = c(0, 0), low = c(0, 0), high = c(0, 0)
  )) %>%
  mutate(
    grp_lbl = ifelse(sample_label == "ag_aewr_settled", "Settled domestic ag workers (AEWR occ)", "Non-ag low-wage placebo")
  )

p_c1 <- ggplot(es_p, aes(x = rel_qtr, y = estimate, color = grp_lbl, shape = grp_lbl)) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_vline(xintercept = 0.5, linetype = "dotted", color = "#C0392B", linewidth = 0.6) +
  geom_errorbar(aes(ymin = low, ymax = high), width = 0.2, position = position_dodge(width = 0.3), linewidth = 0.65) +
  geom_point(size = 2.1, position = position_dodge(width = 0.3)) +
  scale_color_manual(values = c("Settled domestic ag workers (AEWR occ)" = "#1B4F72", "Non-ag low-wage placebo" = "#95A5A6")) +
  scale_x_continuous(breaks = seq(-10, 4, 2), labels = c("23Q1", "23Q3", "24Q1", "24Q3", "25Q1", "25Q3", "26Q1", "26Q3")) +
  coord_cartesian(ylim = c(-3.5, 5.5)) +
  labs(
    title = "A. CPS-MORG Event Study Around Oct 2, 2025 Cut",
    x = "Calendar quarter (ref = 2025Q3)",
    y = "Log wage x ln(AEWR cut) coeff.",
    color = NULL, shape = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), legend.position = "bottom", panel.grid.minor = element_blank())

nat_df <- bind_rows(
  acs_est %>%
    filter(specification %in% c(
      "nonhisp_usborn_hh_ln_aewr_stateYearFE_regCV3J",
      "us_born_hh_ln_aewr_stateYearFE_regCV3J",
      "hispanic_usborn_hh_ln_aewr_stateYearFE_regCV3J",
      "us_citizen_hh_ln_aewr_stateYearFE_regCV3J",
      "settled_domestic_hh_ln_aewr_stateYearFE_regCV3J",
      "hispanic_settled_hh_ln_aewr_stateYearFE_regCV3J",
      "settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J",
      "recent_noncitizen_or_noninst_gq_ln_aewr_stateYearFE_regCV3J"
    ), term == "ln_aewr") %>%
    mutate(survey = "ACS 1-Yr (2011-2024, 17-reg CV3J)"),
  cps_est %>%
    filter(window == "2019Q1_2025Q3", specification %in% c(
      "ag_aewr_us_born_continuous_2019_2025Q3_ln_aewr",
      "ag_aewr_settled_continuous_2019_2025Q3_ln_aewr",
      "nonag_lowwage_placebo_continuous_2019_2025Q3_ln_aewr"
    ), term == "ln_aewr") %>%
    mutate(survey = "CPS-MORG (2019-2025Q3, 48-st CV3J)")
) %>%
  mutate(lbl = case_when(
    specification == "nonhisp_usborn_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Non-Hisp. U.S.-born HH",
    specification == "us_born_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: All U.S.-born HH",
    specification == "hispanic_usborn_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Hispanic U.S.-born HH",
    specification == "us_citizen_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: All U.S. citizens HH",
    specification == "settled_domestic_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Settled domestic HH",
    specification == "hispanic_settled_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Hispanic settled HH",
    specification == "settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Settled non-citizen HH",
    specification == "recent_noncitizen_or_noninst_gq_ln_aewr_stateYearFE_regCV3J" ~ "ACS: Recent non-cit / GQ",
    specification == "ag_aewr_us_born_continuous_2019_2025Q3_ln_aewr" ~ "CPS: U.S.-born AEWR-occ",
    specification == "ag_aewr_settled_continuous_2019_2025Q3_ln_aewr" ~ "CPS: Settled AEWR-occ",
    specification == "nonag_lowwage_placebo_continuous_2019_2025Q3_ln_aewr" ~ "CPS: Non-ag low-wage placebo"
  )) %>%
  mutate(lbl = factor(lbl, levels = rev(c(
    "ACS: Non-Hisp. U.S.-born HH", "ACS: All U.S.-born HH", "ACS: Hispanic U.S.-born HH",
    "ACS: All U.S. citizens HH", "ACS: Settled domestic HH", "ACS: Hispanic settled HH",
    "ACS: Settled non-citizen HH", "ACS: Recent non-cit / GQ",
    "CPS: U.S.-born AEWR-occ", "CPS: Settled AEWR-occ", "CPS: Non-ag low-wage placebo"
  ))))

p_c2 <- ggplot(nat_df, aes(x = estimate, y = lbl, color = survey)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(xmin = pmax(low, -1.2), xmax = pmin(high, 1.5)), orientation = "y", width = 0.24, linewidth = 0.75) +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("ACS 1-Yr (2011-2024, 17-reg CV3J)" = "#006B78", "CPS-MORG (2019-2025Q3, 48-st CV3J)" = "#C0392B")) +
  coord_cartesian(xlim = c(-1.0, 1.4)) +
  labs(
    title = "B. Household Survey ln(AEWR) Gradient by Nativity",
    x = "Log hourly wage elasticity w.r.t. ln(AEWR) (95% CV3J CI)",
    y = NULL, color = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), legend.position = "bottom", panel.grid.minor = element_blank())

save_fig_2p(
  p_c1, p_c2,
  paste0(
    "Notes: Panel A shows CPS-MORG quarterly event-study coefficients around Oct 2, 2025 (State + Former-Region x Year-Qtr FE, EARNWT, state CV3J): agricultural CIs are wide\n",
    "(reflecting ~150 workers/quarter) while the 40,005-worker non-ag low-wage placebo is flat near zero. Panel B compares State + Year FE ln(AEWR) elasticities across ACS (2011-2024)\n",
    "and CPS-MORG (2019-2025Q3): U.S.-born and citizen farmworkers show zero elasticity in both surveys, whereas positive point estimates concentrate among non-citizen farmworkers."
  ),
  "fig_ag_wages_cps_event"
)

# ==============================================================================
# 7. Publication Figure 3: fig_ag_wages_qwi_acs_decomp.{pdf,png}
# ==============================================================================
qwi_ep_plot <- qwi_est %>%
  filter(
    pillar == "qwi_episode",
    ((window == "qwi_2025Q4_EarnS" & specification %in% c(
      "naics111_all_primary", "naics111_hispanic_primary", "naics111_non_hispanic_primary",
      "naics112_all_primary",
      "naics115_all_primary", "naics115_hispanic_primary", "naics115_hispanic_empw",
      "naics115_non_hispanic_primary"
    )) |
    (window == "qwi_2025Q4_2026Q1_EarnBeg" & specification %in% c(
      "naics111_all_primary", "naics115_less_than_hs_primary",
      "naics115_less_than_hs_UI_verified_excluded", "naics115_high_school_primary"
    ))),
    term == "D"
  ) %>%
  mutate(
    lbl = case_when(
      window == "qwi_2025Q4_EarnS" & specification == "naics111_all_primary" ~ "111 Crop: All (25Q4 EarnS)",
      window == "qwi_2025Q4_2026Q1_EarnBeg" & specification == "naics111_all_primary" ~ "111 Crop: All (25Q4-26Q1 Beg)",
      specification == "naics111_hispanic_primary" ~ "111 Crop: Hispanic (25Q4 EarnS)",
      specification == "naics111_non_hispanic_primary" ~ "111 Crop: Non-Hispanic (25Q4 EarnS)",
      specification == "naics112_all_primary" ~ "112 Animal: All (25Q4 EarnS)",
      specification == "naics115_all_primary" ~ "115 Support: All (25Q4 EarnS)",
      specification == "naics115_non_hispanic_primary" ~ "115 Support: Non-Hisp. (25Q4 EarnS)",
      specification == "naics115_hispanic_primary" ~ "115 Support: Hispanic (25Q4 EarnS)",
      specification == "naics115_hispanic_empw" ~ "115 Support: Hisp. Emp-wt (25Q4)",
      specification == "naics115_less_than_hs_primary" ~ "115 Support: <HS (25Q4-26Q1 Beg)",
      specification == "naics115_less_than_hs_UI_verified_excluded" ~ "115 Support: <HS UI-Excl. (Beg)",
      specification == "naics115_high_school_primary" ~ "115 Support: HS (25Q4-26Q1 Beg)"
    ),
    ind_grp = case_when(
      grepl("^naics111", specification) ~ "NAICS 111 (Crop)",
      grepl("^naics112", specification) ~ "NAICS 112 (Animal)",
      TRUE ~ "NAICS 115 (Ag Support)"
    )
  ) %>%
  mutate(lbl = factor(lbl, levels = rev(c(
    "111 Crop: All (25Q4 EarnS)", "111 Crop: All (25Q4-26Q1 Beg)",
    "111 Crop: Hispanic (25Q4 EarnS)", "111 Crop: Non-Hispanic (25Q4 EarnS)",
    "112 Animal: All (25Q4 EarnS)",
    "115 Support: All (25Q4 EarnS)", "115 Support: Non-Hisp. (25Q4 EarnS)",
    "115 Support: Hispanic (25Q4 EarnS)", "115 Support: Hisp. Emp-wt (25Q4)",
    "115 Support: <HS (25Q4-26Q1 Beg)", "115 Support: <HS UI-Excl. (Beg)",
    "115 Support: HS (25Q4-26Q1 Beg)"
  ))))

p_d1 <- ggplot(qwi_ep_plot, aes(x = pct_at_S03_cut_m4, y = lbl, color = ind_grp)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(xmin = pmax(pct_low, -20), xmax = pmin(pct_high, 15)), orientation = "y", width = 0.24, linewidth = 0.75) +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("NAICS 111 (Crop)" = "#1B4F72", "NAICS 112 (Animal)" = "#7F8C8D", "NAICS 115 (Ag Support)" = "#C0392B")) +
  coord_cartesian(xlim = c(-18, 12)) +
  labs(
    title = "A. QWI Oct 2025 Episode by Industry & Demographics",
    x = "% earnings change at S = 0.30, -$4/hr cut (95% CV3J CI)",
    y = NULL, color = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), legend.position = "bottom", panel.grid.minor = element_blank())

qwi_pan_plot <- qwi_est %>%
  filter(
    pillar == "qwi_panel_2011_2024",
    specification %in% c(
      "naics111_all_panel_regionFE", "naics111_hispanic_panel_regionFE",
      "naics111_non_hispanic_panel_regionFE", "naics111_less_than_hs_panel_regionFE",
      "naics111_high_school_panel_regionFE",
      "naics111_all_panel_UI_verified_excluded", "naics111_all_panel_UI_verified_covered",
      "naics112_all_panel_regionFE", "naics115_all_panel_regionFE"
    ),
    term == "S_ln_aewr"
  ) %>%
  mutate(
    lbl = case_when(
      specification == "naics111_all_panel_regionFE" ~ "111 Crop: All (17-reg CV3J)",
      specification == "naics111_hispanic_panel_regionFE" ~ "111 Crop: Hispanic",
      specification == "naics111_non_hispanic_panel_regionFE" ~ "111 Crop: Non-Hispanic",
      specification == "naics111_less_than_hs_panel_regionFE" ~ "111 Crop: Less than HS",
      specification == "naics111_high_school_panel_regionFE" ~ "111 Crop: High School",
      specification == "naics111_all_panel_UI_verified_excluded" ~ "111 Crop: UI-Excluded (10 st.)",
      specification == "naics111_all_panel_UI_verified_covered" ~ "111 Crop: UI-Covered (8 st.)",
      specification == "naics112_all_panel_regionFE" ~ "112 Animal: All",
      specification == "naics115_all_panel_regionFE" ~ "115 Support: All"
    )
  ) %>%
  mutate(lbl = factor(lbl, levels = rev(c(
    "111 Crop: All (17-reg CV3J)", "111 Crop: Hispanic", "111 Crop: Non-Hispanic",
    "111 Crop: Less than HS", "111 Crop: High School",
    "111 Crop: UI-Excluded (10 st.)", "111 Crop: UI-Covered (8 st.)",
    "112 Animal: All", "115 Support: All"
  ))))

p_d2 <- ggplot(qwi_pan_plot, aes(x = estimate, y = lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(xmin = low, xmax = high), orientation = "y", width = 0.24, linewidth = 0.75, color = "#006B78") +
  geom_point(size = 2.5, color = "#006B78") +
  labs(
    title = "B. QWI 2011-2024 Panel: S_0810 x ln(AEWR)",
    x = "Log stable earnings slope on S_0810 x ln(AEWR) (95% CV3J CI)",
    y = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", size = 9.5, hjust = 0), panel.grid.minor = element_blank())

save_fig_2p(
  p_d1, p_d2,
  paste0(
    "Notes: Panel A contrasts Census QWI October 2025 episode YoY earnings responses across NAICS 111 (crop), 112 (animal), and 115 (agricultural support / labor contractors).\n",
    "Panel B plots 2011-2024 annual QWI stable-earnings slopes on S_0810 x ln(AEWR) (County + Region x Year FE, 17-region CV3J; pre-trends clean p = 0.31-0.98 on NAICS 111).\n",
    "At a high-H-2A county (S_0810 = 0.30), Panel B bounds 10% AEWR pass-through on county-wide NAICS 111 stable earnings tightly near zero (-0.01% to +0.16%)."
  ),
  "fig_ag_wages_qwi_acs_decomp"
)

# ==============================================================================
# 8. Integrated Markdown Report, Byte-Verified Publish, and SHA-256 Provenance
# ==============================================================================
md_tbl <- function(df) {
  hdr <- paste0("| ", paste(names(df), collapse = " | "), " |")
  sep <- paste0("| ", paste(rep("---", ncol(df)), collapse = " | "), " |")
  rows <- apply(df, 1L, function(r) paste0("| ", paste(as.character(r), collapse = " | "), " |"))
  c(hdr, sep, rows)
}

n115_pl_s <- qwi_est %>% filter(window == "matched_Q4_placebo_EarnS", sample_label == "naics115_hispanic", term == "D")
n115_pl_b <- qwi_est %>% filter(window == "matched_2Q_placebo_EarnBeg", sample_label == "naics115_less_than_hs", term == "D")
n115_hisp_excl <- pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics115_hispanic_UI_verified_excluded", "D")
n115_hisp_cov <- pick_qwi("qwi_episode", "qwi_2025Q4_EarnS", "naics115_hispanic_UI_verified_covered", "D")

rep_lines <- c(
  "# H-2A Program Effects on Agricultural Wages: Four-Pillar Empirical Evidence (2008--2026)",
  "",
  paste0(
    "Generated ", as.character(Sys.time()), ". Standalone post-inspection branch (`code/designs/ag_wages/`). ",
    "All ", length(checks), " structural, independent `1e-10` OLS/WLS spot-check, and 9-file active `policy_2025` hash-invariance checks passed."
  ),
  "",
  "> **Second-look disclosure:** Pillar 1 updates the November 14, 2026 interim `2025Q4--2026Q1` QCEW earnings window ",
  "> in `code/designs/policy_2025` to the complete three-quarter `2025Q4--2026Q2` release (published December 2, 2026) ",
  "> without modifying any frozen `policy_2025` source file, hash, or fixture.",
  "",
  "## 1. Pillar 1 — BLS QCEW Full Three-Quarter Window (2025Q4--2026Q2) & Verified UI Audit",
  "",
  md_tbl(
    qcew_est %>%
      filter(
        window %in% c("interim_2q_2025Q4_2026Q1", "full_3q_2025Q4_2026Q2", "quarter_2025Q4_common_3q",
                      "quarter_2026Q1_common_3q", "quarter_2026Q2_common_3q", "prior_3q_lead_2024Q4_2025Q2"),
        specification %in% c(
          "crop_111_primary", "crop_111_employment_weighted", "crop_111_UI_verified_excluded",
          "crop_111_UI_verified_excluded_no_tx", "crop_111_UI_verified_covered",
          "crop_111_UI_verified_interaction", "animal_112_primary", "ag_support_115_primary",
          "crop_support_1151_primary", "flc_115115_primary", "all_private_10_primary"
        )
      ) %>%
      select(window, specification, term, n, clusters, estimate, se_jackknife, p, pct_at_S03_cut_m4, mde_pct_at_S03_cut_m4) %>%
      mutate(across(where(is.numeric), ~ round(.x, 4)))
  ),
  "",
  "## 2. Pillar 2 — IPUMS CPS-MORG Direct Individual Hourly Wages (2019--2026M10)",
  "",
  md_tbl(
    cps_est %>%
      filter(
        (window == "2022Q1_2026Q3" & term == "treat_log" & weights == "earnwt") |
          window == "2019Q1_2025Q3"
      ) %>%
      select(window, specification, n, clusters, estimate, se_jackknife, p, low, high, mde_80) %>%
      mutate(across(where(is.numeric), ~ round(.x, 4)))
  ),
  "",
  "## 3. Pillar 3 — Expanded Census QWI Demographics & Industry (2007--2026Q1)",
  "",
  paste0(
    "Matched 2016--2024 historical placebos for `NAICS 115 Hispanic (Q4 EarnS)`: ",
    sum(n115_pl_s$p < 0.05, na.rm = TRUE), "/", nrow(n115_pl_s),
    " at $p<0.05$ (range ", fmt_n(min(n115_pl_s$estimate, na.rm = TRUE), 4L), " to ",
    fmt_n(max(n115_pl_s$estimate, na.rm = TRUE), 4L), "). ",
    "For `NAICS 115 Less-than-HS (2Q EarnBeg)`: ",
    sum(n115_pl_b$p < 0.05, na.rm = TRUE), "/", nrow(n115_pl_b),
    " at $p<0.05$ (range ", fmt_n(min(n115_pl_b$estimate, na.rm = TRUE), 4L), " to ",
    fmt_n(max(n115_pl_b$estimate, na.rm = TRUE), 4L), "). ",
    "Verified UI split for `NAICS 115 Hispanic (2025Q4 EarnS)`: UI-excluded = ",
    fmt_n(n115_hisp_excl$estimate, 4L), " (SE ", fmt_n(n115_hisp_excl$se_jackknife, 4L), ", p=", fmt_n(n115_hisp_excl$p, 4L),
    ", n=", n115_hisp_excl$n, ", ", n115_hisp_excl$clusters, " st.) vs. UI-covered = ",
    fmt_n(n115_hisp_cov$estimate, 4L), " (SE ", fmt_n(n115_hisp_cov$se_jackknife, 4L), ", p=", fmt_n(n115_hisp_cov$p, 4L),
    ", n=", n115_hisp_cov$n, ", ", n115_hisp_cov$clusters, " st.)."
  ),
  "",
  md_tbl(
    qwi_est %>%
      filter(
        (pillar == "qwi_episode" & window %in% c("qwi_2025Q4_EarnS", "qwi_2025Q4_2026Q1_EarnBeg") &
           grepl("^naics(111|115)_.*_(primary|UI_verified_excluded|UI_verified_covered)$", specification)) |
          (pillar == "qwi_panel_2011_2024" & grepl("^naics111_.*_(panel_regionFE|UI_verified_excluded|UI_verified_covered)$", specification))
      ) %>%
      select(pillar, window, specification, n, clusters, estimate, se_jackknife, p, pct_at_S03_cut_m4, mde_80) %>%
      mutate(across(where(is.numeric), ~ round(.x, 4)))
  ),
  "",
  "## 4. Pillar 4 — IPUMS USA ACS 1-Year Nativity & Group-Quarters Microdata (2008--2024)",
  "",
  md_tbl(
    acs_est %>%
      filter(grepl("_ln_aewr_stateYearFE_regCV3J$|pooled_recent_vs_settled_interaction", specification)) %>%
      select(specification, term, n, clusters, estimate, se_jackknife, p, low, high, mde_80) %>%
      mutate(across(where(is.numeric), ~ round(.x, 4)))
  ),
  "",
  "## 5. Primary-Text Verified State UI H-2A Coverage Audit",
  "",
  md_tbl(ui_tbl %>% filter(ui_verified != "ambiguous") %>% select(state_fips, ui_verified, ui_contractor, ui_policy_2025_frozen, statute, sunset_clause))
)
writeLines(rep_lines, file.path(out, "ag_wages.md"))

# Write validation ledger
agw_write_csv(bind_rows(checks), out, "ag_wages_validation_checks.csv")

# Byte-verified publish to retained outputs/
destinations <- character()
for (nm in list.files(out, pattern = "\\.csv$")) {
  destinations[nm] <- path_tables("ag_wages", nm)
}
for (nm in c("table_ag_wages_qcew_2026q2.tex", "table_ag_wages_cps_morg.tex", "table_ag_wages_qwi_acs.tex")) {
  destinations[nm] <- path_tables(nm)
}
for (nm in c(
  "fig_ag_wages_qcew_quarters.pdf", "fig_ag_wages_qcew_quarters.png",
  "fig_ag_wages_cps_event.pdf", "fig_ag_wages_cps_event.png",
  "fig_ag_wages_qwi_acs_decomp.pdf", "fig_ag_wages_qwi_acs_decomp.png"
)) {
  destinations[nm] <- path_figures(nm)
}
destinations["ag_wages.md"] <- path_outputs("reports", "ag_wages.md")

pub_records <- list()
for (nm in names(destinations)) {
  src <- file.path(out, nm)
  tgt <- destinations[[nm]]
  stopifnot(file.exists(src))
  dir.create(dirname(tgt), recursive = TRUE, showWarnings = FALSE)
  stopifnot(file.copy(src, tgt, overwrite = TRUE))
  h <- sha256_file(src)
  stopifnot(identical(sha256_file(tgt), h))
  pub_records[[nm]] <- list(
    path = substring(tgt, nchar(path_root()) + 2L),
    sha256 = h,
    bytes = file.info(tgt)$size
  )
}

input_hashes <- setNames(lapply(contract$inputs, function(p) sha256_file(path_root(p))), contract$inputs)
code_files <- c(list.files(AGW_DIR, recursive = TRUE, full.names = TRUE), path_root("scripts/run_ag_wages.sh"))
code_files <- code_files[!file.info(code_files)$isdir]
code_hashes <- setNames(lapply(code_files, sha256_file), substring(code_files, nchar(path_root()) + 2L))

jsonlite::write_json(
  list(
    design = contract$id,
    generated_at = as.character(Sys.time()),
    outcomes_previously_inspected = TRUE,
    second_look_disclosure = contract$second_look_disclosure,
    checks_passed = length(checks),
    tolerance = tol,
    policy_2025_frozen_inputs_verified = n_p25_ok,
    input_hashes = input_hashes,
    code_hashes = code_hashes,
    outputs = pub_records
  ),
  path_outputs("reports", "ag_wages_provenance.json"),
  pretty = TRUE,
  auto_unbox = TRUE
)

cat(sprintf(
  "Stage 05 complete: %d validation checks passed (incl. %d/9 active policy_2025 hashes); published %d byte-verified artifacts\n",
  length(checks), n_p25_ok, length(pub_records)
))
