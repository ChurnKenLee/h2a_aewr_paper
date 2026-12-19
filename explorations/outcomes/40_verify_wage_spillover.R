# Purpose: Exploratory, post-inspection verification of the domestic wage
# spillover evidence retained in code/designs/ag_wages. It first reproduces two
# retained estimates, then runs checks the retained branch does not contain:
#   A. QWI NAICS 115 Hispanic stable earnings: the same specification in each
#      pre-rule quarter of 2024 and 2025; narrower industries from the new QWI
#      pull (1151 crop support against 1152 animal support, and others); and
#      employment, hires and hire earnings in the same cells.
#   B. ACS 2011-2024: a direct test of the gap between settled non-citizen and
#      citizen farmworkers, and next year's AEWR as a lead.
# Inputs (read only): qwi_county_ag_demographics_earnings.parquet,
#   data/intermediate/outcomes/qwi_crop_industries_county_quarter.parquet,
#   acs_ag_wages_nativity_micro.parquet, county_year_panel.parquet,
#   code/designs/ag_wages/sources/domestic_wage_exposure_frozen.csv,
#   outputs/tables/ag_wages/{qwi_demographics,acs_nativity}_estimates.csv.
# Outputs: explorations/outcomes/ledger_verify_wage_spillover.csv.
# helpers.R of the ag_wages branch is sourced read-only for its fit, window and
# frame functions; no file of that branch is written.
source("code/designs/ag_wages/helpers.R")

results <- list()
fit <- function(d, formula_str, terms, cluster_var, spec, weight = NULL, part = "", window = "") {
  rows <- agw_fit_cv3j(d, formula_str, terms, cluster_var, spec = spec, weight = weight,
    pillar = part, window = window)$rows
  results[[length(results) + 1L]] <<- rows
  rows
}

# ---- Part A: QWI ------------------------------------------------------------
expo <- read_csv(path_code("designs", "ag_wages", "sources", "domestic_wage_exposure_frozen.csv"),
  col_types = cols(county_fips = "c", state_fips = "c", cz_id = "c", .default = "d"))
episode <- function(q, target_q) {
  agw_complete_yoy_window(q, target_q, min_emp = 10) %>% inner_join(expo, by = "county_fips") %>%
    group_by(state_fips) %>% filter(n() >= 2L) %>% ungroup() %>% mutate(D = S_winsorized * cut_us)
}
spec_formula <- "change ~ D + S_winsorized | state_fips"

canon <- read_parquet(path_int("qwi_county_ag_demographics_earnings.parquet")) %>%
  mutate(year = as.integer(year), qtr = as.integer(qtr))
canon_earns <- function(ind, slice) canon %>% filter(industry_code == ind, slice_value == slice) %>%
  transmute(county_fips, year, qtr, wage = as.numeric(qwi_stable_monthly_earnings),
    emp = as.numeric(qwi_stable_employment), disclosed = qwi_stable_monthly_earnings_status == 1L)

# A0. Harness: reproduce the retained NAICS 115 Hispanic 2025Q4 estimate.
ref <- read_csv(file.path("outputs", "tables", "ag_wages", "qwi_demographics_estimates.csv"), show_col_types = FALSE) %>%
  filter(specification == "naics115_hispanic_primary", window == "qwi_2025Q4_EarnS", term == "D")
h <- fit(episode(canon_earns("115", "hispanic"), tibble(year = 2025L, qtr = 4L)), spec_formula, "D", "state_fips",
  "naics115_hispanic_EarnS", part = "A0_harness", window = "2025Q4")
stopifnot(nrow(ref) == 1, h$n == ref$n, abs(h$estimate - ref$estimate) < 1e-8)
cat(sprintf("QWI harness passed: %.4f (n = %d, %d states)\n", h$estimate, h$n, h$clusters))

# A1. The same specification for every quarter from 2024Q1. Quarters through
# 2025Q3 ended before the rule took effect on 2025-10-02.
for (slice in c("hispanic", "all", "less_than_hs", "high_school", "non_hispanic")) {
  for (yq in list(c(2024, 1), c(2024, 2), c(2024, 3), c(2024, 4), c(2025, 1), c(2025, 2), c(2025, 3), c(2025, 4))) {
    fit(episode(canon_earns("115", slice), tibble(year = as.integer(yq[1]), qtr = as.integer(yq[2]))), spec_formula, "D",
      "state_fips", paste0("naics115_", slice, "_EarnS"), part = "A1_quarter_path", window = sprintf("%dQ%d", yq[1], yq[2]))
  }
}

# A2. Narrower industries and other outcomes from the new pull (2010Q1-2026Q1).
new <- read_parquet(file.path("data", "intermediate", "outcomes", "qwi_crop_industries_county_quarter.parquet")) %>%
  filter(year >= 2023L)
new_series <- function(ind, slice, value, status = NULL) {
  d <- new %>% filter(industry_code == ind, slice_value == slice)
  d %>% transmute(county_fips, year, qtr, wage = .data[[value]], emp = qwi_EmpS,
    disclosed = if (is.null(status)) is.finite(.data[[value]]) else .data[[status]] == 1L)
}
p <- fit(episode(new_series("115", "hispanic", "qwi_EarnS", "qwi_sEarnS_status"), tibble(year = 2025L, qtr = 4L)),
  spec_formula, "D", "state_fips", "naics115_hispanic_EarnS_new_pull", part = "A2_industries", window = "2025Q4")
stopifnot(abs(p$estimate - h$estimate) < 1e-8)
for (ind in c("1151", "1152", "111", "1112", "1113", "1114", "112")) for (slice in c("hispanic", "all")) {
  fit(episode(new_series(ind, slice, "qwi_EarnS", "qwi_sEarnS_status"), tibble(year = 2025L, qtr = 4L)),
    spec_formula, "D", "state_fips", paste0("naics", ind, "_", slice, "_EarnS"), part = "A2_industries", window = "2025Q4")
}
# Other outcomes in NAICS 115 Hispanic cells, 2025Q4 over 2024Q4.
others <- list(c("qwi_EmpS", "qwi_sEmpS_status"), c("qwi_Emp", "qwi_sEmp_status"), c("qwi_HirA", "qwi_sHirA_status"),
  c("qwi_EarnHirAS", "qwi_sEarnHirAS_status"), c("qwi_EarnBeg", "qwi_sEarnBeg_status"), c("qwi_Payroll", "qwi_sPayroll_status"))
for (o in others) for (slice in c("hispanic", "all")) {
  fit(episode(new_series("115", slice, o[1], o[2]), tibble(year = 2025L, qtr = 4L)), spec_formula, "D", "state_fips",
    paste0("naics115_", slice, "_", sub("qwi_", "", o[1])), part = "A2_other_outcomes", window = "2025Q4")
}

# ---- Part B: ACS ------------------------------------------------------------
acs <- read_parquet(path_int("acs_ag_wages_nativity_micro.parquet")) %>%
  mutate(state_fips = state_fips(state_fips), year = as.integer(year), ln_wage = log(hourly_wage), age_sq = age^2,
    female = as.integer(sex == 2L), hisp = as.integer(is_hispanic), lt_hs = as.integer(less_than_hs),
    us_citizen_hh = us_citizen & in_household, settled_noncitizen_hh = settled_domestic_hh & !us_citizen)
county_frame <- agw_build_county_intensity_frame()
state_yr <- county_frame %>% filter(year >= 2008L, year <= 2025L) %>% group_by(state_fips, year, aewr_region_id) %>%
  summarise(aewr = unique(aewr), prevailing_ag_min_wage = unique(prevailing_ag_min_wage), .groups = "drop") %>%
  mutate(ln_aewr = if_else(is.finite(aewr) & aewr > 0, log(aewr), NA_real_),
    ln_ag_min = if_else(is.finite(prevailing_ag_min_wage) & prevailing_ag_min_wage > 0, log(prevailing_ag_min_wage), NA_real_))
agw_assert_keys(state_yr, c("state_fips", "year"))
# Next year's AEWR. It is set from the Farm Labor Survey wage of the current
# year, so a loading on it is co-movement with regional farm wages, not an
# effect of the floor.
state_yr <- state_yr %>% left_join(state_yr %>% transmute(state_fips, year = year - 1L, ln_aewr_lead = ln_aewr), by = c("state_fips", "year"))
d_acs <- acs %>% inner_join(state_yr, by = c("state_fips", "year")) %>%
  filter(hourly_wage >= 2.0, hourly_wage <= 150.0, year >= 2011L, year <= 2024L)
ctrl <- "age + age_sq + female + hisp + lt_hs + ln_ag_min"

ref_acs <- read_csv(file.path("outputs", "tables", "ag_wages", "acs_nativity_estimates.csv"), show_col_types = FALSE) %>%
  filter(specification == "settled_noncitizen_hh_ln_aewr_stateYearFE_regCV3J", term == "ln_aewr")
b0 <- fit(filter(d_acs, settled_noncitizen_hh), paste0("ln_wage ~ ln_aewr + ", ctrl, " | state_fips + year"), "ln_aewr",
  "aewr_region_id", "settled_noncitizen", weight = "perwt", part = "B0_harness", window = "2011_2024")
stopifnot(nrow(ref_acs) == 1, b0$n == ref_acs$n, abs(b0$estimate - ref_acs$estimate) < 1e-8)
cat(sprintf("ACS harness passed: %.4f (n = %d)\n", b0$estimate, b0$n))
fit(filter(d_acs, us_citizen_hh), paste0("ln_wage ~ ln_aewr + ", ctrl, " | state_fips + year"), "ln_aewr",
  "aewr_region_id", "us_citizen", weight = "perwt", part = "B0_harness", window = "2011_2024")

# B1. The gap itself: a fully interacted model on the two groups together, so
# the interaction equals the difference between the two separate estimates.
both <- d_acs %>% filter(us_citizen_hh | settled_noncitizen_hh) %>% mutate(noncit = as.integer(settled_noncitizen_hh))
fit(both, paste0("ln_wage ~ ln_aewr + ln_aewr:noncit + (", ctrl, ") + (", ctrl, "):noncit | state_fips^noncit + year^noncit"),
  c("ln_aewr", "ln_aewr:noncit"), "aewr_region_id", "noncitizen_minus_citizen", weight = "perwt", part = "B1_gap", window = "2011_2024")

# B2. Next year's AEWR beside this year's, by group.
for (g in c("settled_noncitizen_hh", "us_citizen_hh")) {
  fit(d_acs[d_acs[[g]], ], paste0("ln_wage ~ ln_aewr + ln_aewr_lead + ", ctrl, " | state_fips + year"),
    c("ln_aewr", "ln_aewr_lead"), "aewr_region_id", sub("_hh", "", g), weight = "perwt", part = "B2_lead", window = "2011_2024")
}

res <- bind_rows(results) %>% select(part = pillar, window, specification, term, status, n, clusters, estimate, se_jackknife, low, high, p)
write_csv(res, file.path("explorations", "outcomes", "ledger_verify_wage_spillover.csv"))
options(width = 200)
print(as.data.frame(res %>% mutate(across(c(estimate, se_jackknife, low, high, p), ~ round(.x, 4)))), row.names = FALSE)
