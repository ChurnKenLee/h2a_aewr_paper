# Purpose: Pillar 2 — IPUMS CPS-MORG (2019-01 to 2026-10) direct individual
# hourly wage analysis of the October 2, 2025 AEWR cut and 2019-2025 continuous
# AEWR pass-through for U.S.-born, U.S.-citizen, and settled domestic farmworkers
# alongside non-agricultural low-wage falsification placebos.

source("code/designs/ag_wages/helpers.R")

out <- agw_work_dir()
cps <- read_parquet(path_int("cps_morg_ag_wages.parquet")) %>%
  mutate(
    state_fips = state_fips(state_fips),
    year = as.integer(year),
    month = as.integer(month),
    qtr = as.integer(qtr),
    year_qtr = sprintf("%dQ%d", year, qtr),
    ym_index = year * 12L + month,
    ln_wage = log(hourly_wage),
    age_sq = age^2,
    female = as.integer(sex == 2L),
    hisp = as.integer(is_hispanic),
    lt_hs = as.integer(less_than_hs),
    post_oct2025 = as.integer((year == 2025L & month >= 10L) | year >= 2026L)
  )
assert_geo_columns(cps, "state_fips")

st_frame <- agw_state_frame()
minwages <- read_parquet(path_int("state_real_minwages.parquet")) %>%
  mutate(
    state_fips = state_fips(state_fips),
    year = as.integer(year),
    ln_ag_min = if_else(
      is.finite(prevailing_ag_min_wage) & prevailing_ag_min_wage > 0,
      log(prevailing_ag_min_wage),
      NA_real_
    )
  ) %>%
  select(state_fips, year, prevailing_ag_min_wage, ln_ag_min)

# Annual AEWR for 2019-2025 (effective April 1 each year) for continuous pre-rule elasticity
aewr_ann <- read_parquet(path_int("aewr_rate_schedule.parquet")) %>%
  mutate(state_fips = state_fips(state_fips)) %>%
  crossing(year = 2019:2025) %>%
  filter(
    effective_start <= as.Date(sprintf("%d-04-01", year)),
    effective_end_exclusive > as.Date(sprintf("%d-04-01", year))
  ) %>%
  group_by(state_fips, year) %>%
  summarise(aewr_apr = unique(aewr), .groups = "drop") %>%
  mutate(ln_aewr = log(aewr_apr))
agw_assert_keys(aewr_ann, c("state_fips", "year"))

# Restrict to 48 contiguous states in st_frame
d_all <- cps %>%
  inner_join(st_frame, by = "state_fips") %>%
  left_join(minwages, by = c("state_fips", "year")) %>%
  left_join(aewr_ann, by = c("state_fips", "year")) %>%
  mutate(
    treat_dollar = post_oct2025 * cut_us,
    treat_log = post_oct2025 * ln_cut_us,
    treat_h2a_dollar = post_oct2025 * cut_h2a
  )

# Summary table of unweighted sample sizes and median wages by subgroup & period
subgroups_def <- list(
  ag_aewr_all = quote(is_aewr_ag_occ & is_private_wage),
  ag_aewr_us_born = quote(is_aewr_ag_occ & is_private_wage & us_born),
  ag_aewr_us_citizen = quote(is_aewr_ag_occ & is_private_wage & us_citizen),
  ag_aewr_settled = quote(is_aewr_ag_occ & is_private_wage & settled_domestic),
  ag_aewr_paidhour = quote(is_aewr_ag_occ & is_private_wage & paidhour == 2L),
  ag_aewr_all_classwkr = quote(is_aewr_ag_occ),
  ag_any_all = quote(is_any_ag & is_private_wage),
  ag_any_us_born = quote(is_any_ag & is_private_wage & us_born),
  ag_any_settled = quote(is_any_ag & is_private_wage & settled_domestic),
  ag_crop_settled = quote(is_any_ag & ind_crop & is_private_wage & settled_domestic),
  ag_animal_settled = quote(is_any_ag & ind_animal & is_private_wage & settled_domestic),
  nonag_lowwage_placebo = quote(low_wage_nonag_placebo & is_private_wage)
)

sample_audit <- bind_rows(lapply(names(subgroups_def), function(nm) {
  sub <- d_all %>% filter(!!subgroups_def[[nm]])
  pre <- sub %>% filter(year >= 2022L, (year < 2025L | (year == 2025L & month <= 9L)))
  post_4q <- sub %>% filter((year == 2025L & month >= 10L) | (year == 2026L & month <= 9L))
  post_all <- sub %>% filter(post_oct2025 == 1L)
  tibble(
    sample_label = nm,
    n_2019_2026 = nrow(sub),
    n_pre_2022_2025Q3 = nrow(pre),
    n_post_2025Q4_2026Q3 = nrow(post_4q),
    n_post_2025Q4_2026M10 = nrow(post_all),
    states_post_4q = n_distinct(post_4q$state_fips),
    med_wage_pre = median(pre$hourly_wage),
    med_wage_post_4q = median(post_4q$hourly_wage)
  )
}))
agw_write_csv(sample_audit, out, "cps_morg_sample_audit.csv")

results <- list()
deletions <- list()

run_cps_fit <- function(df, formula_str, term, spec, weight, window, tau, sample_label) {
  fit_out <- agw_fit_cv3j(
    d = df,
    formula_str = formula_str,
    terms = term,
    cluster_var = "state_fips",
    spec = spec,
    weight = weight,
    pillar = "cps_morg",
    window = window,
    tau = tau,
    sample_label = sample_label
  )
  results[[length(results) + 1L]] <<- fit_out$rows
  if (nrow(fit_out$loo) > 0L) {
    deletions[[length(deletions) + 1L]] <<- fit_out$loo
  }
}

# --- Part A: October 2, 2025 AEWR cut DID (2022Q1-2026Q3 primary window, multi-state regions) ---
# Exact within-former-region identification: state_fips + aewr_region_id^year_qtr FE
# Plus national state_fips + year_qtr FE sensitivity and unweighted / QCEW-matched window sensitivities.
d_win_4q <- d_all %>%
  filter(
    (year >= 2022L & year <= 2025L) | (year == 2026L & month <= 9L),
    multi_state_region
  )
d_win_4q_all48 <- d_all %>%
  filter((year >= 2022L & year <= 2025L) | (year == 2026L & month <= 9L))
d_win_3q_qcew <- d_all %>%
  filter(
    (year >= 2022L & year <= 2025L) | (year == 2026L & month <= 6L),
    multi_state_region
  )
d_win_full <- d_all %>% filter(year >= 2019L, multi_state_region)

controls_rhs <- "age + age_sq + female + hisp + lt_hs + ln_ag_min"

for (nm in names(subgroups_def)) {
  sub_4q <- d_win_4q %>% filter(!!subgroups_def[[nm]])
  # 1. Primary: Log-log elasticity (ln_wage ~ post * ln_cut_us + controls | state + region^yq), EARNWT weighted
  run_cps_fit(
    sub_4q,
    paste0("ln_wage ~ treat_log + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
    "treat_log",
    paste0(nm, "_log_elasticity_regionFE_wt"),
    "earnwt",
    "2022Q1_2026Q3",
    2026L,
    nm
  )
  # 2. Dollar pass-through (hourly_wage ~ post * cut_us + controls | state + region^yq), EARNWT weighted
  run_cps_fit(
    sub_4q,
    paste0("hourly_wage ~ treat_dollar + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
    "treat_dollar",
    paste0(nm, "_dollar_passthrough_regionFE_wt"),
    "earnwt",
    "2022Q1_2026Q3",
    2026L,
    nm
  )
  # 3. Unweighted log-log sensitivity
  run_cps_fit(
    sub_4q,
    paste0("ln_wage ~ treat_log + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
    "treat_log",
    paste0(nm, "_log_elasticity_regionFE_unwt"),
    NULL,
    "2022Q1_2026Q3",
    2026L,
    nm
  )
  # 4. National State + Year-Qtr FE (48 states, higher precision, trades off regional trends)
  sub_48 <- d_win_4q_all48 %>% filter(!!subgroups_def[[nm]])
  run_cps_fit(
    sub_48,
    paste0("ln_wage ~ treat_log + ", controls_rhs, " | state_fips + year_qtr"),
    "treat_log",
    paste0(nm, "_log_elasticity_stateYQ_48st_wt"),
    "earnwt",
    "2022Q1_2026Q3",
    2026L,
    nm
  )
}

# Window sensitivities for core domestic groups (QCEW-matched 2025Q4-2026Q2 & full 2019-2026M10)
for (nm in c("ag_aewr_all", "ag_aewr_us_born", "ag_aewr_settled", "ag_any_settled", "nonag_lowwage_placebo")) {
  run_cps_fit(
    d_win_3q_qcew %>% filter(!!subgroups_def[[nm]]),
    paste0("ln_wage ~ treat_log + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
    "treat_log",
    paste0(nm, "_log_elasticity_qcew_matched_wt"),
    "earnwt",
    "2022Q1_2026Q2",
    2026L,
    nm
  )
  run_cps_fit(
    d_win_full %>% filter(!!subgroups_def[[nm]]),
    paste0("ln_wage ~ treat_log + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
    "treat_log",
    paste0(nm, "_log_elasticity_2019_2026M10_wt"),
    "earnwt",
    "2019Q1_2026M10",
    2026L,
    nm
  )
}

# --- Part B: Quarterly Event Study (2023Q1-2026Q3, ref = 2025Q3) ---
es_quarters <- c(
  "2023Q1", "2023Q2", "2023Q3", "2023Q4",
  "2024Q1", "2024Q2", "2024Q3", "2024Q4",
  "2025Q1", "2025Q2", "2025Q3", "2025Q4",
  "2026Q1", "2026Q2", "2026Q3"
)
es_rows <- list()
for (nm in c("ag_aewr_settled", "ag_aewr_us_born", "ag_any_settled", "nonag_lowwage_placebo")) {
  sub_es <- d_all %>%
    filter(!!subgroups_def[[nm]], year_qtr %in% es_quarters, multi_state_region) %>%
    mutate(yq_idx = match(year_qtr, es_quarters) - match("2025Q3", es_quarters))

  # Compute exact CV3J for every event-time quarter
  for (q_idx in setdiff(sort(unique(sub_es$yq_idx)), 0L)) {
    col_nm <- paste0("ev_", ifelse(q_idx < 0L, paste0("m", abs(q_idx)), paste0("p", q_idx)))
    sub_es[[col_nm]] <- as.numeric(sub_es$yq_idx == q_idx) * sub_es$ln_cut_us
  }
  ev_terms <- setdiff(names(sub_es), names(d_all))
  ev_terms <- ev_terms[startsWith(ev_terms, "ev_")]
  es_form <- paste0(
    "ln_wage ~ ", paste(ev_terms, collapse = " + "), " + ", controls_rhs,
    " | state_fips + aewr_region_id^year_qtr"
  )
  fit_es <- agw_fit_cv3j(
    d = sub_es,
    formula_str = es_form,
    terms = ev_terms,
    cluster_var = "state_fips",
    spec = paste0(nm, "_event_study"),
    weight = "earnwt",
    pillar = "cps_morg_event_study",
    window = "2023Q1_2026Q3",
    tau = 2026L,
    sample_label = nm
  )
  es_rows[[length(es_rows) + 1L]] <- fit_es$rows %>%
    mutate(
      rel_qtr = as.integer(sub("^ev_m", "-", sub("^ev_p", "", term))),
      calendar_qtr = es_quarters[rel_qtr + match("2025Q3", es_quarters)]
    )
}
agw_write_csv(bind_rows(es_rows), out, "cps_morg_event_study.csv")

# --- Part C: Historical Placebo Cutoffs (Oct 2022, Oct 2023, Oct 2024) ---
for (p_yr in c(2023L, 2024L, 2025L)) {
  sub_p <- d_all %>%
    filter(
      (year >= (p_yr - 3L) & year < (p_yr - 1L)) |
        (year == (p_yr - 1L)) |
        (year == p_yr & month <= 9L),
      multi_state_region
    ) %>%
    mutate(
      post_placebo = as.integer((year == (p_yr - 1L) & month >= 10L) | (year == p_yr & month <= 9L)),
      treat_log_p = post_placebo * ln_cut_us
    )
  for (nm in c("ag_aewr_settled", "ag_aewr_us_born", "ag_any_settled")) {
    run_cps_fit(
      sub_p %>% filter(!!subgroups_def[[nm]]),
      paste0("ln_wage ~ treat_log_p + ", controls_rhs, " | state_fips + aewr_region_id^year_qtr"),
      "treat_log_p",
      paste0(nm, "_placebo_oct_", p_yr - 1L),
      "earnwt",
      paste0("placebo_", p_yr),
      p_yr,
      nm
    )
  }
}

# --- Part D: Continuous 2019-2025Q3 AEWR pass-through (State + Year-Qtr FE, 48 states) ---
d_cont <- d_all %>%
  filter((year >= 2019L & year <= 2024L) | (year == 2025L & month <= 9L))
for (nm in c("ag_aewr_all", "ag_aewr_us_born", "ag_aewr_settled", "ag_any_settled", "nonag_lowwage_placebo")) {
  run_cps_fit(
    d_cont %>% filter(!!subgroups_def[[nm]]),
    paste0("ln_wage ~ ln_aewr + ", controls_rhs, " | state_fips + year_qtr"),
    "ln_aewr",
    paste0(nm, "_continuous_2019_2025Q3_ln_aewr"),
    "earnwt",
    "2019Q1_2025Q3",
    2025L,
    nm
  )
}

res_df <- bind_rows(results)
agw_assert_keys(res_df, c("pillar", "window", "tau", "specification", "weights", "term"))
agw_write_csv(res_df, out, "cps_morg_estimates.csv")
agw_write_csv(bind_rows(deletions), out, "cps_morg_deletions.csv")

cat("=== Pillar 2: CPS-MORG Direct Hourly Wage Summary ===\n")
print(
  res_df %>%
    filter(window == "2022Q1_2026Q3", term == "treat_log", weights == "earnwt") %>%
    select(specification, n, clusters, estimate, se_jackknife, p, low, high, mde_80),
  n = 30
)
