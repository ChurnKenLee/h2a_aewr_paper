# Purpose: Pillar 1 — Full 3-quarter BLS QCEW earnings window (2025Q4-2026Q2,
# explicitly labeled as a post-inspection second look updating the Nov 14 interim
# 2025Q4-2026Q1 look), NAICS 112/115/1151/115115/10 diagnostics, verified
# primary-text UI H-2A excluded vs. covered splits + formal interaction test,
# 2016-2024 matched 3-quarter placebos, and 2014-2024 panel intensity UI split.

source("code/designs/ag_wages/helpers.R")

out <- agw_work_dir()
q_raw <- read_parquet(path_int("qcew_county_ag_quarterly_earnings_2026q2.parquet")) %>%
  mutate(
    county_fips = county_fips(county_fips),
    year = as.integer(year),
    qtr = as.integer(qtr),
    industry_code = as.character(industry_code),
    wage = as.numeric(avg_wkly_wage),
    emp = as.numeric(emp),
    disclosed = as.logical(disclosed)
  )
assert_geo_columns(q_raw, "county_fips")

expo <- read_csv(
  path_code("designs", "ag_wages", "sources", "domestic_wage_exposure_frozen.csv"),
  col_types = cols(county_fips = "c", state_fips = "c", cz_id = "c", .default = "d")
) %>%
  mutate(
    county_fips = county_fips(county_fips),
    state_fips = state_fips(state_fips)
  )
agw_assert_keys(expo, "county_fips")

ui <- agw_load_ui(expo$state_fips)
agw_write_csv(ui, out, "ui_h2a_statutes_verified.csv")

# Guard: verify 2026Q2 is genuinely present in the newly acquired vintage.
stopifnot(
  any(q_raw$year == 2026L & q_raw$qtr == 2L & q_raw$industry_code == "111" & q_raw$disclosed)
)

prepare_window <- function(q_ind, target_q, common_fips = NULL, min_emp = 10) {
  d <- agw_complete_yoy_window(q_ind, target_q, min_emp = min_emp) %>%
    inner_join(expo, by = "county_fips")
  if (!is.null(common_fips)) {
    d <- d %>% filter(county_fips %in% common_fips)
  }
  d %>%
    group_by(state_fips) %>%
    filter(n() >= 2L) %>%
    ungroup() %>%
    mutate(
      D = S_winsorized * cut_us,
      D_h2a = S_winsorized * cut_h2a,
      D_cz = S_cz_winsorized * cut_us
    ) %>%
    left_join(ui, by = "state_fips")
}

results <- list()
deletions <- list()
coverage <- list()

record_fit <- function(d, formula_str, terms, spec, weight, window, tau, sample_label) {
  fit_out <- agw_fit_cv3j(
    d = d,
    formula_str = formula_str,
    terms = terms,
    cluster_var = "state_fips",
    spec = spec,
    weight = weight,
    pillar = "qcew_2026q2",
    window = window,
    tau = tau,
    sample_label = sample_label
  )
  results[[length(results) + 1L]] <<- fit_out$rows
  if (nrow(fit_out$loo) > 0L) {
    deletions[[length(deletions) + 1L]] <<- fit_out$loo
  }
}

run_suite <- function(d, series, window, tau = 2026L, full_specs = TRUE, ui_splits = TRUE) {
  coverage[[length(coverage) + 1L]] <<- tibble(
    series = series,
    window = window,
    tau = as.integer(tau),
    counties = nrow(d),
    states = n_distinct(d$state_fips),
    mean_change = if (nrow(d) > 0L) mean(d$change) else NA_real_,
    mean_exposure = if (nrow(d) > 0L) mean(d$S_winsorized) else NA_real_,
    prior_emp = if (nrow(d) > 0L) sum(d$emp_l) else NA_real_,
    n_ui_excl = sum(d$ui_verified == "excluded"),
    states_ui_excl = n_distinct(d$state_fips[d$ui_verified == "excluded"]),
    n_ui_cov = sum(d$ui_verified == "covered"),
    states_ui_cov = n_distinct(d$state_fips[d$ui_verified == "covered"])
  )

  configs <- list(
    list("primary", "change ~ D + S_winsorized | state_fips", "D", NULL),
    list("employment_weighted", "change ~ D + S_winsorized | state_fips", "D", "emp_l"),
    list("cash_dose", "change ~ D_h2a + S_winsorized | state_fips", "D_h2a", NULL),
    list("commuting_zone", "change ~ D_cz + S_cz_winsorized | state_fips", "D_cz", NULL),
    list("no_intensity_control", "change ~ D | state_fips", "D", NULL)
  )
  if (!full_specs) configs <- configs[1L]

  for (cfg in configs) {
    record_fit(d, cfg[[2]], cfg[[3]], paste0(series, "_", cfg[[1]]), cfg[[4]], window, tau, series)
  }

  if (ui_splits) {
    for (grp in c("excluded", "covered", "ambiguous")) {
      record_fit(
        filter(d, ui_verified == grp),
        "change ~ D + S_winsorized | state_fips",
        "D",
        paste0(series, "_UI_verified_", grp),
        NULL,
        window,
        tau,
        paste0(series, "_UI_", grp)
      )
      record_fit(
        filter(d, ui_verified == grp),
        "change ~ D + S_winsorized | state_fips",
        "D",
        paste0(series, "_UI_verified_", grp, "_empw"),
        "emp_l",
        window,
        tau,
        paste0(series, "_UI_", grp)
      )
    }
    # Sensitivity dropping TX (3306(c)(19) statutory drafting reference quirk)
    record_fit(
      filter(d, ui_verified_no_tx == "excluded"),
      "change ~ D + S_winsorized | state_fips",
      "D",
      paste0(series, "_UI_verified_excluded_no_tx"),
      NULL,
      window,
      tau,
      paste0(series, "_UI_excluded_no_tx")
    )
    # Original frozen 5-state policy_2025 split for direct comparability
    for (grp in c("excluded", "covered")) {
      record_fit(
        filter(d, ui_policy_2025_frozen == grp),
        "change ~ D + S_winsorized | state_fips",
        "D",
        paste0(series, "_UI_frozen5_", grp),
        NULL,
        window,
        tau,
        paste0(series, "_UI_frozen5_", grp)
      )
    }
    # Formal difference-in-differences interaction test on the 18 verified states:
    # Does QCEW wage drop differ systematically between UI-covered and UI-excluded states?
    d_ver <- d %>%
      filter(ui_verified %in% c("excluded", "covered")) %>%
      mutate(
        is_cov = as.integer(ui_verified == "covered"),
        D_x_cov = D * is_cov,
        S_x_cov = S_winsorized * is_cov
      )
    record_fit(
      d_ver,
      "change ~ D + D_x_cov + S_winsorized + S_x_cov | state_fips",
      c("D", "D_x_cov"),
      paste0(series, "_UI_verified_interaction"),
      NULL,
      window,
      tau,
      paste0(series, "_UI_verified_18st")
    )
  }
}

# --- Target windows (explicit post-inspection second look updating Nov 14 interim) ---
windows <- list(
  full_3q_2025Q4_2026Q2 = tibble(year = c(2025L, 2026L, 2026L), qtr = c(4L, 1L, 2L)),
  interim_2q_2025Q4_2026Q1 = tibble(year = c(2025L, 2026L), qtr = c(4L, 1L)),
  quarter_2025Q4 = tibble(year = 2025L, qtr = 4L),
  quarter_2026Q1 = tibble(year = 2026L, qtr = 1L),
  quarter_2026Q2 = tibble(year = 2026L, qtr = 2L)
)

industries <- c(
  "111" = "crop_111",
  "112" = "animal_112",
  "115" = "ag_support_115",
  "1151" = "crop_support_1151",
  "115115" = "flc_115115",
  "10" = "all_private_10"
)

for (wname in names(windows)) {
  for (ind_code in names(industries)) {
    series <- industries[[ind_code]]
    q_ind <- filter(q_raw, industry_code == ind_code)
    d_w <- prepare_window(q_ind, windows[[wname]])
    is_crop_main <- (ind_code == "111") && (wname %in% c("full_3q_2025Q4_2026Q2", "interim_2q_2025Q4_2026Q1"))
    is_crop_qtr <- (ind_code == "111") && startsWith(wname, "quarter_")
    is_115_full <- (ind_code == "115") && (wname == "full_3q_2025Q4_2026Q2")
    run_suite(
      d_w,
      series = series,
      window = wname,
      tau = 2026L,
      full_specs = is_crop_main || is_115_full,
      ui_splits = is_crop_main || is_crop_qtr || is_115_full
    )
  }
}

# Common-sample 3-quarter crop counties evaluated quarter by quarter
q_111 <- filter(q_raw, industry_code == "111")
common_3q_fips <- prepare_window(q_111, windows[["full_3q_2025Q4_2026Q2"]])$county_fips
for (wname in c("quarter_2025Q4", "quarter_2026Q1", "quarter_2026Q2")) {
  d_c <- prepare_window(q_111, windows[[wname]], common_fips = common_3q_fips)
  run_suite(d_c, "crop_111", paste0(wname, "_common_3q"), tau = 2026L, full_specs = FALSE, ui_splits = TRUE)
}

# Prior-window lead (2024Q4-2025Q2) on NAICS 111 & 115
lead_3q <- tibble(year = c(2024L, 2025L, 2025L), qtr = c(4L, 1L, 2L))
run_suite(prepare_window(q_111, lead_3q), "crop_111", "prior_3q_lead_2024Q4_2025Q2", tau = 2025L, full_specs = TRUE, ui_splits = TRUE)
run_suite(prepare_window(filter(q_raw, industry_code == "115"), lead_3q), "ag_support_115", "prior_3q_lead_2024Q4_2025Q2", tau = 2025L, full_specs = FALSE, ui_splits = FALSE)

# Matched 3-quarter historical placebos (tau = 2016..2024) on crop_111 (+ UI splits) and ag_support_115
for (tau in 2016:2024) {
  tw <- tibble(year = c(tau - 1L, tau, tau), qtr = c(4L, 1L, 2L))
  d_p111 <- prepare_window(q_111, tw)
  run_suite(d_p111, "crop_111", "matched_3q_placebo", tau = tau, full_specs = FALSE, ui_splits = TRUE)
  d_p115 <- prepare_window(filter(q_raw, industry_code == "115"), tw)
  run_suite(d_p115, "ag_support_115", "matched_3q_placebo", tau = tau, full_specs = FALSE, ui_splits = FALSE)
}

# --- Annual 2014-2024 QCEW panel intensity design (S_0810 x ln_aewr) by verified UI status ---
panel_frame <- agw_build_county_intensity_frame() %>%
  filter(year >= 2014L, year <= 2024L) %>%
  left_join(ui, by = "state_fips")

qcew_ann_111 <- q_111 %>%
  filter(year >= 2014L, year <= 2024L, disclosed, emp >= 10, is.finite(wage), wage > 0) %>%
  group_by(county_fips, year) %>%
  summarise(
    ann_wage = weighted.mean(wage, w = emp),
    ann_emp = mean(emp),
    n_qtr = n(),
    .groups = "drop"
  ) %>%
  filter(n_qtr == 4L) %>%
  inner_join(panel_frame, by = c("county_fips", "year")) %>%
  mutate(
    ln_wage = log(ann_wage),
    S_ln_aewr = S_0810 * ln_aewr
  )

panel_groups <- list(
  list("all_48_states", qcew_ann_111),
  list("UI_verified_excluded", filter(qcew_ann_111, ui_verified == "excluded")),
  list("UI_verified_covered", filter(qcew_ann_111, ui_verified == "covered")),
  list("UI_verified_ambiguous", filter(qcew_ann_111, ui_verified == "ambiguous"))
)
for (pg in panel_groups) {
  cl_var <- if (pg[[1]] == "all_48_states") "aewr_region_id" else "state_fips"
  fit_p <- agw_fit_cv3j(
    d = pg[[2]],
    formula_str = "ln_wage ~ S_ln_aewr | county_fips + aewr_region_id^year",
    terms = "S_ln_aewr",
    cluster_var = cl_var,
    spec = paste0("panel_2014_2024_crop111_", pg[[1]]),
    weight = NULL,
    pillar = "qcew_panel_2014_2024",
    window = "annual_2014_2024",
    tau = 2024L,
    sample_label = pg[[1]]
  )
  results[[length(results) + 1L]] <- fit_p$rows
  if (nrow(fit_p$loo) > 0L) deletions[[length(deletions) + 1L]] <- fit_p$loo
}

# Add interpretable percentage effect at S=0.30, cut=-$4/hr (D = -1.2) matching policy_2025
res_df <- bind_rows(results) %>%
  mutate(
    pct_at_S03_cut_m4 = if_else(
      term %in% c("D", "D_h2a", "D_cz"),
      100 * expm1(-1.2 * estimate),
      NA_real_
    ),
    pct_low = if_else(
      term %in% c("D", "D_h2a", "D_cz"),
      100 * expm1(-1.2 * high),
      NA_real_
    ),
    pct_high = if_else(
      term %in% c("D", "D_h2a", "D_cz"),
      100 * expm1(-1.2 * low),
      NA_real_
    ),
    mde_pct_at_S03_cut_m4 = if_else(
      term %in% c("D", "D_h2a", "D_cz"),
      100 * abs(expm1(-1.2 * mde_80)),
      NA_real_
    )
  )

agw_assert_keys(res_df, c("pillar", "window", "tau", "specification", "weights", "term"))
agw_write_csv(res_df, out, "qcew_2026q2_estimates.csv")
agw_write_csv(bind_rows(deletions), out, "qcew_2026q2_deletions.csv")
agw_write_csv(bind_rows(coverage), out, "qcew_2026q2_coverage.csv")

# Also record NAICS suppression audit for 2025Q4-2026Q2
supp_audit <- q_raw %>%
  filter((year == 2025L & qtr == 4L) | (year == 2026L & qtr %in% 1:2)) %>%
  group_by(industry_code, year, qtr) %>%
  summarise(
    total_records = n(),
    disclosed_records = sum(disclosed),
    disclosed_emp_ge10 = sum(disclosed & is.finite(emp) & emp >= 10),
    suppression_share = 1 - mean(disclosed),
    total_emp = sum(emp[disclosed], na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(industry_code, year, qtr)
agw_write_csv(supp_audit, out, "qcew_2026q2_suppression_audit.csv")

cat("=== Pillar 1: QCEW 2025Q4-2026Q2 Headline Summary ===\n")
print(
  res_df %>%
    filter(
      window %in% c("full_3q_2025Q4_2026Q2", "interim_2q_2025Q4_2026Q1", "quarter_2025Q4", "quarter_2026Q1", "quarter_2026Q2", "prior_3q_lead_2024Q4_2025Q2"),
      specification %in% c(
        "crop_111_primary", "crop_111_employment_weighted", "crop_111_UI_verified_excluded",
        "crop_111_UI_verified_excluded_no_tx", "crop_111_UI_verified_covered",
        "crop_111_UI_verified_interaction", "animal_112_primary", "ag_support_115_primary",
        "crop_support_1151_primary", "flc_115115_primary", "all_private_10_primary"
      )
    ) %>%
    select(window, specification, term, n, clusters, estimate, se_jackknife, p, pct_at_S03_cut_m4, mde_pct_at_S03_cut_m4),
  n = 60
)
