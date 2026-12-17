# Purpose: Pillar 3 — Expanded Census QWI (2007-2026Q1) county-quarter earnings
# by ethnicity (Hispanic vs. Non-Hispanic) and education (Less than HS vs. High
# School) across NAICS 111, 112, and 115:
#   Part A: October 2025 AEWR cut episode — 2025Q4 stable earnings (EarnS, 48 states)
#           and 2025Q4-2026Q1 beginning-of-quarter earnings (EarnBeg, 47-48 states),
#           with verified UI-excluded vs. UI-covered splits and 2016-2024 placebos.
#   Part B: 2011-2024 county intensity x ln(AEWR) panel (County + Region x Year FE,
#           17-region CV3J) with 2008-2010 joint pre-trends and verified UI splits.

source("code/designs/ag_wages/helpers.R")

out <- agw_work_dir()
qwi_raw <- read_parquet(path_int("qwi_county_ag_demographics_earnings.parquet")) %>%
  mutate(
    county_fips = county_fips(county_fips),
    state_fips = state_fips(state_fips),
    year = as.integer(year),
    qtr = as.integer(qtr),
    industry_code = as.character(industry_code),
    slice_value = as.character(slice_value)
  )
assert_geo_columns(qwi_raw, c("county_fips", "state_fips"))

expo <- read_csv(
  path_code("designs", "ag_wages", "sources", "domestic_wage_exposure_frozen.csv"),
  col_types = cols(county_fips = "c", state_fips = "c", cz_id = "c", .default = "d")
) %>%
  mutate(
    county_fips = county_fips(county_fips),
    state_fips = state_fips(state_fips)
  )
ui <- agw_load_ui(expo$state_fips)

results <- list()
deletions <- list()
coverage <- list()

record_fit <- function(d, formula_str, terms, cluster_var, spec, weight, pillar, window, tau, sample_label) {
  fit_out <- agw_fit_cv3j(
    d = d,
    formula_str = formula_str,
    terms = terms,
    cluster_var = cluster_var,
    spec = spec,
    weight = weight,
    pillar = pillar,
    window = window,
    tau = tau,
    sample_label = sample_label
  )
  results[[length(results) + 1L]] <<- fit_out$rows
  if (nrow(fit_out$loo) > 0L) {
    deletions[[length(deletions) + 1L]] <<- fit_out$loo
  }
}

# ==============================================================================
# PART A: October 2025 AEWR Cut Episode in QWI (2025Q4 EarnS & 2025Q4-2026Q1 EarnBeg)
# ==============================================================================
prepare_qwi_episode <- function(q_sub, target_q, measure = c("EarnS", "EarnBeg")) {
  measure <- match.arg(measure)
  q_fmt <- if (measure == "EarnS") {
    q_sub %>%
      transmute(
        county_fips, year, qtr,
        wage = as.numeric(qwi_stable_monthly_earnings),
        emp = as.numeric(qwi_stable_employment),
        disclosed = qwi_stable_monthly_earnings_status == 1L
      )
  } else {
    q_sub %>%
      transmute(
        county_fips, year, qtr,
        wage = as.numeric(qwi_beg_monthly_earnings),
        emp = as.numeric(qwi_beg_employment),
        disclosed = qwi_beg_monthly_earnings_status == 1L
      )
  }
  agw_complete_yoy_window(q_fmt, target_q, min_emp = 10) %>%
    inner_join(expo, by = "county_fips") %>%
    group_by(state_fips) %>%
    filter(n() >= 2L) %>%
    ungroup() %>%
    mutate(D = S_winsorized * cut_us) %>%
    left_join(ui, by = "state_fips")
}

slices <- c("all", "hispanic", "non_hispanic", "less_than_hs", "high_school")
industries <- c("111", "112", "115")

ep_targets <- list(
  qwi_2025Q4_EarnS = list(q = tibble(year = 2025L, qtr = 4L), m = "EarnS", tau = 2026L),
  qwi_2025Q4_2026Q1_EarnBeg = list(q = tibble(year = c(2025L, 2026L), qtr = c(4L, 1L)), m = "EarnBeg", tau = 2026L),
  qwi_2025Q4_EarnBeg = list(q = tibble(year = 2025L, qtr = 4L), m = "EarnBeg", tau = 2026L),
  qwi_2026Q1_EarnBeg = list(q = tibble(year = 2026L, qtr = 1L), m = "EarnBeg", tau = 2026L),
  qwi_2024Q4_lead_EarnS = list(q = tibble(year = 2024L, qtr = 4L), m = "EarnS", tau = 2025L),
  qwi_2024Q4_2025Q1_lead_EarnBeg = list(q = tibble(year = c(2024L, 2025L), qtr = c(4L, 1L)), m = "EarnBeg", tau = 2025L)
)

for (ename in names(ep_targets)) {
  cfg <- ep_targets[[ename]]
  for (ind in industries) {
    for (sl in slices) {
      q_sub <- qwi_raw %>% filter(industry_code == ind, slice_value == sl)
      d_ep <- prepare_qwi_episode(q_sub, cfg$q, cfg$m)
      lbl <- paste0("naics", ind, "_", sl)
      coverage[[length(coverage) + 1L]] <- tibble(
        window = ename,
        industry_code = ind,
        slice_value = sl,
        counties = nrow(d_ep),
        states = n_distinct(d_ep$state_fips),
        mean_change = if (nrow(d_ep) > 0L) mean(d_ep$change) else NA_real_
      )
      record_fit(
        d_ep,
        "change ~ D + S_winsorized | state_fips",
        "D",
        "state_fips",
        paste0(lbl, "_primary"),
        NULL,
        "qwi_episode",
        ename,
        cfg$tau,
        lbl
      )
      # UI verified splits for NAICS 111 and NAICS 115 main windows
      if (ind %in% c("111", "115") && ename %in% c("qwi_2025Q4_EarnS", "qwi_2025Q4_2026Q1_EarnBeg")) {
        record_fit(
          d_ep,
          "change ~ D + S_winsorized | state_fips",
          "D",
          "state_fips",
          paste0(lbl, "_empw"),
          "emp_l",
          "qwi_episode",
          ename,
          cfg$tau,
          lbl
        )
        for (grp in c("excluded", "covered")) {
          record_fit(
            filter(d_ep, ui_verified == grp),
            "change ~ D + S_winsorized | state_fips",
            "D",
            "state_fips",
            paste0(lbl, "_UI_verified_", grp),
            NULL,
            "qwi_episode",
            ename,
            cfg$tau,
            paste0(lbl, "_UI_", grp)
          )
        }
      }
    }
  }
}

# Matched 2016-2024 historical placebos on NAICS 111 and NAICS 115 across all 5 slices (Q4 EarnS & Q4-Q1 EarnBeg)
for (ind_p in c("111", "115")) {
  for (sl in slices) {
    q_sub <- qwi_raw %>% filter(industry_code == ind_p, slice_value == sl)
    lbl <- paste0("naics", ind_p, "_", sl)
    for (tau in 2016:2024) {
      d_p_s <- prepare_qwi_episode(q_sub, tibble(year = tau - 1L, qtr = 4L), "EarnS")
      record_fit(
        d_p_s,
        "change ~ D + S_winsorized | state_fips",
        "D",
        "state_fips",
        paste0(lbl, "_placebo_Q4_EarnS"),
        NULL,
        "qwi_episode",
        "matched_Q4_placebo_EarnS",
        tau,
        lbl
      )
      d_p_b <- prepare_qwi_episode(q_sub, tibble(year = c(tau - 1L, tau), qtr = c(4L, 1L)), "EarnBeg")
      record_fit(
        d_p_b,
        "change ~ D + S_winsorized | state_fips",
        "D",
        "state_fips",
        paste0(lbl, "_placebo_2Q_EarnBeg"),
        NULL,
        "qwi_episode",
        "matched_2Q_placebo_EarnBeg",
        tau,
        lbl
      )
    }
  }
}

# ==============================================================================
# PART B: 2011-2024 Panel Intensity x ln(AEWR) by Demographic Slice & Verified UI
# ==============================================================================
panel_frame <- agw_build_county_intensity_frame() %>%
  filter(year >= 2008L, year <= 2024L) %>%
  left_join(ui, by = "state_fips")

qwi_ann <- qwi_raw %>%
  filter(
    year >= 2008L, year <= 2024L,
    qwi_stable_monthly_earnings_status == 1L,
    is.finite(qwi_stable_monthly_earnings),
    qwi_stable_monthly_earnings > 0,
    is.finite(qwi_stable_employment),
    qwi_stable_employment >= 10
  ) %>%
  group_by(county_fips, year, industry_code, slice_value) %>%
  summarise(
    ann_earns = weighted.mean(qwi_stable_monthly_earnings, w = qwi_stable_employment),
    ann_emp = mean(qwi_stable_employment),
    n_qtr = n(),
    .groups = "drop"
  ) %>%
  filter(n_qtr >= 3L) %>%
  inner_join(panel_frame, by = c("county_fips", "year")) %>%
  mutate(
    ln_earns = log(ann_earns),
    S_ln_aewr = S_0810 * ln_aewr,
    S_ln_agmin = S_0810 * ln_ag_min_wage
  )

pretrend_rows <- list()

for (ind in industries) {
  for (sl in slices) {
    d_p <- qwi_ann %>% filter(industry_code == ind, slice_value == sl, year >= 2011L, year <= 2024L)
    lbl <- paste0("naics", ind, "_", sl)
    # 1. Primary: County + Region x Year FE (17-region CV3J)
    record_fit(
      d_p,
      "ln_earns ~ S_ln_aewr | county_fips + aewr_region_id^year",
      "S_ln_aewr",
      "aewr_region_id",
      paste0(lbl, "_panel_regionFE"),
      NULL,
      "qwi_panel_2011_2024",
      "annual_2011_2024",
      2024L,
      lbl
    )
    # 2. With state agricultural min-wage interaction control + State x Year FE
    record_fit(
      d_p,
      "ln_earns ~ S_ln_aewr | county_fips + state_fips^year",
      "S_ln_aewr",
      "aewr_region_id",
      paste0(lbl, "_panel_stateFE"),
      NULL,
      "qwi_panel_2011_2024",
      "annual_2011_2024",
      2024L,
      lbl
    )
    # 3. 2008-2010 vs 2011 pre-trend check (S_0810 x year indicators, ref = 2011)
    d_pre <- qwi_ann %>%
      filter(industry_code == ind, slice_value == sl, year >= 2008L, year <= 2014L) %>%
      mutate(
        S_y2008 = S_0810 * as.integer(year == 2008L),
        S_y2009 = S_0810 * as.integer(year == 2009L),
        S_y2010 = S_0810 * as.integer(year == 2010L)
      )
    m_pre <- tryCatch(
      feols(ln_earns ~ S_y2008 + S_y2009 + S_y2010 | county_fips + aewr_region_id^year,
            data = d_pre, vcov = ~aewr_region_id),
      error = function(e) NULL
    )
    w_pre <- if (!is.null(m_pre)) {
      tryCatch(wald(m_pre, keep = "^S_y20"), error = function(e) NULL)
    } else {
      NULL
    }
    pretrend_rows[[length(pretrend_rows) + 1L]] <- tibble(
      industry_code = ind,
      slice_value = sl,
      n_2008_2014 = if (!is.null(m_pre)) as.integer(nobs(m_pre)) else 0L,
      beta_2008 = if (!is.null(m_pre)) unname(coef(m_pre)["S_y2008"]) else NA_real_,
      beta_2009 = if (!is.null(m_pre)) unname(coef(m_pre)["S_y2009"]) else NA_real_,
      beta_2010 = if (!is.null(m_pre)) unname(coef(m_pre)["S_y2010"]) else NA_real_,
      wald_stat = if (!is.null(w_pre)) as.numeric(w_pre$stat) else NA_real_,
      wald_p = if (!is.null(w_pre)) as.numeric(w_pre$p) else NA_real_
    )

    # 4. Verified UI-excluded vs UI-covered split on NAICS 111
    if (ind == "111") {
      for (grp in c("excluded", "covered", "ambiguous")) {
        record_fit(
          filter(d_p, ui_verified == grp),
          "ln_earns ~ S_ln_aewr | county_fips + aewr_region_id^year",
          "S_ln_aewr",
          "state_fips",
          paste0(lbl, "_panel_UI_verified_", grp),
          NULL,
          "qwi_panel_2011_2024",
          "annual_2011_2024",
          2024L,
          paste0(lbl, "_UI_", grp)
        )
      }
      # Formal UI interaction on 18 verified states in 2011-2024 QWI panel
      d_p_ver <- d_p %>%
        filter(ui_verified %in% c("excluded", "covered")) %>%
        mutate(S_ln_aewr_x_cov = S_ln_aewr * as.integer(ui_verified == "covered"))
      record_fit(
        d_p_ver,
        "ln_earns ~ S_ln_aewr + S_ln_aewr_x_cov | county_fips + aewr_region_id^year",
        c("S_ln_aewr", "S_ln_aewr_x_cov"),
        "state_fips",
        paste0(lbl, "_panel_UI_verified_interaction"),
        NULL,
        "qwi_panel_2011_2024",
        "annual_2011_2024",
        2024L,
        paste0(lbl, "_UI_verified_18st")
      )
    }
  }
}

res_df <- bind_rows(results) %>%
  mutate(
    pct_at_S03_cut_m4 = if_else(term == "D", 100 * expm1(-1.2 * estimate), NA_real_),
    pct_low = if_else(term == "D", 100 * expm1(-1.2 * high), NA_real_),
    pct_high = if_else(term == "D", 100 * expm1(-1.2 * low), NA_real_),
    mde_pct_at_S03_cut_m4 = if_else(term == "D", 100 * abs(expm1(-1.2 * mde_80)), NA_real_)
  )

agw_assert_keys(res_df, c("pillar", "window", "tau", "specification", "weights", "term"))
agw_write_csv(res_df, out, "qwi_demographics_estimates.csv")
agw_write_csv(bind_rows(deletions), out, "qwi_demographics_deletions.csv")
agw_write_csv(bind_rows(coverage), out, "qwi_demographics_coverage.csv")
agw_write_csv(bind_rows(pretrend_rows), out, "qwi_demographics_pretrends.csv")

cat("=== Pillar 3A: QWI Episode (NAICS 111) Summary ===\n")
print(
  res_df %>%
    filter(
      pillar == "qwi_episode",
      window %in% c("qwi_2025Q4_EarnS", "qwi_2025Q4_2026Q1_EarnBeg"),
      grepl("^naics111_.*_(primary|UI_verified_excluded|UI_verified_covered)$", specification)
    ) %>%
    select(window, specification, n, clusters, estimate, se_jackknife, p, pct_at_S03_cut_m4),
  n = 40
)

cat("\n=== Pillar 3B: QWI 2011-2024 Panel (NAICS 111) Summary ===\n")
print(
  res_df %>%
    filter(
      pillar == "qwi_panel_2011_2024",
      grepl("^naics111_", specification),
      grepl("_(regionFE|UI_verified_excluded|UI_verified_covered|UI_verified_interaction)$", specification)
    ) %>%
    select(specification, term, n, clusters, estimate, se_jackknife, p, low, high),
  n = 40
)
