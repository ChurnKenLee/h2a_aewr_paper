# Purpose: Pillar 4 — Filtered IPUMS USA ACS 1-year (2008-2024) agricultural
# hourly wage microdata disaggregated by nativity, citizenship, arrival cohort,
# and group-quarters residence (isolating U.S.-born and settled domestic
# household workers from recent non-citizen / non-institutional group-quarters
# comparators).

source("code/designs/ag_wages/helpers.R")

out <- agw_work_dir()
acs <- read_parquet(path_int("acs_ag_wages_nativity_micro.parquet")) %>%
  mutate(
    state_fips = state_fips(state_fips),
    year = as.integer(year),
    ln_wage = log(hourly_wage),
    age_sq = age^2,
    female = as.integer(sex == 2L),
    hisp = as.integer(is_hispanic),
    lt_hs = as.integer(less_than_hs),
    us_born_hh = us_born & in_household,
    us_citizen_hh = us_citizen & in_household,
    settled_noncitizen_hh = settled_domestic_hh & !us_citizen,
    hispanic_usborn_hh = us_born_hh & is_hispanic,
    hispanic_settled_hh = settled_domestic_hh & is_hispanic,
    nonhisp_usborn_hh = us_born_hh & !is_hispanic
  )
assert_geo_columns(acs, "state_fips")

# State-year panel from county_year_panel (exact 48-state AEWR, region, ag min wage, and 2008-2010 H-2A intensity)
county_frame <- agw_build_county_intensity_frame()
state_s0810 <- county_frame %>%
  filter(year >= 2008L, year <= 2010L) %>%
  group_by(state_fips) %>%
  summarise(
    h2a_0810_st = sum(coalesce(nbr_workers_certified_start_year, 0), na.rm = TRUE) / 3,
    emp_0810_st = sum(coalesce(qcew_crop_sector_annual_avg_emplvl, emp_farm), na.rm = TRUE) / 3,
    .groups = "drop"
  ) %>%
  mutate(
    S_0810_state = if_else(emp_0810_st > 0, h2a_0810_st / emp_0810_st, 0)
  )

state_yr <- county_frame %>%
  filter(year >= 2008L, year <= 2024L) %>%
  group_by(state_fips, year, aewr_region_id) %>%
  summarise(
    aewr = unique(aewr),
    prevailing_ag_min_wage = unique(prevailing_ag_min_wage),
    .groups = "drop"
  ) %>%
  left_join(state_s0810, by = "state_fips") %>%
  mutate(
    ln_aewr = if_else(is.finite(aewr) & aewr > 0, log(aewr), NA_real_),
    ln_ag_min = if_else(
      is.finite(prevailing_ag_min_wage) & prevailing_ag_min_wage > 0,
      log(prevailing_ag_min_wage),
      NA_real_
    ),
    S_ln_aewr = S_0810_state * ln_aewr
  )
agw_assert_keys(state_yr, c("state_fips", "year"))

# Trim extreme wage reporting errors (<$2 or >$150/hr) matching CPS-MORG convention,
# while also keeping a full-untrimmed parity check. Exclude institutional GQ (gq == 3, prisons)
# from primary worker comparisons.
d_acs <- acs %>%
  inner_join(state_yr, by = c("state_fips", "year")) %>%
  mutate(
    wage_in_bounds = hourly_wage >= 2.0 & hourly_wage <= 150.0,
    non_inst = !is_inst_gq
  )

# Subgroup definitions
groups <- list(
  all_noninst = quote(non_inst & wage_in_bounds),
  us_born_hh = quote(us_born_hh & wage_in_bounds),
  us_citizen_hh = quote(us_citizen_hh & wage_in_bounds),
  settled_noncitizen_hh = quote(settled_noncitizen_hh & wage_in_bounds),
  settled_domestic_hh = quote(settled_domestic_hh & wage_in_bounds),
  recent_noncitizen_or_noninst_gq = quote(recent_noncitizen_or_gq & wage_in_bounds),
  hispanic_usborn_hh = quote(hispanic_usborn_hh & wage_in_bounds),
  hispanic_settled_hh = quote(hispanic_settled_hh & wage_in_bounds),
  nonhisp_usborn_hh = quote(nonhisp_usborn_hh & wage_in_bounds),
  crop_settled_hh = quote(settled_domestic_hh & ind_crop & wage_in_bounds),
  animal_settled_hh = quote(settled_domestic_hh & ind_animal & wage_in_bounds),
  all_untrimmed_parity = quote(is.finite(hourly_wage) & hourly_wage > 0)
)

sample_audit <- bind_rows(lapply(names(groups), function(nm) {
  sub <- d_acs %>% filter(!!groups[[nm]], year >= 2011L, year <= 2024L)
  tibble(
    sample_label = nm,
    n_workers_2011_2024 = nrow(sub),
    weighted_person_years = sum(sub$perwt),
    states = n_distinct(sub$state_fips),
    med_wage_2011 = median(sub$hourly_wage[sub$year == 2011L]),
    med_wage_2024 = median(sub$hourly_wage[sub$year == 2024L])
  )
}))
agw_write_csv(sample_audit, out, "acs_nativity_sample_audit.csv")

results <- list()
deletions <- list()

run_acs_fit <- function(df, formula_str, terms, cluster_var, spec, weight, window, sample_label) {
  fit_out <- agw_fit_cv3j(
    d = df,
    formula_str = formula_str,
    terms = terms,
    cluster_var = cluster_var,
    spec = spec,
    weight = weight,
    pillar = "acs_nativity",
    window = window,
    tau = 2024L,
    sample_label = sample_label
  )
  results[[length(results) + 1L]] <<- fit_out$rows
  if (nrow(fit_out$loo) > 0L) {
    deletions[[length(deletions) + 1L]] <<- fit_out$loo
  }
}

ctrl_rhs <- "age + age_sq + female + hisp + lt_hs + ln_ag_min"

for (nm in names(groups)) {
  sub_1124 <- d_acs %>% filter(!!groups[[nm]], year >= 2011L, year <= 2024L)

  # Spec A: Direct 48-state ln(AEWR) elasticity with State + Year FE, 17-region CV3J (exact policy cluster)
  run_acs_fit(
    sub_1124,
    paste0("ln_wage ~ ln_aewr + ", ctrl_rhs, " | state_fips + year"),
    "ln_aewr",
    "aewr_region_id",
    paste0(nm, "_ln_aewr_stateYearFE_regCV3J"),
    "perwt",
    "2011_2024",
    nm
  )
  # Spec A2: State-clustered CV3J comparison
  run_acs_fit(
    sub_1124,
    paste0("ln_wage ~ ln_aewr + ", ctrl_rhs, " | state_fips + year"),
    "ln_aewr",
    "state_fips",
    paste0(nm, "_ln_aewr_stateYearFE_stCV3J"),
    "perwt",
    "2011_2024",
    nm
  )
  # Spec B: Within-region S_0810_state x ln(AEWR) with State + Region x Year FE, 17-region CV3J
  run_acs_fit(
    sub_1124,
    paste0("ln_wage ~ S_ln_aewr + ", ctrl_rhs, " | state_fips + aewr_region_id^year"),
    "S_ln_aewr",
    "aewr_region_id",
    paste0(nm, "_S0810_x_ln_aewr_regionYearFE"),
    "perwt",
    "2011_2024",
    nm
  )
  # Spec C: Unweighted sensitivity on Spec A (17-region CV3J)
  if (nm %in% c("all_noninst", "us_born_hh", "settled_domestic_hh", "recent_noncitizen_or_noninst_gq")) {
    run_acs_fit(
      sub_1124,
      paste0("ln_wage ~ ln_aewr + ", ctrl_rhs, " | state_fips + year"),
      "ln_aewr",
      "aewr_region_id",
      paste0(nm, "_ln_aewr_stateYearFE_unwt"),
      NULL,
      "2011_2024",
      nm
    )
  }
}

# Formal pooled interaction test: does ln(AEWR) elasticity differ between
# recent_noncitizen_or_noninst_gq (H-2A exposed) vs. settled_domestic_hh?
d_comp <- d_acs %>%
  filter(
    year >= 2011L, year <= 2024L,
    wage_in_bounds,
    settled_domestic_hh | recent_noncitizen_or_gq
  ) %>%
  mutate(
    is_recent_gq = as.integer(recent_noncitizen_or_gq),
    ln_aewr_x_recent = ln_aewr * is_recent_gq,
    ln_agmin_x_recent = ln_ag_min * is_recent_gq
  )
run_acs_fit(
  d_comp,
  paste0(
    "ln_wage ~ ln_aewr + ln_aewr_x_recent + is_recent_gq + ln_agmin_x_recent + ",
    ctrl_rhs, " | state_fips^is_recent_gq + year^is_recent_gq"
  ),
  c("ln_aewr", "ln_aewr_x_recent"),
  "aewr_region_id",
  "pooled_recent_vs_settled_interaction",
  "perwt",
  "2011_2024",
  "recent_vs_settled"
)

# 2008-2010 vs 2011 pre-trend check on S_0810_state x year for core ACS worker groups
pre_rows <- list()
for (nm in c("all_noninst", "us_born_hh", "settled_domestic_hh", "recent_noncitizen_or_noninst_gq")) {
  sub_p <- d_acs %>%
    filter(!!groups[[nm]], year >= 2008L, year <= 2014L) %>%
    mutate(
      S_y2008 = S_0810_state * as.integer(year == 2008L),
      S_y2009 = S_0810_state * as.integer(year == 2009L),
      S_y2010 = S_0810_state * as.integer(year == 2010L)
    )
  m_p <- tryCatch(
    feols(
      as.formula(paste0("ln_wage ~ S_y2008 + S_y2009 + S_y2010 + ", ctrl_rhs, " | state_fips + aewr_region_id^year")),
      data = sub_p, weights = ~perwt, vcov = ~aewr_region_id
    ),
    error = function(e) NULL
  )
  w_p <- if (!is.null(m_p)) tryCatch(wald(m_p, keep = "^S_y20"), error = function(e) NULL) else NULL
  pre_rows[[length(pre_rows) + 1L]] <- tibble(
    sample_label = nm,
    n_2008_2014 = if (!is.null(m_p)) as.integer(nobs(m_p)) else 0L,
    beta_2008 = if (!is.null(m_p)) unname(coef(m_p)["S_y2008"]) else NA_real_,
    beta_2009 = if (!is.null(m_p)) unname(coef(m_p)["S_y2009"]) else NA_real_,
    beta_2010 = if (!is.null(m_p)) unname(coef(m_p)["S_y2010"]) else NA_real_,
    wald_stat = if (!is.null(w_p)) as.numeric(w_p$stat) else NA_real_,
    wald_p = if (!is.null(w_p)) as.numeric(w_p$p) else NA_real_
  )
}
agw_write_csv(bind_rows(pre_rows), out, "acs_nativity_pretrends.csv")

res_df <- bind_rows(results)
agw_assert_keys(res_df, c("pillar", "window", "tau", "specification", "weights", "term"))
agw_write_csv(res_df, out, "acs_nativity_estimates.csv")
agw_write_csv(bind_rows(deletions), out, "acs_nativity_deletions.csv")

cat("=== Pillar 4: ACS 1-Year (2011-2024) Nativity & GQ Summary ===\n")
print(
  res_df %>%
    filter(grepl("(_ln_aewr_stateYearFE_regCV3J|_S0810_x_ln_aewr_regionYearFE|pooled_recent_vs_settled_interaction)$", specification)) %>%
    select(specification, term, n, clusters, estimate, se_jackknife, p, low, high, mde_80),
  n = 30
)
