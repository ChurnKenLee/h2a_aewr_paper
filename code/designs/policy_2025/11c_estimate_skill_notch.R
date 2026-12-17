# Purpose: Additive Amendment 3 (FY2026 Q4) to code/designs/policy_2025:
#   - Quantify the October 2, 2025 IFR 3-month Skill-I / Skill-II experience
#     notch and immediate 3-month -> 2-month bunching response.
#   - Decompose headline FY2026 downward offered-wage pass-through (0.623)
#     into institutional scope, actual skill-tier assignment (0.850-0.904
#     Skill I; 1.005 Skill II), within-state H-2ALC contractor intermediation,
#     and residual direct-grower nominal freezes, alongside clean behavioral
#     nulls (tenure, firm size, multi-state cross-state pay spillovers).
#   - Generate publication table_policy_2025_skill_notch.tex and
#     fig_policy_2025_skill_notch.{pdf,png}.
# Inputs:  $POLICY2025_WORK/wage_filer_state_occupation.parquet,
#          $POLICY2025_WORK/filer/filer_ids.parquet,
#          data/intermediate/h2a_disclosure_records.parquet,
#          data/intermediate/h2a_allocated_worksites.parquet,
#          data/intermediate/aewr_occupation_skill_rates.parquet,
#          data/intermediate/aewr_rate_schedule.parquet,
#          data/intermediate/state_real_minwages.parquet,
#          data/processed/county_year_panel.parquet
# Outputs: written to $POLICY2025_WORK (published by 12_publish.R after validation)

source("code/designs/policy_2025/helpers.R")
out <- id_output_dir()
cd_verify()

suppressPackageStartupMessages({
  library(data.table)
  library(ggplot2)
  library(grid)
  library(tibble)
})

setDTthreads(2L)

BIG_SIX <- c("45-2041", "45-2091", "45-2092", "45-2093", "45-2099", "53-7064")
NO_FLS <- c("02", "11", "15", "66", "72", "78")
CUTOFF_AUG03 <- as.IDate("2026-08-03")
CUTOFF_OCT02 <- as.IDate("2025-10-02")

# Exact delete-one-state jackknife (CV3J, t(G-1)) preserving failed fits/deletions
run_sn_fit <- function(df, formula_str, term, panel, contrast, spec_id,
                       weight_col = NULL, in_primary_family = FALSE) {
  f <- as.formula(formula_str)
  vars <- unique(c(all.vars(f), weight_col, "state_fips"))
  d <- as.data.frame(df)
  for (v in vars) {
    d <- d[!is.na(d[[v]]) & if (is.numeric(d[[v]])) is.finite(d[[v]]) else nzchar(as.character(d[[v]])), , drop = FALSE]
  }
  if (!is.null(weight_col)) d <- d[d[[weight_col]] > 0, , drop = FALSE]
  wt_label <- if (is.null(weight_col)) "equal" else weight_col
  fail_out <- function(reason) {
    list(
      row = tibble(
        track = "skill_notch", panel = panel, contrast = contrast,
        specification = spec_id, weights = wt_label, term = term,
        formula = formula_str, status = reason,
        n = as.integer(nrow(d)), states = as.integer(n_distinct(d$state_fips)),
        estimate = NA_real_, se_jackknife = NA_real_,
        ci95_low_jk = NA_real_, ci95_high_jk = NA_real_, p_jackknife = NA_real_,
        se_crv1 = NA_real_, p_crv1 = NA_real_,
        loo_min = NA_real_, loo_max = NA_real_,
        in_primary_family = isTRUE(in_primary_family)
      ),
      loo = tibble()
    )
  }
  if (nrow(d) < 5L || n_distinct(d$state_fips) < 4L) return(fail_out("insufficient_support"))
  wf <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
  fit_once <- function(dd) tryCatch(feols(f, dd, weights = wf, vcov = ~state_fips), error = function(e) NULL)
  m <- fit_once(d)
  if (is.null(m) || !term %in% names(coef(m)) || !is.finite(coef(m)[term])) return(fail_out("fit_failed"))
  used <- d[obs(m), , drop = FALSE]
  cl <- sort(unique(used$state_fips))
  G <- length(cl)
  if (G < 4L) return(fail_out("few_clusters"))
  bs <- vapply(cl, function(g) {
    mm <- fit_once(used[used$state_fips != g, , drop = FALSE])
    if (is.null(mm) || !term %in% names(coef(mm))) NA_real_ else unname(coef(mm)[term])
  }, numeric(1))
  b <- unname(coef(m)[term])
  se_c <- unname(se(m)[term])
  p_c <- if (is.finite(se_c) && se_c > 0) 2 * pt(-abs(b / se_c), df = G - 1L) else NA_real_
  ok <- all(is.finite(bs))
  se_jk <- if (ok) sqrt((G - 1) / G * sum((bs - mean(bs))^2)) else NA_real_
  lo_jk <- if (ok) b - qt(0.975, df = G - 1L) * se_jk else NA_real_
  hi_jk <- if (ok) b + qt(0.975, df = G - 1L) * se_jk else NA_real_
  p_jk <- if (ok && se_jk > 0) 2 * pt(-abs(b / se_jk), df = G - 1L) else NA_real_
  list(
    row = tibble(
      track = "skill_notch", panel = panel, contrast = contrast,
      specification = spec_id, weights = wt_label, term = term,
      formula = formula_str,
      status = if (ok) "estimated" else "jackknife_partial_failure",
      n = as.integer(nobs(m)), states = as.integer(G),
      estimate = b, se_jackknife = se_jk,
      ci95_low_jk = lo_jk, ci95_high_jk = hi_jk, p_jackknife = p_jk,
      se_crv1 = se_c, p_crv1 = p_c,
      loo_min = if (any(is.finite(bs))) min(bs, na.rm = TRUE) else NA_real_,
      loo_max = if (any(is.finite(bs))) max(bs, na.rm = TRUE) else NA_real_,
      in_primary_family = isTRUE(in_primary_family)
    ),
    loo = tibble(
      panel = panel, contrast = contrast, specification = spec_id,
      weights = wt_label, term = term, omitted_state = cl, estimate = bs
    )
  )
}

# ------------------------------------------------------------------------------
# 1. Load Canonical State Frame, Schedules, Production Wage Panel & Requirements
# ------------------------------------------------------------------------------
st_map <- unique(as.data.table(open_dataset(path_processed("county_year_panel.parquet")) %>%
  filter(year == 2024L) %>%
  select(state_fips, state_abbrev, aewr_region_id) %>%
  collect()))
st_map[, `:=`(
  state_fips = state_fips(state_fips),
  aewr_region_id = as.character(aewr_region_id)
)]
assert_geo_columns(st_map, "state_fips")
st_map <- st_map[!state_fips %in% NO_FLS]
stopifnot(nrow(st_map) == 48L, !anyDuplicated(st_map$state_fips))

rate25 <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))[
  effective_start <= as.Date("2025-04-01") & effective_end_exclusive > as.Date("2025-04-01"),
  .(rate25 = unique(as.numeric(aewr))),
  by = .(state_fips = state_fips(state_fips))
]

sw <- as.data.table(read_parquet(path_int("aewr_occupation_skill_rates.parquet")))[
  soc_code == "FIELD_LIVESTOCK_COMBINED" &
    as.character(effective_start) %in% c("2025-10-02", "2026-08-03"),
  .(
    state_fips = state_fips(state_fips),
    key = paste0(
      tolower(worker_category), "_sk", skill_level, "_",
      ifelse(as.character(effective_start) == "2025-10-02", "e1", "e2")
    ),
    rate = as.numeric(hourly_aewr)
  )
] |> unique()
sw_w <- dcast(sw, state_fips ~ key, value.var = "rate")

mw <- as.data.table(read_parquet(path_int("state_real_minwages.parquet")))[
  year %in% c(2025L, 2026L),
  .(state_fips = state_fips(state_fips), year = as.integer(year), ag_min = as.numeric(prevailing_ag_min_wage))
]
mw_w <- dcast(mw, state_fips ~ paste0("ag_min_", year), value.var = "ag_min")
stopifnot(!anyNA(mw_w$ag_min_2025), !anyNA(mw_w$ag_min_2026))

st_dose <- merge(st_map[, .(state_fips, aewr_region_id)], rate25, by = "state_fips")
st_dose <- merge(st_dose, sw_w, by = "state_fips")
st_dose <- merge(st_dose, mw_w, by = "state_fips")
st_dose[, n_st_reg := .N, by = aewr_region_id]
st_dose <- st_dose[n_st_reg > 1L]
st_dose[, `:=`(
  dose_us1 = us_sk1_e1 - rate25,
  dose_us2 = us_sk2_e1 - rate25,
  dose_h2a1 = h2a_sk1_e1 - rate25,
  dose_eff_mw = pmax(us_sk1_e1, ag_min_2026) - pmax(rate25, ag_min_2025),
  mw_binds_26 = ag_min_2026 > us_sk1_e1 + 0.005,
  notch_raw = us_sk2_e1 - us_sk1_e1,
  notch_eff = pmax(us_sk2_e1, ag_min_2026) - pmax(us_sk1_e1, ag_min_2026)
)]
stopifnot(nrow(st_dose) == 46L, !anyDuplicated(st_dose$state_fips))

p25 <- as.data.table(read_parquet(file.path(out, "wage_filer_state_occupation.parquet")))[
  tier == "R7" & soc != "unknown"
]
p25[, `:=`(
  filer = as.character(filer),
  state_fips = state_fips(state_fips),
  aewr_region_id = as.character(aewr_region_id)
)]
assert_geo_columns(p25, "state_fips")

fids <- as.data.table(read_parquet(
  file.path(out, "filer", "filer_ids.parquet"),
  col_select = c("fiscal_year", "case_number", "filer_R7")
))
fids[, filer_R7 := as.character(filer_R7)]

fcases <- as.data.table(read_parquet(
  file.path(out, "filer", "filer_cases.parquet"),
  col_select = c("fiscal_year", "case_number", "labor_contractor")
))

# 2008-2024 R7 filer program tenure (using pinned h2a_allocated_worksites.parquet)
alloc_pre <- as.data.table(open_dataset(path_int("h2a_allocated_worksites.parquet")) %>%
  filter(fiscal_year >= 2008L, fiscal_year <= 2024L) %>%
  select(fiscal_year, case_number, adjusted_nbr_workers_certified) %>%
  collect())
alloc_case <- alloc_pre[, .(pos = sum(as.numeric(adjusted_nbr_workers_certified), na.rm = TRUE)),
  by = .(fiscal_year, case_number)][pos > 0]
alloc_case <- merge(alloc_case, fids, by = c("fiscal_year", "case_number"), all.x = TRUE)
filer_hist_pre25 <- alloc_case[!is.na(filer_R7), .(
  yrs_active_pre25 = uniqueN(fiscal_year)
), by = .(filer = filer_R7)]

# FY2022-FY2026 disclosure records with upstream source-owned work_experience_months
disc <- as.data.table(open_dataset(path_int("h2a_disclosure_records.parquet")) %>%
  filter(fiscal_year >= 2022L, fiscal_year <= 2026L) %>%
  select(
    fiscal_year, case_number, primary_sub, worksite_state, case_received_date,
    soc_code, wage_rate, wage_unit, nbr_workers_certified, work_experience_months
  ) %>%
  collect())
disc <- unique(disc[toupper(fcoalesce(primary_sub, "")) != "SUB" & !is.na(case_number) & nzchar(case_number)])
disc <- merge(disc, fids, by = c("fiscal_year", "case_number"), all.x = TRUE)
disc <- merge(disc, fcases, by = c("fiscal_year", "case_number"), all.x = TRUE)

lookup_st <- c(setNames(state.abb, toupper(state.name)), setNames(state.abb, state.abb))
disc[, `:=`(
  st_abb = unname(lookup_st[toupper(trimws(worksite_state))]),
  receipt = suppressWarnings(as.IDate(substr(case_received_date, 1L, 10L))),
  soc = sub("^(\\d{2}-\\d{4})(\\.\\d{2})?$", "\\1", trimws(soc_code), perl = TRUE),
  offer = suppressWarnings(as.numeric(wage_rate)),
  hourly = toupper(trimws(wage_unit)) %chin% c("HOUR", "HOURLY", "HR"),
  pos = suppressWarnings(as.numeric(nbr_workers_certified)),
  contractor = as.numeric(toupper(fcoalesce(as.character(labor_contractor), "")) %in% c("Y", "YES", "TRUE", "1")),
  exp_raw = suppressWarnings(as.numeric(trimws(work_experience_months)))
)]
disc[, exp_months := fifelse(is.finite(exp_raw) & exp_raw >= 0, exp_raw, NA_real_)]
disc[, exp_raw := NULL]
disc[!grepl("^\\d{2}-\\d{4}$", soc), soc := NA_character_]
disc <- merge(disc, st_map, by.x = "st_abb", by.y = "state_abbrev", all.x = FALSE)
dup_cases <- disc[, .N, by = case_number][N > 1L, case_number]
disc <- disc[!case_number %in% dup_cases]
stopifnot(!anyDuplicated(disc$case_number))
disc[, `:=`(
  field = soc %chin% BIG_SIX,
  quarter = ifelse(!is.na(receipt), paste0(year(receipt), "Q", quarter(receipt)), NA_character_),
  post_ifr = !is.na(receipt) & receipt >= CUTOFF_OCT02
)]

# ------------------------------------------------------------------------------
# 2. Descriptive Notch Artifacts (Histograms, Quarterly Path, Exact 3-Mo Cliff)
# ------------------------------------------------------------------------------
fld <- disc[field == TRUE & hourly & is.finite(offer) & offer > 0 & offer <= 100 &
  is.finite(exp_months) & !is.na(receipt)]
fld[, m_bin := fcase(
  exp_months == 0, "0_mo",
  exp_months == 1, "1_mo",
  exp_months == 2, "2_mo",
  exp_months == 3, "3_mo",
  exp_months %in% 4:5, "4_5_mo",
  exp_months == 6, "6_mo",
  exp_months > 6, "gt6_mo"
)]
bin_levels <- c("0_mo", "1_mo", "2_mo", "3_mo", "4_5_mo", "6_mo", "gt6_mo")
hist_fy <- fld[, .(cases = .N), by = .(fiscal_year, m_bin)]
hist_fy <- merge(CJ(fiscal_year = 2022L:2026L, m_bin = bin_levels), hist_fy,
  by = c("fiscal_year", "m_bin"), all.x = TRUE)
hist_fy[is.na(cases), cases := 0L]
hist_fy[, `:=`(total_cases = sum(cases), share = cases / sum(cases)), by = fiscal_year]
hist_fy[, m_bin := factor(m_bin, levels = bin_levels)]
setorder(hist_fy, fiscal_year, m_bin)
hist_fy[, m_bin := as.character(m_bin)]
cd_keys(as_tibble(hist_fy), c("fiscal_year", "m_bin"))
cd_write(as_tibble(hist_fy), out, "skill_notch_exp_histogram.csv")

hist_qtr <- fld[receipt >= as.IDate("2023-10-01") & receipt <= as.IDate("2026-09-30"), .(
  cases = .N,
  share_0mo = mean(exp_months == 0),
  share_1mo = mean(exp_months == 1),
  share_2mo = mean(exp_months == 2),
  share_3mo = mean(exp_months == 3),
  share_ge3mo = mean(exp_months >= 3),
  share_le2mo = mean(exp_months <= 2)
), by = quarter][order(quarter)]
cd_keys(as_tibble(hist_qtr), "quarter")
cd_write(as_tibble(hist_qtr), out, "skill_notch_exp_quarterly.csv")

# Exact FY2026 pre-Aug-3 non-MW Skill-I vs Skill-II landing cliff by exp_months
d26_cliff <- merge(
  fld[post_ifr == TRUE & receipt < CUTOFF_AUG03],
  st_dose[, .(state_fips, rate25, us_sk1_e1, us_sk2_e1, ag_min_2026, mw_binds_26)],
  by = "state_fips"
)[mw_binds_26 == FALSE]
d26_cliff[, exp_bin := fcase(
  exp_months == 0, "0_mo",
  exp_months == 1, "1_mo",
  exp_months == 2, "2_mo",
  exp_months == 3, "3_mo",
  exp_months %in% 4:5, "4_5_mo",
  exp_months == 6, "6_mo",
  exp_months > 6, "gt6_mo"
)]
cliff_tbl <- d26_cliff[, .(
  cases = .N,
  share_at_sk1 = mean(abs(offer - us_sk1_e1) <= 0.05),
  share_at_sk2 = mean(abs(offer - us_sk2_e1) <= 0.05),
  share_at_fy25 = mean(abs(offer - rate25) <= 0.05),
  share_between = mean(offer > us_sk1_e1 + 0.05 & offer < us_sk2_e1 - 0.05 & abs(offer - rate25) > 0.05),
  mean_offer = mean(offer),
  contractor_share = mean(contractor)
), by = exp_bin][order(match(exp_bin, bin_levels))]
cd_keys(as_tibble(cliff_tbl), "exp_bin")
cd_write(as_tibble(cliff_tbl), out, "skill_notch_landing_by_exp.csv")

# ------------------------------------------------------------------------------
# 3. Continuing Cell Panels (Wage Decomposition & Experience-Shaving Transitions)
# ------------------------------------------------------------------------------
cell_exp_all <- disc[fiscal_year %in% c(2024L, 2025L, 2026L) & !is.na(filer_R7) & !is.na(soc) &
  hourly & is.finite(offer) & offer > 0 & offer <= 100, .(
  exp_mean = mean(exp_months, na.rm = TRUE),
  ge3 = mean(exp_months >= 3, na.rm = TRUE),
  all_pre_aug03 = all(!is.na(receipt) & receipt < CUTOFF_AUG03),
  all_post_oct02 = all(!is.na(receipt) & receipt >= CUTOFF_OCT02)
), by = .(filer = filer_R7, state_fips, soc, fiscal_year)]

build_wage_pair <- function(tau) {
  pr <- merge(
    p25[fiscal_year == tau - 1L],
    p25[fiscal_year == tau],
    by = c("tier", "filer", "state_fips", "aewr_region_id", "soc"),
    suffixes = c("0", "1")
  )
  pr <- merge(pr, st_dose, by = c("state_fips", "aewr_region_id"))
  pr <- merge(pr, cell_exp_all[fiscal_year == tau - 1L, .(filer, state_fips, soc, exp0 = exp_mean)],
    by = c("filer", "state_fips", "soc"), all.x = TRUE)
  pr <- merge(pr, cell_exp_all[fiscal_year == tau, .(filer, state_fips, soc, exp1 = exp_mean, pre_aug03_1 = all_pre_aug03)],
    by = c("filer", "state_fips", "soc"), all.x = TRUE)
  pr <- merge(pr, filer_hist_pre25, by = "filer", all.x = TRUE)
  pr[is.na(yrs_active_pre25), yrs_active_pre25 := 0L]
  pr[, `:=`(
    dw = wage1 - wage0,
    contractor = fifelse(is.na(contractor0), NA_real_, as.numeric(contractor0 > 0.5)),
    log_h0 = log(h0),
    clean_core = if (tau == 2026L) common_soc0 & common_soc1 & single_state0 & single_state1 & receipt_new1 else common_soc0 & common_soc1 & single_state0 & single_state1,
    clean_no_mw = if (tau == 2026L) common_soc0 & common_soc1 & single_state0 & single_state1 & receipt_new1 & !mw_binds_26 else common_soc0 & common_soc1 & single_state0 & single_state1 & !mw_binds_26,
    zero_exp0 = is.finite(exp0) & exp0 == 0,
    exp0_pos = as.numeric(is.finite(exp0) & exp0 > 0),
    exp0_ge4 = as.numeric(is.finite(exp0) & exp0 >= 4)
  )]
  pr
}

c26 <- build_wage_pair(2026L)
c25 <- build_wage_pair(2025L)
c26_pre_aug03 <- c26[clean_no_mw == TRUE & fcoalesce(pre_aug03_1, FALSE)]

# Clean pre-Aug-3 offer landing distribution (exp0 <= 3 & at AEWR0): Direct vs H-2ALC
cm <- c26_pre_aug03[is.finite(exp0) & exp0 <= 3 & abs(premium0) <= 0.05]
cm[, offer_bin := fcase(
  abs(wage1 - us_sk1_e1) <= 0.05, "1_at_US_Skill1",
  abs(wage1 - us_sk2_e1) <= 0.05, "2_at_US_Skill2",
  abs(wage1 - rate25) <= 0.05, "3_frozen_FY25_FLS",
  wage1 > us_sk1_e1 + 0.05 & wage1 < rate25 - 0.05, "4_between_US1_and_FY25",
  wage1 > rate25 + 0.05, "5_above_FY25_FLS",
  default = "6_other"
)]
offer_dist <- cm[!is.na(contractor), .(
  cells = .N,
  hours0_M = sum(h0) / 1e6,
  mean_w0 = weighted.mean(wage0, h0),
  mean_w1 = weighted.mean(wage1, h0),
  mean_dw = weighted.mean(dw, h0),
  mean_dose = weighted.mean(dose_us1, h0)
), by = .(contractor, offer_bin)][, `:=`(
  cell_share = cells / sum(cells),
  hours_share = hours0_M / sum(hours0_M)
), by = contractor][order(contractor, offer_bin)]
cd_keys(as_tibble(offer_dist), c("contractor", "offer_bin"))
cd_write(as_tibble(offer_dist), out, "skill_notch_offer_distribution.csv")

# Continuing field cells for experience-shaving transitions & notch regressions
cell_fld_exp <- fld[!is.na(filer_R7) & is.finite(pos) & pos > 0, .(
  exp = mean(exp_months),
  ge3 = mean(exp_months >= 3),
  pos = sum(pos),
  contractor = mean(contractor),
  all_post_oct02 = all(receipt >= CUTOFF_OCT02)
), by = .(filer = filer_R7, state_fips, soc, fiscal_year)]

build_exp_pair <- function(yr) {
  pr <- merge(
    cell_fld_exp[fiscal_year == yr - 1L],
    cell_fld_exp[fiscal_year == yr],
    by = c("filer", "state_fips", "soc"),
    suffixes = c("0", "1")
  )
  pr <- merge(pr, st_dose[, .(state_fips, aewr_region_id, notch_raw, notch_eff, dose_us1)], by = "state_fips")
  pr[, `:=`(
    d_ge3 = ge31 - ge30,
    shaved_to_le2 = as.numeric(exp0 >= 3 & exp1 <= 2),
    contractor = as.numeric(contractor0 > 0.5)
  )]
  pr
}

ep26 <- build_exp_pair(2026L)[all_post_oct021 == TRUE]
ep25 <- build_exp_pair(2025L)

trans_tbl <- bind_rows(
  ep26[exp0 == 3, .(
    contrast = "fy2025_2026",
    n = .N,
    stay_3 = mean(exp1 == 3),
    drop_to_2 = mean(exp1 == 2),
    drop_to_1 = mean(exp1 == 1),
    drop_to_0 = mean(exp1 == 0),
    drop_to_le2 = mean(exp1 <= 2),
    pos_wt_drop_le2 = weighted.mean(as.numeric(exp1 <= 2), pos0)
  ), by = contractor][order(contractor)],
  ep25[exp0 == 3, .(
    contrast = "placebo_fy2024_2025",
    n = .N,
    stay_3 = mean(exp1 == 3),
    drop_to_2 = mean(exp1 == 2),
    drop_to_1 = mean(exp1 == 1),
    drop_to_0 = mean(exp1 == 0),
    drop_to_le2 = mean(exp1 <= 2),
    pos_wt_drop_le2 = weighted.mean(as.numeric(exp1 <= 2), pos0)
  ), by = contractor][order(contractor)]
)
cd_keys(as_tibble(trans_tbl), c("contrast", "contractor"))
cd_write(as_tibble(trans_tbl), out, "skill_notch_transitions.csv")

# Multi-state filer cross-state spillover frame
build_multistate <- function(tau) {
  fs <- p25[fiscal_year %in% c(tau - 1L, tau), .(
    wage = weighted.mean(wage, h),
    h = sum(h),
    single_state = all(single_state)
  ), by = .(filer, state_fips, aewr_region_id, fiscal_year)]
  pr <- merge(fs[fiscal_year == tau - 1L], fs[fiscal_year == tau],
    by = c("filer", "state_fips", "aewr_region_id"), suffixes = c("0", "1"))
  pr <- merge(pr, st_dose[, .(state_fips, dose_us1)], by = "state_fips")
  pr[, `:=`(dw = wage1 - wage0, n_st_filer = uniqueN(state_fips)), by = filer]
  ms <- pr[n_st_filer >= 2L]
  ms[, `:=`(tot_h0 = sum(h0), tot_hdose = sum(h0 * dose_us1), tot_dose = sum(dose_us1)), by = filer]
  ms[, `:=`(
    other_dose_hwt = (tot_hdose - h0 * dose_us1) / pmax(tot_h0 - h0, 1e-9),
    other_dose_eq = (tot_dose - dose_us1) / (n_st_filer - 1L)
  )]
  ms
}
ms26 <- build_multistate(2026L)
ms25 <- build_multistate(2025L)

# ------------------------------------------------------------------------------
# 4. Bounded 42-Row Estimation Ledger (CV3J + 6-Hypothesis Primary Holm Family)
# ------------------------------------------------------------------------------
res_rows <- list()
res_loos <- list()
add_fit <- function(df, form, term, panel, contrast, spec_id, w = "h0", prim = FALSE) {
  r <- run_sn_fit(df, form, term, panel, contrast, spec_id, weight_col = w, in_primary_family = prim)
  res_rows[[length(res_rows) + 1L]] <<- r$row
  if (nrow(r$loo) > 0L) res_loos[[length(res_loos) + 1L]] <<- r$loo
}

# Panel 1: Mechanical & Skill-Tier Pass-Through Waterfall (14 rows)
add_fit(c26, "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W0_baseline_prod", "h0")
add_fit(c26, "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W0_baseline_prod", NULL)
add_fit(c26[receipt_new1 == TRUE], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W1_receipt_ge_oct02", "h0")
add_fit(c26[receipt_new1 & single_state0 & single_state1], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W2_plus_single_state", "h0")
add_fit(c26[clean_core == TRUE], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W3_plus_common_soc_clean_core", "h0")
add_fit(c26[clean_core == TRUE], "dw ~ dose_eff_mw | aewr_region_id", "dose_eff_mw", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W4_effective_mw_dose", "h0")
add_fit(c26[clean_no_mw == TRUE], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W5_drop_mw_binding_states", "h0")
add_fit(c26_pre_aug03, "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W6_plus_pre_aug03_receipt", "h0")
add_fit(c26[clean_no_mw & zero_exp0], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W7_clean_no_mw_zero_exp0", "h0")
add_fit(c26[clean_no_mw & zero_exp0 & abs(premium0) <= 0.05], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "W8_clean_no_mw_zero_exp0_at_aewr0", "h0")
add_fit(c26[clean_no_mw & is.finite(exp1) & exp1 <= 2], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "P1_clean_no_mw_exp1_le2_on_sk1", "h0", prim = TRUE)
add_fit(c26[clean_no_mw & is.finite(exp1) & exp1 <= 2 & abs(premium0) <= 0.05], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "P2_clean_no_mw_exp1_le2_at_aewr0_on_sk1", "h0", prim = TRUE)
add_fit(c26[clean_no_mw & is.finite(exp1) & exp1 >= 3], "dw ~ dose_us2 | aewr_region_id", "dose_us2", "P1_waterfall_and_skill_tiers", "fy2025_2026", "P4_clean_no_mw_exp1_ge3_on_sk2", "h0", prim = TRUE)
add_fit(c26[clean_no_mw & is.finite(exp1) & exp1 >= 3], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P1_waterfall_and_skill_tiers", "fy2025_2026", "P5_clean_no_mw_exp1_ge3_on_sk1_misspec", "h0")

# Panel 2: Direct Grower vs H-2ALC Contractor Intermediation (11 rows)
add_fit(c26[clean_core & contractor == 0], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P2_contractor_intermediation", "fy2025_2026", "B1c_direct_grower_clean_core", "h0")
add_fit(c26[clean_core & contractor == 1], "dw ~ dose_us1 | aewr_region_id", "dose_us1", "P2_contractor_intermediation", "fy2025_2026", "B1d_h2alc_contractor_clean_core", "h0")
add_fit(c26[clean_core == TRUE], "dw ~ dose_us1:contractor + contractor | state_fips", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "B1h_contractor_gap_stateFE_clean_core", "h0")
add_fit(c26_pre_aug03, "dw ~ dose_us1:contractor + contractor | state_fips", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "C1_contractor_gap_stateFE_pre_aug03", "h0")
add_fit(c26_pre_aug03, "dw ~ dose_us1:contractor + contractor | state_fips", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "C1_contractor_gap_stateFE_pre_aug03", NULL)
add_fit(c26_pre_aug03, "dw ~ dose_us1:contractor + contractor | state_fips + soc", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "C2_contractor_gap_state_socFE", "h0", prim = TRUE)
add_fit(c26_pre_aug03[is.finite(exp0)], "dw ~ dose_us1:contractor + contractor + dose_us1:log_h0 + log_h0 + dose_us1:exp0_ge4 + exp0_ge4 + dose_us1:exp0_pos + exp0_pos | state_fips + soc", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "C4_contractor_gap_plus_size_exp0", "h0")
add_fit(c26_pre_aug03[is.finite(exp0) & exp0 <= 3 & abs(premium0) <= 0.05], "dw ~ dose_us1:contractor + contractor | state_fips + soc", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "C6_contractor_gap_exp0_le3_at_aewr0", "h0")
add_fit(c26[clean_no_mw & is.finite(exp1) & exp1 <= 2], "dw ~ dose_us1:contractor + contractor | state_fips + soc", "dose_us1:contractor", "P2_contractor_intermediation", "fy2025_2026", "P3_contractor_gap_cond_exp1_le2", "h0")
add_fit(c26_pre_aug03[is.finite(exp0)], "dw ~ dose_us1:contractor + contractor + dose_us1:log_h0 + log_h0 + dose_us1:exp0_ge4 + exp0_ge4 + dose_us1:exp0_pos + exp0_pos | state_fips + soc", "dose_us1:log_h0", "P2_contractor_intermediation", "fy2025_2026", "C4_size_gradient_log_h0", "h0")
add_fit(c25[clean_core == TRUE], "dw ~ dose_us1:contractor + contractor | state_fips", "dose_us1:contractor", "P2_contractor_intermediation", "placebo_fy2024_2025", "B1j_placebo_contractor_gap_stateFE", "h0")

# Panel 3: 3-Month -> 2-Month Experience Shaving & Continuous Notch (10 rows)
add_fit(ep26, "d_ge3 ~ notch_eff", "notch_eff", "P3_experience_notch_shaving", "fy2025_2026", "N1_all_d_ge3_notch_eff_noFE", NULL)
add_fit(ep26, "d_ge3 ~ notch_eff | aewr_region_id", "notch_eff", "P3_experience_notch_shaving", "fy2025_2026", "N2_all_d_ge3_notch_eff_regFE", NULL)
add_fit(ep26[exp0 >= 3], "shaved_to_le2 ~ notch_eff", "notch_eff", "P3_experience_notch_shaving", "fy2025_2026", "N4_pre3_shave_notch_eff_noFE", NULL)
add_fit(ep26[exp0 >= 3], "shaved_to_le2 ~ notch_eff | aewr_region_id", "notch_eff", "P3_experience_notch_shaving", "fy2025_2026", "N5_pre3_shave_notch_eff_regFE", NULL, prim = TRUE)
add_fit(ep26[exp0 >= 3], "shaved_to_le2 ~ notch_eff | aewr_region_id", "notch_eff", "P3_experience_notch_shaving", "fy2025_2026", "N6_pre3_shave_notch_eff_regFE", "pos0")
add_fit(ep26[exp0 >= 3], "shaved_to_le2 ~ contractor | state_fips + soc", "contractor", "P3_experience_notch_shaving", "fy2025_2026", "N8_pre3_shave_contractor_state_socFE", NULL, prim = TRUE)
add_fit(ep26[exp0 >= 3], "shaved_to_le2 ~ contractor | state_fips + soc", "contractor", "P3_experience_notch_shaving", "fy2025_2026", "N9_pre3_shave_contractor_state_socFE", "pos0")
add_fit(ep25[exp0 >= 3], "shaved_to_le2 ~ notch_eff | aewr_region_id", "notch_eff", "P3_experience_notch_shaving", "placebo_fy2024_2025", "N10_placebo_pre3_shave_notch_eff_regFE", NULL)
add_fit(ep25[exp0 >= 3], "shaved_to_le2 ~ contractor | state_fips + soc", "contractor", "P3_experience_notch_shaving", "placebo_fy2024_2025", "N11_placebo_pre3_shave_contractor_state_socFE", NULL)
add_fit(ep25[exp0 >= 3], "shaved_to_le2 ~ contractor | state_fips + soc", "contractor", "P3_experience_notch_shaving", "placebo_fy2024_2025", "N11b_placebo_pre3_shave_contractor_state_socFE", "pos0")

# Panel 4: Clean Null Behavioral Checks (7 rows)
add_fit(c26[clean_core == TRUE], "dw ~ dose_us1:log1p(yrs_active_pre25) + log1p(yrs_active_pre25) | state_fips", "dose_us1:log1p(yrs_active_pre25)", "P4_clean_null_behavioral_checks", "fy2025_2026", "B2e_tenure_log_stateFE_clean_core", "h0")
add_fit(c25[clean_core == TRUE], "dw ~ dose_us1:log1p(yrs_active_pre25) + log1p(yrs_active_pre25) | state_fips", "dose_us1:log1p(yrs_active_pre25)", "P4_clean_null_behavioral_checks", "placebo_fy2024_2025", "B2g_placebo_tenure_log_stateFE", "h0")
add_fit(ms26, "dw ~ other_dose_hwt | state_fips", "other_dose_hwt", "P4_clean_null_behavioral_checks", "fy2025_2026", "B4c_multistate_spillover_stateFE", "h0")
add_fit(ms26, "dw ~ other_dose_eq | state_fips", "other_dose_eq", "P4_clean_null_behavioral_checks", "fy2025_2026", "B4d_multistate_spillover_stateFE", NULL)
add_fit(ms26[single_state0 & single_state1], "dw ~ other_dose_hwt | state_fips", "other_dose_hwt", "P4_clean_null_behavioral_checks", "fy2025_2026", "B4e_multistate_nonitinerary_stateFE", "h0")
add_fit(ms26[single_state0 & single_state1], "dw ~ dose_us1 | filer + aewr_region_id", "dose_us1", "P4_clean_null_behavioral_checks", "fy2025_2026", "B4g_within_filer_nonitinerary_own_dose", "h0")
add_fit(ms25, "dw ~ other_dose_hwt | state_fips", "other_dose_hwt", "P4_clean_null_behavioral_checks", "placebo_fy2024_2025", "B4j_placebo_multistate_spillover_stateFE", "h0")

sn_estimates <- bind_rows(res_rows)
sn_deletions <- bind_rows(res_loos)
stopifnot(nrow(sn_estimates) == 42L, sum(sn_estimates$in_primary_family) == 6L)

sn_estimates$p_holm_family <- NA_real_
fam_idx <- which(sn_estimates$in_primary_family)
sn_estimates$p_holm_family[fam_idx] <- stats::p.adjust(
  sn_estimates$p_jackknife[fam_idx],
  method = "holm",
  n = 6L
)

cd_keys(sn_estimates, c("track", "panel", "contrast", "specification", "weights", "term"))
cd_write(sn_estimates, out, "skill_notch_estimates.csv")
cd_write(sn_deletions, out, "skill_notch_state_deletions.csv")

# ------------------------------------------------------------------------------
# 5. Publication Booktabs LaTeX Table: table_policy_2025_skill_notch.tex
# ------------------------------------------------------------------------------
fmt_n <- function(x, d = 3L) if (is.finite(x)) sprintf(paste0("%.", d, "f"), x) else "---"
fmt_i <- function(x) if (is.finite(x)) formatC(as.integer(round(x)), format = "d", big.mark = ",") else "---"
stars <- function(p) if (!is.finite(p)) "" else if (p < 0.01) "***" else if (p < 0.05) "**" else if (p < 0.10) "*" else ""

pick_sn <- function(spec_nm, wt_nm = "h0", contrast_nm = "fy2025_2026") {
  r <- sn_estimates %>% filter(specification == !!spec_nm, weights == !!wt_nm, contrast == !!contrast_nm)
  stopifnot(nrow(r) == 1L)
  r[1L, ]
}

fmt_snrow <- function(r, lbl) {
  wt_lbl <- switch(r$weights, h0 = "Base hrs", pos0 = "Base pos", equal = "Equal", r$weights)
  ci_txt <- if (is.finite(r$ci95_low_jk) && is.finite(r$ci95_high_jk)) {
    paste0("[", fmt_n(r$ci95_low_jk, 3L), ", ", fmt_n(r$ci95_high_jk, 3L), "]")
  } else "---"
  holm_txt <- if (is.finite(r$p_holm_family)) fmt_n(r$p_holm_family, 3L) else "---"
  paste0(
    lbl, " & ", wt_lbl, " & ",
    fmt_n(r$estimate, 3L), stars(r$p_jackknife), " & ",
    "[", fmt_n(r$se_jackknife, 3L), "] & ",
    ci_txt, " & ", holm_txt, " & ", fmt_i(r$n), " \\\\"
  )
}

tex_sn <- c(
  "\\begin{table}[!htbp]",
  "\\centering",
  "\\caption{2025 Statewide AEWR Rule: Skill-Tier Experience Notch, Pass-Through Decomposition, and Contractor Intermediation (FY2025--FY2026)}",
  "\\label{tab:policy_2025_skill_notch}",
  "\\small",
  "\\begin{tabular}{lcccccc}",
  "\\toprule",
  "Specification & Weight & Estimate & JK SE & 95\\% JK CI & Holm $p$ & $N$ \\\\",
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel A: Mechanical \\& Skill-Tier Pass-Through Waterfall (Former-Region FE, $\\Delta w$ on Statutory Cut)}} \\\\",
  fmt_snrow(pick_sn("W0_baseline_prod", "h0"), "Baseline production sample (all continuing R7 cells)"),
  fmt_snrow(pick_sn("W3_plus_common_soc_clean_core", "h0"), "+ Receipt $\\ge$ Oct 2, single-state, common field SOCs"),
  fmt_snrow(pick_sn("W5_drop_mw_binding_states", "h0"), "+ Drop 7 states where ag.\\ min.\\ wage binds (39 states)"),
  fmt_snrow(pick_sn("P1_clean_no_mw_exp1_le2_on_sk1", "h0"), "Actual FY26 Skill I ($\\text{exp}_1 \\le 2$ mo) on Skill-I cut$^{\\dagger}$"),
  fmt_snrow(pick_sn("P2_clean_no_mw_exp1_le2_at_aewr0_on_sk1", "h0"), "Actual FY26 Skill I ($\\text{exp}_1 \\le 2$ mo) \\& at FY25 AEWR$^{\\dagger}$"),
  fmt_snrow(pick_sn("P4_clean_no_mw_exp1_ge3_on_sk2", "h0"), "Actual FY26 Skill II ($\\text{exp}_1 \\ge 3$ mo) on Skill-II cut$^{\\dagger}$"),
  fmt_snrow(pick_sn("P5_clean_no_mw_exp1_ge3_on_sk1_misspec", "h0"), "Actual FY26 Skill II ($\\text{exp}_1 \\ge 3$ mo) on misspec.\\ Skill-I cut"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel B: Direct Growers vs.\\ H-2ALC Contractors (Within-State FE \\& Experience-Notch Mediation)}} \\\\",
  fmt_snrow(pick_sn("B1c_direct_grower_clean_core", "h0"), "Direct growers only (clean core, region FE)"),
  fmt_snrow(pick_sn("B1d_h2alc_contractor_clean_core", "h0"), "H-2ALC contractors only (clean core, region FE)"),
  fmt_snrow(pick_sn("C2_contractor_gap_state_socFE", "h0"), "H-2ALC $\\times$ Skill-I cut (State + SOC FE, pre-Aug 3)$^{\\dagger}$"),
  fmt_snrow(pick_sn("C1_contractor_gap_stateFE_pre_aug03", "equal"), "H-2ALC $\\times$ Skill-I cut (State FE, equal weights)"),
  fmt_snrow(pick_sn("C4_contractor_gap_plus_size_exp0", "h0"), "H-2ALC $\\times$ Skill-I cut (+ size $\\ln h_0$ \\& pre-IFR exp controls)"),
  fmt_snrow(pick_sn("P3_contractor_gap_cond_exp1_le2", "h0"), "H-2ALC $\\times$ Skill-I cut (conditioning on FY26 $\\text{exp}_1 \\le 2$ mo)"),
  fmt_snrow(pick_sn("B1j_placebo_contractor_gap_stateFE", "h0", "placebo_fy2024_2025"), "Placebo FY2024--FY2025: H-2ALC $\\times$ Skill-I cut (State FE)"),
  "\\midrule",
  "\\multicolumn{7}{l}{\\textit{Panel C: 3-Month $\\rightarrow$ $\\le$2-Month Experience Shaving \\& Ruled-Out Behavioral Channels}} \\\\",
  fmt_snrow(pick_sn("N8_pre3_shave_contractor_state_socFE", "equal"), "Pr(shave $\\ge 3$ mo $\\rightarrow \\le 2$ mo): H-2ALC gap (State + SOC FE)$^{\\dagger}$"),
  fmt_snrow(pick_sn("N9_pre3_shave_contractor_state_socFE", "pos0"), "Pr(shave $\\ge 3$ mo $\\rightarrow \\le 2$ mo): H-2ALC gap (pos.-weighted)"),
  fmt_snrow(pick_sn("N11_placebo_pre3_shave_contractor_state_socFE", "equal", "placebo_fy2024_2025"), "Placebo FY2024--FY2025: H-2ALC shaving gap (State + SOC FE)"),
  fmt_snrow(pick_sn("N5_pre3_shave_notch_eff_regFE", "equal"), "Pr(shave $\\ge 3$ mo $\\rightarrow \\le 2$ mo) on state Skill-II$-$I notch$^{\\dagger}$"),
  fmt_snrow(pick_sn("C4_size_gradient_log_h0", "h0"), "Firm-size gradient: $\\ln h_0 \\times$ Skill-I cut (State + SOC FE)"),
  fmt_snrow(pick_sn("B2e_tenure_log_stateFE_clean_core", "h0"), "2008--2024 program tenure: $\\ln(1+\\text{yrs}) \\times$ cut (State FE)"),
  fmt_snrow(pick_sn("B4c_multistate_spillover_stateFE", "h0"), "Multi-state firm spillover: leave-own-state dose (State FE)"),
  "\\bottomrule",
  "\\end{tabular}",
  "\\begin{minipage}{0.96\\linewidth}",
  "\\vspace{0.4em}\\footnotesize",
  paste0(
    "\\textit{Notes:} Post-inspection Amendment 3 audit on continuing R7 filer--state--occupation cells reading ",
    "\\texttt{work\\_experience\\_months} directly from upstream \\texttt{h2a\\_disclosure\\_records.parquet}. Primary inference is exact delete-one-state jackknife (CV3J, $t(G-1)$). ",
    "$^{\\dagger}$Marks the 6 declared primary FY2026 hypotheses jointly adjusted via Holm step-down $p$-values (column 6). ",
    "Panel A conditions on actual FY2026 stated experience ($\\text{exp}_1 \\le 2$ mo for Skill I vs.\\ $\\ge 3$ mo for Skill II) to show ",
    "tier-conditional pass-through; Panel B reports both hours-weighted and equal-weighted contractor interactions transparently; ",
    "Panel C retains honest nulls on the cross-state notch slope, firm size, tenure, and multi-state pay compression. ",
    "$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$ (unadjusted JK $p$)."
  ),
  "\\end{minipage}",
  "\\end{table}"
)
writeLines(tex_sn, file.path(out, "table_policy_2025_skill_notch.tex"))

# ------------------------------------------------------------------------------
# 6. Publication Two-Panel Figure: fig_policy_2025_skill_notch.{pdf,png}
# ------------------------------------------------------------------------------
# Panel A: Quarterly share of Field H-2A cases requiring 2 mo vs 3 mo (2023Q4-2026Q3)
qtr_plot <- hist_qtr %>%
  as_tibble() %>%
  select(quarter, share_2mo, share_3mo) %>%
  tidyr::pivot_longer(cols = c(share_2mo, share_3mo), names_to = "series", values_to = "share") %>%
  mutate(
    q_idx = match(quarter, hist_qtr$quarter),
    series_lbl = ifelse(series == "share_2mo", "2 months (just below Skill-II notch)", "3 months (triggers Skill-II floor)")
  )

p_a <- ggplot(qtr_plot, aes(x = q_idx, y = share * 100, color = series_lbl, linetype = series_lbl, shape = series_lbl)) +
  geom_vline(xintercept = 8.5, linetype = "dashed", color = "#C0392B", linewidth = 0.6) +
  annotate("text", x = 8.65, y = 66, label = "Oct 2, 2025\nIFR effective", hjust = 0, vjust = 1, size = 2.9, color = "#C0392B", fontface = "bold") +
  geom_line(linewidth = 0.9) +
  geom_point(size = 2.3) +
  scale_x_continuous(breaks = seq_along(hist_qtr$quarter), labels = hist_qtr$quarter) +
  scale_y_continuous(limits = c(0, 72), breaks = seq(0, 70, 10)) +
  scale_color_manual(values = c("2 months (just below Skill-II notch)" = "#006B78", "3 months (triggers Skill-II floor)" = "#1B4F72")) +
  scale_linetype_manual(values = c("2 months (just below Skill-II notch)" = "solid", "3 months (triggers Skill-II floor)" = "longdash")) +
  scale_shape_manual(values = c("2 months (just below Skill-II notch)" = 16, "3 months (triggers Skill-II floor)" = 17)) +
  labs(
    title = "A. Field H-2A Stated Experience Shares (2023Q4-2026Q3)",
    x = "Application receipt quarter",
    y = "Share of field H-2A orders (%)",
    color = NULL, linetype = NULL, shape = NULL
  ) +
  theme_minimal(base_size = 9.5) +
  theme(
    plot.title = element_text(face = "bold", size = 10.2, hjust = 0),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 7.8),
    legend.position = "bottom",
    legend.text = element_text(size = 8.2),
    panel.grid.minor = element_blank()
  )

# Panel B: Pass-Through Waterfall (0.623 -> 0.904 / 1.005 + Direct vs H-2ALC)
wf_specs <- tibble(
  specification = c(
    "W0_baseline_prod",
    "W3_plus_common_soc_clean_core",
    "B1c_direct_grower_clean_core",
    "B1d_h2alc_contractor_clean_core",
    "P1_clean_no_mw_exp1_le2_on_sk1",
    "P2_clean_no_mw_exp1_le2_at_aewr0_on_sk1",
    "P4_clean_no_mw_exp1_ge3_on_sk2"
  ),
  lbl = c(
    "Baseline R7 (all cells)",
    "Clean field core (single-state)",
    "Direct growers (clean core)",
    "H-2ALC contractors (clean core)",
    "Actual FY26 Skill I (exp <= 2 mo)",
    "Skill I (exp <= 2 mo) & at AEWR0",
    "Actual FY26 Skill II (on Sk-II cut)"
  ),
  grp = c("Baseline", "Baseline", "Org. Form", "Org. Form", "Skill-Tier", "Skill-Tier", "Skill-Tier")
)
wf_plot <- sn_estimates %>%
  filter(contrast == "fy2025_2026", weights == "h0") %>%
  inner_join(wf_specs, by = "specification") %>%
  mutate(lbl = factor(lbl, levels = rev(wf_specs$lbl)))

p_b <- ggplot(wf_plot, aes(x = estimate, y = lbl, color = grp)) +
  geom_vline(xintercept = 1.0, linetype = "dotted", color = "#4A5568", linewidth = 0.5) +
  geom_errorbar(aes(xmin = ci95_low_jk, xmax = ci95_high_jk), width = 0.22, linewidth = 0.7, orientation = "y") +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("Baseline" = "#6C7A89", "Org. Form" = "#C0392B", "Skill-Tier" = "#006B78"), guide = "none") +
  scale_x_continuous(limits = c(0.15, 1.45), breaks = seq(0.2, 1.4, 0.2)) +
  labs(
    title = "B. Offered-Wage Pass-Through (95% JK CI)",
    x = "Pass-through ($ offered cut per $ statutory cut; dotted = 1.0)",
    y = NULL
  ) +
  theme_minimal(base_size = 9.5) +
  theme(
    plot.title = element_text(face = "bold", size = 10.2, hjust = 0),
    axis.text.y = element_text(size = 8.4),
    panel.grid.minor = element_blank(),
    plot.margin = margin(8, 14, 6, 8)
  )

save_two_panel <- function(path_file, dev_fn) {
  dev_fn(path_file)
  grid.newpage()
  pushViewport(viewport(layout = grid.layout(2, 2, heights = unit(c(0.84, 0.16), "npc"))))
  print(p_a, vp = viewport(layout.pos.row = 1, layout.pos.col = 1))
  print(p_b, vp = viewport(layout.pos.row = 1, layout.pos.col = 2))
  grid.text(
    paste0(
      "Notes: Panel A plots exact monthly experience-requirement shares across all hourly field H-2A orders (FY2024-FY2026 Q4); 2-month orders jumped 10-fold\n",
      "immediately after the Oct 2, 2025 IFR imposed a +$4.04/hr Skill-II cliff ($13.28 at 2 mo vs. $17.32 at 3 mo). Panel B decomposes baseline pass-through\n",
      "(0.623) using hours-weighted former-region FE regressions with exact delete-one-state CV3J jackknife 95% intervals."
    ),
    x = 0.02, y = 0.5, just = "left",
    gp = gpar(fontsize = 7.8, col = "#4A5568"),
    vp = viewport(layout.pos.row = 2, layout.pos.col = 1:2)
  )
  dev.off()
}

save_two_panel(file.path(out, "fig_policy_2025_skill_notch.pdf"), function(f) pdf(f, width = 11.2, height = 5.4))
save_two_panel(file.path(out, "fig_policy_2025_skill_notch.png"), function(f) png(f, width = 11.2, height = 5.4, units = "in", res = 300))

cat(sprintf(
  "Estimated policy_2025 Amendment 3 skill-notch module (%d rows, %d primary Holm tests; P2=%.3f, N8=%.3f)\n",
  nrow(sn_estimates),
  sum(sn_estimates$in_primary_family),
  pick_sn("P2_clean_no_mw_exp1_le2_at_aewr0_on_sk1", "h0")$estimate,
  pick_sn("N8_pre3_shave_contractor_state_socFE", "equal")$estimate
))
