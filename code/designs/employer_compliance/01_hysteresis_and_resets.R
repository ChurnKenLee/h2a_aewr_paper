# Stage 1: 2008-2025 Employer Lock-In (Hysteresis) & Cleaned 2015-2024 Annual AEWR Resets
# Reads cached intermediate/processed artifacts only; writes to $EMPLOYER_COMPLIANCE_WORK.

source("code/designs/employer_compliance/helpers.R")
out <- ec_work_dir()

# ------------------------------------------------------------------------------
# 1. Reconciled Certified Positions (FY2008-FY2025) & R7 Linkage
# ------------------------------------------------------------------------------
alloc_pos <- as.data.table(open_dataset(path_int("h2a_worksite_exposure_audit.parquet")) %>%
  filter(fiscal_year >= 2008L, fiscal_year <= 2025L, case_allocation_reconciled == TRUE) %>%
  select(fiscal_year, case_number, adjusted_nbr_workers_certified, employer_record_role) %>%
  collect())

alloc_case <- alloc_pos[, .(
  pos = sum(as.numeric(adjusted_nbr_workers_certified), na.rm = TRUE),
  any_assoc_master = any(grepl("association", tolower(fcoalesce(employer_record_role, ""))))
), by = .(fiscal_year = as.integer(fiscal_year), case_number)][pos > 0]

fids <- as.data.table(read_parquet(
  path_int("policy_2025", "filer", "filer_ids.parquet"),
  col_select = c("fiscal_year", "case_number", "filer_R7")
))
fids[, `:=`(fiscal_year = as.integer(fiscal_year), filer_R7 = as.character(filer_R7))]
stopifnot(!anyDuplicated(fids, by = c("fiscal_year", "case_number")))

# Preserve explicit Y/N contractor flag from h2a_with_fips.parquet (FY2020-FY2025)
flag_rows <- as.data.table(open_dataset(path_int("h2a_with_fips.parquet")) %>%
  filter(fiscal_year >= 2020L, fiscal_year <= 2025L) %>%
  select(fiscal_year, case_number, h2a_labor_contractor) %>%
  collect())
flags <- flag_rows[, {
  obs <- unique(toupper(trimws(h2a_labor_contractor)))
  .(contractor_flag = if (length(obs) == 1L && obs %in% c("Y", "N")) obs else "unknown")
}, by = .(fiscal_year = as.integer(fiscal_year), case_number)]

alloc_case <- merge(alloc_case, fids, by = c("fiscal_year", "case_number"), all.x = TRUE)
alloc_case <- merge(alloc_case, flags, by = c("fiscal_year", "case_number"), all.x = TRUE)
alloc_case[is.na(contractor_flag), contractor_flag := "not_collected"]

# ------------------------------------------------------------------------------
# 2. 2008-2025 Filer Growth Accounting (Continuing vs Entry/Exit & H-2ALC Share)
# ------------------------------------------------------------------------------
x_all <- alloc_case[!is.na(filer_R7), .(pos = sum(pos), cases = uniqueN(case_number)),
  by = .(id = filer_R7, fiscal_year)]
setorder(x_all, id, fiscal_year)
x_all[, first_fy := min(fiscal_year), by = id]

years <- 2008L:2025L
growth_flows <- rbindlist(lapply(years[-1L], function(t) {
  pr <- merge(
    x_all[fiscal_year == t - 1L, .(id, prev_pos = pos, prev_cases = cases)],
    x_all[fiscal_year == t, .(id, first_fy, cur_pos = pos, cur_cases = cases)],
    by = "id", all = TRUE
  )
  pr[, cont := !is.na(cur_pos) & !is.na(prev_pos)]
  pr[, .(
    fiscal_year = t,
    total_pos = sum(cur_pos, na.rm = TRUE),
    prev_total_pos = sum(prev_pos, na.rm = TRUE),
    net_pos_change = sum(cur_pos, na.rm = TRUE) - sum(prev_pos, na.rm = TRUE),
    continuing_pos_change = sum(cur_pos[cont] - prev_pos[cont]),
    first_appearance_pos = sum(cur_pos[is.na(prev_pos) & first_fy == t]),
    return_after_gap_pos = sum(cur_pos[is.na(prev_pos) & first_fy < t]),
    disappearance_pos = -sum(prev_pos[is.na(cur_pos)]),
    net_case_change = sum(cur_cases, na.rm = TRUE) - sum(prev_cases, na.rm = TRUE),
    continuing_case_change = sum(cur_cases[cont] - prev_cases[cont])
  )]
}))
ec_keys(growth_flows, "fiscal_year")
ec_write(growth_flows, out, "hysteresis_growth_accounting_2008_2025.csv")

# Contractor position totals FY2020-FY2025 (explicit Y/N/unknown)
contractor_annual <- alloc_case[fiscal_year >= 2020L, .(
  positions = sum(pos),
  cases = uniqueN(case_number),
  filers = uniqueN(filer_R7[!is.na(filer_R7)])
), by = .(fiscal_year, contractor_flag)][order(fiscal_year, contractor_flag)]
ec_keys(contractor_annual, c("fiscal_year", "contractor_flag"))
ec_write(contractor_annual, out, "hysteresis_contractor_growth_2020_2025.csv")

# ------------------------------------------------------------------------------
# 3. Non-Association R7 Filer Tenure Retention Hazards & 6-Year Cohort Survival
# ------------------------------------------------------------------------------
fy_filer <- alloc_case[!any_assoc_master & !is.na(filer_R7), .(
  pos = sum(pos, na.rm = TRUE),
  cases = uniqueN(case_number),
  has_y = any(contractor_flag == "Y"),
  has_n = any(contractor_flag == "N")
), by = .(filer = filer_R7, fiscal_year)]
setorder(fy_filer, filer, fiscal_year)

fy_filer[, `:=`(
  first_fy = min(fiscal_year),
  cum_yr_num = seq_len(.N),
  next_fy = shift(fiscal_year, -1L)
), by = filer]
fy_filer[, returns_next_yr := !is.na(next_fy) & next_fy == fiscal_year + 1L]
fy_filer[, tenure_bin := fcase(
  cum_yr_num == 1L, "1_Year_1_entrant",
  cum_yr_num == 2L, "2_Year_2",
  cum_yr_num == 3L, "3_Year_3",
  cum_yr_num %between% c(4L, 5L), "4_Years_4_5",
  cum_yr_num %between% c(6L, 9L), "5_Years_6_9",
  cum_yr_num >= 10L, "6_Years_10_plus"
)]

sub_1524 <- fy_filer[fiscal_year %between% c(2015L, 2024L)]
tenure_anatomy <- sub_1524[, .(
  filer_years = .N,
  share_of_filers = .N / nrow(sub_1524),
  share_of_positions = sum(pos) / sum(sub_1524$pos),
  return_rate_t_plus_1 = mean(returns_next_yr),
  pos_weighted_return_rate = weighted.mean(as.numeric(returns_next_yr), pos),
  mean_pos = mean(pos),
  median_pos = median(pos),
  mean_cases = mean(cases)
), by = tenure_bin][order(tenure_bin)]
ec_keys(tenure_anatomy, "tenure_bin")
ec_write(tenure_anatomy, out, "hysteresis_tenure_anatomy_2015_2024.csv")

# FY2021-FY2024 split by explicit contractor status (Y vs N-only)
sub_2124 <- fy_filer[fiscal_year %between% c(2021L, 2024L) & (has_y | has_n)]
sub_2124[, contractor_any := has_y]
tenure_by_type <- sub_2124[, .(
  filer_years = .N,
  total_pos = sum(pos),
  return_rate_t_plus_1 = mean(returns_next_yr),
  pos_weighted_return_rate = weighted.mean(as.numeric(returns_next_yr), pos),
  mean_pos = mean(pos),
  median_pos = median(pos),
  mean_cases = mean(cases)
), by = .(contractor_any, tenure_bin)][order(contractor_any, tenure_bin)]
ec_keys(tenure_by_type, c("contractor_any", "tenure_bin"))
ec_write(tenure_by_type, out, "hysteresis_tenure_by_contractor_2021_2024.csv")

# 6-year post-entry survival & scale curve (post-washout entrants first_fy 2012..2019)
entrants <- fy_filer[first_fy %between% c(2012L, 2019L) & fiscal_year == first_fy,
  .(filer, cohort = first_fy, init_pos = pos)]
surv_grid <- merge(CJ(filer = entrants$filer, horizon = 0L:6L), entrants, by = "filer")
surv_grid[, target_fy := cohort + horizon]
surv_grid <- merge(surv_grid, fy_filer[, .(filer, target_fy = fiscal_year, pos, cases)],
  by = c("filer", "target_fy"), all.x = TRUE)
surv_grid[, `:=`(active = as.numeric(!is.na(pos) & pos > 0), pos_zero = fcoalesce(pos, 0))]

surv_curve <- surv_grid[, .(
  cohorts_n = .N,
  active_rate = mean(active),
  pos_ratio_all_incl_zeros = sum(pos_zero) / sum(init_pos),
  mean_pos_conditional_active = mean(pos, na.rm = TRUE),
  median_pos_conditional_active = median(pos, na.rm = TRUE),
  mean_cases_conditional_active = mean(cases, na.rm = TRUE)
), by = horizon][order(horizon)]
ec_keys(surv_curve, "horizon")
ec_write(surv_curve, out, "hysteresis_entrant_survival_2012_2019.csv")

# ------------------------------------------------------------------------------
# 4. Cleaned 2015-2024 Annual AEWR Reset Asymmetry (|dAEWR| >= $0.10, +/- $0.01)
# ------------------------------------------------------------------------------
st_map <- unique(as.data.table(open_dataset(path_processed("county_year_panel.parquet")) %>%
  filter(year == 2024L) %>%
  select(state_fips, state_abbrev) %>%
  collect()))
st_map[, state_fips := state_fips(state_fips)]
assert_geo_columns(st_map, "state_fips")
st_map <- st_map[!state_fips %in% EC_NO_FLS]

mw_all <- as.data.table(read_parquet(path_int("state_real_minwages.parquet")))[
  year %between% c(2014L, 2025L),
  .(state_fips = state_fips(state_fips), reference_year = as.integer(year), ag_min = as.numeric(prevailing_ag_min_wage))
]
fls_res <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))[
  occupation_scope %in% c("nonrange_reference", "fls_common_soc_reference") & worker_category == "covered_workers",
  .(state_fips = state_fips(state_fips), reference_year = as.integer(reference_year),
    aewr = as.numeric(aewr), eff_start = as.IDate(effective_start))
]
setorder(fls_res, state_fips, reference_year)
fls_res[, prior_aewr := shift(aewr), by = state_fips]
fls_res <- merge(fls_res, mw_all, by = c("state_fips", "reference_year"), all.x = TRUE)
fls_res <- fls_res[reference_year %between% c(2015L, 2024L) & is.finite(prior_aewr) & abs(aewr - prior_aewr) >= 0.10]
fls_res[, `:=`(
  direction = fifelse(aewr > prior_aewr, "rise", "fall"),
  mw_binds = is.finite(ag_min) & ag_min > aewr + 0.005
)]

dh <- as.data.table(open_dataset(path_int("h2a_disclosure_records.parquet")) %>%
  filter(fiscal_year >= 2014L, fiscal_year <= 2025L) %>%
  select(fiscal_year, case_number, primary_sub, worksite_state, case_received_date,
    decision_date, soc_code, wage_rate, wage_unit) %>%
  collect())
dh <- unique(dh[toupper(fcoalesce(primary_sub, "")) != "SUB" & !is.na(case_number) & nzchar(case_number)])
lookup_st <- c(setNames(state.abb, toupper(state.name)), setNames(state.abb, state.abb))
dh[, `:=`(
  st_abb = unname(lookup_st[toupper(trimws(worksite_state))]),
  receipt = suppressWarnings(as.IDate(substr(case_received_date, 1L, 10L))),
  decision = suppressWarnings(as.IDate(substr(decision_date, 1L, 10L))),
  soc = sub("^(\\d{2}-\\d{4})(\\.\\d{2})?$", "\\1", trimws(soc_code), perl = TRUE),
  offer = suppressWarnings(as.numeric(wage_rate)),
  hourly = toupper(trimws(wage_unit)) %chin% c("HOUR", "HOURLY", "HR")
)]
dh <- merge(dh, st_map, by.x = "st_abb", by.y = "state_abbrev")
dh <- dh[soc %chin% EC_BIG_SIX & hourly & is.finite(offer) & offer > 0 & offer <= 100 &
  !is.na(receipt) & !is.na(decision) & decision >= receipt & as.integer(decision - receipt) <= 180L]
dh <- dh[!case_number %in% dh[, .N, by = case_number][N > 1L, case_number]]

jr <- merge(dh[, .(case_number, state_fips, receipt, offer)], fls_res, by = "state_fips", allow.cartesian = TRUE)
jr[, day := as.integer(receipt - eff_start)]

# Post-effective tight-tolerance direction table (non-MW-binding states)
res_tight <- jr[day >= 0L & day < 56L & mw_binds == FALSE, .(
  cases = .N,
  state_updates = uniqueN(.SD, by = c("state_fips", "reference_year")),
  mean_d_aewr = mean(aewr - prior_aewr),
  hit_new_1ct = mean(abs(offer - aewr) <= 0.01),
  hit_old_1ct = mean(abs(offer - prior_aewr) <= 0.01),
  strictly_above_new = mean(offer > aewr + 0.01),
  mean_prem_over_new = mean(offer - aewr)
), by = direction, .SDcols = c("state_fips", "reference_year", "aewr", "prior_aewr", "offer")][order(direction)]
ec_keys(res_tight, "direction")
ec_write(res_tight, out, "historical_resets_2015_2024.csv")

# Receipt-day event profile across all non-MW-binding updates
jr_win <- jr[day >= -168L & day < 56L & mw_binds == FALSE]
jr_win[, window := fcase(
  day < -112L, "1_days_-168_to_-113",
  day < -56L, "2_days_-112_to_-57",
  day < 0L, "3_days_-56_to_-1",
  default = "4_days_0_to_55"
)]
res_profile <- jr_win[, .(
  cases = .N,
  hit_new_1ct = mean(abs(offer - aewr) <= 0.01),
  hit_old_1ct = mean(abs(offer - prior_aewr) <= 0.01)
), by = .(direction, window)][order(direction, window)]
ec_keys(res_profile, c("direction", "window"))
ec_write(res_profile, out, "historical_resets_event_profile.csv")

cat(sprintf(
  "Stage 01 complete: %d entrant cohorts (yr+6 active=%.3f, pos_ratio=%.3f); resets rise=%.3f vs fall=%.3f\n",
  surv_curve$cohorts_n[1L],
  surv_curve$active_rate[surv_curve$horizon == 6L],
  surv_curve$pos_ratio_all_incl_zeros[surv_curve$horizon == 6L],
  res_tight$hit_new_1ct[res_tight$direction == "rise"],
  res_tight$hit_new_1ct[res_tight$direction == "fall"]
))
