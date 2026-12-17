# Stage 3: March 30, 2023 AEWR Occupation-Disaggregation Rule
#   (A) Upward offered-wage pass-through, 5-week vacatur snap-back, FY2025->FY2026
#       non-field reversal, and paired 46-state CV3J upward vs. downward asymmetry check.
#   (B) 45-2091 trucking-wording scrubbing, 7:1 scrubbing-to-unbundling audit,
#       FY2026 non-rebound audit, and honest null continuous-penalty gradients.

source("code/designs/employer_compliance/helpers.R")
out <- ec_work_dir()

# ------------------------------------------------------------------------------
# 1. Canonical 48-State Frame & Statutory Wage Schedules
# ------------------------------------------------------------------------------
st_map <- unique(as.data.table(open_dataset(path_processed("county_year_panel.parquet")) %>%
  filter(year == 2024L) %>%
  select(state_fips, state_abbrev, aewr_region_id) %>%
  collect()))
st_map[, `:=`(state_fips = state_fips(state_fips), aewr_region_id = as.character(aewr_region_id))]
assert_geo_columns(st_map, "state_fips")
st_map <- st_map[!state_fips %in% EC_NO_FLS]
stopifnot(nrow(st_map) == 48L, !anyDuplicated(st_map$state_fips))

fls <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))[
  occupation_scope %in% c("nonrange_reference", "fls_common_soc_reference") &
    worker_category == "covered_workers",
  .(
    state_fips = state_fips(state_fips), aewr = as.numeric(aewr),
    eff_start = as.IDate(effective_start), eff_end = as.IDate(effective_end_exclusive)
  )
]

oews_occ <- as.data.table(read_parquet(path_int("aewr_oews_occupation_rates.parquet")))
oews_occ[, `:=`(
  state_fips = state_fips(state_fips),
  soc = substr(trimws(soc_code), 1L, 7L),
  oews_rate = as.numeric(hourly_aewr),
  eff_start = as.IDate(effective_start),
  eff_end = as.IDate(effective_end_exclusive)
)]

ifr_sk <- as.data.table(read_parquet(path_int("aewr_occupation_skill_rates.parquet")))[
  as.character(effective_start) == "2025-10-02" & worker_category == "US",
  .(
    state_fips = state_fips(state_fips), soc_code = trimws(soc_code),
    skill_level = as.integer(skill_level), rate = as.numeric(hourly_aewr),
    sheet = trimws(source_sheet)
  )
]
ifr_field <- dcast(ifr_sk[soc_code == "FIELD_LIVESTOCK_COMBINED"],
  state_fips ~ paste0("ifr_f_sk", skill_level), value.var = "rate")
ifr_nf <- dcast(ifr_sk[sheet == "Statewide 655.120(b)(1)(ii)"],
  state_fips + soc_code ~ paste0("ifr_nf_sk", skill_level), value.var = "rate")
setnames(ifr_nf, "soc_code", "soc")

fls_on <- function(dt_str) {
  d <- as.IDate(dt_str)
  x <- fls[eff_start <= d & (is.na(eff_end) | eff_end > d), .(state_fips, fls_rate = aewr)]
  stopifnot(!anyDuplicated(x$state_fips))
  x
}
oews_on <- function(dt_str) {
  d <- as.IDate(dt_str)
  x <- oews_occ[eff_start <= d & (is.na(eff_end) | eff_end > d) & is.finite(oews_rate),
    .(state_fips, soc, oews_rate)]
  stopifnot(!anyDuplicated(x[, .(state_fips, soc)]))
  x
}

# ------------------------------------------------------------------------------
# 2. FY2020-FY2026 Primary Disclosures + R7/R5 Linkage + Hours + Requirements
# ------------------------------------------------------------------------------
disc <- as.data.table(open_dataset(path_int("h2a_disclosure_records.parquet")) %>%
  filter(fiscal_year >= 2020L, fiscal_year <= 2026L) %>%
  select(
    fiscal_year, case_number, primary_sub, worksite_state,
    case_received_date, decision_date, soc_code, job_title, wage_rate, wage_unit,
    driver_requirements, additional_job_requirements
  ) %>%
  collect())
disc <- unique(disc[toupper(fcoalesce(primary_sub, "")) != "SUB" & !is.na(case_number) & nzchar(case_number)])

fids <- as.data.table(read_parquet(
  path_int("policy_2025", "filer", "filer_ids.parquet"),
  col_select = c("fiscal_year", "case_number", "filer_R5", "filer_R7")
))
fids[, `:=`(filer_R5 = as.character(filer_R5), filer_R7 = as.character(filer_R7))]
fcases <- as.data.table(read_parquet(
  path_int("policy_2025", "filer", "filer_cases.parquet"),
  col_select = c("fiscal_year", "case_number", "labor_contractor")
))
disc <- merge(disc, fids, by = c("fiscal_year", "case_number"), all.x = TRUE)
disc <- merge(disc, fcases, by = c("fiscal_year", "case_number"), all.x = TRUE)

sites <- as.data.table(open_dataset(path_int("h2a_allocated_worksites.parquet")) %>%
  filter(fiscal_year >= 2020L, fiscal_year <= 2026L) %>%
  select(
    fiscal_year, case_number, worksite_state, adjusted_nbr_workers_certified,
    period_begin_date, period_end_date, number_of_hours
  ) %>%
  collect())
lookup_st <- c(setNames(state.abb, toupper(state.name)), setNames(state.abb, state.abb))
sites[, st_clean := unname(lookup_st[toupper(trimws(worksite_state))])]
nh_mean <- mean(as.numeric(sites$number_of_hours), na.rm = TRUE)
sites[, `:=`(
  b = as.IDate(period_begin_date),
  e = as.IDate(period_end_date),
  nh = fifelse(is.finite(as.numeric(number_of_hours)) & as.numeric(number_of_hours) > 0,
    as.numeric(number_of_hours), nh_mean),
  pos = as.numeric(adjusted_nbr_workers_certified)
)]
sites[, h := fifelse(!is.na(b) & !is.na(e) & e >= b & is.finite(pos) & pos > 0,
  as.numeric(e - b) / 7 * nh * pos, 0)]
case_agg <- sites[, .(
  n_states = uniqueN(st_clean[!is.na(st_clean)]),
  site_st = if (uniqueN(st_clean[!is.na(st_clean)]) == 1L) st_clean[!is.na(st_clean)][1L] else NA_character_,
  cert_hours = sum(h, na.rm = TRUE),
  cert_pos = sum(pos, na.rm = TRUE)
), by = .(fiscal_year, case_number)]
disc <- merge(disc, case_agg, by = c("fiscal_year", "case_number"), all.x = TRUE)

disc[, `:=`(
  soc = sub("^(\\d{2}-\\d{4})(\\.\\d{2})?$", "\\1", trimws(soc_code), perl = TRUE),
  receipt = suppressWarnings(as.IDate(substr(case_received_date, 1L, 10L))),
  offer = suppressWarnings(as.numeric(wage_rate)),
  hourly = toupper(trimws(wage_unit)) %chin% c("HOUR", "HOURLY", "HR"),
  st_abb = unname(lookup_st[toupper(trimws(worksite_state))]),
  title_norm = trimws(gsub("[^A-Z0-9]+", " ", toupper(job_title)))
)]
disc[!grepl("^\\d{2}-\\d{4}$", soc), soc := NA_character_]
disc[!hourly | !is.finite(offer) | offer <= 0 | offer > 100, offer := NA_real_]
disc <- merge(disc, st_map, by.x = "st_abb", by.y = "state_abbrev", all.x = FALSE)

disc_dedup <- unique(disc[, .(
  case_number, fiscal_year, receipt, state_fips, aewr_region_id,
  soc, title_norm, offer, hourly, cert_hours, cert_pos, n_states, site_st,
  filer_R7, filer_R5, labor_contractor
)])
dup_cases <- disc_dedup[, .N, by = case_number][N > 1L, case_number]
disc_dedup <- disc_dedup[!case_number %in% dup_cases]
stopifnot(!anyDuplicated(disc_dedup$case_number))

disc_dedup[, `:=`(
  field = soc %chin% EC_BIG_SIX,
  single_state = !is.na(n_states) & n_states == 1L & !is.na(site_st) &
    site_st == st_map$state_abbrev[match(state_fips, st_map$state_fips)]
)]

# Attach receipt-date FLS, vintage OEWS, and IFR rates
disc_dedup[, fls_at_receipt := NA_real_]
for (i in seq_len(nrow(fls))) {
  f <- fls[i]
  disc_dedup[state_fips == f$state_fips & !is.na(receipt) & receipt >= f$eff_start &
    (is.na(f$eff_end) | receipt < f$eff_end), fls_at_receipt := f$aewr]
}
fls25 <- fls_on("2025-04-01")
disc_dedup <- merge(disc_dedup, fls25[, .(state_fips, fls_2025 = fls_rate)], by = "state_fips", all.x = TRUE)
oews_m22 <- oews_on("2023-10-01"); setnames(oews_m22, "oews_rate", "oews_may22")
oews_m23 <- oews_on("2024-10-01"); setnames(oews_m23, "oews_rate", "oews_may23")
disc_dedup <- merge(disc_dedup, oews_m22, by = c("state_fips", "soc"), all.x = TRUE)
disc_dedup <- merge(disc_dedup, oews_m23, by = c("state_fips", "soc"), all.x = TRUE)
disc_dedup <- merge(disc_dedup, ifr_field, by = "state_fips", all.x = TRUE)
disc_dedup <- merge(disc_dedup, ifr_nf, by = c("state_fips", "soc"), all.x = TRUE)

disc_dedup[, oews_at_receipt := NA_real_]
vint_dates <- unique(oews_occ[, .(eff_start, eff_end)])
for (i in seq_len(nrow(vint_dates))) {
  vs <- vint_dates$eff_start[i]; ve <- vint_dates$eff_end[i]
  sub_r <- oews_occ[eff_start == vs & is.finite(oews_rate), .(state_fips, soc, r_tmp = oews_rate)]
  disc_dedup <- merge(disc_dedup, sub_r, by = c("state_fips", "soc"), all.x = TRUE)
  disc_dedup[!is.na(receipt) & receipt >= vs & (is.na(ve) | receipt < ve), oews_at_receipt := r_tmp]
  disc_dedup[, r_tmp := NULL]
}

disc_dedup[, regime := fcase(
  is.na(receipt), "missing_receipt",
  receipt < as.IDate("2023-03-30"), "1_pre_rule_2020_2023Q2",
  receipt >= as.IDate("2023-03-30") & receipt < as.IDate("2025-08-29"), "2_rule2023_active",
  receipt >= as.IDate("2025-08-29") & receipt < as.IDate("2025-10-02"), "3_vacatur_5wks",
  receipt >= as.IDate("2025-10-02") & receipt < as.IDate("2026-08-03"), "4_ifr2025_schedule1",
  receipt >= as.IDate("2026-08-03"), "5_ifr2026_schedule2"
)]

nf_regime <- disc_dedup[!is.na(soc) & field == FALSE & is.finite(offer) & cert_hours > 0, .(
  cases = .N,
  states = uniqueN(state_fips),
  hours_M = sum(cert_hours) / 1e6,
  mean_offer = weighted.mean(offer, cert_hours),
  median_offer = median(offer),
  share_at_fls = weighted.mean(abs(offer - fifelse(is.na(fls_at_receipt), fls_2025, fls_at_receipt)) <= 0.05, cert_hours, na.rm = TRUE),
  share_at_oews_receipt = weighted.mean(abs(offer - oews_at_receipt) <= 0.05, cert_hours, na.rm = TRUE),
  share_at_ifr_sk1 = weighted.mean(abs(offer - ifr_nf_sk1) <= 0.05, cert_hours, na.rm = TRUE),
  share_at_ifr_sk2 = weighted.mean(abs(offer - ifr_nf_sk2) <= 0.05, cert_hours, na.rm = TRUE)
), by = regime][order(regime)]
ec_keys(nf_regime, "regime")
ec_write(nf_regime, out, "rule2023_nonfield_regime_audit.csv")

# ------------------------------------------------------------------------------
# 3. Part A: 2023 Upward Wage Pass-Through (27 rows) & Paired 46-State Asymmetry
# ------------------------------------------------------------------------------
disc_dedup[, md := format(receipt, "%m-%d")]
disc_dedup[, jfeb_season := fifelse(
  !is.na(receipt) & (md >= "07-01" | md <= "02-28"),
  year(receipt) - as.integer(md <= "02-28"),
  NA_integer_
)]

build_cells <- function(dt, time_col, tier_col = "filer_R7") {
  sub <- dt[!is.na(get(time_col)) & !is.na(get(tier_col)) & nzchar(get(tier_col)) &
    !is.na(soc) & is.finite(offer) & is.finite(cert_hours) & cert_hours > 0]
  sub[, .(
    wage = weighted.mean(offer, cert_hours),
    h = sum(cert_hours),
    single_state = all(single_state),
    field = first(field),
    aewr_region_id = first(aewr_region_id),
    oews_may22 = first(oews_may22),
    oews_may23 = first(oews_may23),
    ifr_nf_sk1 = first(ifr_nf_sk1),
    ifr_nf_sk2 = first(ifr_nf_sk2),
    ifr_f_sk1 = first(ifr_f_sk1)
  ), by = .(filer = get(tier_col), state_fips, soc, period = get(time_col))]
}

cells_jf <- build_cells(disc_dedup[jfeb_season %in% 2021:2024], "jfeb_season", "filer_R7")
cells_jf_r5 <- build_cells(disc_dedup[jfeb_season %in% 2021:2024], "jfeb_season", "filer_R5")
fls_season <- rbindlist(lapply(2021:2024, function(s) {
  x <- fls_on(sprintf("%d-10-01", s))
  x[, period := s]
  x
}))
cells_jf <- merge(cells_jf, fls_season, by = c("state_fips", "period"), all.x = TRUE)
cells_jf_r5 <- merge(cells_jf_r5, fls_season, by = c("state_fips", "period"), all.x = TRUE)

make_pair <- function(cells, p0, p1, post_oews_col = "oews_may22") {
  pr <- merge(cells[period == p0], cells[period == p1],
    by = c("filer", "state_fips", "soc", "aewr_region_id", "field"), suffixes = c("0", "1"))
  oews_post <- pr[[paste0(post_oews_col, "1")]]
  pr[, `:=`(
    dw = wage1 - wage0,
    nf_wedge_pmax = fifelse(field, 0, fifelse(is.finite(oews_post), pmax(oews_post - fls_rate1, 0), NA_real_)),
    nf_wedge_raw = fifelse(field, 0, oews_post - fls_rate1)
  )]
  pr
}

fls23 <- fls_on("2023-10-01"); setnames(fls23, "fls_rate", "fls_2023")
pr_22_23 <- make_pair(cells_jf, 2022L, 2023L, "oews_may22")
pr_22_24 <- make_pair(cells_jf, 2022L, 2024L, "oews_may23")
pr_21_22 <- make_pair(cells_jf, 2021L, 2022L, "oews_may22")
pr_21_22 <- merge(pr_21_22, fls23, by = "state_fips", all.x = TRUE)
pr_21_22[, nf_wedge_pmax := fifelse(field, 0, fifelse(is.finite(oews_may221), pmax(oews_may221 - fls_2023, 0), NA_real_))]
pr_22_23_r5 <- make_pair(cells_jf_r5, 2022L, 2023L, "oews_may22")

disc_dedup[, rev_period := fcase(
  !is.na(receipt) & receipt >= as.IDate("2024-07-08") & receipt <= as.IDate("2025-07-10"), 2025L,
  !is.na(receipt) & receipt >= as.IDate("2025-10-02") & receipt <= as.IDate("2026-08-02"), 2026L,
  default = NA_integer_
)]
cells_rev <- build_cells(disc_dedup[!is.na(rev_period)], "rev_period", "filer_R7")
pr_25_26 <- merge(cells_rev[period == 2025L], cells_rev[period == 2026L],
  by = c("filer", "state_fips", "soc", "aewr_region_id", "field"), suffixes = c("0", "1"))
pr_25_26 <- merge(pr_25_26, fls25[, .(state_fips, fls_2025 = fls_rate)], by = "state_fips", all.x = TRUE)
pr_25_26[, `:=`(
  dw = wage1 - wage0,
  dose_sk1 = fifelse(field, ifr_f_sk11 - fls_2025, ifr_nf_sk11 - pmax(oews_may230, fls_2025)),
  dose_sk2 = fifelse(field, ifr_f_sk11 - fls_2025, ifr_nf_sk21 - pmax(oews_may230, fls_2025))
)]

res_a1 <- list()
add_a1 <- function(df, form, term, id, w = "h0") {
  res_a1[[length(res_a1) + 1L]] <<- ec_jk_fit(df, form, term, id, weight_col = w)
}

add_a1(pr_22_23, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to23_all_stateFE_h0", "h0")
add_a1(pr_22_23, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to23_all_stateFE_eq", NULL)
add_a1(pr_22_23, "dw ~ nf_wedge_raw | state_fips", "nf_wedge_raw", "r23_22to23_all_rawWedge_stateFE_h0", "h0")
add_a1(pr_22_23[single_state0 & single_state1], "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to23_singleSt_stateFE_h0", "h0")
add_a1(pr_22_23[single_state0 & single_state1], "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to23_singleSt_stateFE_eq", NULL)
add_a1(pr_22_23, "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to23_all_state_socFE_h0", "h0")
add_a1(pr_22_23[state_fips != "46"], "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to23_all_state_socFE_dropSD46_h0", "h0")
add_a1(pr_22_23, "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to23_all_state_socFE_eq", NULL)
add_a1(pr_22_23[field == FALSE], "dw ~ nf_wedge_pmax | soc", "nf_wedge_pmax", "r23_22to23_nonfieldOnly_socFE_h0", "h0")
add_a1(pr_22_23[field == FALSE], "dw ~ nf_wedge_pmax | soc", "nf_wedge_pmax", "r23_22to23_nonfieldOnly_socFE_eq", NULL)
add_a1(pr_22_23[field == FALSE], "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to23_nonfieldOnly_state_socFE_h0", "h0")
add_a1(pr_22_23[field == FALSE], "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to23_nonfieldOnly_state_socFE_eq", NULL)
add_a1(pr_22_23, "dw ~ nf_wedge_pmax | filer + state_fips", "nf_wedge_pmax", "r23_22to23_withinFiler_h0", "h0")
add_a1(pr_22_23, "dw ~ nf_wedge_pmax | filer + state_fips", "nf_wedge_pmax", "r23_22to23_withinFiler_eq", NULL)
add_a1(pr_22_23_r5, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to23_R5_stateFE_h0", "h0")
add_a1(pr_22_24, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to24_all_stateFE_h0", "h0")
add_a1(pr_22_24, "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_22to24_all_state_socFE_h0", "h0")
add_a1(pr_22_24[state_fips != "22"], "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_22to24_dropLA_stateFE_h0", "h0")
add_a1(pr_21_22, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_placebo_21to22_all_stateFE_h0", "h0")
add_a1(pr_21_22, "dw ~ nf_wedge_pmax | state_fips", "nf_wedge_pmax", "r23_placebo_21to22_all_stateFE_eq", NULL)
add_a1(pr_21_22, "dw ~ nf_wedge_pmax | state_fips + soc", "nf_wedge_pmax", "r23_placebo_21to22_all_state_socFE_h0", "h0")
add_a1(pr_21_22[field == FALSE], "dw ~ nf_wedge_pmax | soc", "nf_wedge_pmax", "r23_placebo_21to22_nonfieldOnly_socFE_h0", "h0")
add_a1(pr_25_26[field == FALSE], "dw ~ dose_sk1 | aewr_region_id", "dose_sk1", "r25_ifr_nonfieldOnly_sk1_regFE_h0", "h0")
add_a1(pr_25_26[field == FALSE], "dw ~ dose_sk1 | aewr_region_id", "dose_sk1", "r25_ifr_nonfieldOnly_sk1_regFE_eq", NULL)
add_a1(pr_25_26[field == FALSE], "dw ~ dose_sk1 | soc", "dose_sk1", "r25_ifr_nonfieldOnly_sk1_socFE_h0", "h0")
add_a1(pr_25_26[field == FALSE], "dw ~ dose_sk1 | state_fips", "dose_sk1", "r25_ifr_nonfieldOnly_sk1_stateFE_h0", "h0")
add_a1(pr_25_26[field == FALSE], "dw ~ dose_sk2 | state_fips", "dose_sk2", "r25_ifr_nonfieldOnly_sk2_stateFE_h0", "h0")

pt_tbl <- bind_rows(res_a1)
stopifnot(nrow(pt_tbl) == 27L)
ec_keys(pt_tbl, "spec_id")
ec_write(pt_tbl, out, "rule2023_passthrough_estimates.csv")

# Formal paired 46-state CV3J asymmetry comparison vs policy_2025 downward pass-through
p25 <- as.data.table(read_parquet(path_processed("policy_2025", "wage_filer_state_occupation.parquet")))[
  tier == "R7" & soc != "unknown"
]
p25[, `:=`(filer = as.character(filer), state_fips = state_fips(state_fips), aewr_region_id = as.character(aewr_region_id))]
st46 <- merge(st_map[, .(state_fips, aewr_region_id)], fls25[, .(state_fips, rate25 = fls_rate)], by = "state_fips")
st46 <- merge(st46, ifr_field[, .(state_fips, us_sk1 = ifr_f_sk1)], by = "state_fips")
st46[, n_st := .N, by = aewr_region_id]
st46 <- st46[n_st > 1L][, dose_us1 := us_sk1 - rate25]

c26 <- merge(p25[fiscal_year == 2025L], p25[fiscal_year == 2026L],
  by = c("tier", "filer", "state_fips", "aewr_region_id", "soc"), suffixes = c("0", "1"))
c26 <- merge(c26, st46, by = c("state_fips", "aewr_region_id"))
c26[, `:=`(
  dw = wage1 - wage0,
  contractor = fifelse(is.na(contractor0), NA_real_, as.numeric(contractor0 > 0.5)),
  clean_core = common_soc0 & common_soc1 & single_state0 & single_state1 & receipt_new1
)]

asym_test <- function(d_up, d_dn, label) {
  cl <- sort(intersect(unique(d_up$state_fips), unique(d_dn$state_fips)))
  G <- length(cl)
  get_diff <- function(drop_g = NULL) {
    u <- if (is.null(drop_g)) d_up[state_fips %in% cl] else d_up[state_fips %in% cl & state_fips != drop_g]
    d <- if (is.null(drop_g)) d_dn[state_fips %in% cl] else d_dn[state_fips %in% cl & state_fips != drop_g]
    bu <- unname(coef(feols(dw ~ nf_wedge_pmax | state_fips, u, weights = ~h0))["nf_wedge_pmax"])
    bd <- unname(coef(feols(dw ~ dose_us1 | aewr_region_id, d, weights = ~h0))["dose_us1"])
    c(bu = bu, bd = bd, diff = bu - bd)
  }
  full <- get_diff(NULL)
  loos <- do.call(rbind, lapply(cl, get_diff))
  se_d <- sqrt((G - 1) / G * sum((loos[, "diff"] - mean(loos[, "diff"]))^2))
  tibble(
    comparison = label, states = as.integer(G),
    beta_up = full["bu"], beta_down = full["bd"], diff_up_minus_down = full["diff"],
    se_cv3j = se_d,
    ci_low = full["diff"] - qt(0.975, df = G - 1L) * se_d,
    ci_high = full["diff"] + qt(0.975, df = G - 1L) * se_d,
    p_cv3j = 2 * pt(-abs(full["diff"] / se_d), df = G - 1L)
  )
}

pr23_46 <- pr_22_23[is.finite(nf_wedge_pmax) & state_fips %in% st46$state_fips]
asym_tbl <- bind_rows(
  asym_test(pr23_46, c26, "2023_up_vs_2025_all_baseline"),
  asym_test(pr23_46, c26[clean_core == TRUE], "2023_up_vs_2025_cleanCore"),
  asym_test(pr23_46, c26[clean_core == TRUE & contractor == 0], "2023_up_vs_2025_directGrowerClean"),
  asym_test(pr23_46, c26[clean_core == TRUE & contractor == 1], "2023_up_vs_2025_h2alcClean")
)
stopifnot(nrow(asym_tbl) == 4L)
ec_keys(asym_tbl, "comparison")
ec_write(asym_tbl, out, "asymmetry_2023_vs_2025_cv3j.csv")

# ------------------------------------------------------------------------------
# 4. Part B: 45-2091 Trucking-Wording Scrubbing, 7:1 Unbundling & FY2026 Audit
# ------------------------------------------------------------------------------
# Deduplicate FY2022-FY2026 job-order requirement fields directly from upstream
# h2a_disclosure_records.parquet (dropping cross-row field conflicts to NA).
req_src <- disc[fiscal_year >= 2022L, .(
  case_number = trimws(case_number),
  drv_clean = toupper(trimws(driver_requirements)),
  add_clean = trimws(additional_job_requirements)
)]
req_src[!nzchar(drv_clean), drv_clean := NA_character_]
req_src[!nzchar(add_clean), add_clean := NA_character_]
req <- req_src[, .(
  driver_requirements = {
    v <- unique(drv_clean[!is.na(drv_clean)])
    if (length(v) == 1L) v else NA_character_
  },
  additional_job_requirements = {
    v <- unique(add_clean[!is.na(add_clean)])
    if (length(v) == 1L) v else NA_character_
  }
), by = case_number]
dt_txt <- merge(
  disc_dedup[!is.na(receipt) & receipt >= as.IDate("2021-07-01") & !is.na(soc)],
  req, by = "case_number", all.x = TRUE
)
pattern_truck <- "\\bcdl\\b|commercial driv|commercial motor|tractor[ -]?trailer|semi[ -]?truck|public road|26,?001"
dt_txt[, `:=`(
  truck_mention = fifelse(!is.na(additional_job_requirements) & nzchar(additional_job_requirements),
    as.numeric(grepl(pattern_truck, tolower(additional_job_requirements))), NA_real_),
  driver_yes = fifelse(driver_requirements %in% c("Y", "N"), as.numeric(driver_requirements == "Y"), NA_real_),
  quarter = paste0(year(receipt), "Q", quarter(receipt))
)]

ts_regime <- dt_txt[soc %in% c("45-2091", "45-2092", "53-3032") & !is.na(truck_mention), .(
  cases = .N,
  hours_M = sum(cert_hours, na.rm = TRUE) / 1e6,
  truck_mention_rate = mean(truck_mention),
  driver_box_rate = mean(driver_yes, na.rm = TRUE),
  mean_offer = mean(offer, na.rm = TRUE)
), by = .(soc, regime)][order(soc, regime)]
ec_keys(ts_regime, c("soc", "regime"))
ec_write(ts_regime, out, "rule2023_trucking_by_regime.csv")

ts_qtr <- dt_txt[soc %in% c("45-2091", "45-2092", "53-3032") & !is.na(truck_mention), .(
  cases = .N,
  truck_mention_rate = mean(truck_mention),
  driver_box_rate = mean(driver_yes, na.rm = TRUE),
  mean_offer = mean(offer, na.rm = TRUE)
), by = .(soc, quarter)][order(soc, quarter)]
ec_keys(ts_qtr, c("soc", "quarter"))
ec_write(ts_qtr, out, "rule2023_trucking_by_quarter.csv")

# Paired recurring 45-2091 transitions (2021->22 through 2024->25/FY26) & penalty gradient
eq_cells <- dt_txt[soc == "45-2091" & jfeb_season %in% 2021:2025 & !is.na(filer_R7) & !is.na(truck_mention), .(
  mention = mean(truck_mention),
  driver = mean(driver_yes, na.rm = TRUE),
  offer = mean(offer, na.rm = TRUE),
  cases = .N,
  aewr_region_id = first(aewr_region_id)
), by = .(filer = filer_R7, state_fips, title_norm, season = jfeb_season)]

truck_pen <- merge(
  oews_on("2023-10-01")[soc == "53-3032", .(state_fips, oews_truck_23 = oews_rate)],
  fls_on("2023-10-01")[, .(state_fips, fls_23 = fls_rate)],
  by = "state_fips"
)[, truck_penalty_23 := oews_truck_23 - fls_23]

eq_trans <- list()
pen_regs <- list()
for (s0 in 2021L:2024L) {
  s1 <- s0 + 1L
  pr <- merge(eq_cells[season == s0], eq_cells[season == s1],
    by = c("filer", "state_fips", "title_norm", "aewr_region_id"), suffixes = c("0", "1"))
  pr <- merge(pr, truck_pen, by = "state_fips", all.x = TRUE)
  pr[, d_mention := mention1 - mention0]
  eq_trans[[length(eq_trans) + 1L]] <- pr[, .(
    transition = paste0(s0, "->", s1),
    cells = .N, states = uniqueN(state_fips),
    pre_mention = mean(mention0), post_mention = mean(mention1), diff_mention = mean(d_mention),
    pre_driver = mean(driver0, na.rm = TRUE), post_driver = mean(driver1, na.rm = TRUE),
    drop_rate_among_pre1 = mean(mention1[mention0 > 0.5] < 0.5)
  )]
  pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(pr, "d_mention ~ truck_penalty_23", "truck_penalty_23",
    paste0("eq_dmention_noFE_", s0, "_", s1), NULL)
  pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(pr, "d_mention ~ truck_penalty_23 | aewr_region_id", "truck_penalty_23",
    paste0("eq_dmention_regFE_", s0, "_", s1), NULL)
  if (nrow(pr[mention0 > 0.5]) >= 20L) {
    pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(pr[mention0 > 0.5], "d_mention ~ truck_penalty_23", "truck_penalty_23",
      paste0("eq_dropAmongPre1_noFE_", s0, "_", s1), NULL)
    pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(pr[mention0 > 0.5], "d_mention ~ truck_penalty_23 | aewr_region_id", "truck_penalty_23",
      paste0("eq_dropAmongPre1_regFE_", s0, "_", s1), NULL)
  }
}
eq_trans_tbl <- bind_rows(eq_trans)
ec_keys(eq_trans_tbl, "transition")
ec_write(eq_trans_tbl, out, "rule2023_eq_transitions.csv")

# Task unbundling vs text scrubbing audit for pre-rule 45-2091 trucking-language filers
pre_eq <- dt_txt[jfeb_season == 2022L & soc == "45-2091" & !is.na(filer_R7) & truck_mention == 1, .(
  pre_eq_cases = .N, pre_eq_pos = sum(cert_pos, na.rm = TRUE), aewr_region_id = first(aewr_region_id)
), by = .(filer = filer_R7, state_fips)]
post_act <- dt_txt[jfeb_season == 2023L & !is.na(filer_R7), .(
  any_post_filing = .N > 0L,
  post_eq_cases = sum(soc == "45-2091"),
  post_eq_still_truck_text = sum(soc == "45-2091" & fcoalesce(truck_mention, 0) == 1),
  post_truck_53_cases = sum(soc == "53-3032"),
  post_truck_53_pos = sum(cert_pos[soc == "53-3032"], na.rm = TRUE),
  post_total_pos = sum(cert_pos, na.rm = TRUE)
), by = .(filer = filer_R7, state_fips)]
unb <- merge(pre_eq, post_act, by = c("filer", "state_fips"), all.x = TRUE)
for (cc in c("post_eq_cases", "post_eq_still_truck_text", "post_truck_53_cases", "post_truck_53_pos", "post_total_pos")) {
  unb[is.na(get(cc)), (cc) := 0]
}
unb[, any_post_filing := fcoalesce(any_post_filing, FALSE)]
unb[, outcome_class := fcase(
  !any_post_filing, "1_exited_state_window",
  post_eq_cases == 0L & post_truck_53_cases > 0L, "2_full_switch_to_53_3032",
  post_eq_cases > 0L & post_truck_53_cases > 0L, "3_unbundled_kept_45_2091_plus_new_53_3032",
  post_eq_cases > 0L & post_eq_still_truck_text > 0L, "4_kept_45_2091_with_truck_text",
  post_eq_cases > 0L & post_eq_still_truck_text == 0L, "5_scrubbed_truck_text_no_53_3032",
  default = "6_shifted_other_soc"
)]
unb_sum <- unb[, .(
  filer_states = .N,
  share = .N / nrow(unb),
  pre_pos = sum(pre_eq_pos),
  post_total_pos = sum(post_total_pos),
  post_53_pos = sum(post_truck_53_pos)
), by = outcome_class][order(outcome_class)]
stopifnot(nrow(unb_sum) == 6L)
ec_keys(unb_sum, "outcome_class")
ec_write(unb_sum, out, "rule2023_unbundling_audit.csv")

unb <- merge(unb, truck_pen, by = "state_fips", all.x = TRUE)
unb[, `:=`(
  any_53 = as.numeric(post_truck_53_cases > 0L),
  scrubbed_only = as.numeric(outcome_class == "5_scrubbed_truck_text_no_53_3032"),
  exited = as.numeric(!any_post_filing)
)]
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "any_53 ~ truck_penalty_23", "truck_penalty_23", "unb_any53_noFE", NULL)
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "any_53 ~ truck_penalty_23 | aewr_region_id", "truck_penalty_23", "unb_any53_regFE", NULL)
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "scrubbed_only ~ truck_penalty_23", "truck_penalty_23", "unb_scrubbed_noFE", NULL)
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "scrubbed_only ~ truck_penalty_23 | aewr_region_id", "truck_penalty_23", "unb_scrubbed_regFE", NULL)
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "exited ~ truck_penalty_23", "truck_penalty_23", "unb_exited_noFE", NULL)
pen_regs[[length(pen_regs) + 1L]] <- ec_jk_fit(unb, "exited ~ truck_penalty_23 | aewr_region_id", "truck_penalty_23", "unb_exited_regFE", NULL)
pen_tbl <- bind_rows(pen_regs)
ec_keys(pen_tbl, "spec_id")
ec_write(pen_tbl, out, "rule2023_penalty_gradient.csv")

r_up <- pt_tbl %>% filter(spec_id == "r23_22to23_all_stateFE_h0")
cat(sprintf(
  "Stage 03 complete: 2023 upward pass-through = %.3f (CV3J SE %.3f); 45-2091 scrubbed_only = %.1f%%\n",
  r_up$estimate, r_up$se_cv3j, 100 * unb_sum$share[unb_sum$outcome_class == "5_scrubbed_truck_text_no_53_3032"]
))
