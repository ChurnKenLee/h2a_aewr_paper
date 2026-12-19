# Purpose: Exploratory, post-inspection. Do other terms of the H-2A job order
# move with the October 2, 2025 statutory wage cut the way the offered wage
# does? Uses the wage design of code/designs/policy_2025 unchanged: R7 filer by
# state by occupation cells present in two consecutive fiscal years, change in
# the cell mean regressed on the state dose (dollars) with AEWR-region effects,
# baseline-hours or equal weights, delete-one-state jackknife.
# Inputs (read only): h2a_allocated_worksites.parquet,
#   h2a_disclosure_records.parquet, county_year_panel.parquet, AEWR tables,
#   data/intermediate/policy_2025/filer/filer_ids.parquet,
#   data/intermediate/outcomes/job_order_terms.parquet,
#   outputs/tables/policy_2025/wage_estimates.csv (harness reference).
# Outputs: explorations/outcomes/ledger_job_order_terms.csv (every fit),
#   explorations/outcomes/out/job_order_cells.parquet (working file).
# Nothing here is retained for the manuscript or changes policy_2025.

# helpers.R supplies cd_fit, cd_mean, cd_keys, ep_state_frame and the path
# functions. It is sourced read-only; no policy_2025 file is written.
source("code/designs/policy_2025/helpers.R")
out_dir <- file.path("explorations", "outcomes", "out")
dir.create(out_dir, showWarnings = FALSE)

# ---- Rows: copied from code/designs/policy_2025/01_build_wages.R ------------
ids <- read_parquet(path_int("policy_2025", "filer", "filer_ids.parquet")) %>%
  select(fiscal_year, case_number, filer = filer_R7)
cd_keys(ids, c("fiscal_year", "case_number"))
cp <- read_parquet(path_processed("county_year_panel.parquet"),
  col_select = c("county_fips", "state_fips", "aewr_region_id", "emp_farm_2011", "year")) %>%
  filter(year == 2011, !state_fips %in% c("02", "15", "11"), is.finite(emp_farm_2011), emp_farm_2011 > 0) %>%
  group_by(aewr_region_id) %>% filter(n_distinct(state_fips) > 1) %>% ungroup() %>% select(-year)
frame <- ep_state_frame() %>% semi_join(cp, by = "state_fips")
# dose: change in the U.S.-worker Skill I rate (the retained design's dose).
# dose_h2a: change in the H-2A-worker Skill I rate, which is lower.
st <- frame %>% select(state_fips, dose = dose1_us, dose_h2a = dose1_h2a)
disc <- open_dataset(path_int("h2a_disclosure_records.parquet")) %>%
  filter(fiscal_year >= 2023L, fiscal_year <= 2026L) %>%
  select(fiscal_year, case_number, decision_date, soc_code) %>% collect() %>%
  group_by(fiscal_year, case_number) %>%
  summarise(decision = as.Date(cd_first(decision_date)), case_soc = cd_unique(soc_code), .groups = "drop")
nh <- open_dataset(path_int("h2a_allocated_worksites.parquet")) %>%
  filter(fiscal_year >= 2012L, fiscal_year <= 2025L) %>%
  select(period_begin_date, number_of_hours) %>% collect() %>% filter(!is.na(as.Date(period_begin_date)))
nh_mean <- mean(as.numeric(nh$number_of_hours), na.rm = TRUE); rm(nh)
r <- open_dataset(path_int("h2a_allocated_worksites.parquet")) %>%
  filter(fiscal_year >= 2023L, fiscal_year <= 2026L) %>%
  select(fiscal_year, case_number, allocation_id, county_fips_list, adjusted_nbr_workers_certified,
    period_begin_date, period_end_date, number_of_hours, wage_rate, wage_unit, soc_code) %>% collect()
cd_keys(r, "allocation_id")
r <- r %>% mutate(begin = as.Date(period_begin_date), end = as.Date(period_end_date),
    nh_raw = as.numeric(number_of_hours), nh = ifelse(is.na(nh_raw), nh_mean, nh_raw),
    h = as.numeric(end - begin) / 7 * nh * as.numeric(adjusted_nbr_workers_certified),
    wage = as.numeric(wage_rate),
    hourly = toupper(trimws(wage_unit)) %in% c("HOUR", "HOURLY", "HR") & is.finite(wage) & wage > 0 & wage <= 100,
    hourly = hourly) %>%
  left_join(disc, by = c("fiscal_year", "case_number"), relationship = "many-to-one") %>%
  # Occupation is the case's disclosed job-order SOC, as in the retained design.
  mutate(case_soc = substr(trimws(case_soc), 1, 7),
    soc = ifelse(!is.na(case_soc) & grepl("^[0-9]{2}-[0-9]{4}$", case_soc), case_soc, "unknown")) %>%
  filter(!is.na(begin), decision >= as.Date(sprintf("%d-10-01", fiscal_year - 1L)),
    decision <= as.Date(sprintf("%d-09-30", fiscal_year))) %>%
  left_join(ids, by = c("fiscal_year", "case_number"), relationship = "many-to-one") %>%
  mutate(county_fips_list = ifelse(is.na(county_fips_list) | county_fips_list == "", "00000", county_fips_list),
    nc = stringr::str_count(county_fips_list, ",") + 1L) %>%
  separate_rows(county_fips_list, sep = ",") %>%
  mutate(county_fips = harmonize_county_fips_2010(trimws(county_fips_list)), h = h / nc) %>%
  inner_join(cp, by = "county_fips", relationship = "many-to-one") %>%
  filter(!is.na(filer), filer != "", hourly, is.finite(h), h > 0)

# ---- Case-level terms --------------------------------------------------------
num <- function(x) suppressWarnings(as.numeric(gsub(",", "", x)))
yn <- function(x) ifelse(x == "Y", 1, ifelse(x == "N", 0, NA_real_))
terms <- read_parquet(file.path("data", "intermediate", "outcomes", "job_order_terms.parquet")) %>%
  filter(fiscal_year >= 2023L, fiscal_year <= 2026L)
cd_keys(terms, c("fiscal_year", "case_number"))
terms <- terms %>% transmute(fiscal_year, case_number,
  piece_main = as.numeric(!is.na(num(piece_rate_offer)) & num(piece_rate_offer) > 0),
  addendum_a = as.numeric(num(total_addendum_a_records) > 0),
  pay_schedule_any = pmax(piece_main, addendum_a),
  overtime = yn(overtime_pay),
  meals = yn(meals_provided),
  on_call = yn(on_call_requirement),
  drug_screen = yn(drug_screen),
  background_check = yn(criminal_background_check),
  driver = yn(driver_requirements),
  lifting = yn(lifting_requirements),
  lifting_lbs = num(lifting_amount),
  training_any = as.numeric(num(training_months) > 0),
  education_any = as.numeric(!is.na(education_level) & education_level != "None"),
  experience_months = num(work_experience_months),
  emergency = yn(emergency_filing),
  rental_housing = ifelse(type_of_housing %in% c("Employer", "Rental"), as.numeric(type_of_housing == "Rental"), NA_real_),
  beds_per_worker = ifelse(num(total_workers_needed) > 0, num(total_occupancy) / num(total_workers_needed), NA_real_),
  domestic_share = ifelse(num(total_workers_needed) > 0,
    pmax(num(total_workers_needed) - num(total_workers_h2a_requested), 0) / num(total_workers_needed), NA_real_))
# Orders whose Addendum A gives H-2A workers a labeled hourly wage below the
# main-form wage (built by 25_two_tier_wage_lines.py).
tiers <- read_parquet(file.path("data", "intermediate", "outcomes", "two_tier_case.parquet")) %>%
  transmute(fiscal_year, case_number, two_tier = as.numeric(two_tier), h2a_wage_shortfall)
cd_keys(tiers, c("fiscal_year", "case_number"))
r <- r %>% left_join(terms, by = c("fiscal_year", "case_number"), relationship = "many-to-one") %>%
  left_join(tiers, by = c("fiscal_year", "case_number"), relationship = "many-to-one") %>%
  mutate(weeks = as.numeric(end - begin) / 7,
    # Wage of an H-2A worker on the order: the main-form wage less the labeled
    # shortfall where the main form carries the U.S.-worker wage.
    wage_h2a = wage - h2a_wage_shortfall,
    ln_wage_h2a = log(wage_h2a),
    hours_week = nh_raw,
    ln_wage = log(wage),
    ln_hours_week = ifelse(is.finite(hours_week) & hours_week > 0, log(hours_week), NA_real_),
    ln_weeks = ifelse(weeks > 0, log(weeks), NA_real_),
    # Offered pay per position over the contract: hourly rate x weekly hours x weeks.
    ln_pay_position = ln_wage + ln_hours_week + ln_weeks,
    ln_pay_position_h2a = ln_wage_h2a + ln_hours_week + ln_weeks)
stopifnot(!anyNA(r$two_tier), all(r$wage_h2a > 0))
cat("rows:", nrow(r), " share of rows with job-order terms:", round(mean(!is.na(r$meals)), 4), "\n")

outcomes <- c("wage", "ln_wage", "ln_hours_week", "ln_weeks", "ln_pay_position", "hours_week", "weeks",
  "two_tier", "wage_h2a", "ln_wage_h2a", "ln_pay_position_h2a",
  "piece_main", "addendum_a", "pay_schedule_any", "overtime", "meals", "on_call", "drug_screen",
  "background_check", "driver", "lifting", "lifting_lbs", "training_any", "education_any",
  "experience_months", "emergency", "rental_housing", "beds_per_worker", "domestic_share")
cells <- r %>% group_by(filer, state_fips, aewr_region_id, soc, fiscal_year) %>%
  summarise(across(all_of(outcomes), ~ cd_mean(.x, h)), h = sum(h), .groups = "drop")
cd_keys(cells, c("filer", "state_fips", "soc", "fiscal_year"))
stopifnot(is.character(cells$state_fips))
write_parquet(cells, file.path(out_dir, "job_order_cells.parquet"))

# ---- Fits --------------------------------------------------------------------
results <- list()
for (tau in 2024:2026) {
  b <- cells %>% filter(fiscal_year == tau - 1L, soc != "unknown") %>% select(-fiscal_year)
  a <- cells %>% filter(fiscal_year == tau, soc != "unknown") %>% select(-fiscal_year)
  pair <- inner_join(b, a, by = c("filer", "state_fips", "aewr_region_id", "soc"),
    suffix = c("0", "1"), relationship = "one-to-one") %>% left_join(st, by = "state_fips")
  for (y in outcomes) {
    pair$dy <- pair[[paste0(y, "1")]] - pair[[paste0(y, "0")]]
    base_mean <- cd_mean(pair[[paste0(y, "0")]], pair$h0)
    for (w in list("h0", NULL)) {
      fit <- cd_fit(pair, "dy ~ dose | aewr_region_id", "dose", y, w, track = "job_order_terms", tau = tau)$rows
      fit$baseline_mean <- base_mean
      fit$mean_change <- cd_mean(pair$dy, if (is.null(w)) rep(1, nrow(pair)) else pair$h0)
      results[[length(results) + 1]] <- fit
      # The H-2A worker's wage against the H-2A statutory change.
      if (y %in% c("wage_h2a", "ln_wage_h2a", "ln_pay_position_h2a")) {
        fit <- cd_fit(pair, "dy ~ dose_h2a | aewr_region_id", "dose_h2a", y, w, track = "job_order_terms", tau = tau)$rows
        fit$baseline_mean <- base_mean
        fit$mean_change <- cd_mean(pair$dy, if (is.null(w)) rep(1, nrow(pair)) else pair$h0)
        results[[length(results) + 1]] <- fit
      }
    }
  }
  if (tau == 2026L) cat("continuing cells FY2025-FY2026:", nrow(pair), " mean dose (h0):", round(cd_mean(pair$dose, pair$h0), 3),
    " mean H-2A dose (h0):", round(cd_mean(pair$dose_h2a, pair$h0), 3), "\n")
}
res <- bind_rows(results) %>% rename(outcome = specification)

# ---- Harness: the wage row must reproduce the retained design ---------------
ref <- read_csv(file.path("outputs", "tables", "policy_2025", "wage_estimates.csv"), show_col_types = FALSE) %>%
  filter(specification == "occupation_dw", tier == "R7") %>% select(tau, weights, ref_estimate = estimate, ref_n = n)
chk <- res %>% filter(outcome == "wage") %>% left_join(ref, by = c("tau", "weights"))
print(chk %>% select(tau, weights, n, ref_n, estimate, ref_estimate))
stopifnot(nrow(chk) == 6, all(chk$n == chk$ref_n), max(abs(chk$estimate - chk$ref_estimate)) < 1e-8)
cat("harness passed: wage rows match outputs/tables/policy_2025/wage_estimates.csv\n")

# Holm adjustment within the declared primary family, FY2025-FY2026, h0 weights.
primary <- c("ln_wage", "ln_hours_week", "ln_weeks", "ln_pay_position", "pay_schedule_any")
res$p_holm_primary <- NA_real_
k <- res$tau == 2026 & res$weights == "h0" & res$outcome %in% primary & res$term == "dose"
res$p_holm_primary[k] <- p.adjust(res$p[k], method = "holm")
write_csv(res, file.path("explorations", "outcomes", "ledger_job_order_terms.csv"))
cat("wrote ledger:", nrow(res), "fits\n")
