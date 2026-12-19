# Purpose: Exploratory, post-inspection. Did piece rates listed by crop and
# activity in Addendum A move with the October 2, 2025 statutory wage cut?
# Cells are R7 filer by state by crop-or-activity label, present with exactly
# one distinct piece rate in each of two consecutive fiscal years. The change
# in the log piece rate is regressed on the state dose with AEWR-region
# effects and a delete-one-state jackknife, as in the retained wage design.
# Inputs (read only): data/intermediate/outcomes/oflc_addendum_a.parquet,
#   data/intermediate/outcomes/two_tier_case.parquet (case state),
#   data/intermediate/policy_2025/filer/filer_ids.parquet,
#   county_year_panel.parquet and the AEWR tables through ep_state_frame().
# Outputs: explorations/outcomes/ledger_piece_rates.csv.
# Limits: labels and units are free text. A cell is the same label from the
# same filer in the same state; a change of unit under an unchanged label
# cannot be seen and would enter as a rate change.
source("code/designs/policy_2025/helpers.R")

ids <- read_parquet(path_int("policy_2025", "filer", "filer_ids.parquet")) %>%
  select(fiscal_year, case_number, filer = filer_R7)
frame <- ep_state_frame()
cp <- read_parquet(path_processed("county_year_panel.parquet"), col_select = c("state_fips", "aewr_region_id", "year")) %>%
  filter(year == 2011, !state_fips %in% c("02", "15", "11")) %>% distinct(state_fips, aewr_region_id) %>%
  group_by(aewr_region_id) %>% filter(n_distinct(state_fips) > 1) %>% ungroup()
st <- frame %>% semi_join(cp, by = "state_fips") %>% select(state_fips, aewr_region_id, dose = dose1_us)
case_state <- read_parquet(file.path("data", "intermediate", "outcomes", "two_tier_case.parquet")) %>%
  select(fiscal_year, case_number, state_fips, certified)

a <- read_parquet(file.path("data", "intermediate", "outcomes", "oflc_addendum_a.parquet")) %>%
  filter(fiscal_year >= 2023L, fiscal_year <= 2026L) %>%
  mutate(label = trimws(gsub("\\s+", " ", tolower(crop_agricultural_activity))),
    rate = suppressWarnings(as.numeric(gsub(",", "", wage_offer))))
cat("pay units by fiscal year (lines):\n")
print(a %>% count(fiscal_year, per) %>% tidyr::pivot_wider(names_from = fiscal_year, values_from = n))

piece <- a %>% filter(per == "Piece Rate", is.finite(rate), rate > 0, !is.na(label), label != "") %>%
  inner_join(ids, by = c("fiscal_year", "case_number")) %>%
  inner_join(case_state, by = c("fiscal_year", "case_number")) %>%
  filter(!is.na(filer), filer != "", !is.na(state_fips)) %>%
  inner_join(st, by = "state_fips")
cells <- piece %>% group_by(filer, state_fips, aewr_region_id, dose, label, fiscal_year) %>%
  summarise(distinct_rates = n_distinct(rate), rate = first(rate), workers = sum(certified, na.rm = TRUE), .groups = "drop")
cat("filer-state-label-year cells:", nrow(cells), " with one distinct rate:", sum(cells$distinct_rates == 1), "\n")
cells <- cells %>% filter(distinct_rates == 1)
cd_keys(cells, c("filer", "state_fips", "label", "fiscal_year"))

results <- list(); shares <- list()
for (tau in 2024:2026) {
  b <- cells %>% filter(fiscal_year == tau - 1L) %>% select(filer, state_fips, aewr_region_id, dose, label, rate0 = rate, w0 = workers)
  c1 <- cells %>% filter(fiscal_year == tau) %>% select(filer, state_fips, label, rate1 = rate)
  pair <- inner_join(b, c1, by = c("filer", "state_fips", "label"), relationship = "one-to-one") %>%
    mutate(dln = log(rate1) - log(rate0), unchanged = as.numeric(abs(rate1 - rate0) < 1e-9),
      cut = as.numeric(rate1 < rate0 - 1e-9), raised = as.numeric(rate1 > rate0 + 1e-9),
      # A change beyond a factor of two is more likely a different unit.
      plausible = abs(dln) <= log(2))
  # Many "Piece Rate" lines carry the hourly guarantee rather than a rate per
  # unit (for example 13.67 with the note "Guaranteed rate $13.67 per hour").
  # Those fall with the hourly floor by construction, so the two kinds are
  # kept apart: a baseline value of $7.25 or more is read as an hourly figure.
  pair <- pair %>% mutate(kind = ifelse(rate0 >= 7.25, "hourly_like", "per_unit"))
  for (k in c("all", "per_unit", "hourly_like")) {
    d <- if (k == "all") pair else filter(pair, kind == k)
    shares[[length(shares) + 1]] <- tibble(tau = tau, kind = k, cells = nrow(d), filers = n_distinct(d$filer), states = n_distinct(d$state_fips),
      share_unchanged = mean(d$unchanged), share_cut = mean(d$cut), share_raised = mean(d$raised),
      share_implausible = mean(!d$plausible), mean_dln_plausible = mean(d$dln[d$plausible]))
    for (y in c("dln", "unchanged", "cut", "raised")) for (w in list(NULL, "w0")) {
      fit <- cd_fit(filter(d, plausible), paste(y, "~ dose | aewr_region_id"), "dose",
        paste0("piece_rate_", y), w, track = "piece_rates", tau = tau)$rows
      fit$kind <- k
      results[[length(results) + 1]] <- fit
    }
  }
}
sh <- bind_rows(shares); print(as.data.frame(sh), digits = 3)
res <- bind_rows(results) %>% rename(outcome = specification)
write_csv(res, file.path("explorations", "outcomes", "ledger_piece_rates.csv"))
write_csv(sh, file.path("explorations", "outcomes", "piece_rate_change_shares.csv"))
print(as.data.frame(res %>% filter(tau == 2026, weights == "equal") %>% select(kind, outcome, n, states, estimate, low, high, p)), digits = 3)
print(as.data.frame(res %>% filter(outcome == "piece_rate_dln", weights == "equal") %>% select(kind, tau, n, states, estimate, low, high, p)), digits = 3)
