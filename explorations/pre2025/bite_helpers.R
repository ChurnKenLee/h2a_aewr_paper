# Local helpers for the pre-2025 bite comparisons. No shared panels are written.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(fixest)
})
setDTthreads(4L)
setFixest_nthreads(4L)
setFixest_notes(FALSE)
out <- path_root("explorations", "pre2025")

county_data <- function() {
  x <- as.data.table(read_parquet(path_processed("county_year_panel.parquet"),
    col_select = c("county_fips", "state_fips", "aewr_region_id", "year", "aewr",
                   "prevailing_ag_min_wage", "farm_cashcrops", "farm_cashanimal", "farm_laborexpense",
                   "nominal_offered_wage_bill_certified_start_year", "man_hours_certified_start_year",
                   "nbr_workers_certified_start_year", "cert_hours_with_hourly_wage_start_year",
                   "cert_hours_at_aewr_start_year", "cert_hours_with_hourly_wage_and_aewr_start_year",
                   "fisher_index", "fisher_quantity_index", "qcew_crop_sector_annual_avg_emplvl")))
  x <- x[year %in% 2011:2024]
  assert_geo_columns(x, c("county_fips", "state_fips", "aewr_region_id"))
  setorder(x, county_fips, year)
  stopifnot(nrow(x) == 3108 * 14, !anyDuplicated(x, by = c("county_fips", "year")),
            all(x$aewr > 0), all(x[, .N, by = county_fips]$N == 14))
  x
}

# Dollar commitments for certified hours with hourly offers, divided by BEA
# receipts (in thousands). Missing wage hours are tracked, not priced at zero
# in the alternative that values them at the annual reference rate.
cost_base <- function(panel) {
  b <- panel[year %in% 2011:2013, .(
    receipts = sum(1000 * (farm_cashanimal + farm_cashcrops)),
    payroll = sum(nominal_offered_wage_bill_certified_start_year),
    missing_value = sum(aewr * (man_hours_certified_start_year - cert_hours_with_hourly_wage_start_year)),
    hours = sum(man_hours_certified_start_year), priced = sum(cert_hours_with_hourly_wage_start_year),
    at_rate = sum(cert_hours_at_aewr_start_year), eligible = sum(cert_hours_with_hourly_wage_and_aewr_start_year)
  ), by = .(county_fips, state_fips)]
  stopifnot(nrow(b) == 3108, all(b$payroll >= 0), all(b$missing_value > -1e-5))
  b[, valid := is.finite(receipts) & receipts > 0]
  b[valid == TRUE, `:=`(cost = payroll / receipts, topup = (payroll + missing_value) / receipts)]
  b[eligible > 0, match_share := at_rate / eligible]
  b
}

# Refit after every group deletion so all nuisance parameters are re-estimated.
# Exactly the same rows enter all slope estimates within a model.
screen_fit <- function(d, outcome, spec, rhs, terms, cluster = "aewr_region_id") {
  z <- copy(d[is.finite(get(outcome))])
  z[, response := get(outcome)]
  if (!"w" %in% names(z)) z[, w := 1]
  f <- as.formula(paste("response ~", rhs))
  stopifnot(nrow(z) > 0, all(is.finite(z$w) & z$w > 0),
            all(complete.cases(z[, c(all.vars(f), cluster), with = FALSE])))
  estimate <- function(frame) feols(f, data = frame, weights = ~w, fixef.rm = "singleton")
  model <- estimate(z)
  used <- z[obs(model)]
  clusters <- sort(unique(used[[cluster]]))
  g <- length(clusters)
  stopifnot(g >= 3L, all(terms %in% names(coef(model))))
  drops <- do.call(cbind, lapply(clusters, function(k) {
    coef(estimate(used[get(cluster) != k]))[terms]
  }))
  stopifnot(all(is.finite(drops)))
  se <- sqrt((g - 1) / g * rowSums((drops - rowMeans(drops))^2))
  beta <- unname(coef(model)[terms])
  data.table(spec, outcome, term = terms, n = nrow(used), cluster, groups = g, slope = beta,
             jack_se = se, low = beta - qt(.975, g - 1) * se, high = beta + qt(.975, g - 1) * se,
             min_drop = apply(drops, 1, min), max_drop = apply(drops, 1, max))
}

# These diagnostics use annual FLS references, independent of whether the
# competing floor or a different occupational rate actually applied.
annual_rates <- function(panel) {
  rates <- unique(panel[, .(state_fips, aewr_region_id, year, aewr, prevailing_ag_min_wage)])
  stopifnot(nrow(rates) == 48 * 14, !anyDuplicated(rates, by = c("state_fips", "year")))
  setorder(rates, state_fips, year)
  rates[, growth := log(aewr) - shift(log(aewr)), by = state_fips]
  rates[, `:=`(previous = shift(growth), future = shift(growth, type = "lead")), by = state_fips]
  rates
}
