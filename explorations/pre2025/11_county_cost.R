# Frozen 2011-13 cost proxy and annual changes. No missing acreage is
# classified as zero, and synthetic Fisher series are separate outcomes.
source("explorations/pre2025/bite_helpers.R")
panel <- county_data()
b <- cost_base(panel)[valid == TRUE]
cap <- quantile(b$cost, .99, names = FALSE)
b[, `:=`(capped = pmin(cost, cap), filled = pmin(topup, quantile(topup, .99, names = FALSE)))]
support <- b[, .(counties = .N, positive = sum(payroll > 0), median = median(cost),
                 p90 = quantile(cost, .9), p99 = cap, largest = max(cost), above_cap = sum(cost > cap),
                 coverage = sum(priced) / sum(hours), unpriced_only = sum(hours > 0 & priced == 0),
                 pooled = sum(payroll) / sum(receipts))]
print(support)
fwrite(support, file.path(out, "bite_cost_support.csv"))

acres <- as.data.table(read_parquet(path_int("downstream", "acreage_fsa_county_crop_year.parquet"),
  col_select = c("county_fips", "year", "crop_class", "acres")))
acres <- acres[year %in% 2013:2024 & crop_class %in% c("labor", "mech")]
assert_geo_columns(acres, "county_fips")
acres <- acres[, .(acres = sum(acres)), by = .(county_fips, year, crop_class)]
acres <- dcast(acres, county_fips + year ~ crop_class, value.var = "acres")
x <- merge(panel, b[, .(county_fips, capped, cost, filled)], by = "county_fips")
x <- merge(x, acres, by = c("county_fips", "year"), all.x = TRUE)
x <- merge(x, annual_rates(panel)[, .(state_fips, year, growth, previous, future)],
           by = c("state_fips", "year"))
setorder(x, county_fips, year)
stopifnot(nrow(x) == 14 * nrow(b), !anyDuplicated(x, by = c("county_fips", "year")))
positive_log <- function(v) log(fifelse(is.finite(v) & v > 0, v, NA_real_))
x[, `:=`(certified = log1p(nbr_workers_certified_start_year),
         hours_cert = log1p(man_hours_certified_start_year),
         labor_acres = log1p(labor), mech_acres = log1p(mech),
         crop_jobs = positive_log(qcew_crop_sector_annual_avg_emplvl),
         farm_pay = positive_log(farm_laborexpense),
         price = positive_log(fisher_index), output = positive_log(fisher_quantity_index))]
metrics <- c("certified", "hours_cert", "labor_acres", "mech_acres", "crop_jobs", "farm_pay", "price", "output")
x[, (metrics) := lapply(.SD, function(v) v - shift(v)), by = county_fips, .SDcols = metrics]
x <- x[year %in% 2015:2024]
# Controls allow a county-specific average growth rate, any state-year
# change, and a common year-specific gradient in the frozen cost share.
models <- list()
info <- list()
for (k in c("capped", "raw", "topup", "no_gradient", "through_2024")) {
  z <- copy(x[year <= 2023 | k == "through_2024"])
  z[, exposure := switch(k, raw = cost, topup = filled, capped)]
  z[, `:=`(current = exposure * growth, next_rate = exposure * future, lag_rate = exposure * previous)]
  terms <- if (k == "through_2024") c("current", "lag_rate") else c("current", "next_rate", "lag_rate")
  controls <- if (k == "no_gradient") "county_fips + state_fips^year" else
    "county_fips + state_fips^year + year[exposure]"
  rhs <- paste(paste(terms, collapse = " + "), "|", controls)
  # Measure concentration after projecting the current regressor on all
  # other terms. Report on the complete certification frame.
  proj <- feols(as.formula(paste("current ~", paste(terms[-1], collapse = " + "), "|", controls)), data = z)
  stopifnot(nobs(proj) == nrow(z))
  z[, info_weight := resid(proj)^2 / sum(resid(proj)^2)]
  r <- z[, .(share = sum(info_weight)), by = aewr_region_id]
  cc <- z[, .(share = sum(info_weight)), by = county_fips]
  info[[k]] <- data.table(spec = k, max_county = max(cc$share), max_region = max(r$share),
                          effective_regions = 1 / sum(r$share^2), ss = sum(resid(proj)^2))
  models[[k]] <- rbindlist(lapply(metrics, function(v) screen_fit(z, v, k, rhs, terms)))
}
est <- rbindlist(models)
stopifnot(nrow(est) == 14L * length(metrics), all(is.finite(est$jack_se)))
print(est[spec == "capped" & term == "current"], digits = 3)
fwrite(est, file.path(out, "bite_cost_changes.csv"))
fwrite(rbindlist(info), file.path(out, "bite_cost_concentration.csv"))
