# Map 2011-13 cost exposure to prices through 2011-13 reported shipment
# weights only. Each matched price change is used once per specification.
source("explorations/pre2025/bite_helpers.R")
panel <- county_data()
base <- cost_base(panel)[valid == TRUE, .(cost = sum(payroll) / sum(receipts)), by = state_fips]
stopifnot(nrow(base) == 48, all(is.finite(base$cost)))
read_tier <- function(name) {
  z <- as.data.table(read_parquet(path_processed("food_prices", paste0("panel_", name, "_monthly.parquet"))))
  z[crop_class == "hand_harvested" & year %in% 2011:2024]
}
m <- read_tier("movement_state_crop")
assert_geo_columns(m, "state_fips")
id <- c("canonical_crop", "year", "month")
stopifnot(!anyDuplicated(m, by = c(id, "state_fips")), all(m$state_lbs > 0), all(m$total_lbs > 0))
origins <- m[year <= 2013]
totals <- origins[, .(market = first(total_lbs), variants = uniqueN(total_lbs)), by = id]
stopifnot(all(totals$variants == 1))
totals <- totals[, .(years = .N, market = sum(market)), by = .(canonical_crop, month)][years == 3]
shares <- origins[, .(lbs = sum(state_lbs)), by = .(canonical_crop, month, state_fips)]
shares <- merge(shares, totals, by = c("canonical_crop", "month"))
shares[, share := lbs / market]
stopifnot(all(shares[, sum(share), by = .(canonical_crop, month)]$V1 <= 1 + 1e-8),
          all(shares$state_fips %in% base$state_fips))
# Day-weight each log reference over its actual effective interval. Stop the
# lead series at November 2024 to avoid the December applicability ambiguity.
s <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
s <- s[reference_year %in% 2012:2024, .(state_fips = state_fips(state_fips), aewr,
       from = as.Date(effective_start), until = as.Date(effective_end_exclusive))]
t <- CJ(state_fips = base$state_fips, year = 2013:2024, month = 1:12)[year < 2024 | month < 12]
t[, start := as.Date(sprintf("%d-%02d-01", year, month))]
t[, end := as.Date(format(start + 32L, "%Y-%m-01"))]
days <- merge(t, s, by = "state_fips", allow.cartesian = TRUE)[from < end & until > start]
days[, n := as.integer(pmin(end, until) - pmax(start, from))]
r <- days[, .(rate = weighted.mean(log(aewr), n), full = sum(n) == as.integer(first(end) - first(start))),
          by = .(state_fips, year, month)]
stopifnot(nrow(r) == nrow(t), all(r$full))
r <- merge(r, base, by = "state_fips")
setorder(r, state_fips, month, year)
r[, current := cost * (rate - shift(rate)), by = .(state_fips, month)]
r[, `:=`(next_rate = shift(current, type = "lead"), lag_rate = shift(current)), by = .(state_fips, month)]
r <- r[year %in% 2015:2023 & !(year == 2023 & month == 12)]
terms <- c("current", "next_rate", "lag_rate")
stopifnot(all(complete.cases(r)), nrow(r) == 48 * 107)
r <- merge(r, unique(panel[, .(state_fips, aewr_region_id)]), by = "state_fips")
mix <- merge(r, shares, by = c("state_fips", "month"), allow.cartesian = TRUE)
dose <- mix[, .(current = sum(current * share), next_rate = sum(next_rate * share),
                 lag_rate = sum(lag_rate * share), exposure = sum(cost * share)), by = id]
stopifnot(!anyDuplicated(dose, by = id))
fwrite(dose[, .(crop_months = uniqueN(paste(canonical_crop, month)), states = uniqueN(shares$state_fips),
                crops = uniqueN(canonical_crop), median_cost = median(exposure), p90_cost = quantile(exposure, .90),
                sd_change = sd(current))], file.path(out, "bite_market_support.csv"))

pairs <- function(z, keys) {
  ids <- c(keys, "canonical_crop", "month", "year")
  d <- z[year %in% 2014:2023 & is.finite(value) & is.finite(count) & count > 0,
         c(ids, "value", "count"), with = FALSE]
  stopifnot(!anyDuplicated(d, by = ids))
  old <- copy(d)[, year := year + 1L]
  setnames(old, c("value", "count"), c("lag_price", "lag_count"))
  a <- merge(d, old, by = ids)
  a[, `:=`(change = value - lag_price, weight = 1 / (1 / count + 1 / lag_count))]
  a
}
results <- list()
for (tier in c("shipping", "wholesale", "retail_ads")) {
  if (tier == "shipping") {
    z <- read_tier("fob_sku")
    keys <- c("district_raw", "origin_geo_type", "sku_key")
  } else if (tier == "wholesale") {
    z <- read_tier("terminal_hub_sku")
    keys <- c("hub_city", "sku_key")
  } else {
    z <- read_tier("retail_sku_region")[is_contiguous_region == TRUE]
    z[, n_quotes := total_store_ads]
    keys <- c("region", "sku_key")
  }
  z[, `:=`(value = mean_log_price, count = n_quotes)]
  a <- pairs(z, keys)
  # Regressors and fixed effects are constant within crop-month-year.
  a <- a[, .(price = weighted.mean(change, weight), w = sum(weight), pairs = .N), by = id]
  a <- merge(a, dose, by = id)
  a[, ym := 100L * year + month]
  for (k in c("calendar", "gradient", "crop_year")) {
    fe <- switch(k, calendar = "ym + canonical_crop^month",
                 gradient = "ym + canonical_crop^month + year[exposure]",
                 crop_year = "ym + canonical_crop^month + canonical_crop^year")
    for (cl in c("canonical_crop", "year")) {
      fit <- screen_fit(a, "price", k, paste("current + next_rate + lag_rate |", fe), terms, cl)
      results[[length(results) + 1L]] <- fit[, `:=`(market = tier, available_pairs = sum(a$pairs))]
    }
  }
}
# A separate comparison of origin states for the same crop and month-year.
a <- pairs(m[, .(year, month, canonical_crop, state_fips, value = log(state_lbs), count = 1)], "state_fips")
a <- merge(a, r, by = c("state_fips", "year", "month"))
a[, ym := 100L * year + month]
for (k in c("calendar", "gradient")) {
  fe <- "state_fips^canonical_crop^month + canonical_crop^ym"
  if (k == "gradient") fe <- paste(fe, "+ year[cost]")
  fit <- screen_fit(a, "change", k, paste("current + next_rate + lag_rate |", fe), terms)
  results[[length(results) + 1L]] <- fit[, `:=`(market = "shipments", available_pairs = nrow(a))]
}
est <- rbindlist(results)
stopifnot(nrow(est) == 60, all(is.finite(est$jack_se)))
print(est[term == "current" & cluster != "year", .(market, spec, n, groups, slope, jack_se)], digits = 4)
fwrite(est, file.path(out, "bite_market_changes.csv"))
