# Remove overlapping event stacks. Compare identical item-market cells with
# their own price 12 months earlier. Each price change enters just once.
source("explorations/price_effects/candidates.R")
source("code/c00_shared/geography.R")
setDTthreads(4L)
setFixest_nthreads(4L)
setFixest_notes(FALSE)
out <- path_root("explorations", "pre2025")
schedule <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
schedule <- schedule[reference_year %in% 2010:2024, .(state_fips = state_fips(state_fips),
                    aewr, reference_year, start = as.Date(effective_start), end = as.Date(effective_end_exclusive))]
calendar <- CJ(state_fips = unique(schedule$state_fips), year = 2011:2024, month = 1:12)[year < 2024 | month < 12]
calendar[, first_day := as.Date(sprintf("%d-%02d-01", year, month))]
calendar[, next_month := as.Date(format(first_day + 32L, "%Y-%m-01"))]
months <- merge(calendar, schedule, by = "state_fips", allow.cartesian = TRUE)[start < next_month & end > first_day]
months[, days := as.integer(pmin(end, next_month) - pmax(start, first_day))]
keys <- c("state_fips", "year", "month")
dated <- months[, .(dated = weighted.mean(log(aewr), days),
                   covered = sum(days) == as.integer(first(next_month) - first(first_day))), by = keys]
jan <- schedule[, .(state_fips, year = reference_year, jan = log(aewr))]
levels <- merge(dated, jan, by = c("state_fips", "year"))
stopifnot(nrow(levels) == 49L * 167L, all(levels$covered), !anyDuplicated(levels, by = keys))
setorder(levels, state_fips, month, year)
levels[, `:=`(dated = dated - shift(dated), jan = jan - shift(jan)), by = .(state_fips, month)]
cost <- as.data.table(read_parquet(file.path(FP_DIR, "cost_shares_state_sector.parquet")))
cost <- cost[, .(state_fips = state_fips(state_fips), sector, s = labor_share * h2a_share_specialty)]
origins <- as.data.table(read_parquet(file.path(FP_DIR, "origin_shares_crop_month.parquet")))
origins <- origins[is_import == FALSE, .(state_fips = state_fips(state_fips), canonical_crop, month, share)]
origins <- merge(origins, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
origins <- merge(origins, cost, by = c("state_fips", "sector"))
weights <- merge(origins, levels[year >= 2012], by = c("state_fips", "month"), allow.cartesian = TRUE)
dose <- weights[, .(dated = sum(share * s * dated), jan = sum(share * s * jan)), by = .(canonical_crop, month, year)]
setorder(dose, canonical_crop, month, year)
counts <- dose[, .N, by = .(canonical_crop, month)]
stopifnot(all(counts$N == ifelse(counts$month == 12, 12, 13)))
for (v in c("dated", "jan")) {
  dose[, (paste0(v, "_lead")) := shift(get(v), type = "lead"), by = .(canonical_crop, month)]
  dose[, (paste0(v, "_lag")) := shift(get(v)), by = .(canonical_crop, month)]
}
dose <- dose[year >= 2013 & (year < 2023 | (year == 2023 & month < 12))]
stopifnot(all(complete.cases(dose)))

run <- function(panel, tier) {
  if (tier == "retail_ads") {
    panel <- panel[is_contiguous_region == TRUE]
    panel[, n_quotes := total_store_ads]
  }
  d <- panel[year %in% 2012:2023 & is.finite(mean_log_price) & n_quotes > 0,
             .(unit_id, canonical_crop, month, year, ym, price = mean_log_price, n_quotes)]
  stopifnot(!anyDuplicated(d, by = c("unit_id", "ym")))
  prev <- d[, .(unit_id, year = year + 1L, month, old = price, n0 = n_quotes)]
  d <- merge(d, prev, by = c("unit_id", "month", "year"))
  d[, `:=`(change = price - old, w = 1 / (1 / n_quotes + 1 / n0))]
  d <- merge(d, dose, by = c("canonical_crop", "month", "year"))
  rbindlist(lapply(c("jan", "dated"), function(clock) {
    d[, `:=`(future = get(paste0(clock, "_lead")), current = get(clock), previous = get(paste0(clock, "_lag")))]
    rbindlist(lapply(c(FALSE, TRUE), function(within_crop_year) {
      f <- if (within_crop_year) change ~ future + current + previous | ym + canonical_crop^year else
        change ~ future + current + previous | ym
      model <- feols(f, data = d, weights = ~w, fixef.rm = "singleton", demeaned = TRUE)
      used <- d[obs(model)]
      # Outcome-year effects are nested in the deleted block, so we can
      # delete each block from the residualized normal equations directly.
      X <- model$X_demeaned
      Y <- model$y_demeaned
      years <- sort(unique(used$year))
      estimates <- vapply(years, function(k) {
        keep <- used$year != k
        lm.wfit(X[keep, ], Y[keep], used$w[keep])$coefficients
      }, numeric(3))
      jack <- sqrt((length(years) - 1) / length(years) * rowSums((estimates - rowMeans(estimates))^2))
      stopifnot(length(coef(model)) == 3, all(is.finite(jack)),
                max(abs(lm.wfit(X, Y, used$w)$coefficients - coef(model))) < 1e-6)
      data.table(tier, clock, within_crop_year, term = names(coef(model)), n = nobs(model),
                 crops = uniqueN(used$canonical_crop), years = length(years), slope = unname(coef(model)),
                 jack_se = jack, min_drop_year = apply(estimates, 1, min), max_drop_year = apply(estimates, 1, max))
    }))
  }))
}
results <- rbind(run(load_fob(), "shipping"), run(load_terminal(), "wholesale"), run(load_retail(), "retail_ads"))
stopifnot(nrow(results) == 36L, all(results$years == 11L))
print(results[clock == "dated" & term == "current"], digits = 3)
fwrite(results, file.path(out, "price_changes.csv"))
