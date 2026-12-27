# Washington reinstatement, July 2024. These are support and reporting checks.
# Neither a matched dollar amount nor a post-order price is a treatment label.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
setDTthreads(4L)
out <- path_root("explorations", "pre2025")
cases <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("fiscal_year", "case_number", "decision", "begin", "end", "cert0", "state_fips")))
cases <- cases[state_fips(state_fips) == "53" & fiscal_year %between% c(2020, 2024) & cert0 > 0]
cases[, cutoff := as.Date(sprintf("%d-07-03", fiscal_year))]
cases <- cases[decision < cutoff & begin <= cutoff & end >= cutoff]
stopifnot(!anyDuplicated(cases$case_number))
lines <- as.data.table(read_parquet(path_int("outcomes", "oflc_addendum_a.parquet"),
  col_select = c("fiscal_year", "case_number", "crop_agricultural_activity", "wage_offer", "per",
                 "piece_rate_units_special_pay")))
lines <- merge(lines, cases, by = c("case_number", "fiscal_year"))
lines <- lines[grepl("cherr", crop_agricultural_activity, ignore.case = TRUE)]
# Figure 3 of Washington's 2020 survey. Only check explicit named varieties,
# a piece-rate unit and pound text. Do not recode inconsistent Hour lines.
lines[, matches := tolower(per) == "piece rate" &
        grepl("pound|lb", piece_rate_units_special_pay, ignore.case = TRUE) &
        ((grepl("dark red", crop_agricultural_activity, ignore.case = TRUE) & as.numeric(wage_offer) == .22) |
         (grepl("lapin", crop_agricultural_activity, ignore.case = TRUE) & as.numeric(wage_offer) == .20) |
         (grepl("sweetheart", crop_agricultural_activity, ignore.case = TRUE) & as.numeric(wage_offer) == .21))]
sample <- lines[, .(cherry_cases = uniqueN(case_number), cherry_lines = .N,
                    flagged_cases = uniqueN(case_number[matches %in% TRUE])), by = fiscal_year][order(fiscal_year)]
print(sample)
fwrite(sample, file.path(out, "cherry_orders.csv"))

# Equal 21-day windows. Omit the week straddling July 3 from the weekly
# terminal counts. Retain the day-level windows intact for movement and FOB.
window <- function(d, full = FALSE) {
  d <- d[commodity == "Cherries" & origin_geo_type == "us_single_state" & year %between% c(2010, 2024)]
  d <- d[state_fips(state_fips) %in% c("41", "53")]
  d[, cutoff := as.Date(sprintf("%d-07-03", year))]
  d[, side := fifelse(report_date < cutoff, "pre", "post")]
  if (full) return(d[month(report_date) %in% 6:8])
  d[report_date >= cutoff - 21 & report_date < cutoff + 21]
}
mov_all <- window(as.data.table(read_parquet(path_int("ams_movement_daily.parquet"),
  col_select = c("year", "report_date", "commodity", "origin_geo_type", "state_fips",
                 "pounds", "movement_source", "is_export"))), full = TRUE)
fob_all <- window(as.data.table(read_parquet(path_int("ams_shipping_point_daily.parquet"),
  col_select = c("year", "report_date", "commodity", "origin_geo_type", "state_fips",
                 "sku_key", "district_raw", "log_price", "has_valid_price"))), full = TRUE)
movement <- window(copy(mov_all))
fob <- window(copy(fob_all))
terminal <- as.data.table(read_parquet(path_int("ams_terminal_market_sku_weekly.parquet"),
  col_select = c("year", "week_min_date", "week_max_date", "commodity", "origin_geo_type",
                 "state_fips", "hub_city")))
terminal[, report_date := week_min_date]
terminal <- window(terminal)[week_max_date < cutoff | (side == "post" & week_max_date < cutoff + 21)]
key <- c("year", "state_fips", "side")
flow <- movement[movement_source == "truck_air_boat" & is_export == FALSE,
                 .(pounds = sum(pounds), movement_dates = uniqueN(report_date)), by = key]
quotes <- fob[has_valid_price == TRUE, .(fob_rows = .N, fob_dates = uniqueN(report_date)), by = key]
hubs <- terminal[, .(terminal_rows = .N, hubs = uniqueN(hub_city)), by = key]
grid <- CJ(year = 2010:2024, state_fips = state_fips(c("41", "53")), side = c("pre", "post"))
coverage <- Reduce(function(x, y) merge(x, y, by = key, all.x = TRUE), list(grid, flow, quotes, hubs))
stopifnot(nrow(coverage) == 60L, !anyDuplicated(coverage, by = key))
print(coverage[year == 2024])
fwrite(coverage, file.path(out, "cherry_coverage.csv"))

# Compare to the same calendar break in every earlier year. Use the mean log
# price change within Washington district-SKU pairs observed on both sides.
ship <- dcast(coverage, year + state_fips ~ side, value.var = "pounds")
ship[, change := log(post / pre)]
gaps <- ship[, .(relative_log_pounds = change[state_fips == "53"] - change[state_fips == "41"]), by = year]
quotes <- fob[state_fips == "53" & has_valid_price == TRUE & is.finite(log_price),
              .(price = mean(log_price)), by = .(year, district_raw, sku_key, side)]
pairs <- dcast(quotes, year + district_raw + sku_key ~ side, value.var = "price")
changes <- pairs[is.finite(post - pre), .(matched_items = .N, wa_log_price = mean(post - pre)), by = year]
comparisons <- merge(gaps, changes, by = "year", all.x = TRUE)
print(comparisons)
fwrite(comparisons, file.path(out, "cherry_windows.csv"))

# Keep identical calendar days in every year. Flag sparse movement coverage.
# The last specification compares weeks before July 3 with weeks from July 16.
test <- function(start, width, omit) {
  pick <- function(z) {
    x <- copy(z)
    x[, t := as.integer(report_date - cutoff) - (start - 3L)]
    x[, side := fifelse(t < 0, "pre", "post")]
    x[t %between% c(-width, -1L) | t %between% c(omit, omit + width - 1L)]
  }
  m <- pick(mov_all)[movement_source == "truck_air_boat" & is_export == FALSE,
                     .(n = uniqueN(report_date), vol = sum(pounds)), by = key]
  a <- merge(grid, m, by = key, all.x = TRUE)
  z <- dcast(a, year + state_fips ~ side, value.var = c("n", "vol"))
  z[, delta := log(vol_post / vol_pre)]
  agg <- z[, .(min_dates = min(n_pre, n_post), relative = delta[state_fips == "53"] - delta[state_fips == "41"]),
           by = year]
  f <- pick(fob_all)[state_fips == "53" & has_valid_price == TRUE & is.finite(log_price),
                     .(price = mean(log_price)), by = .(year, district_raw, sku_key, side)]
  f <- dcast(f, year + district_raw + sku_key ~ side, value.var = "price")
  f <- f[is.finite(post - pre), .(pairs = .N, fob = mean(post - pre)), by = year]
  r <- merge(agg, f, by = "year", all.x = TRUE)
  r[, `:=`(july = start, days = width, skipped = omit, sufficient = !is.na(min_dates) & min_dates >= width / 2)]
  r
}
sens <- rbindlist(list(test(3L, 7L, 0L), test(3L, 14L, 0L), test(3L, 21L, 0L),
                       test(16L, 7L, 0L), test(16L, 14L, 0L), test(3L, 14L, 13L)))
orig <- sens[july == 3 & days == 21]
stopifnot(nrow(sens) == 90, isTRUE(all.equal(orig$relative, comparisons$relative_log_pounds)),
          isTRUE(all.equal(orig$fob, comparisons$wa_log_price)))
fwrite(sens, file.path(out, "cherry_sensitivity.csv"))
