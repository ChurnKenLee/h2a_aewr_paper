# Historical seasonality screen for covered crop-sector jobs, 2016-2023.
# Use only 2013-15 capacity to choose each county's peak quarter. Neither
# this calendar nor the annual wage reference is assumed exogenous.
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
capacity <- as.data.table(read_parquet(path_int("downstream", "h2a_county_month_active.parquet"),
                                      col_select = c("county_fips", "year", "month", "active_workers")))
capacity <- capacity[year %between% c(2013, 2023)]
capacity[, county_fips := county_fips(county_fips)]
stopifnot(!anyDuplicated(capacity, by = c("county_fips", "year", "month")))
quarter <- capacity[, .(active = sum(active_workers) / 3),
                    by = .(county_fips, year, qtr = (month - 1L) %/% 3L + 1L)]
base <- quarter[year <= 2015, .(total = sum(active)), by = .(county_fips, qtr)]
peak <- base[, .(peak_qtr = qtr[which.max(total)], unique_peak = sum(total == max(total)) == 1L,
                 peak_total = max(total)), by = county_fips][unique_peak & peak_total > 0]

panel <- as.data.table(read_parquet(path_processed("county_year_panel.parquet"),
                                   col_select = c("county_fips", "state_fips", "aewr_region_id", "year", "aewr")))
panel <- panel[year %between% c(2015, 2024)]
panel[, `:=`(county_fips = county_fips(county_fips), state_fips = state_fips(state_fips))]
setorder(panel, county_fips, year)
stopifnot(all(panel[, .N, by = county_fips]$N == 10L), all(panel$aewr > 0),
          !anyDuplicated(panel, by = c("county_fips", "year")))
panel[, change := log(aewr) - shift(log(aewr)), by = county_fips]
panel[, future := shift(change, type = "lead"), by = county_fips]
ui <- jsonlite::read_json(path_code("designs", "ag_wages", "sources", "ui_h2a_statutes_verified.json"))
excluded <- names(Filter(function(s) s$direct_agriculture == "excluded", ui$states))
panel[, ui_excluded := state_fips %in% state_fips(excluded)]

qwi <- as.data.table(read_parquet(path_int("outcomes", "qwi_crop_industries_county_quarter.parquet"),
  col_select = c("county_fips", "year", "qtr", "industry_code", "slice_type", "slice_value",
                 "qwi_EarnHirNS", "qwi_sEarnHirNS_status", "qwi_EarnS", "qwi_sEarnS_status")))
qwi <- qwi[year %between% c(2013, 2023) & industry_code == "111" & slice_type == "all" & slice_value == "all"]
qwi[, county_fips := county_fips(county_fips)]
keys <- c("county_fips", "year", "qtr")
stopifnot(!anyDuplicated(qwi, by = keys))
# Include counties with any baseline crop record even when subsequent values
# are suppressed. Never fill unobserved earnings with zero.
frame <- merge(panel[year <= 2023], peak[county_fips %in% qwi[year <= 2015, county_fips]], by = "county_fips")
frame <- frame[rep(seq_len(.N), each = 4L)]
frame[, qtr := rep(1:4, .N / 4)]
x <- merge(merge(frame, quarter, by = keys, all.x = TRUE), qwi, by = keys, all.x = TRUE)
stopifnot(nrow(x) == nrow(frame), !anyDuplicated(x, by = keys))
x[is.na(active), active := 0]
x[, usable := as.integer(qwi_sEarnHirNS_status %in% 1 & qwi_sEarnS_status %in% 1 &
                          is.finite(qwi_EarnHirNS) & qwi_EarnHirNS > 0 & is.finite(qwi_EarnS) & qwi_EarnS > 0)]
x[usable == 1, `:=`(new_hire = log(qwi_EarnHirNS), stable = log(qwi_EarnS))]
setorder(x, county_fips, qtr, year)
x[, `:=`(d_new = new_hire - shift(new_hire), d_stable = stable - shift(stable),
         d_capacity = log1p(active) - shift(log1p(active))), by = .(county_fips, qtr)]
x <- x[year >= 2016]
x[, `:=`(peak = as.integer(qtr == peak_qtr), d_gap = d_new - d_stable)]
x[, `:=`(now = peak * change, ahead = peak * future)]

# Region deletion jackknife. Results for the UI subset are especially fragile.
audit <- function(z, outcome, scope) {
  d <- z[is.finite(get(outcome)), .(y = get(outcome), now, ahead, county_fips,
                                   state_fips, aewr_region_id, year, qtr, peak)]
  estimate <- function(data) feols(
    y ~ now + ahead | county_fips^year + county_fips^qtr + state_fips^year^qtr + peak^year,
    data = data, fixef.rm = "singleton", warn = TRUE)
  fit <- estimate(d)
  used <- d[obs(fit)]
  regions <- unique(used$aewr_region_id)
  g <- length(regions)
  drops <- vapply(regions, function(r) coef(estimate(d[aewr_region_id != r])), numeric(2))
  jack <- sqrt((g - 1) / g * rowSums((drops - rowMeans(drops))^2))
  data.table(scope, outcome, term = names(coef(fit)), n = nobs(fit),
             counties = uniqueN(used$county_fips), states = uniqueN(used$state_fips), regions = g,
             coefficient = unname(coef(fit)), jack_se = jack,
             min_drop_region = apply(drops, 1, min), max_drop_region = apply(drops, 1, max))
}
results <- rbindlist(lapply(c("d_capacity", "usable", "d_new", "d_stable", "d_gap"), function(v) {
  rbind(audit(x, v, "all"), audit(x[ui_excluded == TRUE], v, "direct_UI_exclusion_screen"))
}))
stopifnot(nrow(results) == 20, all(is.finite(results$jack_se)))
print(results, digits = 3)
fwrite(results, file.path(out, "seasonal_earnings.csv"))

# Independent support check for following the same citizen worker instead.
# This is a linked sample count, not a transition rate or attrition estimate.
cps <- as.data.table(read_parquet(path_int("cps_morg_ag_wages.parquet"),
  col_select = c("year", "month", "state_fips", "cpsidv", "us_citizen", "is_private_wage",
                 "is_aewr_ag_occ", "ind_crop", "direct_hourwage", "paidhour")))
cps <- cps[year %between% c(2019, 2024) & us_citizen == TRUE & is_private_wage == TRUE &
             cpsidv > 0 & (is_aewr_ag_occ | ind_crop)]
cps[, `:=`(state_fips = state_fips(state_fips), direct = paidhour == 2 & is.finite(direct_hourwage))]
link <- c("cpsidv", "state_fips", "year", "month")
stopifnot(!anyDuplicated(cps, by = link))
pairs <- merge(cps, copy(cps)[, year := year - 1L], by = link)
support <- pairs[, .(occupation = sum(is_aewr_ag_occ.x & is_aewr_ag_occ.y),
                     occupation_direct = sum(is_aewr_ag_occ.x & is_aewr_ag_occ.y & direct.x & direct.y),
                     crop = sum(ind_crop.x & ind_crop.y),
                     crop_direct = sum(ind_crop.x & ind_crop.y & direct.x & direct.y)), by = year][order(year)]
print(support)
fwrite(support, file.path(out, "citizen_pairs.csv"))

# Keep the earnings observations fixed when checking capacity. Distinguish
# a reporting screen determined before 2016 from a selected balanced panel.
prior <- qwi[year %in% 2013:2015 & qwi_sEarnHirNS_status == 1 & qwi_sEarnS_status == 1 &
             qwi_EarnHirNS > 0 & qwi_EarnS > 0, .N, by = county_fips][N == 12, county_fips]
both <- x[is.finite(d_gap)]
balanced <- both[, .N, by = county_fips][N == 32, county_fips]
opposite <- copy(both)
opposite[, peak := as.integer(qtr == (peak_qtr + 1L) %% 4L + 1L)]
opposite[, `:=`(now = peak * change, ahead = peak * future)]
groups <- list(matched = both, prior = both[county_fips %in% prior],
               balanced = both[county_fips %in% balanced], opposite = opposite,
               omit_2020_to_2022 = both[!year %in% 2020:2022])
checks <- rbindlist(lapply(names(groups), function(k) {
  rbindlist(lapply(c("d_gap", "d_capacity"), function(v) audit(groups[[k]], v, k)))
}))
stopifnot(all(checks[, uniqueN(n), by = scope]$V1 == 1), nrow(checks) == 20,
          all(is.finite(checks$jack_se)))
fwrite(checks, file.path(out, "qwi_stability.csv"))

# Same-person citizen hourly pay. Match the reference floor on the twelfth
# of each interview month. The state reference is an exposure proxy only.
links <- pairs[direct.x & direct.y & ind_crop.x & ind_crop.y]
links[, wage_growth := log(direct_hourwage.y / direct_hourwage.x)]
regions <- unique(panel[, .(state_fips, aewr_region_id)])
links <- merge(links, regions, by = "state_fips", all.x = TRUE)
stopifnot(nrow(links) == sum(support$crop_direct),
          all(links[is.na(aewr_region_id), state_fips] %in% state_fips(c("02", "15"))))
links <- links[!is.na(aewr_region_id)]
schedule <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
schedule <- schedule[reference_year %in% 2019:2024, .(state_fips = state_fips(state_fips), aewr,
                    start = as.Date(effective_start), end = as.Date(effective_end_exclusive))]
calendar <- CJ(state_fips = unique(links$state_fips), year = 2019:2024, month = 1:12)
calendar[, when := as.Date(sprintf("%d-%02d-12", year, month))]
calendar <- merge(calendar, schedule, by = "state_fips", allow.cartesian = TRUE)[when >= start & when < end]
stopifnot(!anyDuplicated(calendar, by = c("state_fips", "year", "month")))
setorder(calendar, state_fips, month, year)
calendar[, shock := shift(log(aewr), type = "lead") - log(aewr), by = .(state_fips, month)]
links <- merge(links, calendar[, .(state_fips, year, month, shock)], by = c("state_fips", "year", "month"), all.x = TRUE)
stopifnot(all(is.finite(links$wage_growth + links$shock)), !anyDuplicated(links, by = link))
worker <- function(spec) {
  formula <- if (spec == "calendar") wage_growth ~ shock | year^month else
    wage_growth ~ shock | year^month + state_fips
  estimate <- function(z) feols(formula, data = z, fixef.rm = "singleton")
  model <- estimate(links)
  used <- links[obs(model)]
  reg <- unique(used$aewr_region_id)
  deletes <- vapply(reg, function(r) coef(estimate(links[aewr_region_id != r]))[1], numeric(1))
  g <- length(reg)
  data.table(spec, pairs = nrow(links), used = nrow(used), states = uniqueN(used$state_fips), regions = g,
             slope = unname(coef(model)[1]), jack_se = sqrt((g - 1) / g * sum((deletes - mean(deletes))^2)),
             min_drop_region = min(deletes), max_drop_region = max(deletes))
}
workers <- rbind(worker("calendar"), worker("calendar_and_state"))
stopifnot(all(is.finite(workers$jack_se)))
fwrite(workers, file.path(out, "citizen_wages.csv"))
