# The 2020 Farm Labor report was released on 2021-02-11. The 2021 AEWR
# became applicable on 2021-02-23. A diagnostic of the opportunity to revise
# demand before filing. Both calendar groups ultimately faced the higher rate.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
setDTthreads(4L)
out <- path_root("explorations", "pre2025")
d <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("case_number", "case_status", "received", "decision", "begin", "filer", "state_fips",
                 "aewr_region_id", "cert0", "req", "soc", "wage", "hourly")))
d <- d[received >= as.Date("2015-12-01") & decision < as.Date("2025-01-01") &
         (month(received) <= 6L | month(received) == 12L)]
d[, `:=`(yr = year(received) + as.integer(month(received) == 12L), st = state_fips(state_fips))]
d <- d[yr <= 2024 & !is.na(aewr_region_id) & !is.na(st) & !is.na(filer)]
stopifnot(!anyDuplicated(d$case_number), all(is.finite(d$req)))
rates <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
rates <- dcast(rates[reference_year %in% 2017:2021, .(st = state_fips(state_fips), reference_year, aewr)],
               st ~ reference_year, value.var = "aewr")
# Keep the same 2021 geographical pattern in all placebo years.
rates[, `:=`(old = `2020`, new = `2021`, growth = log(`2021` / `2020`),
             excess = log(`2021` / `2020`) - log(`2020` / `2017`) / 3)]
d <- merge(d, rates, by = "st", all.x = TRUE)
stopifnot(all(is.finite(d$excess)), all(d$new > d$old))
d[, feb11 := as.Date(sprintf("%d-02-11", yr))]
d[, offset := as.integer(begin - feb11)]
offers <- d[received %between% as.Date(c("2021-01-01", "2021-03-31")) &
              hourly & soc %in% c("45-2091", "45-2092", "45-2093")]
offers[, phase := fcase(received < feb11, "1_before",
                        received < as.Date("2021-02-23"), "2_between", default = "3_after")]
matches <- offers[, .(cases = .N, old_matches = sum(abs(wage - old) < 0.005),
                      new_matches = sum(abs(wage - new) < 0.005)), by = phase][order(phase)]
print(matches)
fwrite(matches, file.path(out, "february_offers.csv"))

# Receipt is not job-order submission. Assign using only the two prior seasons'
# start calendars, with 42 days either side of the ambiguous filing window.
season <- d[, .(
  n = .N, start = first(offset), request = sum(req), cert = sum(cert0), filed = 1,
  withdrawal = as.integer(all(grepl("WITHDRAWN", toupper(case_status)))),
  denial = as.integer(all(grepl("DENIED", toupper(case_status)))),
  after_news = mean(received >= feb11), after_reset = mean(received >= feb11 + 12),
  region = first(aewr_region_id), excess = first(excess), growth = first(growth)
), by = .(yr, st, filer)]
base <- season[n == 1 & (start %between% c(18, 59) | start %between% c(76, 117))]
base[, late := as.integer(start >= 76)]
frame <- merge(base[, .(yr = yr + 1L, st, filer, late, region, excess, growth,
                        lag_req = request, lag_cert = cert, first_offset = start,
                        lag_withdrawal = withdrawal, lag_denial = denial)],
               base[, .(yr = yr + 2L, st, filer, late, lag2_req = request, second_offset = start)],
               by = c("yr", "st", "filer", "late"))
x <- merge(frame[yr <= 2024], season[, .(yr, st, filer, request, cert, filed, after_news, after_reset,
                                         withdrawal, denial)],
           by = c("yr", "st", "filer"), all.x = TRUE)
stopifnot(nrow(x) == nrow(frame[yr <= 2024]), !anyDuplicated(x, by = c("yr", "st", "filer")))
x[is.na(filed), `:=`(request = 0, cert = 0, filed = 0)]
x[, `:=`(d_req = log1p(request) - log1p(lag_req), d_cert = log1p(cert) - log1p(lag_cert),
         prior_change = log1p(lag_req) - log1p(lag2_req))]

# Collapse to state-specific late-minus-early differences. Weight n1*n0/(n1+n0)
# gives the slope from equal-filer-state OLS with state FE and a late intercept.
fit <- function(group, outcome, measure, return_drops = FALSE) {
  z <- group[is.finite(get(outcome)), .(y = get(outcome), late, st, region, shock = get(measure))]
  s <- z[, .(a = sum(late), b = sum(1 - late), delta = mean(y[late == 1]) - mean(y[late == 0])),
         by = .(st, region, shock)][a > 0 & b > 0]
  s[, w := a * b / (a + b)]
  s[, info := w * (shock - weighted.mean(shock, w))^2]
  leverage <- s[, .(total = sum(info)), by = region]$total / sum(s$info)
  slope <- function(t) unname(coef(lm(delta ~ shock, data = t, weights = w))[2])
  drops <- vapply(unique(s$region), function(r) slope(s[region != r]), numeric(1))
  if (return_drops) {
    return(data.table(outcome, omitted = c("none", as.character(unique(s$region))),
                      slope = c(slope(s), drops)))
  }
  data.table(outcome, measure, early_n = sum(s$b), late_n = sum(s$a),
             states = nrow(s), regions = length(leverage), effective_regions = 1 / sum(leverage^2),
             gap = weighted.mean(s$delta, s$w), slope = slope(s),
             min_drop_region = min(drops), max_drop_region = max(drops))
}
metrics <- c("after_news", "after_reset", "filed", "d_req", "d_cert", "prior_change")
fits <- x[, rbindlist(lapply(metrics, function(v) {
  rbind(fit(.SD, v, "excess"), fit(.SD, v, "growth"))
})), by = yr]
stopifnot(nrow(fits) == length(metrics) * 2L * 7L, all(is.finite(fits$slope)))
print(fits[yr == 2021])
fwrite(fits[order(yr, outcome, measure)], file.path(out, "february_calendar.csv"))

# Repeated filer-state-occupation cells before and after the reset. Keep one
# equal-weight mean per side within each cell. Other years use their own rates.
raw <- as.data.table(read_parquet(path_int("h2a_disclosure_records.parquet"),
  col_select = c("fiscal_year", "case_number", "case_received_date", "decision_date", "nbr_workers_requested")))
hist <- raw[fiscal_year == 2021, .(rows = .N, requests = uniqueN(nbr_workers_requested),
                                 receipts = uniqueN(case_received_date), decisions = uniqueN(decision_date)),
            by = case_number]
fwrite(hist[, .(rows = sum(rows), ids = .N, repeated = sum(rows > 1), revised_counts = sum(requests > 1),
                multiple_receipts = sum(receipts > 1), multiple_decisions = sum(decisions > 1))],
       file.path(out, "february_versions.csv"))
sched <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
sched <- sched[reference_year %between% c(2018, 2024),
               .(st = state_fips(state_fips), yr = reference_year, target = aewr)]
stopifnot(!anyDuplicated(sched, by = c("st", "yr")))
sample <- merge(d[month(received) %in% 1:3 & hourly & soc %in% c("45-2091", "45-2092", "45-2093")],
                sched, by = c("st", "yr"))
sample[, `:=`(phase = fcase(received < feb11, "before", received < feb11 + 12, "between", default = "after"),
             match_rate = as.numeric(abs(wage - target) < 0.005), decided_late = decision >= feb11 + 12)]
stopifnot(all(is.finite(sample$match_rate)), nrow(sample[yr == 2021]) == nrow(offers))
cells <- sample[, .(rate = mean(match_rate)), by = .(yr, st, filer, soc, phase)]
wide <- dcast(cells, yr + st + filer + soc ~ phase, value.var = "rate")
repeats <- wide[is.finite(before + after), .(cells = .N, filers = uniqueN(filer), states = uniqueN(st),
                early = mean(before), late = mean(after), difference = mean(after - before)), by = yr]
fwrite(repeats, file.path(out, "february_repeats.csv"))
by_decision <- sample[yr == 2021, .(cases = .N, old_matches = sum(abs(wage - old) < 0.005),
                  new_matches = sum(match_rate)), by = .(phase, decided_late)]
fwrite(by_decision, file.path(out, "february_decisions.csv"))

# Move the outer edges toward the ambiguous band. Maintain both lag tests.
sens <- rbindlist(lapply(c(42L, 28L, 21L), function(width) {
  sub <- x[first_offset >= 60 - width & second_offset >= 60 - width &
           first_offset <= 75 + width & second_offset <= 75 + width]
  z <- sub[, rbindlist(lapply(c("d_req", "d_cert", "after_news", "prior_change"),
                               function(v) fit(.SD, v, "excess"))), by = yr]
  z[, days := width]
}))
stopifnot(nrow(sens) == 84L, all(is.finite(sens$slope)))
fwrite(sens, file.path(out, "february_bands.csv"))

# Compare with the prior three calendar gradients, deleting the same region
# in all years. Decompose the certified change into requests and the gap
# between certifications and requests. This gap is defined even for exits.
x[, `:=`(d_gap = d_cert - d_req, no_cert = as.numeric(request > 0 & cert == 0) -
                              as.numeric(lag_req > 0 & lag_cert == 0))]
x[, `:=`(no_by_withdrawal = as.numeric(request > 0 & cert == 0 & withdrawal == 1) -
                             as.numeric(lag_req > 0 & lag_cert == 0 & lag_withdrawal == 1),
         no_by_denial = as.numeric(request > 0 & cert == 0 & denial == 1) -
                             as.numeric(lag_req > 0 & lag_cert == 0 & lag_denial == 1))]
counts <- x[, .(eligible = .N, no_cert = sum(request > 0 & cert == 0),
                withdrawals = sum(request > 0 & cert == 0 & withdrawal == 1),
                denials = sum(request > 0 & cert == 0 & denial == 1)), by = .(yr, late)]
fwrite(counts[order(yr, late)], file.path(out, "february_noncertification.csv"))
contrasts <- rbindlist(lapply(c(42L, 28L, 21L), function(width) {
  sub <- x[yr <= 2021 & first_offset >= 60 - width & second_offset >= 60 - width &
           first_offset <= 75 + width & second_offset <= 75 + width]
  vars <- c("d_req", "d_cert", "d_gap", "no_cert", "no_by_withdrawal", "no_by_denial")
  z <- sub[, rbindlist(lapply(vars, function(v) {
    fit(.SD, v, "excess", TRUE)
  })), by = yr]
  stopifnot(all(is.finite(z$slope)))
  grid <- CJ(outcome = unique(z$outcome), omitted = unique(z$omitted), yr = 2018:2021)
  z <- merge(grid, z, by = c("outcome", "omitted", "yr"), all.x = TRUE)
  z[, slope := fifelse(is.na(slope), slope[omitted == "none"], slope), by = .(yr, outcome)]
  differences <- z[, .(slope_2021 = slope[yr == 2021], pre = mean(slope[yr < 2021]),
                        difference = slope[yr == 2021] - mean(slope[yr < 2021])),
                   by = .(omitted, outcome)]
  differences[, {
    drops <- difference[omitted != "none"]
    g <- length(drops)
    .(days = width, regions = g, slope = slope_2021[omitted == "none"], pre = pre[omitted == "none"],
      change = difference[omitted == "none"], jack_se = sqrt((g - 1) / g * sum((drops - mean(drops))^2)),
      min_drop = min(drops), max_drop = max(drops))
  }, by = outcome]
}))
stopifnot(nrow(contrasts) == 18L, all(is.finite(contrasts$jack_se)),
          all(abs(contrasts[outcome == "d_req", change] + contrasts[outcome == "d_gap", change] -
                  contrasts[outcome == "d_cert", change]) < 1e-8))
fwrite(contrasts, file.path(out, "february_contrasts.csv"))
