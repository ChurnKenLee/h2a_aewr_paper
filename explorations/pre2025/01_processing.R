# Early 2016 congestion. All contrasts are exploratory, not causal estimates.
# Use the existing one-row-per-case extract. Never use start dates to measure
# queue duration, since the disclosure fields changed between FY2015 and FY2016.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
setDTthreads(4L)
out <- path_root("explorations", "pre2025")
cases <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("case_number", "received", "decision", "filer", "state_fips",
                 "cert0", "req", "begin", "job_title")))
cases <- cases[received >= as.Date("2012-01-01") & decision < as.Date("2025-01-01")]
cases[, `:=`(yr = year(received), mo = month(received), st = state_fips(state_fips),
             days = as.integer(decision - received))]
stopifnot(!anyDuplicated(cases$case_number), all(cases$days >= 0), all(cases$cert0 >= 0))

# Separate June 2015 consular interruption. Count starts already authorized
# before the failure, without assuming an interview or actual arrival date.
starts <- cases[decision < as.Date("2015-06-09") & cert0 > 0 &
                  begin %between% as.Date(c("2015-06-09", "2015-06-30"))]
outage <- starts[, .(applications = .N, filers = uniqueN(filer), positions = sum(cert0),
                     through_june19 = sum(cert0[begin <= as.Date("2015-06-19")]),
                     berry_positions = sum(cert0[grepl("berr", job_title, ignore.case = TRUE)])),
                 by = .(state_fips = st)][order(state_fips)]
stopifnot(!anyNA(outage$state_fips), sum(outage$positions) == sum(starts$cert0))
fwrite(outage, file.path(out, "june_starts.csv"))
cases <- cases[mo <= 6L]
cases[, win := fcase(mo <= 2L, "JanFeb", mo %in% 4:5, "AprMay", default = "other")]
raw <- cases[win != "other", .(
  cases = .N, mean_days = mean(days), median_days = as.numeric(median(days)),
  pct_gt35 = 100 * mean(days > 35L), requested = sum(req), certified = sum(cert0),
  pct_cert_by_35 = 100 * sum(cert0[days <= 35L]) / sum(cert0),
  pct_cert_to_req = 100 * sum(cert0) / sum(req)
), by = .(yr, win)][order(yr, win)]
print(raw[yr %in% 2015:2017])
fwrite(raw, file.path(out, "receipt_windows.csv"))

# Predict filing season from the two prior years, using the R7 filing entity
# and the main worksite state. Keep nonreturners. Compare early vs later
# filers WITHIN each state, weighting each filer-state equally in the regression.
annual <- cases[!is.na(filer) & !is.na(st), .(
  n = .N, window = first(win), applied = 1, certified = as.integer(any(cert0 > 0)),
  positions = sum(cert0), fast_positions = sum(cert0[days <= 35]),
  days = mean(days), gt35 = mean(days > 35), gt28 = mean(days > 28), gt42 = mean(days > 42)
), by = .(yr, filer, st)]
base <- annual[n == 1 & window != "other", .(yr, filer, st, window, baseline = positions)]
prior <- merge(base[, .(yr = yr + 1L, filer, st, window, baseline)],
               base[, .(yr = yr + 2L, filer, st, window)], by = c("yr", "filer", "st", "window"))
target <- annual[, !"window"]
panel <- merge(prior[yr <= 2024], target, by = c("yr", "filer", "st"), all.x = TRUE)
stopifnot(nrow(panel) == nrow(prior[yr <= 2024]), !anyDuplicated(panel, by = c("yr", "filer", "st")))
panel[is.na(applied), `:=`(applied = 0, certified = 0, positions = 0, fast_positions = 0)]
panel[, early := as.integer(window == "JanFeb")]
panel[, `:=`(log_positions = log1p(positions), log_baseline = log1p(baseline))]

# Within-state OLS on the binary calendar indicator is an overlap-weighted
# average of state differences. Record the state deletions and leverage too.
summarize_gap <- function(d, var) {
  x <- d[is.finite(get(var)), .(y = get(var), early, st)]
  g <- x[, .(a = sum(early), b = sum(1 - early),
             diff = mean(y[early == 1]) - mean(y[early == 0])), by = st][a > 0 & b > 0]
  g[, weight := a * b / (a + b)]
  g[, weight := weight / sum(weight)]
  gap <- sum(g$weight * g$diff)
  deletions <- (gap - g$weight * g$diff) / (1 - g$weight)
  data.table(outcome = var, n_early = sum(g$a), n_later = sum(g$b), states = nrow(g),
             effective_states = 1 / sum(g$weight^2), gap, min_drop_state = min(deletions),
             max_drop_state = max(deletions))
}
metrics <- c("days", "gt28", "gt35", "gt42", "applied", "certified",
             "positions", "fast_positions", "log_positions", "log_baseline")
gaps <- panel[, rbindlist(lapply(metrics, function(v) summarize_gap(.SD, v))), by = yr]
setorder(gaps, outcome, yr)
stopifnot(nrow(gaps) == length(metrics) * 11L, all(is.finite(gaps$gap)))
print(gaps[yr == 2016])
fwrite(gaps, file.path(out, "prior_calendar.csv"))

# Compare each filer-state with its own prior January-June. This controls
# persistent differences in processing speed. Exits stay in both count series.
lagged <- annual[, .(yr = yr + 1L, filer, st, days0 = days, gt0 = gt35,
                     positions0 = positions, fast0 = fast_positions)]
delta <- merge(panel, lagged, by = c("yr", "filer", "st"))
stopifnot(nrow(delta) == nrow(panel), all(delta$positions0 == delta$baseline))
delta[, `:=`(d_days = days - days0, d_gt35 = gt35 - gt0,
             d_fast = (fast_positions > 0) - (fast0 > 0),
             d_final = (positions > 0) - (positions0 > 0),
             d_fast_size = log1p(fast_positions) - log1p(fast0),
             d_size = log_positions - log_baseline)]
changes <- delta[, rbindlist(lapply(c("d_days", "d_gt35", "d_fast", "d_final", "d_fast_size", "d_size"),
                    function(v) summarize_gap(.SD, v))), by = yr]
stopifnot(nrow(changes) == 66, all(is.finite(changes$gap)))
fwrite(changes[order(outcome, yr)], file.path(out, "processing_changes.csv"))
