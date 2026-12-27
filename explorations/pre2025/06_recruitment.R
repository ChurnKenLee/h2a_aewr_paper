# Fixed recruitment costs, not a wage experiment. First post-change winter is
# November 2019 to February 2020. Assignment uses previous winter only.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
setDTthreads(4L)
d <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("case_number", "filer", "state_fips", "received", "decision", "cert0")))
d <- d[received >= as.Date("2011-11-01") & received < as.Date("2024-03-01") &
       decision < as.Date("2025-01-01") & !is.na(filer) & !is.na(state_fips)]
d <- d[month(received) %in% c(11, 12, 1, 2)]
stopifnot(!anyDuplicated(d$case_number), all(d$cert0 >= 0))
d[, winter := year(received) + as.integer(month(received) >= 11)]
winter <- d[, .(cases = .N, m = month(min(received)), total = sum(cert0)),
            by = .(winter, filer, st = state_fips(state_fips))]
# A risk set of single-application filer-states. The denominator includes
# exits. A change in filing month within the winter still counts as a return.
prior <- winter[cases == 1 & (total %between% c(1, 2) | total %between% c(5, 10)) & winter < 2024,
                .(winter = winter + 1L, st, filer, m, small = total <= 2, last = total)]
x <- merge(prior, winter[, .(winter, st, filer, cases, total)], by = c("winter", "st", "filer"), all.x = TRUE)
stopifnot(nrow(x) == nrow(prior), !anyDuplicated(x, by = c("winter", "st", "filer")))
x[is.na(cases), `:=`(cases = 0L, total = 0)]
x[, `:=`(returned = as.integer(cases > 0), approved = as.integer(total > 0),
         split_proxy = as.integer(cases > 1))]
metrics <- c("returned", "approved", "split_proxy")
gaps <- rbindlist(lapply(metrics, function(metric) {
  cell <- x[, .(a = sum(small), b = sum(!small),
                p_small = mean(get(metric)[small]), p_larger = mean(get(metric)[!small])),
            by = .(winter, st, m)][a > 0 & b > 0]
  cell[, weight := a * b / (a + b)]
  cell[, .(outcome = metric, small_n = sum(a), larger_n = sum(b), states = uniqueN(st),
           small_rate = weighted.mean(p_small, weight), larger_rate = weighted.mean(p_larger, weight),
           gap_pp = 100 * weighted.mean(p_small - p_larger, weight)), by = winter]
}))
setorder(gaps, outcome, winter)
stopifnot(nrow(gaps) == 12L * length(metrics), all(is.finite(gaps$gap_pp)))
print(gaps[outcome == "returned"], digits = 4)
fwrite(gaps, path_root("explorations", "pre2025", "recruitment.csv"))

# Track total positions as well as returns and multiple applications.
# Compare adjacent cohorts holding the state and previous month mix fixed.
x[, d_size := log1p(total) - log1p(last)]
changes <- rbindlist(lapply(c(metrics, "d_size"), function(v) {
  cell <- x[, .(a = sum(small), b = sum(!small),
                gap = mean(get(v)[small]) - mean(get(v)[!small])), by = .(winter, st, m)][a > 0 & b > 0]
  lagged <- cell[, .(winter = winter + 1L, st, m, gap0 = gap, a0 = a, b0 = b)]
  z <- merge(cell, lagged, by = c("winter", "st", "m"))
  z[, w := 1 / (1 / a + 1 / b + 1 / a0 + 1 / b0)]
  z[, {
    diff <- gap - gap0
    drops <- vapply(unique(st), function(k) weighted.mean(diff[st != k], w[st != k]), numeric(1))
    .(outcome = v, cells = .N, states = uniqueN(st), small_n = sum(a), larger_n = sum(b),
      previous = weighted.mean(gap0, w), current = weighted.mean(gap, w),
      change = weighted.mean(diff, w), min_drop_state = min(drops), max_drop_state = max(drops))
  }, by = winter]
}))
stopifnot(nrow(changes) == 44L, all(is.finite(changes$change)))
fwrite(changes[order(outcome, winter)], path_root("explorations", "pre2025", "recruitment_changes.csv"))
