# Stage 2: November 14, 2022 H-2ALC Surety-Bond Threshold Bunching
# Production promotion of explorations/historical_usage/policy/bond_thresholds.R.
# Preserves exact sample definitions, placebos, split-year leads, total-needed check,
# and filer/state-clustered uncertainty with deletion ranges.

source("code/designs/employer_compliance/helpers.R")
out <- ec_work_dir()

fields <- c(
  "fiscal_year", "case_number", "case_received_date", "decision_date",
  "type_of_employer_application", "h2a_labor_contractor",
  "nbr_workers_requested", "worksite_state"
)
x <- as.data.table(read_parquet(path_int("h2a_disclosure_records.parquet"), col_select = all_of(fields)))
x <- x[fiscal_year %between% c(2020L, 2025L)]
x[, `:=`(
  received = suppressWarnings(as.IDate(substr(case_received_date, 1L, 10L))),
  decision = suppressWarnings(as.IDate(substr(decision_date, 1L, 10L))),
  workers = suppressWarnings(as.numeric(nbr_workers_requested))
)]
x <- unique(x[, .(
  fiscal_year, case_number, received, decision, type_of_employer_application,
  h2a_labor_contractor, workers, worksite_state
)])
x <- x[nzchar(case_number) & !duplicated(case_number) & !duplicated(case_number, fromLast = TRUE)]

# Two full April-March receipt cycles avoiding the 2022 rule transition
x[, era := fcase(
  received >= as.IDate("2020-04-01") & received < as.IDate("2022-04-01"), "early",
  received >= as.IDate("2023-04-01") & received < as.IDate("2025-04-01"), "late"
)]
x <- x[!is.na(era) & as.integer(decision - received) %between% c(0L, 180L) &
  type_of_employer_application == "Individual Employer" &
  h2a_labor_contractor %chin% c("Y", "N") & workers > 0 & workers == floor(workers)]
stopifnot(nrow(x) > 0L, !anyDuplicated(x$case_number))
x[, contractor := h2a_labor_contractor == "Y"]

sample_tbl <- x[, .(cases = .N), by = .(era, contractor)][order(era, contractor)]
ec_keys(sample_tbl, c("era", "contractor"))
ec_write(sample_tbl, out, "bond_sample.csv")

# Attach R7 filer IDs for filer-clustered inference
ids <- unique(as.data.table(read_parquet(
  path_int("policy_2025", "filer", "filer_ids.parquet"),
  col_select = c("fiscal_year", "case_number", "filer_R7")
)))
ids[, `:=`(fiscal_year = as.integer(fiscal_year), filer_R7 = as.character(filer_R7))]
stopifnot(!anyDuplicated(ids, by = c("fiscal_year", "case_number")))
x <- merge(x, ids, by = c("fiscal_year", "case_number"), all.x = TRUE)
x[, `:=`(
  id = fifelse(is.na(filer_R7), paste0("unmatched_", case_number), filer_R7),
  late = as.integer(era == "late"),
  alc = as.integer(contractor),
  receipt_year = fcase(
    received < as.IDate("2021-04-01"), "2020/21",
    received < as.IDate("2022-04-01"), "2021/22",
    received < as.IDate("2024-04-01"), "2023/24",
    default = "2024/25"
  )
)]

thresholds <- data.table(
  k = c(25L, 50L, 75L, 100L, 150L, 200L, 250L, 300L, 35L, 60L, 85L, 110L, 125L, 175L, 225L, 275L),
  kind = rep(c("existing_step", "new_step", "placebo_low", "placebo_high"), each = 4L)
)

counts <- list()
local_bins <- list()
for (i in seq_len(nrow(thresholds))) {
  k <- thresholds$k[i]
  kd <- thresholds$kind[i]
  slice <- copy(x[workers >= k - 5L & workers < k + 5L])
  local_bins[[i]] <- slice[, `:=`(cutoff = k, kind = kd, below = as.integer(workers < k))]
  for (w in c(1L, 3L, 5L)) {
    loc <- x[workers >= k - w & workers < k + w]
    cells <- loc[, .(below = sum(workers < k), at = sum(workers == k), total = .N), by = .(era, contractor)]
    cells <- merge(CJ(era = c("early", "late"), contractor = c(FALSE, TRUE)),
      cells, by = c("era", "contractor"), all.x = TRUE)
    for (nm in c("below", "at", "total")) setnafill(cells, cols = nm, fill = 0)
    counts[[length(counts) + 1L]] <- cells[, `:=`(k = k, width = w, kind = kd)]
  }
}
tab <- rbindlist(counts)
local <- rbindlist(local_bins)

groups <- tab[, .(below = sum(below), at = sum(at), total = sum(total)),
  by = .(kind, width, era, contractor)][, below_share := below / total][order(kind, width, contractor, era)]
ec_keys(groups, c("kind", "width", "era", "contractor"))
ec_write(groups, out, "bond_groups.csv")

# Complete integer distribution around new steps (150, 200, 250, 300)
dist <- local[kind == "new_step", .(cases = .N), by = .(delta = workers - cutoff, era, contractor)]
dist <- merge(CJ(delta = -5L:4L, era = c("early", "late"), contractor = c(FALSE, TRUE)),
  dist, by = c("delta", "era", "contractor"), all.x = TRUE)
dist[is.na(cases), cases := 0L]
dist[, pct := 100 * cases / sum(cases), by = .(era, contractor)]
setorder(dist, contractor, era, delta)
ec_keys(dist, c("contractor", "era", "delta"))
ec_write(dist, out, "bond_distribution.csv")

# Unified 21-row bond_estimates.csv (12 local-window DiD + 9 exact-one-below DiD)
did_stat <- function(s) {
  ct <- s[, .(p = mean(below)), by = .(alc, late)]
  if (nrow(ct) != 4L) return(NA_real_)
  ct[, sum(p * (2L * alc - 1L) * (2L * late - 1L))]
}

est_rows <- list()
for (grp in c("new_step", "existing_step", "placebo_high", "placebo_low")) {
  for (w in c(1L, 3L, 5L)) {
    s <- local[kind == grp & workers >= cutoff - w & workers < cutoff + w]
    fit <- fixest::feols(below ~ alc * late, data = s, vcov = ~id, notes = FALSE)
    ci_f <- as.numeric(confint(fit)["alc:late", ])
    ci_s <- as.numeric(confint(fit, vcov = ~worksite_state)["alc:late", ])
    drop_st <- vapply(unique(s$worksite_state), function(st) did_stat(s[worksite_state != st]), 0.0)
    drop_fl <- vapply(unique(s$id), function(j) did_stat(s[id != j]), 0.0)
    est_rows[[length(est_rows) + 1L]] <- tibble(
      estimand = "local_below_cutoff", group = grp, window_or_width = paste0("pm", w),
      cases = as.integer(nrow(s)), filers = as.integer(uniqueN(s$id)), states = as.integer(uniqueN(s$worksite_state)),
      estimate = did_stat(s),
      filer_ci_lo = ci_f[1L], filer_ci_hi = ci_f[2L],
      state_ci_lo = ci_s[1L], state_ci_hi = ci_s[2L],
      state_del_min = min(drop_st, na.rm = TRUE), state_del_max = max(drop_st, na.rm = TRUE),
      filer_del_min = min(drop_fl, na.rm = TRUE), filer_del_max = max(drop_fl, na.rm = TRUE)
    )
  }
}

large <- x[workers %between% c(100, 349)]
for (dsn in c("new_step", "placebo_high", "all_large_100_349")) {
  if (dsn == "all_large_100_349") {
    s <- copy(large)
    s[, below := as.integer(workers %in% c(149, 199, 249, 299))]
  } else {
    s <- copy(local[kind == dsn])
    s[, below := as.integer(workers == cutoff - 1L)]
  }
  for (per in c("both_windows", "split_early_placebo", "split_late_stability")) {
    u <- if (per == "both_windows") copy(s) else if (per == "split_early_placebo") copy(s[late == 0L]) else copy(s[late == 1L])
    if (per != "both_windows") u[, late := as.integer(receipt_year %chin% c("2021/22", "2024/25"))]
    fit <- fixest::feols(below ~ alc * late, data = u, vcov = ~id, notes = FALSE)
    ci_f <- as.numeric(confint(fit)["alc:late", ])
    ci_s <- as.numeric(confint(fit, vcov = ~worksite_state)["alc:late", ])
    drop_st <- vapply(unique(u$worksite_state), function(st) did_stat(u[worksite_state != st]), 0.0)
    drop_fl <- vapply(unique(u$id), function(j) did_stat(u[id != j]), 0.0)
    est_rows[[length(est_rows) + 1L]] <- tibble(
      estimand = "exact_one_below", group = dsn, window_or_width = per,
      cases = as.integer(nrow(u)), filers = as.integer(uniqueN(u$id)), states = as.integer(uniqueN(u$worksite_state)),
      estimate = did_stat(u),
      filer_ci_lo = ci_f[1L], filer_ci_hi = ci_f[2L],
      state_ci_lo = ci_s[1L], state_ci_hi = ci_s[2L],
      state_del_min = min(drop_st, na.rm = TRUE), state_del_max = max(drop_st, na.rm = TRUE),
      filer_del_min = min(drop_fl, na.rm = TRUE), filer_del_max = max(drop_fl, na.rm = TRUE)
    )
  }
}

bond_est <- bind_rows(est_rows)
stopifnot(nrow(bond_est) == 21L)
ec_keys(bond_est, c("estimand", "group", "window_or_width"))
ec_write(bond_est, out, "bond_estimates.csv")

# Check total workers needed consistency on exact-one-below cases
crew_sizes <- unique(as.data.table(read_parquet(
  path_int("h2a_disclosure_records.parquet"),
  col_select = c("fiscal_year", "case_number", "nbr_workers_needed")
))[fiscal_year %between% c(2020L, 2025L), .(
  fiscal_year, case_number, needed = suppressWarnings(as.numeric(nbr_workers_needed))
)])
crew_sizes <- crew_sizes[!duplicated(crew_sizes, by = c("fiscal_year", "case_number")) &
  !duplicated(crew_sizes, by = c("fiscal_year", "case_number"), fromLast = TRUE)]
crew <- merge(local[kind == "new_step"], crew_sizes, by = c("fiscal_year", "case_number"), all.x = TRUE)
stopifnot(nrow(crew) == nrow(local[kind == "new_step"]), sum(is.finite(crew$needed)) > 0.95 * nrow(crew))
total_needed_tbl <- crew[, .(
  cases = .N,
  total_known = sum(is.finite(needed)),
  same_as_request = sum(needed == workers, na.rm = TRUE),
  total_at_or_above_step = sum(needed >= cutoff, na.rm = TRUE),
  smaller_inconsistent = sum(needed < workers, na.rm = TRUE)
), by = .(era, contractor, one_below = workers == cutoff - 1L)][order(era, contractor, one_below)]
ec_keys(total_needed_tbl, c("era", "contractor", "one_below"))
ec_write(total_needed_tbl, out, "bond_total_needed.csv")

main_1b <- bond_est %>% filter(estimand == "exact_one_below", group == "new_step", window_or_width == "both_windows")
cat(sprintf(
  "Stage 02 complete: 2022 bond exact-one-below DiD = %+.3f (filer 95%% CI [%+.3f, %+.3f], n=%d)\n",
  main_1b$estimate, main_1b$filer_ci_lo, main_1b$filer_ci_hi, main_1b$cases
))
