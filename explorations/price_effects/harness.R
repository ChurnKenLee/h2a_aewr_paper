# Purpose: One harness for every price-effect candidate. A candidate is a panel,
# an outcome, an exposure (the predicted full-pass-through farm-gate price
# change), fixed effects and a cluster. The harness estimates the pass-through
# rate rho around a pseudo-event in October of each placebo year, uses the
# spread of those placebo estimates as the noise level, and only then estimates
# the real October 2025 event. Post-inspection exploratory work.
# Inputs: data/processed/food_prices/*.parquet, data/intermediate/price_effects/*.parquet
# Outputs: none directly; callers write explorations/price_effects/ledger.json

source("code/paths.R")

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(fixest)
  library(jsonlite)
})

setFixest_notes(FALSE)

PX_DIR <- path_int("price_effects")
FP_DIR <- path_processed("food_prices")
PX_HOME <- path_root("explorations", "price_effects")
VARIANTS <- c("E_main", "E_low", "E_alt", "E_cap")
PLACEBO_YEARS <- 2007L:2023L
REAL_YEAR <- 2025L
END_YM <- 202611L
# A candidate is "powered" when full pass-through sits at least this many
# placebo root-mean-squares from zero.
POWER_THRESHOLD <- 2

# Last calendar month of an event window: k = 0 is October of event year `py`.
end_ym <- function(py, kmax) {
  tot <- py * 12L + 9L + kmax
  (tot %/% 12L) * 100L + tot %% 12L + 1L
}

# Rows from January three years before the event to event month `kmax`, with
# one treatment column per exposure variant.
prep_window <- function(spec, py, kmax) {
  d <- spec$data[ym >= (py - 3L) * 100L + 1L & ym <= end_ym(py, kmax)]
  if (nrow(d) == 0L) return(NULL)
  d[, k := (year - py) * 12L + month - 10L]
  if (!any(d$k >= 0L) || !any(d$k < 0L)) return(NULL)
  if (spec$dose_mode == "static") {
    # Exposure is a column of the panel and switches on fully at k = 0.
    for (v in spec$variants) set(d, j = paste0("t_", v), value = d[[v]] * (d$k >= 0L))
  } else {
    # Exposure follows the state-by-month share of H-2A work under the new rule.
    ex <- spec$exposure_k[k <= kmax, c(spec$keys, "k", spec$variants), with = FALSE]
    d <- merge(d, ex, by = c(spec$keys, "k"), all.x = TRUE, sort = FALSE)
    for (v in spec$variants) {
      x <- d[[v]]
      x[is.na(x)] <- 0
      set(d, j = paste0("t_", v), value = x)
    }
  }
  d
}

fit_formula <- function(spec, rhs) {
  as.formula(paste0(spec$outcome, " ~ ", rhs, " | ", spec$fe))
}

run_feols <- function(spec, fml, d) {
  args <- list(fml, data = d, cluster = as.formula(paste0("~", spec$cluster)))
  if (!is.null(spec$weights)) args$weights <- as.formula(paste0("~", spec$weights))
  tryCatch(do.call(feols, args), error = function(e) {
    message("feols skipped (", spec$id, "): ", conditionMessage(e))
    NULL
  })
}

# One event year, all exposure variants in one call.
fit_event <- function(spec, py, kmax, d = NULL) {
  if (is.null(d)) d <- prep_window(spec, py, kmax)
  if (is.null(d)) return(NULL)
  tv <- paste0("t_", spec$variants)
  live <- tv[vapply(tv, function(x) sd(d[[x]]) > 0, logical(1))]
  if (length(live) == 0L) return(NULL)
  rhs <- if (length(live) == 1L) live else paste0("sw(", paste(live, collapse = ", "), ")")
  fit <- run_feols(spec, fit_formula(spec, rhs), d)
  if (is.null(fit)) return(NULL)
  fits <- if (inherits(fit, "fixest_multi")) as.list(fit) else list(fit)
  rbindlist(lapply(seq_along(fits), function(i) {
    f <- fits[[i]]
    ct <- coeftable(f)
    nm <- live[i]
    if (!(nm %in% rownames(ct))) return(NULL)
    data.table(
      id = spec$id, variant = sub("^t_", "", nm), kmax = kmax, py = py,
      b = unname(ct[nm, "Estimate"]), se = unname(ct[nm, "Std. Error"]),
      n_obs = f$nobs, n_clusters = uniqueN(d[[spec$cluster]])
    )
  }))
}

# Placebo estimates only: uses no outcome data after the latest placebo window.
screen_candidate <- function(spec, kmaxes = c(13L, 10L)) {
  years <- if (is.null(spec$placebo_years)) PLACEBO_YEARS else spec$placebo_years
  runs <- rbindlist(lapply(kmaxes, function(km) {
    rbindlist(lapply(years, function(py) fit_event(spec, py, km)))
  }))
  if (nrow(runs) == 0L) return(list(runs = runs, stats = data.table()))
  stats <- runs[, {
    rms <- sqrt(mean(b^2))
    # Share of placebo years in which a planted full pass-through would beat
    # the 90th percentile of the other placebo years' absolute estimates.
    detect <- if (.N >= 5L) {
      mean(vapply(seq_len(.N), function(j) abs(b[j] + spec$rho_full) > quantile(abs(b[-j]), 0.9), logical(1)))
    } else {
      NA_real_
    }
    .(n_placebo = .N, placebo_mean = mean(b), placebo_sd = sd(b), placebo_rms = rms,
      median_cluster_se = median(se), power_ratio = spec$rho_full / rms,
      detect_rate_full = detect, median_n_obs = as.numeric(median(n_obs)),
      n_clusters = as.integer(median(n_clusters)))
  }, by = .(id, variant, kmax)]
  stats[, powered := power_ratio >= POWER_THRESHOLD]
  list(runs = runs, stats = stats)
}

classify <- function(b, ri_p, powered, rho_full) {
  if (is.na(b) || is.na(ri_p)) return("not estimated")
  if (is.na(rho_full)) {
    # Outcomes with no full-pass-through benchmark (quantities, promotions).
    return(if (ri_p < 0.10) "effect by placebo rank" else "no detectable effect; power not defined")
  }
  beyond_cap <- b > 2 * rho_full || b < -1 * rho_full
  if (ri_p < 0.10 && beyond_cap) return("confounded: significant but larger than the cost share allows")
  if (!isTRUE(powered)) return("underpowered")
  if (ri_p < 0.10 && b > 0) return("informative effect")
  if (ri_p < 0.10) return("informative effect, wrong sign")
  "informative null: full pass-through would have been detected"
}

# Real event, with inference from the placebo distribution.
estimate_candidate <- function(spec, screen, kmaxes = c(13L, 10L), extras = TRUE) {
  real <- rbindlist(lapply(kmaxes, function(km) fit_event(spec, REAL_YEAR, km)))
  if (nrow(real) == 0L) return(NULL)
  real <- merge(real, screen$stats, by = c("id", "variant", "kmax"), all.x = TRUE)
  real[, ri_p := vapply(seq_len(.N), function(i) {
    pb <- screen$runs[variant == real$variant[i] & kmax == real$kmax[i]]$b
    if (length(pb) < 5L) return(NA_real_)
    (1 + sum(abs(pb) >= abs(real$b[i]))) / (length(pb) + 1)
  }, numeric(1))]
  real[, `:=`(
    rho_full = spec$rho_full,
    ci90_lo = b - 1.645 * placebo_rms,
    ci90_hi = b + 1.645 * placebo_rms,
    verdict = mapply(classify, b, ri_p, powered, MoreArgs = list(rho_full = spec$rho_full))
  )]
  out <- list(real = real)
  if (!extras) return(out)

  v1 <- spec$variants[1]
  d <- prep_window(spec, REAL_YEAR, 13L)
  s_col <- if (spec$dose_mode == "static") v1 else paste0("S_", v1)

  # Yearly path on the static exposure; reference is January-September 2025.
  d[, yr_f := fifelse(k >= 0L & year == REAL_YEAR, REAL_YEAR + 0.5, as.numeric(year))]
  d[, s_static := get(s_col)]
  es <- run_feols(spec, fit_formula(spec, paste0("i(yr_f, s_static, ref = ", REAL_YEAR, ")")), d)
  if (!is.null(es)) {
    ct <- coeftable(es)
    out$event_study <- data.table(
      id = spec$id, period = as.numeric(sub("yr_f::([0-9.]+):s_static", "\\1", rownames(ct))),
      b = ct[, "Estimate"], se = ct[, "Std. Error"]
    )
  }

  # Dose-response: quartiles of the static exposure, least exposed as reference.
  qs <- unique(quantile(d$s_static, c(0.25, 0.5, 0.75)))
  if (length(qs) == 3L) {
    d[, dose_bin := 4L - findInterval(s_static, qs)]
    d[, post := as.integer(k >= 0L)]
    bf <- run_feols(spec, fit_formula(spec, "i(dose_bin, post, ref = 1)"), d)
    if (!is.null(bf)) {
      ct <- coeftable(bf)
      out$bins <- merge(
        data.table(id = spec$id, dose_bin = as.integer(sub("dose_bin::([0-9]+):post", "\\1", rownames(ct))),
                   b = ct[, "Estimate"], se = ct[, "Std. Error"]),
        d[, .(mean_exposure = mean(s_static), n = .N), by = dose_bin], by = "dose_bin", all = TRUE
      )
    }
  }

  # Leave one group out (crops for market-level designs, states for origin-level).
  loo_col <- if (is.null(spec$loo_col)) "canonical_crop" else spec$loo_col
  groups <- sort(unique(d[[loo_col]]))
  solo <- spec
  solo$variants <- v1
  loo <- rbindlist(lapply(groups, function(g) {
    r <- fit_event(solo, REAL_YEAR, 13L, d = d[get(loo_col) != g])
    if (is.null(r)) NULL else data.table(dropped = as.character(g), b = r$b)
  }))
  if (nrow(loo) > 0L) {
    out$loo <- list(
      group = loo_col, n = nrow(loo), min_b = min(loo$b), max_b = max(loo$b),
      drop_for_min = loo$dropped[which.min(loo$b)], drop_for_max = loo$dropped[which.max(loo$b)]
    )
  }
  out
}

# Reversal test: a separate pass-through rate before (k <= 10) and after
# (k >= 11) the August 2026 ruling. Returns late minus early for one year.
fit_split <- function(spec, py) {
  solo <- spec
  solo$variants <- spec$variants[1]
  d <- prep_window(solo, py, 13L)
  if (is.null(d)) return(NULL)
  tcol <- paste0("t_", solo$variants)
  d[, t_early := get(tcol) * (k <= 10L)]
  d[, t_late := get(tcol) * (k >= 11L)]
  if (sd(d$t_late) == 0 || sd(d$t_early) == 0) return(NULL)
  f <- run_feols(solo, fit_formula(solo, "t_early + t_late"), d)
  if (is.null(f)) return(NULL)
  cf <- coef(f)
  if (!all(c("t_early", "t_late") %in% names(cf))) return(NULL)
  data.table(id = spec$id, py = py, b_early = cf[["t_early"]], b_late = cf[["t_late"]],
             diff = cf[["t_late"]] - cf[["t_early"]])
}

# ---------------------------------------------------------------------------
# Ledger: one JSON file, entries keyed by candidate id and stage.
# ---------------------------------------------------------------------------
ledger_path <- file.path(PX_HOME, "ledger.json")

read_ledger <- function() {
  if (!file.exists(ledger_path)) return(list())
  fromJSON(ledger_path, simplifyVector = FALSE)
}

write_ledger_entry <- function(id, stage, payload) {
  led <- read_ledger()
  key <- paste(id, stage, sep = "::")
  led[[key]] <- c(list(id = id, stage = stage, written_utc = format(Sys.time(), tz = "UTC", usetz = TRUE)), payload)
  led <- led[order(names(led))]
  tmp <- paste0(ledger_path, ".tmp")
  writeLines(toJSON(led, auto_unbox = TRUE, pretty = TRUE, digits = 8, na = "null", dataframe = "rows"), tmp)
  file.rename(tmp, ledger_path)
  invisible(key)
}

spec_meta <- function(spec) {
  list(
    label = spec$label, route = spec$route, tier = spec$tier, outcome = spec$outcome,
    fixed_effects = spec$fe, cluster = spec$cluster, weights = spec$weights,
    dose_mode = spec$dose_mode, rho_full = spec$rho_full, expected = spec$expected,
    rows = nrow(spec$data), years = range(spec$data$year)
  )
}
