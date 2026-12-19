# Purpose: Check the harness, then screen every candidate for power using
# placebo years only. No estimate of the real October 2025 event is made here.
# Post-inspection exploratory work.
# Inputs: see candidates.R
# Outputs: explorations/price_effects/ledger.json (stage "screen"),
#          explorations/price_effects/out/{screens.rds,screen_stats.csv,harness_checks.json}

source(file.path("explorations", "price_effects", "candidates.R"))

out_dir <- file.path(PX_HOME, "out")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cand <- build_candidates()
specs <- cand$specs

# ---------------------------------------------------------------------------
# Harness checks
# ---------------------------------------------------------------------------
# (1) Fed the branch's dose and sample, the harness must return the branch's
#     wholesale subnational estimate.
ref <- fread(path_tables("food_prices", "main_elasticities.csv"))[
  tier == "ams_terminal" & column == "col3_subnational_sourcing" & window == "2022_2026" &
    sample == "hand_plus_placebo" & dose == "us_skill1_eff" & weighted == TRUE
]
stopifnot(nrow(ref) == 1L)
repro_spec <- make_spec(
  "CHECK_repro", "Branch wholesale subnational estimate", "check", "wholesale",
  cand$terminal[!is.na(dest_dlog_w_us_s1)], "canonical_crop", NULL,
  "unit_id^month + canonical_crop^ym + hub_city^ym", 1, "match", weights = "n_quotes",
  dose_mode = "static", variants = "dest_dlog_w_us_s1"
)
repro <- fit_event(repro_spec, REAL_YEAR, 13L)
repro_gap <- c(estimate = abs(repro$b - ref$estimate), se = abs(repro$se - ref$se))
cat(sprintf("[check] reproduction: harness %.12f (SE %.12f) vs branch %.12f (SE %.12f); n %d vs %d\n",
            repro$b, repro$se, ref$estimate, ref$se, repro$n_obs, ref$n_obs))
if (any(repro_gap > 1e-8) || repro$n_obs != ref$n_obs) stop("Harness does not reproduce the branch estimate.")

# (2) A planted full pass-through must be recovered exactly: adding rho_full
#     times the exposure to the outcome raises the estimate by rho_full.
plant_spec <- specs$A3
plant_spec$variants <- "E_main"
d0 <- prep_window(plant_spec, 2018L, 13L)
b0 <- fit_event(plant_spec, 2018L, 13L, d = d0)$b
d1 <- copy(d0)
d1[, mean_log_price := mean_log_price + plant_spec$rho_full * t_E_main]
b1 <- fit_event(plant_spec, 2018L, 13L, d = d1)$b
cat(sprintf("[check] planted effect (A3, 2018): recovered %.10f, planted %.4f\n", b1 - b0, plant_spec$rho_full))
if (abs((b1 - b0) - plant_spec$rho_full) > 1e-8) stop("Planted effect not recovered.")

writeLines(toJSON(list(
  reproduction = list(harness = repro$b, branch = ref$estimate, abs_gap = unname(repro_gap["estimate"]),
                      se_abs_gap = unname(repro_gap["se"]), n_obs = repro$n_obs),
  planted = list(candidate = "A3", year = 2018, planted = plant_spec$rho_full, recovered = b1 - b0)
), auto_unbox = TRUE, pretty = TRUE, digits = 12), file.path(out_dir, "harness_checks.json"))

# ---------------------------------------------------------------------------
# Power screen
# ---------------------------------------------------------------------------
screens <- list()
for (id in names(specs)) {
  t0 <- Sys.time()
  screens[[id]] <- screen_candidate(specs[[id]])
  st <- screens[[id]]$stats
  if (nrow(st) == 0L) {
    write_ledger_entry(id, "screen", c(spec_meta(specs[[id]]), list(failed = "no placebo year could be estimated")))
    cat(sprintf("[screen] %-4s no placebo year could be estimated\n", id))
    next
  }
  write_ledger_entry(id, "screen", c(spec_meta(specs[[id]]), list(
    placebo_years = range(screens[[id]]$runs$py), stats = st
  )))
  m <- st[variant == "E_main" & kmax == 13L]
  cat(sprintf("[screen] %-4s %-62s placebo RMS %8.3f  power %6.3f  detect %4.2f  (%d yrs, %.0fs)\n",
              id, substr(specs[[id]]$label, 1, 62), m$placebo_rms, m$power_ratio, m$detect_rate_full,
              m$n_placebo, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}

# Reversal split (A10): spread of late-minus-early across placebo years.
split_runs <- rbindlist(lapply(c("A1", "A3", "A4"), function(id) {
  yrs <- if (is.null(specs[[id]]$placebo_years)) PLACEBO_YEARS else specs[[id]]$placebo_years
  rbindlist(lapply(yrs, function(py) fit_split(specs[[id]], py)))
}))
split_stats <- split_runs[, .(n_placebo = .N, placebo_rms_diff = sqrt(mean(diff^2))), by = id]
split_stats[, rho_full := vapply(id, function(i) specs[[i]]$rho_full, numeric(1))]
split_stats[, power_ratio := rho_full / placebo_rms_diff]
write_ledger_entry("A10", "screen", list(
  label = "Reversal after the August 2026 ruling: late (k 11-13) minus early (k 0-10) pass-through",
  route = "A", stats = split_stats
))
print(split_stats)

saveRDS(list(screens = screens, split_runs = split_runs, split_stats = split_stats),
        file.path(out_dir, "screens.rds"))
all_stats <- rbindlist(lapply(screens, function(s) s$stats), fill = TRUE)
fwrite(all_stats, file.path(out_dir, "screen_stats.csv"))
cat(sprintf("[screen] wrote %d candidate screens to the ledger\n", length(screens)))
