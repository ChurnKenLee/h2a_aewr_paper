# Purpose: Route A, direct price effects. Estimates the real October 2025 event
# for every screened price candidate, then three designs that do not fit the
# common event window: the reversal split (A10), single-product synthetic
# controls (A7) and stacked historical AEWR changes (A11).
# Post-inspection exploratory work. Run 10_power_screen.R first.
# Inputs: see candidates.R; explorations/price_effects/out/screens.rds;
#         data/processed/food_prices/{state_monthly_floors,origin_shares_crop_month}.parquet
# Outputs: explorations/price_effects/ledger.json (stage "estimate"),
#          explorations/price_effects/out/{route_a_estimates,synth_gaps,stacked_history}.csv

source(file.path("explorations", "price_effects", "candidates.R"))

out_dir <- file.path(PX_HOME, "out")
sc <- readRDS(file.path(out_dir, "screens.rds"))
cand <- build_candidates()
specs <- cand$specs

# ---------------------------------------------------------------------------
# Harness candidates
# ---------------------------------------------------------------------------
a_ids <- names(specs)[vapply(specs, function(s) s$route == "A", logical(1))]
all_real <- list()
for (id in a_ids) {
  est <- estimate_candidate(specs[[id]], sc$screens[[id]])
  if (is.null(est)) next
  all_real[[id]] <- est$real
  write_ledger_entry(id, "estimate", c(spec_meta(specs[[id]]), list(
    real = est$real, event_study = est$event_study, dose_bins = est$bins, leave_one_out = est$loo
  )))
  m <- est$real[variant == "E_main" & kmax == 13L]
  cat(sprintf("[estimate] %-4s rho %8.3f  placebo RMS %7.3f  RI p %5.3f  %s\n",
              id, m$b, m$placebo_rms, m$ri_p, m$verdict))
}
fwrite(rbindlist(all_real, fill = TRUE), file.path(out_dir, "route_a_estimates.csv"))

# ---------------------------------------------------------------------------
# A10: reversal after the August 2026 ruling
# ---------------------------------------------------------------------------
a10 <- rbindlist(lapply(c("A1", "A3", "A4"), function(id) {
  r <- fit_split(specs[[id]], REAL_YEAR)
  if (is.null(r)) return(NULL)
  pb <- sc$split_runs[id == r$id]$diff
  cbind(r, placebo_rms_diff = sqrt(mean(pb^2)), n_placebo = length(pb),
        ri_p = (1 + sum(abs(pb) >= abs(r$diff))) / (length(pb) + 1), rho_full = specs[[id]]$rho_full)
}))
a10[, power_ratio := rho_full / placebo_rms_diff]
write_ledger_entry("A10", "estimate", list(
  label = "Reversal after the August 2026 ruling: late (k 11-13) minus early (k 0-10) pass-through",
  route = "A", expected = "negative difference if a real early effect is undone by backpay", real = a10
))
print(a10)

# ---------------------------------------------------------------------------
# A7: single-product synthetic controls on the crop price indexes
# ---------------------------------------------------------------------------
synth_fit <- function(y, X, fit_rows) {
  obj <- function(th) {
    w <- exp(th - max(th))
    w <- w / sum(w)
    sum((y[fit_rows] - X[fit_rows, , drop = FALSE] %*% w)^2)
  }
  o <- optim(rep(0, ncol(X)), obj, method = "BFGS", control = list(maxit = 400))
  w <- exp(o$par - max(o$par))
  w / sum(w)
}

run_synth <- function(index_col, tier_label, rho_full) {
  x <- cand$index[ym >= 201601L & ym <= END_YM & !is.na(get(index_col)), .(canonical_crop, ym, month, v = get(index_col))]
  months <- sort(unique(x$ym))
  full <- x[, .N, by = canonical_crop][N == length(months)]$canonical_crop
  x <- x[canonical_crop %in% full]
  fit_ym <- months[months <= 202509L]
  # Remove each crop's own calendar-month means, measured before the rule.
  x[, v := v - mean(v[ym %in% fit_ym]), by = .(canonical_crop, month)]
  wide <- as.matrix(dcast(x, ym ~ canonical_crop, value.var = "v")[, -1])
  fit_rows <- which(months %in% fit_ym)
  post_rows <- which(months >= 202602L & months <= 202608L)

  expo <- EX$crop_k[k >= 4L & k <= 10L, .(e = mean(E_main)), by = canonical_crop]
  ann <- EX$crop_m[, .(e_static = mean(E_main_static)), by = canonical_crop]
  targets <- head(ann[canonical_crop %in% colnames(wide)][order(e_static)]$canonical_crop, 3L)

  one <- function(crop) {
    X <- wide[, setdiff(colnames(wide), crop), drop = FALSE]
    w <- synth_fit(wide[, crop], X, fit_rows)
    gap <- wide[, crop] - as.numeric(X %*% w)
    e_d <- expo[match(colnames(X), canonical_crop)]$e
    e_d[is.na(e_d)] <- 0
    e_t <- expo[canonical_crop == crop]$e
    if (length(e_t) == 0L) e_t <- 0
    list(crop = crop, pre_rmse = sqrt(mean(gap[fit_rows]^2)), post_gap = mean(gap[post_rows]),
         exposure_gap = e_t - sum(w * e_d))
  }
  res <- rbindlist(lapply(colnames(wide), one))
  res[, ratio := abs(post_gap) / pre_rmse]
  res[, `:=`(tier = tier_label, n_crops = .N, rank_of_ratio = frank(-ratio, ties.method = "min"))]
  res[, placebo_p := rank_of_ratio / .N]
  res[, implied_rho := fifelse(abs(exposure_gap) > 1e-5, post_gap / exposure_gap, NA_real_)]
  res[, `:=`(is_target = crop %in% targets, rho_full = rho_full)]
  res
}

synth <- rbind(run_synth("idx_terminal", "wholesale", RHO_WHOLESALE), run_synth("idx_fob", "farm_gate", RHO_FARM))
fwrite(synth, file.path(out_dir, "synth_gaps.csv"))
write_ledger_entry("A7", "estimate", list(
  label = "Single-product synthetic controls on crop price indexes (fit 2016-01 to 2025-09, gap February-August 2026)",
  route = "A",
  note = "Targets are the three crops with the largest predicted full-pass-through change that have a complete monthly index. placebo_p is the crop's rank of |gap|/pre-fit error among all crops.",
  targets = synth[is_target == TRUE],
  all_crops_summary = synth[, .(median_abs_gap = median(abs(post_gap)), median_pre_rmse = median(pre_rmse)), by = tier]
))
print(synth[is_target == TRUE, .(tier, crop, pre_rmse, post_gap, exposure_gap, implied_rho, placebo_p)])

# ---------------------------------------------------------------------------
# A11: stacked historical AEWR changes (each January 2006-2024)
# ---------------------------------------------------------------------------
# Exposure for event year y is the origin-share-weighted labor-cost change from
# that January's AEWR revision. Before 2025 H-2A wages sat at the AEWR, so the
# wage pass-through is one, not the 2025 offered-wage rate. Cost shares are the
# 2022 values in every year, which overstates H-2A reliance in early years.
floors <- as.data.table(read_parquet(file.path(FP_DIR, "state_monthly_floors.parquet")))
jan <- floors[month == 1L, .(state_fips, year, w1 = log_w_eff_us_s1_t)]
dec <- floors[month == 12L, .(state_fips, year = year + 1L, w0 = log_w_eff_us_s1_t)]
jump <- merge(jan, dec, by = c("state_fips", "year"))[!is.na(w1) & !is.na(w0), .(state_fips, year, dlog = w1 - w0)]
cs <- as.data.table(read_parquet(file.path(FP_DIR, "cost_shares_state_sector.parquet")))[, .(state_fips, sector, s = labor_share * h2a_share_specialty)]
shares <- as.data.table(read_parquet(file.path(FP_DIR, "origin_shares_crop_month.parquet")))[is_import == FALSE]
shares <- merge(shares, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
shares <- merge(shares, cs, by = c("state_fips", "sector"))
ev_expo <- merge(shares, jump, by = "state_fips", allow.cartesian = TRUE)[
  , .(E_hist = sum(share * s * dlog)), by = .(canonical_crop, month, ev = year)
]
event_years <- sort(intersect(unique(ev_expo$ev), 2006L:2024L))

stack_panel <- function(d) {
  rbindlist(lapply(event_years, function(y) {
    w <- d[ym >= (y - 3L) * 100L + 1L & ym <= pmin((y + 1L) * 100L + 12L, 202509L)]
    if (!nrow(w) || !any(w$year >= y) || !any(w$year < y)) return(NULL)
    w <- merge(w, ev_expo[ev == y], by = c("canonical_crop", "month"))
    w[, `:=`(
      t_post1 = E_hist * (year == y), t_post2 = E_hist * (year == y + 1L),
      t_lead = E_hist * (year == y - 1L), t_post = E_hist * (year >= y)
    )]
    w
  }))
}

run_stack <- function(d, tier_label, weight_col, rho_full) {
  s <- stack_panel(d[, c("unit_id", "canonical_crop", "year", "month", "ym", "mean_log_price", weight_col), with = FALSE])
  wf <- as.formula(paste0("~", weight_col))
  fe <- "unit_id^month^ev + ym^ev"
  f_all <- feols(as.formula(paste0("mean_log_price ~ t_post | ", fe)), s, cluster = ~canonical_crop, weights = wf)
  f_dyn <- feols(as.formula(paste0("mean_log_price ~ t_lead + t_post1 + t_post2 | ", fe)), s, cluster = ~canonical_crop, weights = wf)
  one <- function(f, nm) data.table(term = nm, b = coef(f)[[nm]], se = se(f)[[nm]])
  out <- rbind(one(f_all, "t_post"), one(f_dyn, "t_lead"), one(f_dyn, "t_post1"), one(f_dyn, "t_post2"))
  out[, `:=`(tier = tier_label, rho_full = rho_full, n_obs = f_all$nobs, n_events = uniqueN(s$ev),
             n_clusters = uniqueN(s$canonical_crop), exposure_sd = sd(s$E_hist))]
  out[, `:=`(ci95_lo = b - 1.96 * se, ci95_hi = b + 1.96 * se)]
  out
}

tm_nat <- specs$A5b$data
rt_nat <- attach_static(load_retail()[is_national == TRUE], EX$crop_m, "canonical_crop")
stacked <- rbind(
  run_stack(specs$A1$data, "farm_gate", "n_quotes", RHO_FARM),
  run_stack(tm_nat, "wholesale", "n_quotes", RHO_WHOLESALE),
  run_stack(rt_nat, "retail", "total_store_ads", RHO_RETAIL)
)
fwrite(stacked, file.path(out_dir, "stacked_history.csv"))
write_ledger_entry("A11", "estimate", list(
  label = "Stacked historical AEWR revisions, each January 2006-2024 (three years before, two after)",
  route = "A",
  note = "Standard errors are clustered by crop; this design has no placebo-year distribution. t_lead is the year before each revision and should be zero. Post windows overlap the next year's revision.",
  event_years = event_years, estimates = stacked
))
print(stacked[, .(tier, term, b, se, ci95_lo, ci95_hi, rho_full, n_events, n_obs)])
