# Purpose: Route B, the indirect price effect. Step 1 estimates how origin
# shipments respond to the origin's predicted cost change, holding the market
# price fixed with crop-by-month effects; that response is the supply
# elasticity. Step 2 converts it to a pass-through rate with the textbook
# incidence formula rho = e_S / (e_S + |e_D|) over a grid of demand elasticities.
# Post-inspection exploratory work. Run 10_power_screen.R first.
# Inputs: see candidates.R; explorations/price_effects/out/screens.rds;
#         data/intermediate/ams_movement_daily.parquet
# Outputs: explorations/price_effects/ledger.json (stage "estimate"),
#          explorations/price_effects/out/{route_b_estimates,season_outcomes,indirect_rho}.csv

source(file.path("explorations", "price_effects", "candidates.R"))

out_dir <- file.path(PX_HOME, "out")
sc <- readRDS(file.path(out_dir, "screens.rds"))
cand <- build_candidates()
specs <- cand$specs

# ---------------------------------------------------------------------------
# B1a-c: monthly origin outcomes through the harness
# ---------------------------------------------------------------------------
b_ids <- names(specs)[vapply(specs, function(s) s$route == "B", logical(1))]
all_real <- list()
for (id in b_ids) {
  est <- estimate_candidate(specs[[id]], sc$screens[[id]])
  if (is.null(est)) next
  all_real[[id]] <- est$real
  write_ledger_entry(id, "estimate", c(spec_meta(specs[[id]]), list(
    real = est$real, event_study = est$event_study, dose_bins = est$bins, leave_one_out = est$loo
  )))
  m <- est$real[variant == "E_main" & kmax == 13L]
  cat(sprintf("[estimate] %-4s coefficient %8.3f  placebo RMS %7.3f  RI p %5.3f  %s\n",
              id, m$b, m$placebo_rms, m$ri_p, m$verdict))
}
monthly <- rbindlist(all_real, fill = TRUE)
fwrite(monthly, file.path(out_dir, "route_b_estimates.csv"))

# ---------------------------------------------------------------------------
# B1d-f: season outcomes by origin state, crop and season (December-November)
# ---------------------------------------------------------------------------
mv <- as.data.table(read_parquet(
  path_int("ams_movement_daily.parquet"),
  col_select = c("report_date", "year", "month", "movement_source", "commodity",
                 "origin_geo_type", "state_fips", "is_export", "pounds")
))
mv <- mv[movement_source == "truck_air_boat" & origin_geo_type == "us_single_state" & is_export == FALSE]
mv <- merge(mv, crosswalk_map("ams_commodities"), by = "commodity")
# Crops whose domestic movement reporting stopped in 2025 (flagged by the branch).
mv <- mv[crop_class %in% PRODUCE &
           !(canonical_crop %in% c("Oranges", "Lemons", "Tangerines_Mandarins", "Grapefruit", "Carrots", "Kiwifruit"))]
mv[, sy := year + as.integer(month == 12L)]
mv[, season_day := as.integer(report_date - as.Date(paste0(sy - 1L, "-12-01")))]
mv <- mv[sy >= 2005L & sy <= 2026L]

# Late season starts at each state-crop's pooled 85th percentile shipping day.
setorder(mv, state_fips, canonical_crop, season_day)
cut85 <- mv[sy <= 2024L, {
  cw <- cumsum(pounds) / sum(pounds)
  .(late_start = season_day[which(cw >= 0.85)[1]])
}, by = .(state_fips, canonical_crop)]
mv <- merge(mv, cut85, by = c("state_fips", "canonical_crop"))
season <- mv[, .(
  pounds = sum(pounds), weeks = uniqueN(season_day %/% 7L),
  late_share = sum(pounds[season_day >= late_start]) / sum(pounds)
), by = .(state_fips, canonical_crop, sy)]
season[, n_seasons := .N, by = .(state_fips, canonical_crop)]
season <- season[n_seasons >= 12L]
season[, `:=`(log_pounds = log(pounds), log_weeks = log(weeks))]
season[, unit_id := .GRP, by = .(state_fips, canonical_crop)]

# Season exposure: the origin's phased-in cost change averaged over December
# 2025-November 2026 with the state-crop's usual monthly shipping pattern.
pattern <- mv[sy <= 2024L, .(lbs = sum(pounds)), by = .(state_fips, canonical_crop, month)]
pattern[, w := lbs / sum(lbs), by = .(state_fips, canonical_crop)]
pattern <- merge(pattern, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
ok <- EX$origin_k[k >= 2L, c("state_fips", "sector", "month", VARIANTS), with = FALSE]
season_expo <- merge(pattern, ok, by = c("state_fips", "sector", "month"))[
  , lapply(.SD, function(x) sum(w * x)), by = .(state_fips, canonical_crop), .SDcols = VARIANTS
]
season <- merge(season, season_expo, by = c("state_fips", "canonical_crop"))
fwrite(season, file.path(out_dir, "season_outcomes.csv"))

fit_season <- function(outcome, py, variant = "E_main") {
  d <- season[sy >= py - 2L & sy <= py + 1L]
  d[, treat := get(variant) * (sy == py + 1L)]
  if (!any(d$sy == py + 1L)) return(NULL)
  f <- tryCatch(
    feols(as.formula(paste0(outcome, " ~ treat | unit_id + canonical_crop^sy")), d, cluster = ~state_fips),
    error = function(e) NULL
  )
  if (is.null(f) || !("treat" %in% names(coef(f)))) return(NULL)
  data.table(outcome = outcome, variant = variant, py = py, b = coef(f)[["treat"]], se = se(f)[["treat"]],
             n_obs = f$nobs, n_clusters = uniqueN(d$state_fips))
}

season_ids <- c(log_pounds = "B1d", log_weeks = "B1e", late_share = "B1f")
season_labels <- c(
  log_pounds = "Season shipments by origin (log pounds, December-November)",
  log_weeks = "Season length by origin (log weeks with shipments)",
  late_share = "Late-season share of the origin's shipments"
)
season_rows <- list()
for (oc in names(season_ids)) {
  for (v in VARIANTS) {
    plac <- rbindlist(lapply(2007L:2023L, function(py) fit_season(oc, py, v)))
    real <- fit_season(oc, REAL_YEAR, v)
    if (is.null(real) || nrow(plac) < 5L) next
    rms <- sqrt(mean(plac$b^2))
    season_rows[[paste(oc, v)]] <- cbind(real, placebo_rms = rms, n_placebo = nrow(plac),
      ri_p = (1 + sum(abs(plac$b) >= abs(real$b))) / (nrow(plac) + 1),
      ci90_lo = real$b - 1.645 * rms, ci90_hi = real$b + 1.645 * rms)
  }
  res <- rbindlist(season_rows[grepl(paste0("^", oc, " "), names(season_rows))])
  write_ledger_entry(season_ids[[oc]], "estimate", list(
    label = season_labels[[oc]], route = "B", tier = "quantity", outcome = oc,
    fixed_effects = "state-crop + crop-by-season", cluster = "state_fips",
    expected = "negative: a cost cut raises shipments, lengthens the season, raises the late share",
    note = "Screen and estimate are computed together here; placebo seasons are 2008-2024.",
    real = res
  ))
  m <- res[variant == "E_main"]
  cat(sprintf("[estimate] %-4s %-52s coefficient %8.3f  placebo RMS %7.3f  RI p %5.3f\n",
              season_ids[[oc]], season_labels[[oc]], m$b, m$placebo_rms, m$ri_p))
}
season_res <- rbindlist(season_rows)

# ---------------------------------------------------------------------------
# B2: implied pass-through rate from the supply response
# ---------------------------------------------------------------------------
# With crop-by-month effects absorbing the market price, an origin's shipments
# move by -e_S times its own cost change, so e_S = -coefficient. In a market
# where every supplier has supply elasticity e_S, a cost change of E on the
# exposed share moves price by E * e_S / (e_S + |e_D|).
demand_grid <- c(0.25, 0.5, 1, 2)
rho_of <- function(es, ed) pmax(es, 0) / (pmax(es, 0) + ed)
sources <- rbind(
  monthly[id == "B1a" & variant %in% VARIANTS & kmax == 13L, .(source = "B1a monthly log pounds", variant, b, placebo_rms, ri_p)],
  season_res[outcome == "log_pounds", .(source = "B1d season log pounds", variant, b, placebo_rms, ri_p)]
)
indirect <- sources[, {
  es <- -b
  es_lo <- -(b + 1.645 * placebo_rms)
  es_hi <- -(b - 1.645 * placebo_rms)
  data.table(
    abs_demand_elasticity = demand_grid, supply_elasticity = es, supply_ci90_lo = es_lo, supply_ci90_hi = es_hi,
    rho = rho_of(es, demand_grid), rho_ci90_lo = rho_of(es_lo, demand_grid), rho_ci90_hi = rho_of(es_hi, demand_grid)
  )
}, by = .(source, variant, ri_p)]
fwrite(indirect, file.path(out_dir, "indirect_rho.csv"))
write_ledger_entry("B2", "estimate", list(
  label = "Implied pass-through rate from the origin supply response",
  route = "B",
  formula = "rho = e_S / (e_S + |e_D|), e_S = -(shipment coefficient); rho = 0 when e_S <= 0",
  note = paste(
    "The demand elasticities are a grid, not sourced estimates.",
    "Candidate published sources to verify before citing any single value:",
    "USDA ERS fruit and vegetable demand studies (for example Okrent and Alston, ERS Economic Research Report 139).",
    "None has been checked in this session.",
    "The plan stated the conversion as quantity change over demand elasticity;",
    "with crop-by-month effects the shipment coefficient is a supply elasticity, so the incidence formula is the correct conversion."
  ),
  estimates = indirect
))
print(indirect[variant == "E_main", .(source, abs_demand_elasticity, supply_elasticity, supply_ci90_lo, supply_ci90_hi, rho, rho_ci90_lo, rho_ci90_hi)])
