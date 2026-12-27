# Does the A11 lead pick out the correct year? Keep the historical exposure
# construction, but rotate complete annual shock vectors across event stacks.
# The final event's follow-up stops in December 2024. No existing outputs change.
source("explorations/price_effects/candidates.R")
source("code/c00_shared/geography.R")
setDTthreads(4L)
setFixest_nthreads(4L)

floors <- as.data.table(read_parquet(file.path(FP_DIR, "state_monthly_floors.parquet")))
floors[, state_fips := state_fips(state_fips)]
jump <- merge(
  floors[month == 1, .(state_fips, ev = year, jan = log_w_eff_us_s1_t)],
  floors[month == 12, .(state_fips, ev = year + 1L, dec = log_w_eff_us_s1_t)],
  by = c("state_fips", "ev")
)[ev %between% c(2006, 2024) & is.finite(jan - dec), .(state_fips, ev, change = jan - dec)]
years <- sort(unique(jump$ev))
stopifnot(length(years) == 17L, all(table(jump$state_fips, jump$ev) == 1L))
cost <- as.data.table(read_parquet(file.path(FP_DIR, "cost_shares_state_sector.parquet")))
cost <- cost[, .(state_fips = state_fips(state_fips), sector, s = labor_share * h2a_share_specialty)]
origins <- as.data.table(read_parquet(file.path(FP_DIR, "origin_shares_crop_month.parquet")))
origins <- origins[is_import == FALSE, .(state_fips = state_fips(state_fips), canonical_crop, month, share)]
origins <- merge(origins, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
origins <- merge(origins, cost, by = c("state_fips", "sector"))
dose <- merge(origins, jump, by = "state_fips", allow.cartesian = TRUE)[
  , .(x = sum(share * s * change)), by = .(canonical_crop, month, ev)]
stopifnot(all(is.finite(dose$x)), all(dose[, .N, by = .(canonical_crop, month)]$N == length(years)))

# Both sets of fixed effects are stack-specific. Partial out separately in each
# stack and pool the weighted normal equations. No p-values from the rotations.
audit_prices <- function(panel, tier) {
  prices <- panel[year <= 2024, .(unit_id, year, month, ym, canonical_crop, mean_log_price, n_quotes)]
  moments <- array(0, c(4L, 4L, length(years)))
  by_event <- list()
  for (i in seq_along(years)) {
    y <- years[i]
    rows <- prices[year %between% c(y - 3L, y + 1L)]
    # The same sample applies to every rotation, including all-zero shocks.
    x <- dcast(dose, canonical_crop + month ~ ev, value.var = "x")
    rows <- merge(rows, x, by = c("canonical_crop", "month"))
    rows[, group_size := .N, by = .(unit_id, month)]
    rows <- rows[group_size > 1L]
    group <- list(interaction(rows$unit_id, rows$month, drop = TRUE), rows$ym)
    wt <- rows$n_quotes
    stopifnot(nrow(rows) > 0, all(wt > 0), all(is.finite(rows$mean_log_price)))
    for (k in seq_along(years)) {
      assigned <- years[(i + k - 2L) %% length(years) + 1L]
      z <- rows[[as.character(assigned)]]
      mat <- cbind(z * (rows$year == y - 1L), z * (rows$year == y),
                   z * (rows$year == y + 1L), rows$mean_log_price)
      r <- demean(mat, f = group, weights = wt, tol = 1e-8)
      cross <- crossprod(r * sqrt(wt))
      moments[, , k] <- moments[, , k] + cross
      if (k == 1L) by_event[[i]] <- cross
    }
  }
  solve_stack <- function(m) {
    b <- solve(m[1:3, 1:3], m[1:3, 4])
    data.table(tier, lead = b[1], event = b[2], following = b[3])
  }
  shifts <- rbindlist(lapply(seq_along(years), function(k) {
    solve_stack(moments[, , k])[, rotation := k - 1L]
  }))
  deletions <- rbindlist(lapply(seq_along(years), function(i) {
    solve_stack(moments[, , 1] - by_event[[i]])[, omitted := years[i]]
  }))
  rbind(shifts, deletions, fill = TRUE)
}

results <- rbind(
  audit_prices(load_fob(), "farm_gate"),
  audit_prices(attach_static(load_terminal(), EX$crop_m, "canonical_crop"), "wholesale")
)
stopifnot(nrow(results) == 4L * length(years), all(is.finite(results$lead)))
print(results[rotation == 0])
print(results[rotation > 0, .(min_lead = min(lead), median_lead = median(lead),
                              max_lead = max(lead)), by = tier])
print(results[!is.na(omitted), .(min_lead = min(lead), min_year = omitted[which.min(lead)],
                                max_lead = max(lead)), by = tier])
fwrite(results, path_root("explorations", "pre2025", "price_timing.csv"))
