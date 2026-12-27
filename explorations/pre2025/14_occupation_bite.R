# July-February seasons keep the 2022 follow-up before March 2023, and
# 2023/24 wholly within one OEWS vintage. Assignment never uses later SOCs.
source("explorations/pre2025/bite_helpers.R")
cases <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("fiscal_year", "case_number", "received", "decision", "state_fips", "aewr_region_id",
                 "soc", "filer", "req", "cert0", "wage", "hourly")))
cases <- cases[!is.na(aewr_region_id) & month(received) %in% c(7:12, 1:2)]
cases[, season := year(received) - as.integer(month(received) <= 2)]
cases <- cases[season %in% 2019:2023]
assert_geo_columns(cases, c("state_fips", "aewr_region_id"))
stopifnot(all(cases$decision < as.Date("2025-01-01")), !anyDuplicated(cases$case_number),
          all(cases$req > 0), !anyNA(cases$soc), !anyNA(cases$filer))
ids <- as.data.table(read_parquet(path_int("policy_2025", "filer", "filer_ids.parquet"),
        col_select = c("fiscal_year", "case_number", "filer_R5")))
ids[, filer_R5 := as.character(filer_R5)]
cases <- merge(cases, ids, by = c("fiscal_year", "case_number"), all.x = TRUE)
stopifnot(!anyNA(cases$filer_R5), !anyDuplicated(cases$case_number))

six <- c("45-2041", "45-2091", "45-2092", "45-2093", "45-2099", "53-7064")
rates <- annual_rates(county_data())[year == 2023, .(state_fips, aewr)]
o <- as.data.table(read_parquet(path_int("aewr_oews_occupation_rates.parquet")))
o <- o[effective_start == as.Date("2023-07-01"), .(state_fips = state_fips(state_fips),
                                                     soc = soc_code, oews = hourly_aewr)]
stopifnot(!anyDuplicated(o, by = c("state_fips", "soc")), nrow(o) > 0)
cases <- merge(merge(cases, rates, by = "state_fips", all.x = TRUE), o,
               by = c("state_fips", "soc"), all.x = TRUE)
cases[, other := !soc %in% six]
cases[, premium := fifelse(other, log(oews / aewr), 0)]
stopifnot(!anyDuplicated(cases$case_number), all(is.finite(cases$aewr)))
# Explicit baseline SOC shares allow different trends by occupation even
# absent the wage change. The residual variation is the state-specific wedge.
soc_list <- c("53-3032", "47-2061", "45-1011", "49-3041")
outcomes <- c("requests", "certifications", "filed", "outside_six", "inside_six", "offer")
estimates <- list()
support <- list()
for (link in c("R7", "R5")) {
  d <- copy(cases)
  d[, entity := if (link == "R7") as.character(filer) else filer_R5]
  by_id <- c("state_fips", "entity")
  base <- d[season %in% 2019:2020, .(
    aewr_region_id = first(aewr_region_id), size = log1p(sum(req)), baseline = sum(req),
    both = uniqueN(season) == 2L, premium = weighted.mean(premium, req),
    affected = weighted.mean(other, req), truck = weighted.mean(soc == soc_list[1], req),
    build = weighted.mean(soc == soc_list[2], req), lead = weighted.mean(soc == soc_list[3], req),
    repair = weighted.mean(soc == soc_list[4], req)), by = by_id]
  missing <- base[!is.finite(premium), .N]
  base <- base[is.finite(premium)]
  stopifnot(all(is.finite(base$premium)), !anyDuplicated(base, by = by_id))
  counts <- d[season >= 2021, .(requests = sum(req), certifications = sum(cert0),
              filed = 1, outside_six = sum(req[other]), inside_six = sum(req[!other]),
              offer = if (any(hourly)) weighted.mean(log(wage[hourly]), req[hourly]) else NA_real_),
              by = .(state_fips, entity, season)]
  # Include nonreturning filers for every quantity and filing outcome.
  z <- base[rep(seq_len(.N), each = 3L)]
  z[, season := rep(2021:2023, .N / 3L)]
  z <- merge(z, counts, by = c(by_id, "season"), all.x = TRUE)
  stopifnot(nrow(z) == 3L * nrow(base), !anyDuplicated(z, by = c(by_id, "season")))
  z[is.na(filed), `:=`(requests = 0, certifications = 0, filed = 0, outside_six = 0, inside_six = 0)]
  stopifnot(all(z$requests == z$outside_six + z$inside_six))
  setorder(z, state_fips, entity, season)
  v <- c("requests", "certifications", "outside_six", "inside_six")
  z[, (v) := lapply(.SD, log1p), .SDcols = v]
  z[, (outcomes) := lapply(.SD, function(y) y - shift(y)), by = by_id, .SDcols = outcomes]
  a <- z[season == 2023]
  a[, offer_pair := is.finite(offer)]
  support[[link]] <- a[, .(link, eligible = .N, excluded_missing_rate = missing, exposed = sum(affected > 0),
           positive_dose = sum(premium > 0), negative_dose = sum(premium < 0),
           median_nonzero = median(premium[abs(premium) > 0]), states_exposed = uniqueN(state_fips[affected > 0]),
           paired_offers = sum(offer_pair & affected > 0), exposed_both = sum(affected > 0 & both))]
  for (k in c("size", "occupation", "repeat", "exclude_truck", "exclude_build")) {
    if (link == "R5" && !k %in% c("size", "occupation")) next
    sub <- switch(k, "repeat" = z[both == TRUE], exclude_truck = z[truck == 0],
                  exclude_build = z[build == 0], copy(z))
    # Drop any columns fixed at zero in a sector exclusion.
    controls <- if (k == "size") "size" else
      paste(setdiff(c("size", "affected", "truck", "build", "lead", "repair"),
                    switch(k, exclude_truck = "truck", exclude_build = "build", character())), collapse = " + ")
    rhs <- paste("premium +", controls, "| state_fips")
    for (yr in 2022:2023) {
      name <- paste(link, k, yr, sep = "_")
      sample <- sub[season == yr]
      estimates[[name]] <- rbindlist(lapply(outcomes, function(y) {
        fit <- screen_fit(sample, y, name, rhs, "premium")
        proj <- feols(as.formula(paste("premium ~", controls, "| state_fips")),
                      data = sample[is.finite(get(y))], fixef.rm = "singleton")
        u <- sample[is.finite(get(y))][obs(proj)]
        stopifnot(nobs(proj) == fit$n)
        u[, information := resid(proj)^2 / sum(resid(proj)^2)]
        info <- u[, .(share = sum(information)), by = aewr_region_id]
        fit[, `:=`(effective_regions = 1 / sum(info$share^2), largest_region = max(info$share))]
      }))
    }
  }
}
est <- rbindlist(estimates)
stopifnot(nrow(est) == 84, all(is.finite(est$jack_se)))
print(rbindlist(support))
print(est[spec %in% c("R7_occupation_2022", "R7_occupation_2023")], digits = 3)
fwrite(rbindlist(support), file.path(out, "bite_occupation_support.csv"))
fwrite(est, file.path(out, "bite_occupation_changes.csv"))

# Conditional mechanism check. Restrict to the same filer, state and SOC
# posting an hourly offer in all three seasons. Changes in this selected
# group describe pay schedules only. They cannot measure exits or relabeling.
job <- cases[season >= 2021 & hourly & is.finite(premium),
             .(pay = weighted.mean(log(wage), req), shock = first(premium),
               aewr_region_id = first(aewr_region_id)), by = .(filer, state_fips, soc, season)]
stable <- dcast(job, filer + state_fips + soc + aewr_region_id + shock ~ season, value.var = "pay")
stable <- stable[complete.cases(stable)]
stable[, `:=`(before = `2022` - `2021`, after = `2023` - `2022`)]
stable[, difference := after - before]
# Restrict all three comparisons to July-December, before the January
# update of the common rate. Also require the same filing month throughout.
exact <- cases[season >= 2021 & month(received) >= 7 & hourly & is.finite(premium),
               .(pay = weighted.mean(log(wage), req), shock = first(premium),
                 aewr_region_id = first(aewr_region_id)),
               by = .(filer, state_fips, soc, month = month(received), season)]
exact <- dcast(exact, filer + state_fips + soc + month + aewr_region_id + shock ~ season, value.var = "pay")
exact <- exact[complete.cases(exact)]
exact[, `:=`(before = `2022` - `2021`, after = `2023` - `2022`)]
exact[, difference := after - before]
paired <- list()
for (k in c("state", "state_soc", "no_construction", "no_trucks", "same_month", "exposed_only")) {
  frame <- switch(k, no_construction = stable[soc != "47-2061"], no_trucks = stable[soc != "53-3032"],
                  same_month = exact, exposed_only = stable[shock != 0], stable)
  rhs <- switch(k, state = "shock | state_fips", same_month = "shock | state_fips + soc + month",
                "shock | state_fips + soc")
  fit <- feols(as.formula(paste("difference ~", rhs)), data = frame, fixef.rm = "singleton")
  kept <- frame[obs(fit)]
  paired[[k]] <- rbindlist(lapply(c("before", "after", "difference"), function(v) {
    result <- screen_fit(frame, v, k, rhs, "shock")
    result[, `:=`(nonzero = sum(kept$shock != 0), filers_exposed = uniqueN(kept[shock != 0, filer]),
                  states_exposed = uniqueN(kept[shock != 0, state_fips]))]
  }))
}
paired <- rbindlist(paired)
stopifnot(nrow(paired) == 18L, all(is.finite(paired$jack_se)),
          all(abs(paired[outcome == "difference", slope] - paired[outcome == "after", slope] +
                  paired[outcome == "before", slope]) < 1e-7))
fwrite(paired, file.path(out, "bite_occupation_paired.csv"))

# Track every baseline filer-state-occupation, even when it stops posting.
# Compare same-code demand with total demand, which permits switching codes.
cell_key <- c("filer", "state_fips", "soc")
prior <- cases[season %in% 2019:2020, .(shock = first(premium), size = log1p(sum(req)),
               aewr_region_id = first(aewr_region_id)), by = cell_key]
prior <- prior[, if (all(is.finite(shock))) .SD, by = .(filer, state_fips)]
prior[, occupations := .N, by = .(filer, state_fips)]
totals <- cases[season >= 2021, .(all_req = sum(req)), by = .(filer, state_fips, season)]
same <- cases[season >= 2021, .(same_req = sum(req), same_cert = sum(cert0)), by = c(cell_key, "season")]
track <- prior[rep(seq_len(.N), each = 3L)]
track[, season := rep(2021:2023, .N / 3L)]
track <- merge(track, same, by = c(cell_key, "season"), all.x = TRUE)
track <- merge(track, totals, by = c("filer", "state_fips", "season"), all.x = TRUE)
track[is.na(same_req), `:=`(same_req = 0, same_cert = 0)]
track[is.na(all_req), all_req := 0]
stopifnot(nrow(track) == nrow(prior) * 3L, all(track$same_req <= track$all_req))
setorder(track, filer, state_fips, soc, season)
track[, retained := as.numeric(same_req > 0)]
vol <- c("same_req", "same_cert", "all_req")
track[, (vol) := lapply(.SD, log1p), .SDcols = vol]
outcomes <- c(vol, "retained")
track[, (outcomes) := lapply(.SD, function(v) v - shift(v)), by = cell_key, .SDcols = outcomes]
checks <- list()
for (k in c("all_codes", "single_code", "within_filer")) {
  frame <- switch(k, all_codes = track, single_code = track[occupations == 1L],
                  within_filer = track[occupations > 1L])
  rhs <- if (k == "within_filer") "shock + size | filer^state_fips + soc" else
    "shock + size | state_fips + soc"
  metrics <- if (k == "single_code") outcomes else setdiff(outcomes, "all_req")
  for (yr in 2022:2023) {
    name <- paste0(k, "_", yr)
    sample <- frame[season == yr]
    fit <- feols(as.formula(paste("same_req ~", rhs)), data = sample, fixef.rm = "singleton")
    checks[[name]] <- rbindlist(lapply(metrics, function(v) {
      screen_fit(sample, v, name, rhs, "shock")[, nonzero := sum(sample[obs(fit), shock] != 0)]
    }))
  }
}
check <- rbindlist(checks)
stopifnot(nrow(check) == 20L, all(is.finite(check$jack_se)))
fwrite(check, file.path(out, "bite_occupation_tracking.csv"))
