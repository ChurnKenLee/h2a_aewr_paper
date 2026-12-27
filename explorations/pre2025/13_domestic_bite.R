# Baseline U.S.-citizen crop workers below the annual FLS reference.
# This measures relative wage position, not job-level legal eligibility.
source("explorations/pre2025/bite_helpers.R")
rates <- annual_rates(county_data())
workers <- as.data.table(read_parquet(path_int("acs_ag_wages_nativity_micro.parquet"),
  col_select = c("state_fips", "year", "puma", "us_citizen", "ind_crop", "in_household", "hourly_wage",
                 "age", "sex", "perwt", "is_hispanic", "less_than_hs")))
workers <- workers[year %in% 2011:2024 & us_citizen & ind_crop & in_household &
                   hourly_wage %between% c(2, 150) & perwt > 0]
assert_geo_columns(workers, "state_fips")
workers <- merge(workers, rates, by = c("state_fips", "year"))
stopifnot(all(complete.cases(workers[, .(hourly_wage, puma, age, sex, is_hispanic, less_than_hs, aewr)])),
          is.character(workers$puma), all(grepl("^[0-9]{5}$", workers$puma)))
workers[, `:=`(demographic = paste(is_hispanic, less_than_hs),
               below = as.integer(hourly_wage < aewr), female = as.integer(sex == 2))]
results <- list()
support <- list()
for (design in c("group", "puma")) {
  # Keep a single PUMA vintage in the geographic version.
  z <- if (design == "group") copy(workers) else copy(workers[year %in% 2012:2021])
  z[, group := if (design == "group") demographic else puma]
  z[, cell := paste(state_fips, group)]
  end <- if (design == "group") 2013L else 2014L
  base <- z[year <= end, .(n0 = .N, w0 = sum(perwt), bite = weighted.mean(below, perwt),
                          effective_n = sum(perwt)^2 / sum(perwt^2)), by = cell]
  annual <- z[year > end, .(wage = weighted.mean(log(hourly_wage), perwt),
              female = weighted.mean(female, perwt), age = weighted.mean(age, perwt),
              age2 = weighted.mean(age^2, perwt), n = .N, below = weighted.mean(below, perwt)),
              by = .(cell, state_fips, group, year)]
  annual <- merge(annual, base, by = "cell")
  annual <- merge(annual, rates, by = c("state_fips", "year"))
  setorder(annual, cell, year)
  stopifnot(!anyDuplicated(annual, by = c("cell", "year")))
  annual[, `:=`(wage_growth = wage - shift(wage), change_female = female - shift(female),
                change_age = age - shift(age), change_age2 = age2 - shift(age2),
                adjacent = year - shift(year) == 1L), by = cell]
  annual[, `:=`(current = bite * growth, next_rate = bite * future, lag_rate = bite * previous,
                w = w0)]
  # Is below-reference status persistent out of sample? Use only the first
  # follow-up year, before any of the outcome changes in the main regression.
  check <- annual[year == end + 1L & n0 >= 15L]
  results[[length(results) + 1L]] <- screen_fit(check, "below", paste0(design, "_persistence"),
                                              "bite | state_fips", "bite")
  for (k in c("primary", "no_gradient", "equal_cells", "min30", "no_2020", "through_end")) {
    cutoff <- if (k == "min30") 30L else 15L
    sample <- annual[adjacent == TRUE & n0 >= cutoff & year <= if (k == "through_end") 2024L else 2023L]
    if (k == "equal_cells") sample[, w := 1]
    if (k == "no_2020") sample <- sample[!year %in% c(2020L, 2021L)]
    terms <- if (k == "through_end") c("current", "lag_rate") else c("current", "next_rate", "lag_rate")
    fe <- "cell + state_fips^year"
    if (design == "group") fe <- paste(fe, "+ group^year")
    if (k != "no_gradient") fe <- paste(fe, "+ year[bite]")
    rhs <- paste(terms, collapse = " + ")
    name <- paste(design, k, sep = "_")
    results[[length(results) + 1L]] <- screen_fit(sample, "wage_growth", name,
                  paste(rhs, "+ change_female + change_age + change_age2 |", fe), terms)
    if (k == "primary") {
      results[[length(results) + 1L]] <- screen_fit(sample, "change_female", name, paste(rhs, "|", fe), terms)
      results[[length(results) + 1L]] <- screen_fit(sample, "wage_growth", paste0(design, "_unadjusted"),
                                                  paste(rhs, "|", fe), terms)
      b <- base[n0 >= cutoff]
      support[[design]] <- data.table(design, baseline_cells = nrow(b), retained_cells = uniqueN(sample$cell),
        median_effective_n = median(b$effective_n), median_annual_n = median(sample$n),
        p10 = quantile(b$bite, .1), p90 = quantile(b$bite, .9), start_year = min(sample$year),
        last_year = max(sample$year))
    }
  }
}
est <- rbindlist(results)
stopifnot(nrow(est) == 48, all(is.finite(est$jack_se)))
print(est[term != "next_rate" & term != "lag_rate", .(spec, outcome, n, groups, slope, jack_se)], digits = 3)
fwrite(est, file.path(out, "bite_domestic_changes.csv"))
fwrite(rbindlist(support), file.path(out, "bite_domestic_support.csv"))
