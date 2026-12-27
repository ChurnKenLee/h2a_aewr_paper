# Replicate the pre-2025 reference fits, then replace the local wage ranking
# with the observed fraction of eligible certified hours near the AEWR.
source("code/paths.R")
source(path_code("designs", "bite", "helpers.R"))
source("explorations/pre2025/bite_helpers.R")
b <- as.data.table(read_parquet(path_processed("bite_county_year_panel.parquet")))
assert_geo_columns(b, c("county_fips", "state_fips", "aewr_region_id"))
b[, year := as.integer(year)]
stopifnot(!anyDuplicated(b, by = c("county_fips", "year")))
raw <- b[year %in% c(2008L, 2010L), .(wage = mean(log(wage_p25)), exposure = first(E_p25)),
         by = .(aewr_region_id, county_fips)]
raw[, check := as.numeric(scale(-wage)), by = aewr_region_id]
stopifnot(max(abs(raw$check - raw$exposure)) < 1e-12)
x <- b[year %in% 2011:2024]
stopifnot(nrow(x) == 3108L * 14L)
base <- cost_base(x)
x <- merge(x, base[, .(county_fips, match_share, eligible)], by = "county_fips")
x[, match_x_rate := match_share * ln_aewr]
support <- rbindlist(lapply(c("2011_24", "2011_13", "2015_24"), function(period) {
  d <- switch(period, "2011_24" = x, "2011_13" = x[year <= 2013], "2015_24" = x[year >= 2015])
  d[, .(period, matched = sum(cert_hours_at_aewr_start_year) /
          sum(cert_hours_with_hourly_wage_and_aewr_start_year),
        coverage = sum(cert_hours_with_hourly_wage_and_aewr_start_year) /
          sum(man_hours_certified_start_year)), by = E_p25_quartile]
}))
fwrite(support, file.path(out, "bite_offer_quartiles.csv"))
base_stats <- base[eligible > 0, .(counties = .N, at_one = sum(match_share >= 1 - 1e-10),
                                 sd = sd(match_share), pooled = sum(at_rate) / sum(eligible))]
fwrite(base_stats, file.path(out, "bite_offer_support.csv"))
# Conditional validation uses hours as weights and only counties with offers.
offers <- x[cert_hours_with_hourly_wage_and_aewr_start_year > 0,
            .(county_fips, aewr_region_id, year, E_p25, match_share,
              share = share_cert_hours_at_aewr_start_year, w = cert_hours_with_hourly_wage_and_aewr_start_year)]
valid <- rbind(
  screen_fit(offers, "share", "local_p25", "E_p25 | aewr_region_id^year", "E_p25"),
  screen_fit(offers[year >= 2015 & is.finite(match_share)], "share", "lagged_matching",
             "match_share | aewr_region_id^year", "match_share"))
fwrite(valid, file.path(out, "bite_offer_prediction.csv"))

# Use the same rows in both projections, including singleton groups that
# have zero residual. The incumbent samples can start after 2011.
retained_share <- function(data, term, mod, w = rep(1, nrow(data))) {
  compare <- function(extra) {
    f <- as.formula(paste(term, "~", extra, "| county_fips + aewr_region_id^year"))
    model <- feols(f, data = data, weights = w, fixef.rm = "none")
    stopifnot(nobs(model) == nrow(data))
    sum(w * resid(model)^2)
  }
  compare(sprintf("i(year, %s, ref=%d)", mod, min(data$year))) / compare("1")
}

# Match the retained PPML branch's estimator with an earlier endpoint.
# The direct match-share models require prior presence. Repeat the old
# interaction on that frame to separate this restriction from measurement.
frames <- list(p25 = x, oews = x, shortfall = x,
               incumbent = x[year >= 2015 & is.finite(match_share)],
               direct = x[year >= 2015 & is.finite(match_share)],
               direct_early = x[year %in% 2015:2019 & is.finite(match_share)],
               direct_late = x[year %in% 2020:2024 & is.finite(match_share)],
               direct_support = x[year >= 2015 & is.finite(match_share) & eligible >= 5000])
res <- list()
for (k in names(frames)) {
  mod <- if (startsWith(k, "direct")) "match_share" else
    switch(k, oews = "E_oews", shortfall = "E_sf_log", "E_p25")
  term <- if (mod == "match_share") "match_x_rate" else paste0(mod, "_x_ln_aewr")
  z <- frames[[k]]
  z <- z[is.finite(get(mod))]
  split <- retained_share(z, term, mod)
  for (flex in c(FALSE, TRUE)) {
    pair <- list()
    rhs <- paste(term, if (flex) paste0("+ i(year,", mod, ",ref=", min(z$year), ")") else "",
                 "| county_fips + aewr_region_id^year")
    for (v in c("nbr_workers_certified_start_year", "man_hours_certified_start_year")) {
      model <- bite_fit_cv3j(z, as.formula(paste(v, "~", rhs)), term, "fepois", "aewr_region_id",
                             k, "exploratory", k, v, mod, rhs, paste(range(z$year), collapse = "-"))
      row <- as.data.table(model$summary)
      pair[[v]] <- model
      row[, `:=`(flexible = flex, share_unweighted = split)]
      if (!flex) {
        info <- bite_cluster_leverage(model$fit, model$used, term, outcome_col = v)
        weighted <- retained_share(model$used, term, mod, fitted(model$fit))
        row[, `:=`(effective_regions = info$g_eff_fisher, share_weighted = weighted)]
      }
      res[[length(res) + 1L]] <- row
    }
    delta <- bite_implied_difference(pair[[2]], pair[[1]], term, k, "exploratory", k,
              exposure_name = mod, fe_label = rhs, sample_label = paste(range(z$year), collapse = "-"))
    res[[length(res) + 1L]] <- as.data.table(delta$summary)[, flexible := flex]
  }
}
result <- rbindlist(res, fill = TRUE)
stopifnot(nrow(result) == 6L * length(frames), all(is.finite(result$se_cv3j)), all(result$year_max <= 2024L))
print(result[flexible == FALSE, .(spec_id, outcome, estimate, se_cv3j, share_weighted)], digits = 3)
fwrite(result, file.path(out, "bite_offer_ppml.csv"))

# Can the apparent position response be reproduced by a national time
# pattern, with no cross-region differences in wage growth?
national <- unique(x[, .(aewr_region_id, year, ln_aewr)])[, .(common = mean(ln_aewr)), by = year]
stopifnot(nrow(national) == 14L)
fake <- merge(frames$direct, national, by = "year")
fake[, `:=`(national_rate = match_share * common, linear = match_share * (year - 2015))]
checks <- list()
for (v in c("nbr_workers_certified_start_year", "man_hours_certified_start_year")) {
  for (k in c("national_rate", "linear", "with_trend")) {
    term <- if (k == "with_trend") "match_x_rate" else k
    rhs <- paste(term, if (k == "with_trend") "+ linear" else "", "| county_fips + aewr_region_id^year")
    model <- bite_fit_cv3j(fake, as.formula(paste(v, "~", rhs)), term, "fepois", "aewr_region_id",
                           k, "timing", k, v, "match_share", rhs, "2015-2024")
    checks[[length(checks) + 1L]] <- as.data.table(model$summary)
  }
}
timing <- rbindlist(checks)
stopifnot(nrow(timing) == 6L, all(is.finite(timing$se_cv3j)))
fwrite(timing, file.path(out, "bite_offer_trends.csv"))
